"""Offline regression tests: no provider requests or embedding downloads."""

import asyncio
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from backend.services import ai_pipeline, local_db


def grading_step(step_id=1, **changes):
    result = {
        "step_id": step_id,
        "is_correct": False,
        "points_awarded": 1.0,
        "feedback": f"第 {step_id} 项错误",
        "needs_review": False,
    }
    result.update(changes)
    return result


class ModelConfigurationTests(unittest.TestCase):
    def test_missing_key_fails_only_when_client_requested(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ai_pipeline.ModelConfigurationError, "DASHSCOPE_API_KEY"):
                ai_pipeline._get_llm("vision")

    def test_configuration_is_passed_without_altering_proxy(self):
        environment = {
            "DASHSCOPE_API_KEY": "offline-test-key",
            "VISION_MODEL": "test-vision",
            "AI_REQUEST_TIMEOUT_SECONDS": "12",
            "AI_MAX_RETRIES": "1",
            "HTTP_PROXY": "http://existing-proxy.invalid:1234",
        }
        with patch.dict(os.environ, environment, clear=True), patch.object(ai_pipeline, "_create_client") as create:
            ai_pipeline._get_llm("vision")
            self.assertEqual(create.call_args.args[0], "test-vision")
            self.assertEqual(create.call_args.args[-2:], (12.0, 1))
            self.assertEqual(os.environ["HTTP_PROXY"], environment["HTTP_PROXY"])


class SourceRecordTests(unittest.TestCase):
    def test_extended_sources_keep_order_deduplicate_and_share_the_original_character_budget(self):
        matches = [{"content": str(i) * 450, "metadata": {"source_document_id": str(i),
                    "chunk_index": 0, "char_start": 0, "char_end": 450}} for i in range(12)]
        invalid = [{"content": " " * 50}, {"content": "excluded" * 1000, "metadata": {"source_type": "image"}}]
        ordered = invalid + matches[:6] + [matches[0]] + matches[6:]
        records = ai_pipeline._source_records(ordered, text_only=True, max_records=12, total_characters=5400)
        self.assertLessEqual(sum(len(r["excerpt"]) for r in records), 5400)
        # Items 10 and 11 contain two-character numbers, so the single global
        # budget cuts the final included excerpt instead of increasing context.
        self.assertEqual([r["source_chunk"]["source_document_id"] for r in records], [str(i) for i in range(11)])
        self.assertEqual(records[-1]["source_chunk"]["char_end"], 450)
        self.assertEqual(len(ai_pipeline._source_records(matches)), 3)

    def test_record_limits_cannot_increase_excerpt_budget_past_5400(self):
        matches = [{"content": str(i) + "长" * 5000} for i in range(20)]
        records = ai_pipeline._source_records(matches, max_records=99, total_characters=99999)
        self.assertEqual(sum(len(r["excerpt"]) for r in records), 5400)
        self.assertTrue(all(len(r["excerpt"]) <= 1800 for r in records))
        self.assertEqual(len(records), 3)
        smaller = ai_pipeline._source_records(matches, max_records=12, total_characters=4000)
        self.assertEqual([len(r["excerpt"]) for r in smaller], [1800, 1800, 400])

    def test_invalid_source_budgets_fail_explicitly(self):
        for kwargs in ({"max_records": 0}, {"max_records": True}, {"total_characters": -1}):
            with self.assertRaises(ValueError):
                ai_pipeline._source_records([], **kwargs)

    def test_source_types_distinguish_legacy_text_and_generated_image_descriptions(self):
        matches = [
            {"content": "教材原文", "metadata": {"Chapter": "第三章"}},
            {"content": "自动生成的图表说明", "metadata": {"source_type": "image", "image_path": "example.jpg"}},
        ]
        records = ai_pipeline._source_records(matches)
        self.assertEqual(records[0]["source_type"], "text")
        self.assertEqual(records[0]["source_kind"], "textbook_text")
        self.assertEqual(records[1]["source_type"], "image")
        self.assertEqual(records[1]["source_kind"], "generated_image_description")
        self.assertEqual(ai_pipeline._source_records(matches, text_only=True), [records[0]])

    def test_generated_sources_are_filtered_before_the_three_source_limit(self):
        matches = [{"content": f"未核验说明{i}", "metadata": {"source_type": "image"}} for i in range(4)]
        matches += [{"content": "真正的教材原文", "metadata": {"Chapter": "第三章"}}]
        records = ai_pipeline._source_records(matches, text_only=True)
        self.assertEqual([r["excerpt"] for r in records], ["真正的教材原文"])

    def test_original_document_offsets_are_preserved_even_when_excerpt_is_trimmed(self):
        metadata = {
            "source_document_id": "textbook-chapter-07",
            "chunk_index": 0,
            "char_start": 0,
            "char_end": 2404,
            "chapter": "第七章",
            "internal_field": "not part of the citation",
        }
        match = {"content": "  " + "教材" * 1200 + "  ", "metadata": metadata}
        records = ai_pipeline._source_records([match])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["source_chunk"], {
            "source_document_id": "textbook-chapter-07",
            "chunk_index": 0,
            "char_start": 0,
            "char_end": 2404,
        })
        self.assertEqual(len(records[0]["excerpt"]), 1800)
        self.assertNotIn("page", records[0])
        self.assertNotIn("internal_field", records[0]["source_chunk"])
        self.assertEqual(metadata["char_end"], 2404)
        self.assertEqual(len(match["content"]), 2404)

    def test_partial_chunk_metadata_is_kept_without_inventing_missing_offsets(self):
        records = ai_pipeline._source_records([{
            "content": "片段",
            "metadata": {"source_document_id": "original-337", "char_start": 157},
        }])
        self.assertEqual(records[0]["source_chunk"], {
            "source_document_id": "original-337", "char_start": 157,
        })
        self.assertNotIn("char_end", records[0]["source_chunk"])
        self.assertNotIn("chunk_index", records[0]["source_chunk"])

    def test_legacy_sources_without_document_id_do_not_gain_guessed_chunk_citations(self):
        records = ai_pipeline._source_records([{
            "content": "旧教材片段",
            "metadata": {"char_start": 12, "char_end": 34, "Chapter": "第三章"},
        }])
        self.assertNotIn("source_chunk", records[0])
        self.assertEqual(records[0]["chapter"], "第三章")

    def test_identical_passages_at_different_original_offsets_remain_distinct_sources(self):
        matches = [{
            "content": "重复的教材句子",
            "metadata": {
                "source_document_id": "same-document",
                "chunk_index": index,
                "char_start": index * 100,
                "char_end": index * 100 + 8,
            },
        } for index in (0, 1)]
        records = ai_pipeline._source_records(matches + [matches[0]])
        self.assertEqual(len(records), 2)
        self.assertNotEqual(records[0]["source_id"], records[1]["source_id"])
        self.assertEqual([record["source_chunk"]["char_start"] for record in records], [0, 100])


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_dual_queries_match_diagnostic_and_keep_full_original_feedback(self):
        feedback, standard = "错" * 500, "答" * 500
        search = Mock(return_value=[])
        result = await ai_pipeline.node_c_rag_feedback_async(
            [grading_step(feedback=feedback)], search, question_text="题目背景",
            rubric=[{"step_id": 1, "description": "当前评分项"}], standard_answer=standard,
        )
        self.assertEqual([c.args[0] for c in search.call_args_list], [
            feedback[:420], "标准答案：" + standard[:300] + "\n反馈：" + feedback[:100],
        ])
        self.assertEqual(result["enhanced_results"][0]["feedback"], feedback)
        self.assertEqual(result["enhanced_results"][0]["points_awarded"], 1)

    async def test_dual_queries_merge_each_top_six_in_order_and_preserve_late_sources(self):
        first = [{"content": chr(65 + i) * 450, "metadata": {"source_document_id": f"first-{i}",
                   "chunk_index": 0, "char_start": 0, "char_end": 450}} for i in range(6)]
        second = [first[0]] + [{"content": chr(75 + i) * 450, "metadata": {"source_document_id": f"second-{i}",
                    "chunk_index": 0, "char_start": 0, "char_end": 450}} for i in range(5)]
        search = Mock(side_effect=lambda query: second if query.startswith("标准答案：") else first)
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content="仅用于离线回归")))
        with patch.object(ai_pipeline, "_get_llm", return_value=model):
            result = await ai_pipeline.node_c_rag_feedback_async(
                [grading_step(feedback="原反馈")], search, standard_answer="教师标准答案",
                question_text="题干背景", rubric=[{"step_id": 1, "description": "当前评分项"}],
            )
        sources = result["enhanced_results"][0]["rag_sources"]
        self.assertEqual(len(sources), 11)
        self.assertEqual([r["source_chunk"]["source_document_id"] for r in sources],
                         [f"first-{i}" for i in range(6)] + [f"second-{i}" for i in range(5)])
        self.assertEqual(sum(len(r["excerpt"]) for r in sources), 4950)
        payload = json.loads(model.ainvoke.call_args.args[0][1].content)
        self.assertEqual(payload["sources"], sources)
        self.assertEqual(payload["error_context"], "原反馈")
        self.assertEqual(payload["task_context"]["question_text"], "题干背景")
        self.assertNotIn("教师标准答案", json.dumps(payload["sources"], ensure_ascii=False))

    async def test_one_failed_query_preserves_other_route_sources_and_reports_warning(self):
        for failed_route in (1, 2):
            with self.subTest(failed_route=failed_route):
                def search(query):
                    route = 2 if query.startswith("标准答案：") else 1
                    if route == failed_route:
                        raise RuntimeError("offline retrieval failure")
                    return [{"content": "另一条路线返回的真实原文", "metadata": {"Chapter": "第三章"}}]

                model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content="原文讲解")))
                with patch.object(ai_pipeline, "_get_llm", return_value=model):
                    result = await ai_pipeline.node_c_rag_feedback_async([grading_step()], search, standard_answer="标答")
                model.ainvoke.assert_awaited_once()
                self.assertEqual(len(result["enhanced_results"][0]["rag_sources"]), 1)
                self.assertIn(f"第 {failed_route} 路", result["warnings"][0])
                self.assertEqual(result["enhanced_results"][0]["points_awarded"], 1)
                self.assertEqual(result["enhanced_results"][0]["feedback"], "第 1 项错误")

    async def test_both_failed_queries_do_not_call_model_or_erase_score(self):
        search = Mock(side_effect=RuntimeError("index unavailable"))
        with patch.object(ai_pipeline, "_get_llm", side_effect=AssertionError("no sources")):
            result = await ai_pipeline.node_c_rag_feedback_async([grading_step()], search, standard_answer="标答")
        self.assertEqual(search.call_count, 2)
        self.assertEqual(result["enhanced_results"][0]["rag_sources"], [])
        self.assertEqual(result["enhanced_results"][0]["points_awarded"], 1)
        self.assertIn("第 1 路", result["warnings"][0])
        self.assertIn("第 2 路", result["warnings"][0])

    async def test_legacy_rag_call_retains_feedback_only_query(self):
        search = Mock(return_value=[])
        original = grading_step(feedback="原判分依据保持完整")
        result = await ai_pipeline.node_c_rag_feedback_async([original], search)
        search.assert_called_once_with(original["feedback"])
        self.assertEqual(result["enhanced_results"][0]["feedback"], original["feedback"])
        self.assertEqual(result["enhanced_results"][0]["points_awarded"], original["points_awarded"])

    async def test_retrieval_adds_question_and_only_the_current_rubric_item(self):
        question = "单位负反馈，G(s)=12/[s(s+7)]，求闭环传递函数和稳定性。"
        rules = [{"step_id": 7, "description": "负反馈公式的应用", "points": 3},
                 {"step_id": 2, "description": "分母为s^2+7s+12", "points": 2}]
        originals = [grading_step(2, feedback="常数项误写成10"), grading_step(7, feedback="负反馈公式误用")]
        search = Mock(return_value=[{"content": "单位负反馈公式的教材依据", "metadata": {"Chapter": "第二章"}}])
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content="依据来源讲解")))
        with patch.object(ai_pipeline, "_get_llm", return_value=model):
            result = await ai_pipeline.node_c_rag_feedback_async(originals, search, question_text=question, rubric=rules)
        queries = [call.args[0] for call in search.call_args_list]
        second = next(query for query in queries if "常数项误写成10" in query)
        seventh = next(query for query in queries if "负反馈公式误用" in query)
        self.assertIn(question, second)
        self.assertIn("分母为s^2+7s+12", second)
        self.assertNotIn("负反馈公式的应用", second)
        self.assertIn("负反馈公式的应用", seventh)
        self.assertNotIn("分母为s^2+7s+12", seventh)
        for old, new in zip(originals, result["enhanced_results"]):
            for field in ("feedback", "points_awarded", "step_id", "is_correct"):
                self.assertEqual(new[field], old[field])
            self.assertNotIn("rag_sources", old)
        payloads = [json.loads(call.args[0][1].content) for call in model.ainvoke.call_args_list]
        self.assertEqual({p["task_context"]["rubric_description"] for p in payloads}, {r["description"] for r in rules})
        self.assertTrue(all(p["task_context"]["question_text"] == question for p in payloads))
        self.assertTrue(all("不是教材来源" in p["task_context"]["purpose"] for p in payloads))
        self.assertIn("必须以 sources", model.ainvoke.call_args.args[0][0].content)

    async def test_context_query_has_independent_field_budgets_and_keeps_original_feedback(self):
        question, description, feedback = "题" * 1000, "则" * 1000, "错" * 1000
        search = Mock(return_value=[])
        result = await ai_pipeline.node_c_rag_feedback_async(
            [grading_step(feedback=feedback)], search, question_text=question,
            rubric=[{"step_id": 1, "description": description}],
        )
        query = search.call_args.args[0]
        self.assertLessEqual(len(query), 450)
        self.assertEqual(query, "题干：" + question[:180] + "\n评分细则：" + description[:120] + "\n反馈：" + feedback[:120])
        self.assertEqual(result["enhanced_results"][0]["feedback"], feedback)

    async def test_missing_matching_rubric_does_not_add_another_items_description(self):
        search = Mock(return_value=[])
        await ai_pipeline.node_c_rag_feedback_async(
            [grading_step(5)], search, rubric=[{"step_id": 1, "description": "不是当前项"}],
        )
        search.assert_called_once_with("第 5 项错误")

    async def test_custom_search_cannot_inject_image_descriptions_into_feedback_model(self):
        search = Mock(return_value=[
            {"content": "看起来正确但未经验证的生成说明", "metadata": {"source_type": "image"}},
            {"content": "显式生成来源", "metadata": {"source_kind": "generated_image_description"}},
        ])
        with patch.object(ai_pipeline, "_get_llm", side_effect=AssertionError("no verified text source")):
            result = await ai_pipeline.node_c_rag_feedback_async([grading_step()], search, question_text="题目")
        self.assertEqual(result["enhanced_results"][0]["rag_sources"], [])
        self.assertIsNone(result["enhanced_results"][0]["rag_knowledge"])
        self.assertIn("教材原文依据", result["warnings"][0])
        self.assertEqual(result["enhanced_results"][0]["points_awarded"], 1)

    async def test_mixed_search_sends_only_textbook_text_to_feedback_model(self):
        matches = [
            {"content": "BAD_GENERATED_DESCRIPTION", "metadata": {"source_type": "image"}},
            {"content": "教材原文支持", "metadata": {"Chapter": "第三章"}},
        ]
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content="讲解")))
        with patch.object(ai_pipeline, "_get_llm", return_value=model):
            result = await ai_pipeline.node_c_rag_feedback_async([grading_step()], lambda _: matches)
        payload = model.ainvoke.call_args.args[0][1].content
        self.assertNotIn("BAD_GENERATED_DESCRIPTION", payload)
        self.assertEqual(len(result["enhanced_results"][0]["rag_sources"]), 1)
        self.assertEqual(result["enhanced_results"][0]["rag_sources"][0]["source_kind"], "textbook_text")

    async def test_transcription_uses_actual_image_mime(self):
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content='{"steps":[]}')))
        with patch.object(ai_pipeline, "_get_llm", return_value=model):
            await ai_pipeline.node_a_extract_steps_async("encoded-image", "image/png")
        messages = model.ainvoke.call_args.args[0]
        self.assertEqual(messages[1].content[0]["image_url"]["url"], "data:image/png;base64,encoded-image")
        self.assertIn("teacher_annotations_present", messages[0].content)
        self.assertIn("[无法辨认]", messages[0].content)

    async def test_grading_passes_question_and_evidence_with_shared_prompt(self):
        model = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(content="[]")),
            invoke=Mock(return_value=SimpleNamespace(content="[]")),
        )
        rubric = [{"step_id": 7, "description": "稳定性", "points": 3}]
        args = ('[{"step_id":1,"content":"学生原文"}]', "完整标答", rubric, "G(s)=1/(s+1)，判定稳定性")
        with patch.object(ai_pipeline, "_get_llm", return_value=model):
            await ai_pipeline.node_b_logic_matcher_async(*args)
            ai_pipeline.node_b_logic_matcher(*args)
        async_messages = model.ainvoke.call_args.args[0]
        self.assertEqual(async_messages, model.invoke.call_args.args[0])
        payload = json.loads(async_messages[1].content)
        self.assertEqual(payload["question_text"], args[-1])
        self.assertEqual(payload["student_steps"], args[0])
        self.assertEqual(payload["rubric"], rubric)
        self.assertIn("student_step_ids", async_messages[0].content)

    async def test_empty_retrieval_never_calls_model_or_loses_score(self):
        original = [grading_step()]
        with patch.object(ai_pipeline, "_get_llm", side_effect=AssertionError("must not call model")):
            result = await ai_pipeline.node_c_rag_feedback_async(original, lambda _: [])
        self.assertEqual(result["enhanced_results"][0]["points_awarded"], 1)
        self.assertEqual(result["enhanced_results"][0]["rag_sources"], [])
        self.assertEqual(len(result["warnings"]), 1)
        self.assertNotIn("rag_sources", original[0])

    async def test_failure_isolated_and_sources_preserved_off_event_loop(self):
        event_loop_thread = threading.get_ident()
        search_threads = []

        def search(query):
            search_threads.append(threading.get_ident())
            if "1" in query:
                raise RuntimeError("offline index failure")
            return [{"content": "稳定性的教材内容", "metadata": {
                "Chapter": "第三章", "page": 53, "image_path": "output/example.png",
            }}]

        model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content="依据所列教材解释错误。")))
        with patch.object(ai_pipeline, "_get_llm", return_value=model):
            result = await ai_pipeline.node_c_rag_feedback_async([grading_step(1), grading_step(2)], search)
        self.assertTrue(all(thread != event_loop_thread for thread in search_threads))
        self.assertEqual([step["points_awarded"] for step in result["enhanced_results"]], [1, 1])
        source = result["enhanced_results"][1]["rag_sources"][0]
        self.assertEqual(source["chapter"], "第三章")
        self.assertEqual(source["page"], "53")
        self.assertEqual(source["image_path"], "output/example.png")
        self.assertTrue(source["source_id"].startswith("kb-"))
        self.assertEqual(len(result["warnings"]), 1)
        model.ainvoke.assert_awaited_once()

    async def test_model_failure_keeps_score_and_actual_sources(self):
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=RuntimeError("provider offline")))
        with patch.object(ai_pipeline, "_get_llm", return_value=model):
            result = await ai_pipeline.node_c_rag_feedback_async(
                [grading_step()], lambda _: [{"content": "教材", "metadata": {"chapter": "第三章 53"}}]
            )
        step = result["enhanced_results"][0]
        self.assertEqual(step["points_awarded"], 1)
        self.assertIsNone(step["rag_knowledge"])
        self.assertEqual(len(step["rag_sources"]), 1)
        self.assertNotIn("page", step["rag_sources"][0])
        self.assertEqual(len(result["warnings"]), 1)

    async def test_long_context_bounded_and_duplicate_sources_removed(self):
        match = {"content": "长" * 10000, "metadata": {"page": 0}}
        matches = [match, match] + [{"content": str(i) * 10000} for i in range(4)]
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content="有教材依据的讲解")))
        with patch.object(ai_pipeline, "_get_llm", return_value=model):
            result = await ai_pipeline.node_c_rag_feedback_async([grading_step()], lambda _: matches)
        sources = result["enhanced_results"][0]["rag_sources"]
        self.assertEqual(len(sources), 3)
        self.assertEqual(sources[0]["page"], "0")
        self.assertTrue(all(len(source["excerpt"]) <= 1800 for source in sources))
        payload = json.loads(model.ainvoke.call_args.args[0][1].content)
        self.assertEqual(payload["sources"], sources)

    async def test_uncertain_work_not_called_correct_or_explained_as_error(self):
        search = Mock(side_effect=AssertionError("uncertain step must not be taught as confirmed error"))
        result = await ai_pipeline.node_c_rag_feedback_async([grading_step(needs_review=True)], search)
        search.assert_not_called()
        self.assertIn("复核", result["overall"])
        self.assertNotIn("完全正确", result["overall"])

    async def test_bad_optional_rag_configuration_does_not_discard_grading(self):
        with patch.dict(os.environ, {"RAG_MAX_CONCURRENCY": "invalid"}):
            result = await ai_pipeline.node_c_rag_feedback_async([grading_step(is_correct=True)], lambda _: [])
        self.assertEqual(result["enhanced_results"][0]["points_awarded"], 1)
        self.assertEqual(len(result["warnings"]), 1)


class LocalDatabaseTests(unittest.TestCase):
    def test_path_is_absolute_and_independent_of_working_directory(self):
        self.assertTrue(Path(local_db.DB_PATH).is_absolute())

    def test_missing_index_is_not_created(self):
        with tempfile.TemporaryDirectory() as temp:
            missing = Path(temp) / "does-not-exist"
            with patch.object(local_db, "DB_PATH", str(missing)), patch.object(local_db, "_vectorstore", None):
                with self.assertRaisesRegex(local_db.KnowledgeBaseUnavailable, "未安装"):
                    local_db.get_vectorstore()
            self.assertFalse(missing.exists())

    def test_empty_collection_is_rejected_before_loading_embeddings(self):
        with tempfile.TemporaryDirectory() as temp:
            connection = sqlite3.connect(Path(temp) / "chroma.sqlite3")
            connection.executescript(
                'CREATE TABLE collections(id TEXT, name TEXT);'
                'CREATE TABLE segments(id TEXT, collection TEXT);'
                'CREATE TABLE embeddings(segment_id TEXT);'
            )
            connection.close()
            with patch.object(local_db, "DB_PATH", temp), patch.object(local_db, "_vectorstore", None):
                with self.assertRaisesRegex(local_db.KnowledgeBaseUnavailable, "为空"):
                    local_db.get_vectorstore()

    def test_search_preserves_metadata_and_exposes_unavailability(self):
        metadata = {"Chapter": "第三章", "page": 53, "image_path": "example.png"}
        vectorstore = SimpleNamespace(similarity_search=Mock(return_value=[
            SimpleNamespace(page_content="教材原文", metadata=metadata)
        ]))
        with patch.object(local_db, "get_vectorstore", return_value=vectorstore):
            result = local_db.similarity_search("稳定性")
        self.assertEqual(result, [{"content": "教材原文", "metadata": metadata}])
        vectorstore.similarity_search.assert_called_once_with("稳定性", k=3, filter={"source_type": {"$ne": "image"}})
        with patch.object(local_db, "get_vectorstore", side_effect=RuntimeError("broken")):
            with self.assertRaises(local_db.KnowledgeBaseUnavailable):
                local_db.similarity_search("稳定性")


class RagSynchronousCompatibilityTests(unittest.TestCase):
    def test_sync_wrapper_forwards_optional_keyword_context(self):
        implementation = AsyncMock(return_value={"enhanced_results": []})
        rules = [{"step_id": 1, "description": "当前评分项"}]
        search = Mock()
        with patch.object(ai_pipeline, "node_c_rag_feedback_async", implementation):
            result = ai_pipeline.node_c_rag_feedback([], search, question_text="题干", rubric=rules, standard_answer="标答")
        implementation.assert_awaited_once_with([], search, question_text="题干", rubric=rules, standard_answer="标答")
        self.assertEqual(result, {"enhanced_results": []})

    def test_sync_legacy_two_argument_call_remains_valid(self):
        search = Mock(return_value=[])
        result = ai_pipeline.node_c_rag_feedback([grading_step()], search)
        search.assert_called_once_with("第 1 项错误")
        self.assertEqual(result["enhanced_results"][0]["points_awarded"], 1)


if __name__ == "__main__":
    unittest.main()
