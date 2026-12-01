"""Incremental semantic indexing uses current sources and keeps time locations."""
from unittest.mock import Mock

from backend.services import course_materials as assets, material_retrieval as retrieval


def test_changed_transcript_never_resurfaces_under_an_old_timestamp(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_MATERIALS_DATABASE", str(tmp_path / "materials.sqlite3"))
    monkeypatch.setenv("COURSE_TRANSCRIPTS_DIR", str(tmp_path))
    model = Mock()
    model.embed_documents.side_effect = lambda texts: [[1., 0.] for _ in texts]
    model.embed_query.return_value = [1., 0.]
    monkeypatch.setattr(retrieval, "encoder", lambda name: model)
    vtt = tmp_path / "反馈.vtt"
    vtt.write_text("WEBVTT\n\n00:10.000 --> 00:13.000\n闭环反馈设置。", encoding="utf-8")
    assert retrieval.build_index() == (1, 1)
    assert retrieval.search_materials("闭环反馈")[0]["start_ms"] == 10000
    assert retrieval.build_index() == (1, 0)
    assert model.embed_documents.call_count == 1

    vtt.write_text("WEBVTT\n\n00:20.000 --> 00:26.000\n修订之后的闭环反馈讲解。", encoding="utf-8")
    assert retrieval.search_materials("闭环反馈") == []
    assert retrieval.build_index() == (1, 1)
    assert retrieval.search_materials("闭环反馈")[0]["start_ms"] == 20000
    vtt.unlink()
    assert not retrieval.search_materials("闭环反馈")
    assert retrieval.build_index() == (0, 0)
    assert retrieval.index_count() == 0


def test_courseware_search_does_not_load_recordings_or_model(tmp_path, monkeypatch):
    monkeypatch.setenv("COURSE_MATERIALS_DATABASE", str(tmp_path / "materials.sqlite3"))
    monkeypatch.setattr(retrieval, "encoder", Mock(side_effect=AssertionError))
    monkeypatch.setattr(retrieval, "course_recordings", Mock(side_effect=AssertionError))
    pages = "\n\n".join(f"反馈控制课堂练习 {i}" for i in range(17))
    assets.publish("练习.md", pages.encode())
    matches = retrieval.search_materials("反馈控制", limit=40, semantic=False)
    assert len(matches) == 17
    assert all(s["kind"] == "material" for s in matches)
