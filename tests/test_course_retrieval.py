from langchain_core.documents import Document

from backend.services import course_retrieval as search


class SemanticStore:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def similarity_search(self, query, k, filter):
        self.calls.append((query, k, filter))
        return self.results[:k]


def test_semantic_only_store_preserves_existing_call():
    docs = [Document(page_content="教材正文")]
    store = SemanticStore(docs)
    assert search.retrieve_course_text(store, "问题", 3) == docs
    assert store.calls == [("问题", 3, {"source_type": {"$ne": "image"}})]


def test_hybrid_keeps_semantic_leader_and_unique_term_hit(monkeypatch):
    general = Document(page_content="概念讲解第一段。")
    other = Document(page_content="概念讲解第二段。")
    definition = Document(page_content="数字采样仪器的标记 QXP，表示一个用于检索的测试词。")
    index = search._BM25([general, other, definition])
    monkeypatch.setattr(search, "_lexical_index", lambda store: index)
    store = SemanticStore([general, other, general])
    results = search.retrieve_course_text(store, "QXP是什么意思？", 3)
    assert results == [general, definition, other]


def test_cross_source_sort_keeps_retriever_prior_and_citation_ids_without_term_overlap():
    books = [{"id": f"S{i}", "excerpt": "教材摘录"} for i in (1, 2, 3)]
    slides = [{"id": "P1", "excerpt": "课件摘录"}]
    videos = [{"id": f"V{i}", "excerpt": "课堂摘录"} for i in (1, 2)]
    groups = (books, slides, videos)
    ranked = search.rank_course_sources("Nyquist", groups)
    assert [s["id"] for s in ranked] == ["S1", "P1", "V1", "S2", "V2", "S3"]
    pinned = search.rank_course_sources("Nyquist", groups, selected_id="V2")
    assert pinned == [videos[1], *[s for s in ranked if s is not videos[1]]]


def test_cross_source_sort_can_return_three_relevant_passages_of_the_same_type():
    books = [{"id": f"S{i}", "excerpt": value} for i, value in enumerate(
        ["奈奎斯特判据的推导。", "奈奎斯特判据的应用。", "奈奎斯特判据的适用条件。"], 1)]
    other = [{"id": "P1", "excerpt": "采样与离散化。"}]
    assert search.rank_course_sources("奈奎斯特判据", (books, other))[:3] == books
