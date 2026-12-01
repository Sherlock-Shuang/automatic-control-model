"""Blend textbook phrase matching with the course embedding index."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import log1p
import re

from langchain_core.documents import Document


TEXT_FILTER = {"source_type": {"$ne": "image"}}
WORDS = re.compile(r"[a-zA-Z][a-zA-Z0-9]*|[\u3400-\u9fff]+|[0-9]+")
QUESTION_WORDS = re.compile(
    r"请(?:问|解释一下|解释|说明|给出)|什么(?:是|叫(?:做)?)|(?:起|有)什么(?:作用|区别|关系)|"
    r"什么时候讲|什么时候|为什么|是什么|怎么(?:样|理解)?|如何|什么|老师|课堂|教材|时间戳|视频|讲解|帮我|一下"
)


def topical_terms(query):
    return {term for term in _terms(QUESTION_WORDS.sub(" ", query)) if len(term) >= 2}


def _terms(text):
    for word in WORDS.findall(text.lower()):
        if not "\u3400" <= word[0] <= "\u9fff":
            yield word
            continue
        for size in (1, 2, 3):
            for i in range(len(word) - size + 1):
                yield word[i:i + size]


class _BM25:
    def __init__(self, documents):
        self.documents = documents
        self.postings = defaultdict(list)
        lengths = []
        for index, doc in enumerate(documents):
            counts = Counter(_terms(doc.page_content))
            lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self.postings[term].append((index, frequency))
        average = max(1, sum(lengths) / len(lengths))
        self.length_penalties = [1.2 * (0.25 + 0.75 * length / average) for length in lengths]

    def scores(self, query):
        scores = Counter()
        for term in sorted(set(_terms(query))):
            matches = self.postings.get(term)
            if not matches:
                continue
            inverse_frequency = log1p((len(self.documents) - len(matches) + 0.5) / (len(matches) + 0.5))
            if len(term) == 1:
                inverse_frequency *= 0.25
            for index, frequency in matches:
                scores[index] += inverse_frequency * 2.2 * frequency / (frequency + self.length_penalties[index])
        return scores

    def search(self, query, k):
        return [self.documents[i] for i, _ in self.scores(query).most_common(k)]


def rank_course_sources(query, groups, *, selected_id=None):
    """Rank existing citations across retrievers without changing their IDs or loading a model."""
    candidates = [(source, position) for group in groups for position, source in enumerate(group, 1)]
    if len(candidates) < 2:
        return [source for source, _ in candidates]
    documents = [
        Document(page_content="\n".join(filter(None, (source.get("title"), source.get("heading"), source["excerpt"]))))
        for source, _ in candidates
    ]
    scores = _BM25(documents).scores(QUESTION_WORDS.sub(" ", query))
    strongest = max(scores.values(), default=1)

    def priority(index):
        source, position = candidates[index]
        # Raw embedding scores from separate indices are not comparable. Keep
        # each retriever's rank as a prior alongside one shared lexical score.
        relevance = 0.7 * scores[index] / strongest + 0.3 / position
        return source["id"] == selected_id, relevance, -position

    return [candidates[i][0] for i in sorted(range(len(candidates)), key=priority, reverse=True)]


@lru_cache(maxsize=1)
def _lexical_index(vectorstore):
    # Build from the same open collection that supplied semantic results. This
    # also works with legacy chunks and doesn't depend on the source PDF layout.
    if not callable(getattr(vectorstore, "get", None)):
        return None
    from langchain_chroma import Chroma

    if not isinstance(vectorstore, Chroma):
        return None
    documents = []
    offset = 0
    while True:
        rows = vectorstore.get(where=TEXT_FILTER, include=["documents", "metadatas"], limit=512, offset=offset)
        texts = rows.get("documents") or []
        metadata = rows.get("metadatas") or [{} for _ in texts]
        for text, meta in zip(texts, metadata):
            if text and (meta or {}).get("source_type") != "image":
                documents.append(Document(page_content=text, metadata=meta or {}))
        if len(texts) < 512:
            break
        offset += len(texts)
    return _BM25(documents) if documents else None


def retrieve_course_text(vectorstore, query, k=5):
    """Return original text Documents. The first semantic and lexical hits each get a slot."""
    try:
        lexical = _lexical_index(vectorstore)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError):
        lexical = None
    if lexical is None:
        return vectorstore.similarity_search(query, k=k, filter=TEXT_FILTER)
    limit = max(12, k * 3)
    keywords = lexical.search(query, limit)
    if not keywords:
        return vectorstore.similarity_search(query, k=k, filter=TEXT_FILTER)
    semantic = vectorstore.similarity_search(query, k=limit, filter=TEXT_FILTER)
    by_text = {}
    scores = Counter()
    for ranking in (semantic, keywords):
        seen = set()
        for rank, doc in enumerate(ranking, 1):
            key = doc.page_content
            if key not in seen:
                by_text.setdefault(key, doc)
                scores[key] += 1 / (10 + rank)
                seen.add(key)
    # Keep the best of both retrieval methods before filling by reciprocal rank.
    leaders = [ranking[0].page_content for ranking in (semantic, keywords) if ranking]
    ordered = dict.fromkeys(leaders + [key for key, _ in scores.most_common()])
    return [by_text[key] for key in list(ordered)[:k]]
