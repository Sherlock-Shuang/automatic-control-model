"""Index imported handouts and timestamped recordings without changing the textbook index."""
from collections import Counter
from contextlib import closing
from functools import lru_cache
import json
import os

import numpy as np
from langchain_core.documents import Document

from backend.services import course_materials as assets
from backend.services.course_retrieval import _BM25, topical_terms
from backend.services.course_video import _passages, course_recordings


def model_name():
    return os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")


@lru_cache(maxsize=1)
def encoder(name):
    from langchain_huggingface import HuggingFaceEmbeddings
    from backend.services.local_db import _embedding_model_options
    return HuggingFaceEmbeddings(model_name=name, model_kwargs=_embedding_model_options(),
                                 encode_kwargs={"normalize_embeddings": True})


def corpus():
    yield from assets.material_chunks()
    for record in course_recordings():
        for cue in _passages(record.cues):
            source = record.source(cue)
            yield f"audio:{record.name}:{record.digest}:{cue.start}:{cue.end}", source


def build_index(progress=lambda done, total: None):
    rows = dict(corpus())
    model = model_name()
    with closing(assets.connect()) as db:
        existing = dict(db.execute("SELECT ref,source FROM vectors WHERE model=?", (model,)))
        encoded = {key: json.dumps(src, ensure_ascii=False, sort_keys=True) for key, src in rows.items()}
        changed = [key for key, value in encoded.items() if existing.get(key) != value]
        invalid = set(existing) - set(rows)
        # Prepare outside the transaction. Failed batches do not replace a usable index.
        results = []
        for start in range(0, len(changed), 48):
            batch = changed[start:start+48]
            vectors = encoder(model).embed_documents([rows[key]["excerpt"] for key in batch])
            for key, vector in zip(batch, vectors, strict=True):
                arr = np.asarray(vector, dtype="<f4")
                results.append((model, key, encoded[key], arr.tobytes()))
            progress(min(start+48, len(changed)), len(changed))
        with db:
            db.executemany("DELETE FROM vectors WHERE model=? AND ref=?", [(model, k) for k in invalid])
            db.executemany("INSERT OR REPLACE INTO vectors VALUES(?,?,?,?)", results)
    return len(rows), len(changed)


def index_count():
    if not assets.database().is_file():
        return 0
    with closing(assets.connect()) as db:
        return db.execute("SELECT count(*) FROM vectors WHERE model=?", (model_name(),)).fetchone()[0]


@lru_cache(maxsize=3)
def _index(path, version, model, recording_versions):
    chunks = dict(assets.material_chunks())
    docs = [Document(page_content=s["excerpt"], metadata={"ref": key}) for key, s in chunks.items()]
    lexical = _BM25(docs) if docs else None
    if recording_versions is None:
        return chunks, lexical, [], None
    current_recordings = dict(recording_versions)
    with closing(assets.connect()) as db:
        rows = db.execute("SELECT ref,source,embedding FROM vectors WHERE model=? ORDER BY ref", (model,)).fetchall()
    vectors, keys = [], []
    for key, serialized, raw in rows:
        source = json.loads(serialized)
        if source["kind"] == "video":
            if current_recordings.get(source["transcript"]) != source["digest"]:
                continue
        elif chunks.get(key) != source:
            continue
        chunks.setdefault(key, source)
        keys.append(key)
        vectors.append(np.frombuffer(raw, dtype="<f4"))
    return chunks, lexical, keys, np.asarray(vectors)


def search_materials(query, limit=3, *, semantic=True):
    path = assets.database()
    if not path.is_file() or limit <= 0 or not query.strip():
        return []
    stat = path.stat()
    # Replacing a VTT does not touch the database. A current file signature
    # keeps citations from a previous recording out of new answers.
    recordings = tuple((r.name, r.digest) for r in course_recordings()) if semantic else None
    chunks, lexical, keys, matrix = _index(str(path), (stat.st_mtime_ns, stat.st_size), model_name(), recordings)
    terms = topical_terms(query)
    scores = Counter()
    if lexical:
        for rank, doc in enumerate(lexical.search(query, max(limit, 12)), 1):
            if terms & topical_terms(doc.page_content):
                scores[doc.metadata["ref"]] += 1 / (8+rank)
    if semantic and keys:
        try:
            query_vec = np.asarray(encoder(model_name()).embed_query(query), dtype="<f4")
            sims = matrix @ query_vec
            for rank, i in enumerate(np.argsort(-sims)[:12], 1):
                if sims[i] >= .58:
                    scores[keys[i]] += 1 / (8+rank)
        except (OSError, ValueError, RuntimeError, ImportError):
            pass
    return [chunks[key] for key, _ in scores.most_common(limit)]
