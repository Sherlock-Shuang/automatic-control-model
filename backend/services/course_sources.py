"""Locate retrieved textbook excerpts in the local MinerU transcription and original PDF."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re


COURSE_FILES = Path(__file__).resolve().parents[2] / "output" / "自动控制原理" / "hybrid_auto"
CONTENT_LIST = COURSE_FILES / "自动控制原理_content_list.json"
ORIGINAL_PDF = COURSE_FILES / "自动控制原理_origin.pdf"


def _compact(text):
    return re.sub(r"\s+", "", text)


# Confirmed against the scan (PDF 69, printed 61). Bind to the exact OCR
# equation, not a global replacement of x or a page number in another edition.
_OCR_OVERSHOOT = "217fe7a3cbf13477e633d3f590dc24cc79595aee77c057ea35514b8ba6b08fa2"
_CHECKED_OVERSHOOT = r"\sigma_{\mathrm{p}}\% = e^{-\frac{\zeta\pi}{\sqrt{1-\zeta^2}}} \times 100\% \tag{3-38}"


def checked_math(text):
    if r"\sigma" not in text or r"\tag" not in text:
        return text

    def checked(match):
        normalized = _compact(match[0])
        return _CHECKED_OVERSHOOT if sha256(normalized.encode()).hexdigest() == _OCR_OVERSHOOT else match[0]

    return re.sub(r"\\sigma[^$]{1,350}?\\tag\s*\{\s*3\s*-\s*38\s*\}", checked, text)


def _valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(type(n) in (int, float) and 0 <= n <= 1000 for n in box)
            and box[0] < box[2] and box[1] < box[3])


@dataclass(frozen=True)
class _Page:
    number: int
    text: str
    ends: list[int]
    boxes: list
    headings: dict
    printed_number: int | None
    reading_text: str
    reading_blocks: tuple = ()
    checked_blocks: tuple = ()


@lru_cache(maxsize=1)
def _load_pages(path, modified_ns, size):
    # File identity is part of the cache key so rebuilt content is picked up.
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        return ()
    by_page = {}
    headings = {}
    printed_labels = {}
    reading_blocks = {}
    corrections = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        page_idx = row.get("page_idx")
        if type(page_idx) is not int or page_idx < 0:
            continue
        kind = row.get("type")
        if kind == "page_number":
            printed_labels.setdefault(page_idx, set()).add(str(row.get("text", "")).strip())
            continue
        if kind == "image":
            captions = row.get("image_caption")
            if isinstance(captions, list):
                reading_blocks.setdefault(page_idx, []).extend(
                    (t.strip(), None) for t in captions if isinstance(t, str) and t.strip())
            continue
        if kind == "list":
            parts = row.get("list_items")
            value = " ".join(x for x in parts if isinstance(x, str)) if isinstance(parts, list) else ""
        elif kind in ("text", "equation", "code"):
            value = row.get("text")
            if kind == "code" and not value:
                code = row.get("code_body")
                if isinstance(code, str) and code.strip():
                    value = "```\n" + code.strip() + "\n```"
        else:
            continue
        if isinstance(value, str) and value.strip():
            corrected = checked_math(value)
            if corrected != value:
                corrections.setdefault(page_idx, []).append(len(reading_blocks.get(page_idx, [])))
                value = corrected
            reading_blocks.setdefault(page_idx, []).append((value.strip(), row.get("bbox")))
            compact = _compact(value)
            by_page.setdefault(page_idx, []).append((compact, row.get("bbox")))
            if kind == "text" and row.get("text_level"):
                headings.setdefault(page_idx, {})[compact] = row.get("bbox")
    pages = []
    for page_idx, paragraphs in reading_blocks.items():
        blocks = by_page.get(page_idx, [])
        ends = []
        length = 0
        for value, _ in blocks:
            length += len(value)
            ends.append(length)
        labels = printed_labels.get(page_idx, set())
        label = next(iter(labels)) if len(labels) == 1 else ""
        printed = int(label) if re.fullmatch(r"[1-9][0-9]{0,4}", label) else None
        pages.append(_Page(page_idx + 1, "".join(t for t, _ in blocks), ends,
                           [box for _, box in blocks], headings.get(page_idx, {}), printed,
                           "\n".join(text for text, _ in paragraphs), tuple(paragraphs),
                           tuple(corrections.get(page_idx, ()))))
    return tuple(pages)


def _current_pages():
    try:
        stat = CONTENT_LIST.stat()
        return _load_pages(CONTENT_LIST, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError):
        return ()


def printed_page_number(pdf_page):
    """Use the printed folio recognized on this page, never an assumed cover offset."""
    return next((page.printed_number for page in _current_pages() if page.number == pdf_page), None)


def course_page_text(pdf_page):
    return next((page.reading_text for page in _current_pages() if page.number == pdf_page), "")


def course_page_passages(pdf_page):
    """Keep OCR block boundaries so display equations and repeated paragraphs stay identifiable."""
    page = next((item for item in _current_pages() if item.number == pdf_page), None)
    if page is None:
        return []
    blocks = getattr(page, "reading_blocks", ())
    if not blocks:
        # Older page caches held the joined plain text but no per-paragraph bounds.
        # Preserve complete multiline math and fenced examples when separating paragraphs.
        parts = re.split(r"(\$\$.*?\$\$|\\\[.*?\\\]|```.*?```)", course_page_text(pdf_page), flags=re.S)
        blocks = [(line.strip(), None) for i, part in enumerate(parts)
                  for line in ([part] if i % 2 else part.splitlines()) if line.strip()]
    return [{"id": "S1", "page": pdf_page, "title": "自动控制原理", "excerpt": text,
             **({"checked_math": True} if i in getattr(page, "checked_blocks", ()) else {}),
             "bbox": box if _valid_box(box) else None} for i, (text, box) in enumerate(blocks)]


@lru_cache(maxsize=1)
def _pdf_length(path, modified_ns, size):
    import fitz
    with fitz.open(path) as pdf:
        return len(pdf)


def course_pdf_length():
    try:
        stat = ORIGINAL_PDF.stat()
        return _pdf_length(ORIGINAL_PDF, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, RuntimeError):
        return 0


_CHAPTER_TITLE = re.compile(r"(?:(\d{1,2})(?=[\u3400-\u9fff])|第([一二三四五六七八九十百零〇0-9]+)章)(.+)")
_SECTION_TITLE = re.compile(r"((?:[\d]{1,2}|[A-Z])(?:\.\d{1,2}){1,3})\s*([^\d.].+)")


def course_outline():
    """Resolve chapter/section headings to their body pages and original bounding boxes."""
    chapters = []
    active = None
    for page in sorted(_current_pages(), key=lambda item: item.number):
        for heading, box in page.headings.items():
            # MinerU marks some TOC rows as headings. Their trailing folio is
            # absent from the heading on the actual chapter-opening page.
            if re.search(r"\d$", heading):
                continue
            chapter = _CHAPTER_TITLE.fullmatch(heading)
            section = _SECTION_TITLE.fullmatch(heading)
            bounds = box if _valid_box(box) else None
            if chapter or heading.startswith("附录") or heading == "参考文献":
                label = (f"第{chapter[1] or chapter[2]}章　{chapter[3]}" if chapter else heading)
                active = {"label": label, "page": page.number, "bbox": bounds, "sections": []}
                chapters.append(active)
            elif section and active is not None:
                label = f"{section[1]}　{section[2]}"
                active["sections"].append({"label": label, "page": page.number, "bbox": bounds})
    return chapters


def search_course_pages(query):
    """Literal full-text search, including headings, captions and equations skipped by Q&A ranking."""
    term = query.strip().casefold()
    if not term:
        return []
    matches = []
    for page in _current_pages():
        for line in page.reading_text.splitlines():
            offset = line.casefold().find(term)
            if offset < 0:
                continue
            compact = _compact(line)
            position = page.text.find(compact)
            box = None
            if position >= 0:
                block = bisect_right(page.ends, position)
                box = page.boxes[block]
            # Keep the actual occurrence visible when it falls deep inside a long paragraph.
            start = max(0, offset - 45)
            quote = line[start:max(start + 140, offset + len(term))]
            rank = 0 if compact in page.headings else 1
            matches.append((rank, page.number, {"id": "S1", "page": page.number, "title": "自动控制原理",
                                               "bbox": box if _valid_box(box) else None, "excerpt": quote}))
            break
    return [source for _, _, source in sorted(matches, key=lambda item: item[:2])]


@lru_cache(maxsize=1)
def _passage_index(path, modified_ns, size):
    from langchain_core.documents import Document
    from backend.services.course_retrieval import _BM25

    rows = json.loads(path.read_text(encoding="utf-8"))
    documents = []
    heading = ""
    for row in rows:
        if not isinstance(row, dict) or row.get("type") not in ("text", "list"):
            continue
        if row["type"] == "list":
            items = row.get("list_items")
            text = " ".join(x for x in items if isinstance(x, str)) if isinstance(items, list) else ""
        else:
            text = row.get("text")
        page = row.get("page_idx")
        if not isinstance(text, str) or type(page) is not int or page < 0:
            continue
        text = checked_math(text.strip())
        if row.get("text_level") or re.fullmatch(r"[（(]\d+[）)]\s*[^。，；]{2,24}", text):
            heading = re.sub(r"^(?:[（(]\d+[）)]|[\d.]+)\s*", "", text)
            continue
        context, heading = heading, ""
        # MinerU sometimes serialises the table of contents as long lists.
        # Navigation rows and chapter keyword lists cannot substantiate an answer.
        if context == "知识要点" or is_navigation_row(text):
            continue
        if len(text) < 24 or re.search(r"主要介绍以下内容|本章(?:还)?介绍了|参见本章习题", text):
            continue
        # An index of short comma-separated terms is not an explanation.
        clauses = re.split(r"[，、]", text.rstrip("。"))
        if len(clauses) >= 5 and max(map(len, clauses)) < 12:
            continue
        box = row.get("bbox")
        documents.append(Document(page_content=f"{context} {text}".strip(), metadata={
            "page": page + 1, "bbox": box if _valid_box(box) else None,
            "excerpt": text, "heading": context,
        }))
    return _BM25(documents) if documents else None


def is_navigation_row(text):
    """Exclude OCR contents rows, including short lists joined into plain text."""
    if re.search(r"[。！？；]", text):
        return False
    sections = re.findall(r"(?:^|\s)\d+\.\d+(?:\.\d+)*\s+[\u3400-\u9fff]", text)
    return len(sections) >= 3 or (len(sections) >= 2 and bool(re.search(r"\s\d+\s*$", text)))


def _prose_terms(text):
    """Index both spellings of a parenthesized Chinese qualifier, e.g. （完全）可控.

    Never strip groups from a formula. The original page and quoted excerpt are unchanged.
    """
    from backend.services.course_retrieval import _terms

    terms = set(_terms(text))
    joined = re.sub(r"[（(]([\u3400-\u9fff]{1,5})[）)](?=[\u3400-\u9fff])", r"\1", text)
    if joined != text:
        terms.update(_terms(joined))
    return terms


def search_book_passages(query, limit=3):
    """Read matching paragraphs directly from the page-indexed MinerU export."""
    from backend.services.course_retrieval import QUESTION_WORDS, _terms, topical_terms

    clean = QUESTION_WORDS.sub(" ", query)
    terms = topical_terms(query)
    aspects = {word for word in re.split(r"[\s，。？、,?!]+|[的是否要与及和]|分别", clean)
               if 2 <= len(word) <= 12}
    if not terms:
        return []
    try:
        stat = CONTENT_LIST.stat()
        index = _passage_index(CONTENT_LIST, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError):
        return []
    if not index or limit <= 0:
        return []
    # A conversational question creates many overlapping n-grams which occur
    # nowhere in this book. Count the vocabulary actually available to a hit,
    # while rejecting questions with very little connection to the corpus.
    known = {term for term in terms if term in index.postings}
    if len(known) < len(terms) / 3:
        return []
    matches = []
    for rank, doc in enumerate(index.search(clean, max(12, limit * 4))):
        terms_here = _prose_terms(doc.page_content)
        if not known.intersection(_terms(doc.metadata["excerpt"])) or len(known & terms_here) < max(1, len(known) * .4):
            continue
        # A matching section heading immediately followed by a definition is
        # stronger evidence than a paragraph which only mentions the term.
        definition = (doc.metadata["excerpt"].startswith(("指", "所谓", "凡是"))
                      and clean.strip(" ？?。") in doc.metadata["heading"])
        coverage = sum(word in doc.metadata["excerpt"] for word in aspects) / max(1, len(aspects))
        matches.append((rank - 8 * coverage - (15 if definition else 0), doc))
    matches.sort(key=lambda item: item[0])
    return [{"id": f"S{i}", "title": "自动控制原理", **doc.metadata}
            for i, (_, doc) in enumerate(matches[:limit], 1)]


def course_sections():
    """Reading entry points whose exact section headings occur on one PDF page."""
    pages = _current_pages()
    sections = []
    for section, title in [("2.4.3", "控制系统的传递函数"), ("3.4.1", "稳定性的概念"), ("5.4.1", "相对稳定性")]:
        key = section + title
        matches = [p for p in pages if key in p.headings]
        if len(matches) == 1:
            page = matches[0]
            box = page.headings[key]
            sections.append({"id": section, "title": title, "page": page.number,
                             "bbox": box if _valid_box(box) else None})
    return sections


def _locate(quote, pages):
    needle = _compact(quote)
    if len(needle) < 16:
        return None
    found = None
    for page in pages:
        offset = page.text.find(needle)
        if offset < 0:
            continue
        if found is not None or page.text.find(needle, offset + 1) >= 0:
            return None
        first = bisect_right(page.ends, offset)
        last = bisect_right(page.ends, offset + len(needle) - 1)
        boxes = page.boxes[first:last + 1]
        box = None
        if all(_valid_box(b) for b in boxes):
            box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                   max(b[2] for b in boxes), max(b[3] for b in boxes)]
        found = (page.number, box)
    return found


def _verified_excerpt(excerpt, pages):
    complete = _locate(excerpt, pages)
    if complete:
        return excerpt, complete
    # Chunk boundaries, Markdown tables, and figure paths can separate body
    # text from the rest of the chunk. Preserve the longest continuous portion
    # present in the original layout, including adjacent formulas and lists.
    candidates = set()
    for line in re.finditer(r"(?m)^\s*(?=\S)", excerpt):
        tail = excerpt[line.end():]
        positions = [i for i, char in enumerate(tail) if not char.isspace()]
        needle = "".join(tail[i] for i in positions)
        if len(needle) < 16:
            continue
        anchor = needle[:16]
        for page in pages:
            offset = page.text.find(anchor)
            while offset >= 0:
                length = 16
                end = min(len(needle), len(page.text) - offset)
                while length < end and page.text[offset + length] == needle[length]:
                    length += 1
                candidates.add(tail[:positions[length - 1] + 1])
                offset = page.text.find(anchor, offset + 1)
    for quote in sorted(candidates, key=lambda q: (-len(_compact(q)), excerpt.find(q), q)):
        result = _locate(quote, pages)
        if result:
            return quote, result
    return excerpt, (None, None)


def build_course_sources(documents):
    """Return prompt/display sources; a page identifies only the returned excerpt.

    Numbered pages are one-based PDF positions. A missing, ambiguous, or short
    match retains the retrieved excerpt and chapter without assigning a page.
    """
    pages = _current_pages()
    sources = []
    for document in documents:
        if isinstance(document, dict):
            text = document.get("content", "")
            metadata = document.get("metadata") or {}
        else:
            text = document.page_content
            metadata = document.metadata or {}
        if metadata.get("source_type") == "image" or not isinstance(text, str) or not text.strip():
            continue
        excerpt = checked_math(text.strip())[:450].strip()
        number = box = None
        if pages:
            excerpt, (number, box) = _verified_excerpt(excerpt, pages)
        sources.append({"id": f"S{len(sources) + 1}", "chapter": metadata.get("chapter") or metadata.get("Chapter"),
                        "excerpt": excerpt, "page": number, "bbox": box})
    return sources


@lru_cache(maxsize=8)
def _read_pdf_page(path, version, page, box):
    import fitz

    with fitz.open(path) as pdf:
        total = len(pdf)
        if page > total:
            return None, total
        sheet = pdf[page - 1]
        bounds = sheet.rect
        if box:
            rect = fitz.Rect(box[0] * bounds.width / 1000, box[1] * bounds.height / 1000,
                             box[2] * bounds.width / 1000, box[3] * bounds.height / 1000)
            sheet.draw_rect(rect * sheet.derotation_matrix, color=(0.85, 0.22, 0.05), width=2)
        zoom = 1450 / max(bounds.width, bounds.height)
        return sheet.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).tobytes("png"), total


def read_course_page(page, bbox=None):
    """Return the page image and actual length of the same local PDF."""
    if type(page) is not int or page < 1:
        return None, 0
    try:
        stat = ORIGINAL_PDF.stat()
        version = (stat.st_mtime_ns, stat.st_size)
        box = tuple(bbox) if _valid_box(bbox) else None
        return _read_pdf_page(ORIGINAL_PDF, version, page, box)
    except (OSError, RuntimeError, ValueError):
        return None, 0


def render_course_page(page, bbox=None):
    """Return a bounded-size PNG of the original page, with an optional MinerU block outline."""
    return read_course_page(page, bbox)[0]
