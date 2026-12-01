"""Resolve an explicit follow-up about the open textbook page or lecture clip."""
import re

from backend.services.course_sources import course_page_text
from backend.services.course_video import simplified


_PAGE = re.compile(r"(?:这(?:一|个)?页|本页|当前页|这(?:张|幅|个)图|这个公式|这道例题)")
_CLIP = re.compile(r"(?:这(?:一)?(?:节课|段课|段视频|段录音|段字幕)|当前(?:字幕|片段))")
_PASSAGE = re.compile(r"(?:这(?:一)?段|这句话|这一句|这部分|这里|此处|高亮(?:处|部分|的))")


def reading_source(question, reader, page):
    if not reader:
        return None
    question = simplified(question)
    is_passage = bool(_PASSAGE.search(question))
    if reader.get("kind") == "material":
        if is_passage or _PAGE.search(question) or re.search(r"这(?:一)?张|这份课件|当前课件", question):
            return {**reader, "id": "P1"}
        return None
    if reader.get("kind") == "video":
        if _PAGE.search(question) or not (_CLIP.search(question) or is_passage) or not reader.get("excerpt"):
            return None
        return {**reader, "id": "V1", "excerpt": simplified(reader["excerpt"])}
    if _CLIP.search(question) or not (_PAGE.search(question) or is_passage):
        return None
    page = page if page is not None else reader.get("page")
    if is_passage and not _PAGE.search(question) and page == reader.get("page") and reader.get("excerpt"):
        return {**reader, "id": "S1"}
    if type(page) is not int or page < 1:
        return None
    return {"id": "S1", "title": reader.get("title") or "自动控制原理", "page": page,
            "bbox": None, "excerpt": course_page_text(page)[:6000]}
