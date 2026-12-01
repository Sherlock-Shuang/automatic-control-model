"""Crop the actual textbook page locally and attach it to the existing image composer."""

import base64
import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

from backend.services.course_images import prepare_image
from backend.services.course_sources import read_course_page


_picker = components.declare_component("course_page_region",
                                       path=str(Path(__file__).with_name("course_clip_component")))


def crop_page_region(png, page, bbox):
    if (not isinstance(bbox, list) or len(bbox) != 4
            or any(type(n) is not int or not 0 <= n <= 1000 for n in bbox)):
        raise ValueError("选区无效，请在教材页上重新框选。")
    left, top, right, bottom = bbox
    if right <= left or bottom <= top:
        raise ValueError("请拖出有宽度和高度的选区。")
    with Image.open(BytesIO(png)) as sheet:
        width, height = sheet.size
        region = (left * width // 1000, top * height // 1000,
                  (right * width + 999) // 1000, (bottom * height + 999) // 1000)
        if region[2] - region[0] < 4 or region[3] - region[1] < 4:
            raise ValueError("选区太小，请多框进一点内容。")
        output = BytesIO()
        sheet.crop(region).save(output, "PNG")
    image = prepare_image(f"教材第{page}页选区.jpg", output.getvalue())
    return image, {"id": "S1", "title": "自动控制原理", "page": page, "bbox": bbox}


def render_page_clip(page, on_attach):
    """Return True if the interactive page is showing in place of the static preview."""
    if not st.toggle("框选本页", key="course_clip_enabled", help="拖出公式或框图，加入提问"):
        return False
    png, _ = read_course_page(page)
    if not png:
        return False
    generation = st.session_state.get("course_clip_generation", 0)
    revision = f"{page}.{hashlib.sha256(png).hexdigest()[:20]}.{generation}"
    selection = _picker(png=base64.b64encode(png).decode("ascii"), revision=revision,
                        page=page, key="course_clip_" + revision, default=None)
    if isinstance(selection, dict) and selection.get("revision") == revision:
        try:
            image, source = crop_page_region(png, page, selection.get("bbox"))
        except ValueError as error:
            st.warning(str(error))
        else:
            # A component's result survives reruns. Rotate the key before the callback
            # so sending the question or navigating back cannot attach the old crop again.
            st.session_state["course_clip_generation"] = generation + 1
            on_attach(image, source)
            st.rerun()
    return True
