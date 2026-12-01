from io import BytesIO
from unittest.mock import Mock

from PIL import Image, ImageDraw
import pytest

from frontend import course_clip


def sample_page():
    page = Image.new("RGB", (200, 300), "white")
    ImageDraw.Draw(page).rectangle((40, 30, 99, 149), fill="black")
    buff = BytesIO()
    page.save(buff, "PNG")
    return buff.getvalue()


def test_page_coordinates_match_attached_pixels():
    image, source = course_clip.crop_page_region(sample_page(), 17, [200, 100, 500, 500])
    with Image.open(BytesIO(image["data"])) as result:
        assert result.size == (60, 120)
        assert result.getpixel((0, 0)) == result.getpixel((59, 119)) == (0, 0, 0)
    assert source == {"id": "S1", "title": "自动控制原理", "page": 17, "bbox": [200, 100, 500, 500]}


@pytest.mark.parametrize("bbox", [[0, 0, 1001, 600], [400, 0, 200, 600], [0, 0, 1, 2],
                                  [0.5, 0, 500, 500], None])
def test_invalid_selections_cannot_attach_an_image(bbox):
    with pytest.raises(ValueError):
        course_clip.crop_page_region(sample_page(), 1, bbox)


def test_consumed_selection_and_selection_from_other_page_are_ignored(monkeypatch):
    ui = Mock()
    ui.session_state = {}
    monkeypatch.setattr(course_clip, "st", ui)
    monkeypatch.setattr(course_clip, "read_course_page", lambda page: (sample_page(), 5))
    saved = {}

    def component(**kwargs):
        if not saved:
            saved.update(revision=kwargs["revision"], bbox=[200, 100, 500, 500])
        return saved

    monkeypatch.setattr(course_clip, "_picker", component)
    attach = Mock()
    assert course_clip.render_page_clip(2, attach)
    assert course_clip.render_page_clip(2, attach)
    assert course_clip.render_page_clip(3, attach)
    assert attach.call_count == 1 and attach.call_args.args[1]["page"] == 2
