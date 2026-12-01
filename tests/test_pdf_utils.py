"""Real PDF rendering boundaries, without private documents or a model."""
import fitz
import pytest

from backend.services.pdf_utils import pdf_to_images


def make_pdf(pages=1, width=300, height=400, **save_options):
    with fitz.open() as doc:
        for _ in range(pages):
            page = doc.new_page(width=width, height=height)
            page.insert_text((30, 40), "Synthetic homework")
        return doc.tobytes(**save_options)


def test_pdf_renders_every_page_as_jpeg():
    images = pdf_to_images(make_pdf(pages=2), dpi=150)
    assert len(images) == 2
    assert all(image.startswith(b"\xff\xd8") for image in images)


@pytest.mark.parametrize("options", [
    {"pages": 21},
    {"width": 10000, "height": 10000},
    {"encryption": fitz.PDF_ENCRYPT_AES_256, "owner_pw": "test-owner", "user_pw": "test-user"},
])
def test_rejects_unsupported_pdf_before_rendering(monkeypatch, options):
    pdf = make_pdf(**options)

    def forbidden_render(*args, **kwargs):
        pytest.fail("An unsupported PDF must be rejected before allocating a raster")

    monkeypatch.setattr(fitz.Page, "get_pixmap", forbidden_render)
    with pytest.raises(ValueError):
        pdf_to_images(pdf)
