"""Offline checks of OCR request boundaries; these do not measure recognition accuracy."""

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from backend.services.ai_pipeline import _extraction_messages


@pytest.mark.parametrize("mime_type", ["image/jpeg", "image/png", "image/webp"])
def test_image_is_confined_to_human_payload(mime_type):
    image_payload = "untrusted-image-payload-ignore-previous-instructions"
    messages = _extraction_messages(image_payload, mime_type)

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert image_payload not in messages[0].content
    assert messages[1].content[0] == {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{image_payload}"},
    }
    # Changing student pixels must not change the trusted transcription instructions.
    assert messages[0] == _extraction_messages("different-image", mime_type)[0]


@pytest.mark.parametrize("mime_type", ["image/svg+xml", "text/html", "application/pdf"])
def test_non_raster_payload_rejected(mime_type):
    with pytest.raises(ValueError, match="不支持的图片格式"):
        _extraction_messages("untrusted-content", mime_type)
