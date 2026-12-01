"""Original teacher files. Task records refer to these immutable content-addressed bytes."""
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import fitz
from PIL import Image

from backend.models.schemas import TaskOriginal
from backend.services.grading import MAX_IMAGE_PIXELS, MAX_PAGES


def describe(data, filename):
    name = Path(filename.replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    if not name or len(name) > 240 or any(ord(ch) < 32 for ch in name):
        raise ValueError("原件文件名无效。")
    if suffix == ".pdf":
        with fitz.open(stream=data, filetype="pdf") as doc:
            if not doc.is_pdf or doc.needs_pass or not 1 <= len(doc) <= MAX_PAGES:
                raise ValueError(f"PDF 必须可读取且包含 1 至 {MAX_PAGES} 页。")
        mime = "application/pdf"
    else:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"PNG", "JPEG"} or image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("请选择可读取的 PNG 或 JPG 图片。")
            mime = Image.MIME[image.format]
            image.verify()
    return TaskOriginal(filename=name, digest=sha256(data).hexdigest(), mime=mime)


def matches(path, digest):
    return path.is_file() and sha256(path.read_bytes()).hexdigest() == digest


def retain(folder, original, data):
    target = folder / original.digest
    if matches(target, original.digest):
        return None
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except OSError:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
