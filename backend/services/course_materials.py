"""Teacher-published course files and their page-level, stable references."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import posixpath
import re
import sqlite3
from zipfile import ZipFile

from defusedxml.ElementTree import fromstring
import fitz


def database():
    return Path(os.getenv("COURSE_MATERIALS_DATABASE") or
                Path(__file__).resolve().parents[2] / "output/course-materials/library.sqlite3")


def connect():
    path = database()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS assets(id TEXT PRIMARY KEY,title TEXT,ext TEXT,data BLOB,pages TEXT);
        CREATE TABLE IF NOT EXISTS vectors(model TEXT,ref TEXT,source TEXT,embedding BLOB,
                                           PRIMARY KEY(model,ref));
    """)
    return db


def _relationships(z, part):
    base = posixpath.dirname(part)
    rel_file = posixpath.join(base, "_rels", posixpath.basename(part) + ".rels")
    if rel_file not in z.namelist():
        return {}
    return {r.get("Id"): posixpath.normpath(posixpath.join(base, r.get("Target", ""))).lstrip("/")
            for r in fromstring(z.read(rel_file)) if r.get("TargetMode") != "External"}


def _slides(z):
    if sum(f.file_size for f in z.infolist()) > 220 * 1024**2 or len(z.infolist()) > 10000:
        raise ValueError("课件解压后过大，请按章节拆分。")
    doc = "ppt/presentation.xml"
    rels = _relationships(z, doc)
    rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    return [rels[node.attrib[rid]] for node in fromstring(z.read(doc)).findall("./{*}sldIdLst/{*}sldId")]


def _slide_elements(z, part):
    root = fromstring(z.read(part))
    lines = ["".join(n.text or "" for n in p.iter() if n.tag.endswith("}t")).strip()
             for p in root.iter() if p.tag.endswith("}p")]
    rel = _relationships(z, part)
    pictures = []
    for pic in root.findall(".//{*}blip"):
        path = rel.get(next((v for k, v in pic.attrib.items() if k.endswith("}embed")), ""))
        if path and Path(path).suffix.lower() in {".png", ".jpeg", ".jpg", ".webp"} and path not in pictures:
            pictures.append(path)
    return "\n".join(filter(None, lines)), pictures


def _location(ext, number):
    if ext == ".pptx":
        return f"第 {number} 张幻灯片"
    if ext == ".pdf":
        return f"PDF 第 {number} 页"
    return f"讲义第 {number} 段"


def extract_units(name, data, read_image=None):
    """Keep slide order, including hidden/image-only pages, so citations never shift."""
    if not data or len(data) > 50 * 1024**2:
        raise ValueError("请选择 50 MB 以内的非空课件。")
    ext = Path(name).suffix.lower()
    pages = []
    if ext == ".pdf":
        with fitz.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass or len(pdf) > 800:
                raise ValueError("请提供未加密、800 页以内的 PDF。")
            for page in pdf:
                value = page.get_text(sort=True).strip()
                if read_image and (not value or page.get_images() or page.get_drawings()):
                    zoom = min(2, 1500 / max(page.rect.width, page.rect.height))
                    ocr = read_image(page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png"))
                    value = "\n".join(filter(None, [value, ocr]))
                pages.append(value)
    elif ext == ".pptx":
        with ZipFile(BytesIO(data)) as z:
            for part in _slides(z):
                value, pictures = _slide_elements(z, part)
                if read_image:
                    value = "\n".join(filter(None, [value, *(read_image(z.read(p)) for p in pictures)]))
                pages.append(value)
    elif ext in {".md", ".txt"}:
        content = data.decode("utf-8-sig").strip()
        pages = [p.strip() for p in re.split(r"\n\s*\n", content) if p.strip()]
    else:
        raise ValueError("支持 PPTX、PDF、UTF-8 的 TXT 和 Markdown。")
    if not pages:
        raise ValueError("文件中没有可以打开的页或段落。")
    return pages


def publish(name, data, read_image=None):
    name = Path(name.replace("\\", "/")).name
    identity = sha256(data).hexdigest()
    pages = extract_units(name, data, read_image)
    with closing(connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT pages FROM assets WHERE id=?", (identity,)).fetchone()
        if old:
            previous = json.loads(old[0])
            if not read_image:
                return identity, previous
            # A blank OCR result can leave only the native text on a slide.
            pages = [prior if not current or prior.startswith(current + "\n") else current
                     for prior, current in zip(previous, pages, strict=True)]
            if pages == previous:
                return identity, previous
        db.execute("INSERT INTO assets VALUES(?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET pages=excluded.pages",
                   (identity, name, Path(name).suffix.lower(), data, json.dumps(pages, ensure_ascii=False)))
        db.execute("DELETE FROM vectors WHERE ref LIKE ?", (identity + ":%",))
    return identity, pages


def catalog():
    if not database().is_file():
        return []
    with closing(connect()) as db:
        return db.execute("SELECT id,title,ext,json_array_length(pages) FROM assets ORDER BY title,id").fetchall()


def _source(identity, title, ext, unit, text):
    return {"kind": "material", "material_id": identity, "title": title, "unit": unit,
            "location": _location(ext, unit), "excerpt": text}


def unit_source(identity, unit):
    if type(unit) is not int or unit < 1 or not database().is_file():
        return None
    with closing(connect()) as db:
        row = db.execute("SELECT title,ext,json_extract(pages,?) FROM assets WHERE id=?",
                         (f"$[{unit-1}]", identity)).fetchone()
    if row and row[2] is not None:
        return _source(identity, row[0], row[1], unit, row[2])
    return None


def original(identity):
    if not database().is_file():
        return None
    with closing(connect()) as db:
        return db.execute("SELECT title,ext,data FROM assets WHERE id=?", (identity,)).fetchone()


def illustrations(ext, data, unit):
    if ext == ".pdf":
        with fitz.open(stream=data, filetype="pdf") as pdf:
            page = pdf[unit-1]
            scale = min(1.3, 1600 / max(page.rect.width, page.rect.height))
            return [page.get_pixmap(matrix=fitz.Matrix(scale, scale)).tobytes("png")]
    if ext == ".pptx":
        with ZipFile(BytesIO(data)) as z:
            _, paths = _slide_elements(z, _slides(z)[unit-1])
            return [z.read(p) for p in paths]
    return []


def material_chunks():
    if not database().is_file():
        return
    with closing(connect()) as db:
        for identity, title, ext, encoded in db.execute("SELECT id,title,ext,pages FROM assets"):
            for unit, value in enumerate(json.loads(encoded), 1):
                value = value.strip()
                for start in range(0, len(value), 600):
                    yield f"{identity}:{unit}:{start}", _source(identity, title, ext, unit, value[start:start+700])
                    if start + 700 >= len(value):
                        break
