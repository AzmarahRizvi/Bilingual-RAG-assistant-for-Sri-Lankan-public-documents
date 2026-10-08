"""PDF -> positioned text lines, with per-span legacy-font conversion and an OCR fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from lankarag.schema import DocumentMeta
from lankarag.text.sinhala import fm_converter, is_fm_font, normalize_text, repair_unicode_sinhala

log = logging.getLogger(__name__)

# Pages with fewer extractable characters than this are treated as scanned images.
_MIN_TEXT_CHARS = 40


@dataclass
class Line:
    page: int  # 0-indexed
    x0: float
    y0: float
    x1: float
    size: float
    bold: bool
    text: str
    page_width: float
    is_table: bool = False


def _is_skipped(page_no: int, skip: list[list[int]]) -> bool:
    return any(lo <= page_no <= hi for lo, hi in skip)


def _span_text(span: dict, encoding: str) -> str:
    text = span["text"]
    if encoding == "fm_abhaya" and is_fm_font(span["font"]):
        text = fm_converter().convert(text)
    return text


def _ocr_page_dict(page: pymupdf.Page, lang: str) -> dict:
    # Needs Tesseract with the language packs installed (`tesseract-ocr-sin` for Sinhala);
    # the Docker image ships them. Used for scanned gazettes, not for the Acts.
    tess_lang = "sin+eng" if lang == "si" else "eng"
    tp = page.get_textpage_ocr(language=tess_lang, dpi=300, full=True)
    return page.get_text("dict", textpage=tp)


def _dedupe(line: dict) -> list[dict]:
    """Drop fake-bold overprints: the printer draws "5." and then "5. Section 52 ..." at the
    same x, which would otherwise extract as "5.5. Section 52 ..."."""
    spans = line["spans"]
    out = []
    for i, s in enumerate(spans):
        nxt = spans[i + 1] if i + 1 < len(spans) else None
        if (
            nxt is not None
            and s["text"].strip()
            and abs(nxt["bbox"][0] - s["bbox"][0]) < 1.5
            and nxt["text"].startswith(s["text"].strip())
        ):
            continue
        out.append(s)
    return out


def _clean(text: str, doc: DocumentMeta) -> str:
    text = normalize_text(text)
    if doc.language == "si":
        text = repair_unicode_sinhala(text)
    return text.strip()


def _clip_text(page: pymupdf.Page, bbox, doc: DocumentMeta) -> str:
    d = page.get_text("dict", clip=pymupdf.Rect(bbox))
    parts = []
    for b in d["blocks"]:
        for ln in b.get("lines", []):
            parts.append("".join(_span_text(s, doc.encoding) for s in ln["spans"]))
    return _clean(" ".join(parts), doc)


def _find_tables(page: pymupdf.Page, doc: DocumentMeta) -> list[tuple[pymupdf.Rect, str]]:
    """Ruled tables (tax-rate bands, commencement tables) rendered as 'a | b' rows.

    Without this, PyMuPDF emits each cell as its own line and a rate band like
    'Exceeding Rs. 600,000 ... | Rs. 24,000 plus 8% ...' is split across unrelated lines.
    """
    out = []
    page_area = page.rect.width * page.rect.height
    for tab in page.find_tables().tables:
        rect = pymupdf.Rect(tab.bbox)
        if tab.col_count < 2 or tab.row_count < 2 or rect.width * rect.height > 0.8 * page_area:
            continue
        rows = []
        for row in tab.rows:
            cells = [_clip_text(page, c, doc) if c else "" for c in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            out.append((rect, "\n".join(rows)))
    return out


def extract_lines(path: Path, doc: DocumentMeta) -> list[Line]:
    lines: list[Line] = []
    with pymupdf.open(path) as pdf:
        for page in pdf:
            if _is_skipped(page.number, doc.skip_pages):
                continue
            tables = _find_tables(page, doc)
            emitted_tables: set[int] = set()
            page_dict = page.get_text("dict")
            n_chars = sum(
                len(s["text"].strip())
                for b in page_dict["blocks"]
                for ln in b.get("lines", [])
                for s in ln["spans"]
            )
            if n_chars < _MIN_TEXT_CHARS and page.get_images():
                log.info("%s p%d: no text layer, running OCR", doc.id, page.number + 1)
                page_dict = _ocr_page_dict(page, doc.language)

            for block in page_dict["blocks"]:
                for ln in block.get("lines", []):
                    spans = [s for s in ln["spans"] if s["text"].strip()]
                    if not spans:
                        continue
                    lead = spans[0]
                    centre = pymupdf.Rect(ln["bbox"]).tl + (2, 2)
                    hit = next((i for i, (r, _) in enumerate(tables) if centre in r), None)
                    if hit is not None:
                        # Replace all of a table's cell lines with one rendered table line,
                        # emitted where its first cell appeared in reading order.
                        if hit not in emitted_tables:
                            emitted_tables.add(hit)
                            rect, table_text = tables[hit]
                            lines.append(
                                Line(
                                    page=page.number,
                                    x0=rect.x0,
                                    y0=rect.y0,
                                    x1=rect.x1,
                                    size=round(lead["size"], 1),
                                    bold=False,
                                    text=table_text,
                                    page_width=page.rect.width,
                                    is_table=True,
                                )
                            )
                        continue
                    text = _clean("".join(_span_text(s, doc.encoding) for s in _dedupe(ln)), doc)
                    if not text:
                        continue
                    lines.append(
                        Line(
                            page=page.number,
                            x0=ln["bbox"][0],
                            y0=ln["bbox"][1],
                            x1=ln["bbox"][2],
                            size=round(max(s["size"] for s in spans), 1),
                            bold=bool(lead["flags"] & 16) or "bold" in lead["font"].lower(),
                            text=text,
                            page_width=page.rect.width,
                        )
                    )
    return lines
