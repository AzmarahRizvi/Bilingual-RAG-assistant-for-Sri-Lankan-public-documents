"""Ingestion: PDFs -> data/processed/sections.jsonl (+ a quality report)."""

from __future__ import annotations

import json
import logging

from lankarag.config import get_settings
from lankarag.ingest.download import load_manifest, pdf_path
from lankarag.ingest.pdf import extract_lines
from lankarag.ingest.structure import parse_sections
from lankarag.schema import DocumentMeta, Section
from lankarag.text.sinhala import orphan_prebase_count, sinhala_ratio

log = logging.getLogger(__name__)


def ingest_document(doc: DocumentMeta) -> list[Section]:
    lines = extract_lines(pdf_path(doc), doc)
    return parse_sections(lines, doc)


def _report(doc: DocumentMeta, sections: list[Section]) -> dict:
    numbered = [s for s in sections if s.section_id[0].isdigit()]
    text = "\n".join(s.text for s in sections)
    nums = sorted({int("".join(c for c in s.section_id if c.isdigit())) for s in numbered})
    missing = sorted(set(range(1, nums[-1] + 1)) - set(nums)) if nums else []
    return {
        "doc_id": doc.id,
        "sections": len(numbered),
        "schedules": len(sections) - len(numbered),
        "untitled_sections": [s.section_id for s in numbered if not s.title],
        "missing_section_numbers": missing,
        "chars": len(text),
        "sinhala_ratio": round(sinhala_ratio(text), 3),
        # Pre-base vowel signs at a word start = legacy-font reordering failures.
        "orphan_prebase_signs": orphan_prebase_count(text) if doc.language == "si" else 0,
    }


def run_ingestion() -> list[dict]:
    settings = get_settings()
    out_dir = settings.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    with (out_dir / "sections.jsonl").open("w", encoding="utf-8") as f:
        for doc in load_manifest():
            sections = ingest_document(doc)
            for s in sections:
                f.write(s.model_dump_json() + "\n")
            rep = _report(doc, sections)
            reports.append(rep)
            log.info("%s: %d sections, %d schedules", doc.id, rep["sections"], rep["schedules"])
    (out_dir / "ingest_report.json").write_text(
        json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return reports


def load_sections() -> list[Section]:
    path = get_settings().processed_dir / "sections.jsonl"
    return [Section.model_validate_json(line) for line in path.read_text("utf-8").splitlines()]
