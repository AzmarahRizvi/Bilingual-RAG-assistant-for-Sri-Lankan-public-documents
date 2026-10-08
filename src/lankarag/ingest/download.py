"""Download the corpus PDFs listed in data/corpus.yaml and verify their checksums."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import httpx
import yaml

from lankarag.config import get_settings
from lankarag.schema import DocumentMeta

log = logging.getLogger(__name__)


def load_manifest(path: Path | None = None) -> list[DocumentMeta]:
    path = path or get_settings().corpus_manifest
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [DocumentMeta(**d) for d in data["documents"]]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pdf_path(doc: DocumentMeta) -> Path:
    return get_settings().raw_dir / f"{doc.id}.pdf"


def download_corpus(force: bool = False) -> list[Path]:
    raw = get_settings().raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    paths = []
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for doc in load_manifest():
            dest = pdf_path(doc)
            if dest.exists() and not force and sha256_of(dest) == doc.sha256:
                log.info("cached  %s", dest.name)
                paths.append(dest)
                continue
            log.info("fetch   %s", doc.url)
            resp = client.get(doc.url)
            resp.raise_for_status()
            if not resp.content.startswith(b"%PDF"):
                raise RuntimeError(f"{doc.url} did not return a PDF")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(resp.content)
            digest = sha256_of(tmp)
            if digest != doc.sha256:
                tmp.unlink()
                raise RuntimeError(
                    f"checksum mismatch for {doc.id}: expected {doc.sha256}, got {digest}. "
                    "The publisher may have replaced the file; review it and update corpus.yaml."
                )
            tmp.rename(dest)
            paths.append(dest)
    return paths
