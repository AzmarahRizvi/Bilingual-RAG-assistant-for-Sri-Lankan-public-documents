"""Tools the agent can call.

Schemas are LangChain tools (bound to the planner model for native tool calling); the
graph's tool node executes them against the objects below, so tools can return both a
message for the planner and state updates (retrieved chunks, notes) for the generator.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Callable
from typing import Literal

import httpx
from langchain_core.tools import tool

from lankarag.schema import Chunk, RetrievedChunk

# --- tool schemas (what the planner sees) ------------------------------------------------


@tool
def search_tax_law(query: str) -> str:
    """Search the Inland Revenue Act No. 24 of 2017 and its 2021-2026 amendments (English
    and Sinhala) with hybrid dense + keyword retrieval. Use one focused query per call;
    call it again with a different query for each part of a multi-part question."""
    raise NotImplementedError  # executed by the graph's tool node


@tool
def lookup_section(section_id: str, language: Literal["en", "si"] = "en") -> str:
    """Fetch a specific section or schedule of the Act by number from the sections
    database, e.g. "52", "15A" or "Schedule 3". Use when the user names a section."""
    raise NotImplementedError


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str = "LKR") -> str:
    """Convert an amount between currencies at today's market rate (live API). Use only
    when the question involves money in a foreign currency, e.g. foreign income in USD."""
    raise NotImplementedError


@tool
def ask_clarifying_question(question: str) -> str:
    """Ask the user one short clarifying question instead of answering, when the request is
    too vague to search (it is unclear which tax, person or period is meant). Write it in
    the user's language."""
    raise NotImplementedError


@tool
def decline(reason: str) -> str:
    """Decline a question that is out of scope: not about Sri Lankan income tax under the
    Inland Revenue Act (e.g. another country, VAT or customs, unrelated topics), or a request
    for personal legal or financial advice. Give a one-sentence reason in the user's
    language."""
    raise NotImplementedError


ALL_TOOLS = [search_tax_law, lookup_section, convert_currency, ask_clarifying_question, decline]
TERMINAL_TOOLS = {"ask_clarifying_question": "clarify", "decline": "refuse"}


# --- sections database ---------------------------------------------------------------------


def normalise_section_id(raw: str) -> str:
    """'s. 15a' -> '15A', 'Section 52' -> '52', 'schedule 3' / 'Third Schedule' -> 'Schedule-3'."""
    s = raw.strip()
    ordinals = {
        "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
        "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    }  # fmt: skip
    m = re.search(r"(\w+)\s+schedule", s, re.I)
    if m and m.group(1).lower() in ordinals:
        return f"Schedule-{ordinals[m.group(1).lower()]}"
    m = re.search(r"schedule[\s\-]*(\d+)", s, re.I)
    if m:
        return f"Schedule-{m.group(1)}"
    m = re.search(r"(\d+)\s*([A-Za-z])?\b", s)
    if m:
        return m.group(1) + (m.group(2) or "").upper()
    return s


class SectionDB:
    """SQLite table over the served index's chunks, queried with SQL by section number.

    Built from the index (not data/processed) so it works inside the Docker image, which
    ships only the index artifacts.
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        self._lock = threading.Lock()
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute(
            "CREATE TABLE chunks (idx INTEGER PRIMARY KEY, doc_id TEXT, section_id TEXT, "
            "language TEXT, version TEXT, title TEXT, parent_id TEXT)"
        )
        self._db.execute("CREATE INDEX ix_section ON chunks (section_id, language)")
        self._db.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (i, c.doc_id, c.section_id, c.language, c.version, c.title, c.parent_id)
                for i, c in enumerate(chunks)
            ],
        )

    def lookup(self, section_id: str, language: str = "en", limit: int = 4) -> list[Chunk]:
        sid = normalise_section_id(section_id)
        with self._lock:
            rows = self._db.execute(
                # Consolidated (current) text first, then amendments, then as-enacted.
                "SELECT idx, parent_id FROM chunks WHERE section_id = ? AND language = ? "
                "ORDER BY CASE WHEN version LIKE 'consolidated%' THEN 0 ELSE 1 END, "
                "doc_id, idx",
                (sid, language),
            ).fetchall()
        out, seen = [], set()
        for idx, parent in rows:
            key = parent or idx
            if key not in seen:
                seen.add(key)
                out.append(self._chunks[idx])
        return out[:limit]


# --- exchange-rate API ---------------------------------------------------------------------

RateFetcher = Callable[[str], dict]


def http_rate_fetcher(url_template: str, timeout: float = 10.0) -> RateFetcher:
    """Fetch {"rates": {...}, "time_last_update_utc": ...} for a base currency."""

    def fetch(base: str) -> dict:
        r = httpx.get(url_template.format(base=base), timeout=timeout)
        r.raise_for_status()
        data = r.json()
        if data.get("result", "success") != "success" or "rates" not in data:
            raise RuntimeError(f"exchange-rate API error: {data.get('error-type', data)}")
        return data

    return fetch


def run_convert_currency(
    fetch: RateFetcher, amount: float, from_currency: str, to_currency: str = "LKR"
) -> str:
    src, dst = from_currency.strip().upper(), to_currency.strip().upper()
    if not (re.fullmatch(r"[A-Z]{3}", src) and re.fullmatch(r"[A-Z]{3}", dst)):
        return "Error: currencies must be 3-letter ISO codes, e.g. USD, LKR."
    try:
        data = fetch(src)
    except Exception as e:  # a tool failure is reported to the planner, not raised
        return f"Error: exchange-rate service unavailable ({type(e).__name__})."
    rate = data["rates"].get(dst)
    if rate is None:
        return f"Error: no rate for {dst}."
    when = data.get("time_last_update_utc", "today")
    return (
        f"{amount:,.2f} {src} = {amount * rate:,.2f} {dst} "
        f"(rate 1 {src} = {rate:,.4f} {dst}, source: open.er-api.com, updated {when})"
    )


def summarise_hits(chunks: list[RetrievedChunk], max_chars: int = 240) -> str:
    """Compact tool output so the planner can judge whether it has what it needs."""
    if not chunks:
        return "No matching provisions found."
    lines = []
    for rc in chunks:
        c = rc.chunk
        body = re.sub(r"\s+", " ", c.context_text.split("\n", 1)[-1])[:max_chars]
        lines.append(f"- {c.citation_label} ({c.language}, {c.version}) {c.title}: {body}")
    return "\n".join(lines)
