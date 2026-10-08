"""Positioned lines -> Sections (numbered sections + schedules) of a Sri Lankan Act.

Layout conventions this relies on (same for the English and Sinhala Government Printer
editions, verified on the Inland Revenue Act and its amendments):

* A section starts with its number at the left edge of the body column: either the number
  alone on a line ("9.") or followed by the first subsection ("9. (1) The amounts ...").
* The section's short title is a marginal note in a smaller font beside the section start;
  the consolidated English text also carries amendment provenance there ("S 4, 10 of 2021").
* CHAPTER / PART / Division headings are centred lines between sections.
* Schedules follow the last section; inside them, "1." starts a paragraph, not a section.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from lankarag.ingest.pdf import Line
from lankarag.schema import DocumentMeta, Section

_SECTION_ONLY = re.compile(r"^(\d{1,3})([A-Z]{0,2})\s?\.$")
_SECTION_INLINE = re.compile(r"^(\d{1,3})([A-Z]{0,2})\s?\.\s+(?=\S)")
_MARKER = re.compile(r"^\((?:\d{1,3}[A-Z]{0,2}|[a-z]{1,3}|[ivxlc]+|[අ-ෳ]{1,3})\)")
_SUBSECTION = re.compile(r"^\(\d{1,3}[A-Z]{0,2}\)")

_CHAPTER = re.compile(r"^(?:CHAPTER\s+[IVXLC]+[A-Z]?|[IVXLC]+[A-Z]?\s+වන\s+පරිච්ඡේදය)\s*$")
_PART = re.compile(r"^(?:PART\s+[IVXLC]+|[IVXLC]+\s+වන\s+කොටස)\s*$")
_DIVISION = re.compile(r"^(?:Division\s+[IVXLC]+[A-Z]?\s*[:\-]|[IVXLC]+[A-Z]?\s+වන\s+කාණ්ඩය)")

_ORDINALS_EN = ["FIRST", "SECOND", "THIRD", "FOURTH", "FIFTH", "SIXTH", "SEVENTH", "EIGHTH"]
_ORDINALS_SI = ["පළමුවන", "දෙවන", "තුන්වන", "හතරවන", "පස්වන", "හයවන", "හත්වන", "අටවන"]
_SCHEDULE = re.compile(
    rf"^(?:({'|'.join(_ORDINALS_EN)})\s+SCHEDULE|({'|'.join(_ORDINALS_SI)})\s+උපලේඛනය)\s*$"
)
# Marginal notes that record amendment provenance rather than the section's title.
_AMENDMENT_NOTE = re.compile(
    r"(^S\.?\s?\d+[A-Z]?\s*,|w\.?\s?e\.?\s?f|\b(?:of|0f)\s+20\d\d\b|^\(Section)", re.I
)


@dataclass
class _Draft:
    section_id: str
    page: int
    y: float
    chapter: str
    division: str
    paragraphs: list[str] = field(default_factory=list)
    marginal: list[str] = field(default_factory=list)  # title groups, in order
    amendments: list[str] = field(default_factory=list)
    last_page: int = 0
    is_schedule: bool = False

    def add_text(self, line: Line) -> None:
        text = line.text
        self.last_page = line.page
        if line.is_table:
            self.paragraphs.append(text)
            self.paragraphs.append("")  # force a paragraph break after a table
            return
        starts_new = _starts_paragraph(text, self.paragraphs[-1] if self.paragraphs else "")
        starts_new = starts_new or not self.paragraphs or self.paragraphs[-1] == ""
        if starts_new:
            if self.paragraphs and self.paragraphs[-1] == "":
                self.paragraphs[-1] = text
            else:
                self.paragraphs.append(text)
        else:
            prev = self.paragraphs[-1]
            # A bare marker line "(d)" is followed by its text on the next line.
            joiner = " " if not prev.endswith("-") or _MARKER.fullmatch(prev) else ""
            self.paragraphs[-1] = prev + joiner + text


# A line that starts with "(2)" is usually a new subsection, but legal cross-references wrap
# too: "... within the limit referred to in subsection\n(2). The limit ...".
_REF_WORDS = re.compile(
    r"(?:sub-?section|section|sub-?paragraph|paragraph|items?|and|or|of|under|in|to|"
    r"Chapter|Schedule)[,]?$",
    re.I,
)
_REF_AFTER_MARKER = re.compile(r"^\([^)]+\)\s*(?:[.,;:]|of\b|and\b|or\b|වන\b|ඡේද|උප)")


def _starts_paragraph(text: str, prev: str) -> bool:
    if not _MARKER.match(text):
        return False
    if _REF_AFTER_MARKER.match(text):
        return False
    return not (prev and not _MARKER.fullmatch(prev) and _REF_WORDS.search(prev))


def _section_key(num: str, suffix: str) -> tuple[int, str]:
    return int(num), suffix


def _norm_repeat(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def _repeat_key(ln: Line) -> tuple[str, int]:
    return _norm_repeat(ln.text), round(ln.y0 / 25)


def _repeated_lines(lines: list[Line], min_page_frac: float = 0.2) -> set[tuple[str, int]]:
    """Running headers/footers: same digit-normalised text at the same height on many pages.

    The height matters: amendment Acts open most sections with the same formula ("N. Section
    M of the principal enactment is hereby amended"), which is body text, not a header.
    """
    pages_by_key: dict[tuple[str, int], set[int]] = defaultdict(set)
    for ln in lines:
        # Require real words: digit-normalised "9." / "(1)" recur on every page but are
        # structure, not headers. Bare page numbers are dropped separately.
        letters = sum(ch.isalpha() for ch in ln.text)
        if len(ln.text) < 90 and letters >= 4 and not ln.is_table:
            pages_by_key[_repeat_key(ln)].add(ln.page)
    n_pages = len({ln.page for ln in lines}) or 1
    threshold = max(3, min_page_frac * n_pages)
    return {k for k, pages in pages_by_key.items() if len(pages) >= threshold}


@dataclass
class _PageGeometry:
    body_size: float
    body_left: float


def _page_geometry(lines: list[Line]) -> dict[int, _PageGeometry]:
    by_page: dict[int, list[Line]] = defaultdict(list)
    for ln in lines:
        by_page[ln.page].append(ln)
    doc_size = _dominant_size(lines)
    geo = {}
    for page, pls in by_page.items():
        # Per-page body size: the Sinhala schedules are typeset entirely in 8pt, which
        # against the 10pt document body would make every schedule line look marginal.
        size = _dominant_size(pls) if sum(len(ln.text) for ln in pls) > 600 else doc_size
        body = [ln for ln in pls if ln.size == size and not ln.is_table]
        left = min((ln.x0 for ln in body), default=min(ln.x0 for ln in pls))
        # Use a low percentile rather than min so one stray left-hanging line doesn't move it.
        if len(body) >= 5:
            left = statistics.quantiles([ln.x0 for ln in body], n=20)[0]
        geo[page] = _PageGeometry(body_size=size, body_left=left)
    return geo


def _dominant_size(lines: list[Line]) -> float:
    weights: Counter[float] = Counter()
    for ln in lines:
        if not ln.is_table:
            weights[ln.size] += len(ln.text)
    return weights.most_common(1)[0][0]


def _is_marginal(ln: Line, g: _PageGeometry) -> bool:
    if ln.is_table or _SECTION_ONLY.match(ln.text):
        # Schedule paragraph numbers are set small at the left edge, like marginal notes.
        return False
    small = ln.size <= 0.85 * g.body_size
    if small and (ln.x0 < g.body_left - 20 or ln.x0 > g.body_left + 180):
        return True
    return ln.x0 >= 0.74 * ln.page_width and ln.size <= g.body_size


def _group_marginals(marginals: list[Line]) -> list[list[Line]]:
    groups: list[list[Line]] = []
    for ln in sorted(marginals, key=lambda m: (m.page, m.y0)):
        if groups and groups[-1][-1].page == ln.page and ln.y0 - groups[-1][-1].y0 < 2.2 * ln.size:
            groups[-1].append(ln)
        else:
            groups.append([ln])
    return groups


def parse_sections(lines: list[Line], doc: DocumentMeta) -> list[Section]:
    repeated = _repeated_lines(lines)
    geo = _page_geometry(lines)

    drafts: list[_Draft] = []
    marginals: list[Line] = []
    chapter = division = ""
    pending_heading: str | None = None  # "chapter" -> next line is the chapter's title
    last_key = (0, "")
    in_schedules = False

    preamble = _Draft("preamble", lines[0].page if lines else 0, 0, "", "")
    current = preamble

    # The consolidated Act prints superseded and current wording side by side; the only
    # thing telling them apart is a marginal note ("S 45, 10 of 2021 w.e.f. 01.04.2021").
    # Weave those notes into the text at their height so retrieval and the LLM see which
    # version applies from when.
    notes = _inline_notes(lines, geo, repeated)

    def flush_notes(page: int, y: float) -> None:
        while notes and (notes[0][0], notes[0][1]) <= (page, y + 3):
            _, _, note = notes.pop(0)
            current.paragraphs.append(f"[Amendment note: {note}]")
            current.paragraphs.append("")

    for ln in lines:
        text = ln.text
        g = geo[ln.page]
        # A bare number at the left edge is a section whose "." was lost in typesetting
        # (s.142, s.15A of the consolidated Act) if bold or letter-suffixed; any other bare
        # number is a page number.
        bare = re.fullmatch(r"(\d{1,3})([A-Z]{0,2})", text)
        if bare and (ln.bold or bare.group(2)) and ln.x0 <= g.body_left + 45 and not in_schedules:
            text = ln.text = f"{text}."
        elif _repeat_key(ln) in repeated or re.fullmatch(r"[\d\s\-–—]+", text) and len(text) < 6:
            continue
        if _is_marginal(ln, g):
            marginals.append(ln)
            continue

        sched = _SCHEDULE.match(text)
        if sched:
            ordinal = sched.group(1) or sched.group(2)
            idx = _ORDINALS_EN.index(ordinal) if sched.group(1) else _ORDINALS_SI.index(ordinal)
            in_schedules = True
            current = _Draft(f"Schedule-{idx + 1}", ln.page, ln.y0, "", "", is_schedule=True)
            current.marginal.append(text)
            drafts.append(current)
            pending_heading = "schedule"
            continue

        if not in_schedules:
            if _CHAPTER.match(text):
                chapter, division, pending_heading = text, "", "chapter"
                continue
            if _PART.match(text):
                continue
            if _DIVISION.match(text):
                division = text
                continue
            if pending_heading == "chapter" and not _SECTION_ONLY.match(text):
                chapter = f"{chapter} - {text}"
                pending_heading = None
                continue

            m = _SECTION_ONLY.match(text) or _SECTION_INLINE.match(text)
            near_left = ln.x0 <= g.body_left + 45
            if m and near_left:
                key = _section_key(m.group(1), m.group(2))
                # Monotonic numbering (gaps allowed for repealed sections) rejects quoted
                # replacement sections inside amendment Acts and stray "2018." line starts.
                if last_key < key and (last_key[0] == 0 or key[0] <= last_key[0] + 6):
                    last_key = key
                    current = _Draft(f"{key[0]}{key[1]}", ln.page, ln.y0, chapter, division)
                    drafts.append(current)
                    rest = text[m.end() :].strip()
                    if rest:
                        current.add_text(Line(**{**ln.__dict__, "text": rest}))
                    continue
        elif pending_heading == "schedule" and not _MARKER.match(text) and len(text) < 120:
            # Schedule title, e.g. "TAX RATES" / "EXEMPT AMOUNTS".
            current.marginal.append(text)
            pending_heading = None
            continue

        flush_notes(ln.page, ln.y0)
        current.add_text(ln)

    _attach_marginals(drafts, _group_marginals(marginals))

    sections = []
    for d in drafts:
        text = "\n".join(p for p in d.paragraphs if p).strip()
        if not text:
            continue
        offsets, pos = [], 0
        for p in (p for p in d.paragraphs if p):
            if _SUBSECTION.match(p):
                offsets.append(pos)
            pos += len(p) + 1
        sections.append(
            Section(
                doc_id=doc.id,
                section_id=d.section_id,
                title=" ".join(d.marginal).strip().rstrip("."),
                chapter=d.chapter,
                division=d.division,
                text=text,
                page_start=d.page + 1,
                page_end=max(d.page, d.last_page) + 1,
                amendment_notes=d.amendments,
                subsection_offsets=offsets,
            )
        )
    return sections


def _inline_notes(
    lines: list[Line], geo: dict[int, _PageGeometry], repeated: set
) -> list[tuple[int, float, str]]:
    marg = [
        ln for ln in lines if _is_marginal(ln, geo[ln.page]) and _repeat_key(ln) not in repeated
    ]
    out = []
    for group in _group_marginals(marg):
        text = " ".join(ln.text for ln in group)
        m = re.search(r"w\.?\s?e\.?\s?f\.?", text, re.I)
        if m:
            note = text[re.search(r"S\.?\s?\d|Prior|Repeal|w\.?\s?e", text).start() :].strip()
            out.append((group[0].page, group[0].y0, note))
    return out


def _attach_marginals(drafts: list[_Draft], groups: list[list[Line]]) -> None:
    """Assign each marginal-note group to the section whose start is nearest above it."""
    numbered = [d for d in drafts if not d.is_schedule]
    if not numbered:
        return
    for group in groups:
        page, y = group[0].page, group[0].y0
        owner = None
        for d in numbered:
            if (d.page, d.y) <= (page, y + 8):
                owner = d
            else:
                break
        if owner is None:
            continue
        # A group can hold the title followed by provenance ("Deductible amount of financial
        # cost." / "Prior to April 1, 2021 Repeal S 10, 10 of 2021"). Titles end in a full stop.
        title_lines: list[str] = []
        rest = list(group)
        while rest and not _AMENDMENT_NOTE.search(rest[0].text):
            title_lines.append(rest.pop(0).text)
            if title_lines[-1].endswith("."):
                break
        notes = " ".join(ln.text for ln in rest).strip()
        beside_start = owner.page == page and owner.y >= y - 40
        if title_lines and not owner.marginal and beside_start:
            # Only a note that sits beside the section's first line is its short title;
            # later notes are sub-headings or amendment remarks.
            owner.marginal.append(" ".join(title_lines))
        elif title_lines:
            notes = " ".join(title_lines + ([notes] if notes else []))
        if notes:
            owner.amendments.append(notes)
