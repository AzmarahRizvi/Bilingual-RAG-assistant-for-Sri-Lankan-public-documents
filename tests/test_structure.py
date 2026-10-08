from lankarag.ingest.pdf import Line
from lankarag.ingest.structure import parse_sections
from lankarag.schema import DocumentMeta

DOC = DocumentMeta(
    id="t",
    title="T",
    act_name="Test Act",
    act_number=1,
    year=2017,
    language="en",
    version="v",
    kind="principal",
    url="u",
    sha256="x",
)


def L(page, x, y, text, size=12.0, bold=False):
    return Line(page=page, x0=x, y0=y, x1=x + 300, size=size, bold=bold, text=text, page_width=596)


def _lines():
    out = []
    for p in range(6):  # running header on every page -> must be removed
        out.append(L(p, 200, 20, "Inland Revenue Act, No. 24 of 2017"))
    out += [
        L(0, 250, 60, "CHAPTER II"),
        L(0, 200, 80, "INCOME TAX BASE"),
        L(0, 220, 100, "Division III: Exempt Amounts", bold=True),
        L(0, 88, 120, "9."),
        L(0, 124, 120, "(1)"),
        L(0, 155, 120, "The amounts referred to in the Third Schedule shall be"),
        L(0, 155, 135, "exempt from the payment of tax."),
        L(0, 457, 121, "Exempt", size=11),
        L(0, 457, 133, "amounts.", size=11),
        L(0, 124, 160, "(2)"),
        L(0, 155, 160, "Subject to the limit referred to in subsection"),
        L(0, 155, 175, "(2). The limit applies."),
        L(0, 457, 200, "S 4, 10 of 2021", size=9),
        L(0, 457, 210, "w.e.f.01.04.2018", size=9),
        L(1, 88, 120, "10. (1) No deduction shall be allowed."),
        L(1, 457, 121, "General deductions.", size=9.5),
        # quoted replacement section inside text must not open a section
        L(1, 88, 160, "52A. (1) inserted text"),
        L(1, 300, 700, "17"),  # page number
        L(2, 245, 100, "FIRST SCHEDULE", size=14),
        L(2, 270, 120, "TAX RATES"),
        L(2, 92, 140, "1.", size=9.5, bold=True),
        L(2, 135, 140, "Tax rates for individuals."),
    ]
    return out


def test_sections_titles_and_structure():
    secs = {s.section_id: s for s in parse_sections(_lines(), DOC)}
    assert list(secs) == ["9", "10", "Schedule-1"]
    s9 = secs["9"]
    assert s9.title == "Exempt amounts"
    assert s9.chapter == "CHAPTER II - INCOME TAX BASE"
    assert s9.division.startswith("Division III")
    assert s9.amendment_notes == ["S 4, 10 of 2021 w.e.f.01.04.2018"]
    assert "Inland Revenue Act" not in s9.text  # header stripped
    # cross-reference "(2)." stays inline instead of starting a new subsection
    assert "subsection (2). The limit applies." in s9.text
    assert len(s9.subsection_offsets) == 2


def test_inline_section_and_monotonic_numbering():
    secs = {s.section_id: s for s in parse_sections(_lines(), DOC)}
    assert secs["10"].title == "General deductions"
    assert secs["10"].text.startswith("(1) No deduction")
    assert "52A. (1) inserted text" in secs["10"].text
    assert "17" not in secs["10"].text.split()


def test_schedule_mode_keeps_paragraph_numbers():
    sched = {s.section_id: s for s in parse_sections(_lines(), DOC)}["Schedule-1"]
    assert sched.title == "FIRST SCHEDULE TAX RATES"
    assert sched.text.startswith("1. Tax rates for individuals.")
