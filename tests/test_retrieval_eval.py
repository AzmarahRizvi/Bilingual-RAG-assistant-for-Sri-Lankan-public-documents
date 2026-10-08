import math

from lankarag.eval import metrics as M
from lankarag.eval.dataset import EvalItem
from lankarag.eval.gate import check
from lankarag.generation.answer import quote_is_grounded
from lankarag.llm.pricing import cost_usd
from lankarag.retrieval.fusion import rrf
from lankarag.schema import Chunk


def chunk(section, doc="ira-2017-cons-en", covered=None):
    return Chunk(
        chunk_id=f"{doc}:{section}",
        doc_id=doc,
        section_id=section,
        text="t",
        page_start=1,
        page_end=1,
        language="en",
        act_name="A",
        act_number=24,
        year=2017,
        version="v",
        strategy="section",
        covered_sections=covered or [section],
    )


ITEM = EvalItem(
    id="x",
    question="q",
    language="en",
    type="factoid",
    reference_answer="a",
    gold_sections=["9", "10"],
    gold_docs=["ira-2017-cons-en", "ira-2017-si"],
)


def test_rrf_prefers_consensus():
    fused = dict(rrf([["a", "b", "c"], ["b", "c", "a"]], k=60))
    assert max(fused, key=fused.get) == "b"
    # an item ranked first in only one list loses to one ranked 2nd in both
    fused = dict(rrf([["x", "y"], ["z", "y"]], k=60))
    assert fused["y"] > fused["x"]


def test_context_recall_precision_mrr():
    ranked = [chunk("3"), chunk("9"), chunk("4"), chunk("10", doc="ira-2017-si")]
    assert M.context_recall(ranked, ITEM) == 1.0
    assert M.reciprocal_rank(ranked, ITEM) == 0.5
    assert math.isclose(M.context_precision(ranked, ITEM), (1 / 2 + 2 / 4) / 2)
    # wrong document doesn't count even with the right section number
    assert M.context_recall([chunk("9", doc="ira-amend-11-2026-en")], ITEM) == 0.0


def test_covered_sections_count_for_structure_blind_chunks():
    assert M.context_recall([chunk("8", covered=["8", "9", "10"])], ITEM) == 1.0


def test_quote_grounding():
    src = (
        "(2) Notwithstanding subsection (1), no interest shall be payable\n"
        "[Amendment note: S 45, 10 of 2021 w.e.f. 01.04.2021]\nwithin six months."
    )
    assert quote_is_grounded("no interest shall be payable within six months", src)
    assert quote_is_grounded("“Notwithstanding subsection (1)” ... six months", src)
    assert not quote_is_grounded("within sixty days", src)


def test_pricing():
    assert math.isclose(cost_usd("claude-sonnet-5-5", 1_000_000, 0), 2.0)
    assert math.isclose(cost_usd("claude-haiku-4-5-20251001", 0, 1_000_000), 5.0)
    assert cost_usd("unknown-model", 10, 10) == 0.0


def test_gate_detects_faithfulness_regression():
    base = {
        "overall": {
            "faithfulness": 0.95,
            "hallucination_rate": 0.05,
            "context_recall": 0.8,
            "citation_grounded": 0.9,
            "correctness": 0.8,
        }
    }
    ok, _ = check({"overall": dict(base["overall"])}, base)
    assert ok
    worse = {**base["overall"], "faithfulness": 0.85}
    ok, lines = check({"overall": worse}, base)
    assert not ok and any("FAIL" in ln and "faithfulness" in ln for ln in lines)
    # absolute floor applies even when the baseline itself is bad
    ok, _ = check(
        {"overall": {**base["overall"], "hallucination_rate": 0.3}},
        {"overall": {**base["overall"], "hallucination_rate": 0.3}},
    )
    assert not ok
