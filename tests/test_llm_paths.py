"""LLM code paths against a fake Anthropic client (no network, no key)."""

from types import SimpleNamespace

import pytest

from lankarag.generation.answer import NOT_FOUND, generate_answer
from lankarag.llm.client import LLMClient, RefusalError, UsageLedger
from lankarag.schema import Chunk, RetrievedChunk


class FakeMessages:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.parsed, self.stop_reason, self.calls = parsed, stop_reason, []

    def parse(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            parsed_output=self.parsed(kw["output_format"]) if callable(self.parsed) else None,
            stop_reason=self.stop_reason,
            stop_details=SimpleNamespace(category="cyber"),
            model=kw["model"],
            usage=SimpleNamespace(
                input_tokens=1000,
                output_tokens=200,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
        )


class FakeAnthropic:
    def __init__(self, messages):
        self.messages = messages
        self.beta = SimpleNamespace(messages=messages)


def rc(text, section="9"):
    return RetrievedChunk(
        chunk=Chunk(
            chunk_id=section,
            doc_id="ira-2017-cons-en",
            section_id=section,
            text=text,
            page_start=16,
            page_end=16,
            language="en",
            act_name="Inland Revenue Act",
            act_number=24,
            year=2017,
            version="consolidated-2025",
            strategy="section",
        ),
        score=1.0,
    )


def answer_factory(answerable, answer, citations):
    def make(cls):
        return cls(answerable=answerable, answer=answer, citations=citations)

    return make


def test_generate_answer_verifies_citations_and_costs():
    fake = FakeMessages(
        answer_factory(
            True,
            "Exempt amounts are listed in the Third Schedule [1].",
            [
                {"source": 1, "quote": "referred to in the Third Schedule"},
                {"source": 1, "quote": "invented words"},
                {"source": 7, "quote": "x"},
            ],
        )
    )
    llm, ledger = LLMClient(FakeAnthropic(fake)), UsageLedger()
    ans, checks = generate_answer(
        llm,
        "claude-sonnet-5-5",
        "What is exempt?",
        [rc("The amounts referred to in the Third Schedule shall be exempt.")],
        "en",
        effort="low",
        ledger=ledger,
    )
    assert ans.answerable
    assert [c["grounded"] for c in checks] == [True, False, False]
    assert checks[2]["valid_source"] is False
    call = fake.calls[0]
    # Sonnet 5.5 goes through the beta endpoint with the server-side refusal fallback
    assert call["betas"] == ["server-side-fallback-2026-07-01"] and call["fallbacks"] == "default"
    assert call["output_config"] == {"effort": "low"}
    assert ledger.cost_usd == pytest.approx((1000 * 2 + 200 * 10) / 1e6)


def test_unanswerable_is_normalised():
    fake = FakeMessages(answer_factory(False, "I think it's 18%", [{"source": 1, "quote": "x"}]))
    ans, checks = generate_answer(
        LLMClient(FakeAnthropic(fake)), "claude-haiku-4-5", "VAT rate?", [rc("text")], "si"
    )
    assert ans.answer == NOT_FOUND["si"] and checks == []
    assert "fallbacks" not in fake.calls[0] and "output_config" not in fake.calls[0]


def test_no_context_short_circuits_without_llm_call():
    fake = FakeMessages(None)
    ans, _ = generate_answer(LLMClient(FakeAnthropic(fake)), "m", "q", [], "en")
    assert not ans.answerable and fake.calls == []


def test_refusal_raises():
    fake = FakeMessages(None, stop_reason="refusal")
    with pytest.raises(RefusalError):
        generate_answer(LLMClient(FakeAnthropic(fake)), "claude-sonnet-5-5", "q", [rc("t")], "en")
