"""LangGraph agent paths with a scripted tool-calling model (no network, no key)."""

from types import SimpleNamespace

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from test_llm_paths import FakeAnthropic, FakeMessages, answer_factory, rc

from lankarag.agent.graph import TaxAgent
from lankarag.agent.tools import normalise_section_id, run_convert_currency
from lankarag.config import Settings
from lankarag.llm.client import LLMClient
from lankarag.retrieval.retriever import RetrievalResult


class ScriptedChatModel(BaseChatModel):
    """Returns the scripted AIMessages in order; records what it was shown."""

    script: list[AIMessage]
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kw):
        self.seen.append(("tools", [t.name for t in tools]))
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        self.seen.append(("messages", messages))
        msg = self.script.pop(0)
        msg.usage_metadata = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
        return ChatResult(generations=[ChatGeneration(message=msg)])


def call(name, i=0, **args):
    return {"name": name, "args": args, "id": f"call_{name}_{i}", "type": "tool_call"}


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def retrieve(self, question, cfg=None, ledger=None):
        self.queries.append(question)
        return RetrievalResult(
            chunks=[rc("The amounts referred to in the Third Schedule shall be exempt.", "9")],
            queries=[question],
        )


def make_agent(script, answer=None, rates=None):
    settings = Settings(
        _env_file=None,
        generation_model="claude-haiku-4-5",
        rewrite_model="claude-haiku-4-5",
        agent_max_tool_rounds=3,
    )
    fake = FakeMessages(answer)
    model = ScriptedChatModel(script=script, seen=[])
    index_chunks = [rc("Residence rules ...", "15A").chunk, rc("Exempt amounts ...", "9").chunk]
    agent = TaxAgent(
        retriever=FakeRetriever(),
        index_chunks=index_chunks,
        llm=LLMClient(FakeAnthropic(fake)),
        settings=settings,
        urls={"ira-2017-cons-en": "https://example.org/act.pdf"},
        chat_model=model,
        rate_fetcher=rates or (lambda base: {"rates": {"LKR": 300.0}, "time_last_update_utc": "t"}),
    )
    return agent, model, fake


def test_search_then_answer_with_verified_citations():
    agent, model, fake = make_agent(
        [
            AIMessage("", tool_calls=[call("search_tax_law", query="exempt amounts")]),
            AIMessage("READY"),
        ],
        answer=answer_factory(
            True,
            "Third Schedule amounts are exempt [1].",
            [{"source": 1, "quote": "referred to in the Third Schedule"}],
        ),
    )
    res = agent.ask("What income is exempt?")
    assert res.action == "answer" and res.answerable
    assert [t.name for t in res.tool_calls] == ["search_tax_law"]
    assert agent.retriever.queries == ["exempt amounts"]
    assert res.citations[0].grounded and res.sources[0].section_id == "9"
    assert res.sources[0].url.startswith("https://example.org/act.pdf#page=")
    # planner was bound to all five tools and its usage lands in the same ledger
    assert model.seen[0] == (
        "tools",
        ["search_tax_law", "lookup_section", "convert_currency", "ask_clarifying_question",
         "decline"],
    )  # fmt: skip
    purposes = [c["purpose"] for c in res.usage["calls"]]
    assert purposes == ["agent.plan", "agent.plan", "generate"]
    # the planner saw the tool result on its second turn
    second_turn = [m for kind, m in model.seen if kind == "messages"][1]
    assert any("Third Schedule" in str(m.content) for m in second_turn)


def test_clarify_short_circuits_without_generation():
    agent, _, fake = make_agent(
        [AIMessage("", tool_calls=[call("ask_clarifying_question", question="Which tax?")])]
    )
    res = agent.ask("How much do I pay?")
    assert res.action == "clarify" and res.answer == "Which tax?"
    assert not res.answerable and res.sources == [] and fake.calls == []


def test_decline_out_of_scope():
    agent, _, fake = make_agent(
        [AIMessage("", tool_calls=[call("decline", reason="Indian GST is out of scope.")])]
    )
    res = agent.ask("What is the GST rate in India?")
    assert res.action == "refuse" and "out of scope" in res.answer and fake.calls == []


def test_section_lookup_and_currency_feed_the_generator():
    agent, _, fake = make_agent(
        [
            AIMessage(
                "",
                tool_calls=[
                    call("lookup_section", section_id="s. 15a"),
                    call("convert_currency", 1, amount=1000, from_currency="usd"),
                ],
            ),
            AIMessage("READY"),
        ],
        answer=answer_factory(True, "See s.15A [1].", []),
    )
    res = agent.ask("Under section 15A, is my $1000 salary taxable?")
    assert [s.section_id for s in res.sources] == ["15A"]
    user_prompt = fake.calls[0]["messages"][0]["content"]
    assert "<tool_results>" in user_prompt and "300,000.00 LKR" in user_prompt
    assert "tool_results" in fake.calls[0]["system"]


def test_round_limit_forces_answer():
    script = [
        AIMessage("", tool_calls=[call("search_tax_law", i, query=f"q{i}")]) for i in range(10)
    ]
    agent, _, _ = make_agent(script, answer=answer_factory(False, "", []))
    res = agent.ask("loop forever")
    assert res.action == "answer"
    assert len(agent.retriever.queries) == agent.settings.agent_max_tool_rounds


def test_tool_errors_are_reported_not_raised():
    def broken(base):
        raise ConnectionError("down")

    out = run_convert_currency(broken, 10, "USD")
    assert out.startswith("Error: exchange-rate service unavailable")
    assert run_convert_currency(broken, 10, "dollars").startswith("Error: currencies")


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("52", "52"),
        ("s. 15a", "15A"),
        ("Section 163", "163"),
        ("Schedule 3", "Schedule-3"),
        ("Third Schedule", "Schedule-3"),
    ],
)
def test_normalise_section_id(raw, expected):
    assert normalise_section_id(raw) == expected


def test_api_agent_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from lankarag.api import app as app_module

    agent, _, _ = make_agent(
        [AIMessage("", tool_calls=[call("decline", reason="Out of scope.")])]
    )
    embedder = SimpleNamespace(embed_queries=lambda q: None)
    pipe = SimpleNamespace(agent=agent, retriever=SimpleNamespace(embedder=embedder))
    monkeypatch.setattr(app_module, "get_pipeline", lambda: pipe)
    monkeypatch.setattr(app_module, "stats", app_module._Stats())  # keep /metrics tests isolated
    monkeypatch.setattr(app_module.get_settings().retrieval, "rerank", False)
    with TestClient(app_module.app) as c:
        app_module._ready.wait(5)
        r = c.post("/agent", json={"question": "Weather in Colombo?"})
    assert r.status_code == 200
    body = r.json()
    assert body["action"] == "refuse" and body["tool_calls"][0]["name"] == "decline"
