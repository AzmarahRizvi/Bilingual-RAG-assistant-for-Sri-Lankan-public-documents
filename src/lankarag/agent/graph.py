"""LangGraph agent: plan with tool calls, then answer with verified citations.

                 ┌──────────────── tool calls ───────────────┐
                 ▼                                           │
    START ─▶ planner ──(search / lookup / convert)──▶ tools ─┘
                 │
                 ├──(ask_clarifying_question)──▶ finish ─▶ END   action = "clarify"
                 ├──(decline)───────────────────▶ finish ─▶ END   action = "refuse"
                 └──(no tool call / round limit)─▶ answer ─▶ END  action = "answer"

The planner is a tool-calling chat model (LangChain, native tool calling on Gemini, Claude
or OpenAI). It never writes the answer: the `answer` node runs the same grounded generator
as /ask over every chunk the tools collected, so citations are still verified verbatim.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from lankarag import tracing
from lankarag.agent.tools import (
    ALL_TOOLS,
    TERMINAL_TOOLS,
    RateFetcher,
    SectionDB,
    http_rate_fetcher,
    run_convert_currency,
    summarise_hits,
)
from lankarag.config import Settings
from lankarag.generation.answer import generate_answer
from lankarag.llm.client import LLMClient, Usage, UsageLedger
from lankarag.rag import AskResult, build_citations, build_sources
from lankarag.retrieval.retriever import Retriever
from lankarag.schema import Chunk, RetrievedChunk
from lankarag.text.sinhala import detect_language

log = logging.getLogger(__name__)

PLANNER_SYSTEM = """You are the planning step of LankaRAG, an assistant for Sri Lankan \
income tax. Its knowledge base is the Inland Revenue Act, No. 24 of 2017 and its \
2021-2026 amendments, in English and Sinhala.

Decide how to handle the user's question by calling tools:
- search_tax_law for any question about Sri Lankan income tax. Split multi-part \
questions into one focused query per part.
- lookup_section when the user names a section or schedule number.
- convert_currency only when an amount in a foreign currency must be expressed in LKR \
(or the reverse), e.g. foreign employment income in USD.
- ask_clarifying_question when the question is too vague to search, e.g. "how much tax \
do I pay?" with no hint of income type or amount. Do not ask when a reasonable search \
is possible.
- decline when the question is not about Sri Lankan income tax under this Act, or asks \
for personal legal advice.

Never answer the question yourself and never state the law from memory. When the tool \
results cover every part of the question (or more searching will not help), reply with \
the single word READY and no tool call; a separate step writes the cited answer."""


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any]
    result: str


class AgentResult(AskResult):
    action: Literal["answer", "clarify", "refuse"]
    tool_calls: list[ToolCallRecord]


def _merge_chunks(old: list[RetrievedChunk], new: list[RetrievedChunk]) -> list[RetrievedChunk]:
    seen = {rc.chunk.parent_id or rc.chunk.chunk_id for rc in old}
    out = list(old)
    for rc in new:
        key = rc.chunk.parent_id or rc.chunk.chunk_id
        if key not in seen:
            seen.add(key)
            out.append(rc)
    return out


def _concat(old: list, new: list) -> list:
    return old + new


class AgentState(TypedDict, total=False):
    question: str
    language: str
    messages: Annotated[list[AnyMessage], add_messages]
    chunks: Annotated[list[RetrievedChunk], _merge_chunks]
    notes: Annotated[list[str], _concat]  # non-citable tool facts (exchange rates)
    queries: Annotated[list[str], _concat]
    tool_log: Annotated[list[dict], _concat]
    rounds: int
    action: str
    reply: str
    answerable: bool
    checks: list[dict]


def make_chat_model(model: str, settings: Settings, provider: str) -> BaseChatModel:
    """LangChain chat model for the planner, on the same provider/keys as LLMClient."""
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return ChatGoogleGenerativeAI(model=model, api_key=key, temperature=0, max_retries=3)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        key = settings.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        return ChatAnthropic(
            model=model, api_key=key, temperature=0, max_tokens=1024, max_retries=3
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        key = settings.openai_api_key or os.getenv("OPENAI_API_KEY")
        return ChatOpenAI(model=model, api_key=key, temperature=0, max_retries=3)
    raise ValueError(f"unsupported provider for agent: {provider}")


def _run_ctx(config: RunnableConfig) -> dict:
    return config["configurable"]["run"]


class TaxAgent:
    def __init__(
        self,
        retriever: Retriever,
        index_chunks: list[Chunk],
        llm: LLMClient,
        settings: Settings,
        urls: dict[str, str] | None = None,
        chat_model: BaseChatModel | None = None,
        rate_fetcher: RateFetcher | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings
        self.urls = urls or {}
        self.db = SectionDB(index_chunks)
        self.fetch_rates = rate_fetcher or http_rate_fetcher(settings.exchange_rate_url)
        self.planner_model = settings.agent_model or settings.rewrite_model
        if chat_model is None:
            provider = llm._resolve_provider(self.planner_model)
            chat_model = make_chat_model(self.planner_model, settings, provider)
        self.planner = chat_model.bind_tools(ALL_TOOLS)
        self.graph = self._build()

    # --- graph ---------------------------------------------------------------------------

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("planner", self._planner)
        g.add_node("tools", self._tools)
        g.add_node("finish", self._finish)
        g.add_node("answer", self._answer)
        g.add_edge(START, "planner")
        g.add_conditional_edges(
            "planner", self._route, {"tools": "tools", "finish": "finish", "answer": "answer"}
        )
        g.add_edge("tools", "planner")
        g.add_edge("finish", END)
        g.add_edge("answer", END)
        return g.compile()

    def _route(self, state: AgentState) -> str:
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        if any(c["name"] in TERMINAL_TOOLS for c in calls):
            return "finish"
        if calls and state.get("rounds", 0) <= self.settings.agent_max_tool_rounds:
            return "tools"
        return "answer"

    # --- nodes ---------------------------------------------------------------------------

    def _planner(self, state: AgentState, config: RunnableConfig) -> dict:
        run = _run_ctx(config)
        t0 = time.perf_counter()
        with tracing.observe("agent.plan", as_type="generation", model=self.planner_model):
            msg: AIMessage = self.planner.invoke(
                [SystemMessage(PLANNER_SYSTEM), *state["messages"]]
            )
        latency = (time.perf_counter() - t0) * 1000
        run["timings"]["plan"] = run["timings"].get("plan", 0.0) + latency
        um = msg.usage_metadata or {}
        run["ledger"].add(
            "agent.plan",
            Usage(
                model=self.planner_model,
                input_tokens=um.get("input_tokens", 0),
                output_tokens=um.get("output_tokens", 0),
                latency_ms=latency,
            ),
        )
        return {"messages": [msg], "rounds": state.get("rounds", 0) + 1}

    def _tools(self, state: AgentState, config: RunnableConfig) -> dict:
        run = _run_ctx(config)
        last = state["messages"][-1]
        messages, chunks, notes, queries, log_ = [], [], [], [], []
        for call in last.tool_calls:
            name, args = call["name"], call["args"]
            t0 = time.perf_counter()
            with tracing.observe(f"tool.{name}", as_type="tool", input=args):
                try:
                    if name == "search_tax_law":
                        res = self.retriever.retrieve(args["query"], ledger=run["ledger"])
                        chunks += res.chunks
                        queries += res.queries
                        out = summarise_hits(res.chunks)
                    elif name == "lookup_section":
                        found = self.db.lookup(args["section_id"], args.get("language", "en"))
                        hits = [RetrievedChunk(chunk=c, score=1.0) for c in found]
                        chunks += hits
                        out = summarise_hits(hits) if hits else (
                            f"No section {args['section_id']} in the sections database."
                        )
                    elif name == "convert_currency":
                        out = run_convert_currency(
                            self.fetch_rates,
                            float(args["amount"]),
                            args["from_currency"],
                            args.get("to_currency", "LKR"),
                        )
                        if not out.startswith("Error"):
                            notes.append(out)
                    else:
                        out = f"Error: unknown tool {name}."
                except Exception as e:  # report to the planner so it can recover
                    log.exception("tool %s failed", name)
                    out = f"Error: {name} failed ({type(e).__name__})."
            key = f"tool.{name}"
            run["timings"][key] = run["timings"].get(key, 0.0) + (time.perf_counter() - t0) * 1000
            messages.append(ToolMessage(content=out, tool_call_id=call["id"], name=name))
            log_.append({"name": name, "args": args, "result": out[:500]})
        return {
            "messages": messages,
            "chunks": chunks,
            "notes": notes,
            "queries": queries,
            "tool_log": log_,
        }

    def _finish(self, state: AgentState) -> dict:
        call = next(
            c for c in state["messages"][-1].tool_calls if c["name"] in TERMINAL_TOOLS
        )
        text = call["args"].get("question") or call["args"].get("reason") or ""
        return {
            "action": TERMINAL_TOOLS[call["name"]],
            "reply": text,
            "answerable": False,
            "checks": [],
            "tool_log": [{"name": call["name"], "args": call["args"], "result": ""}],
        }

    def _answer(self, state: AgentState, config: RunnableConfig) -> dict:
        run = _run_ctx(config)
        t0 = time.perf_counter()
        chunks = state.get("chunks", [])[: self.settings.agent_max_sources]
        ans, checks = generate_answer(
            self.llm,
            self.settings.generation_model,
            state["question"],
            chunks,
            state["language"],
            effort=self.settings.generation_effort,
            max_tokens=self.settings.max_answer_tokens,
            ledger=run["ledger"],
            tool_notes=state.get("notes") or None,
        )
        run["timings"]["generate"] = (time.perf_counter() - t0) * 1000
        return {
            "action": "answer",
            "reply": ans.answer,
            "answerable": ans.answerable,
            "checks": checks,
            "chunks": [],  # no-op merge; the answer node only reads
        }

    # --- entry point ---------------------------------------------------------------------

    def ask(self, question: str) -> AgentResult:
        ledger, timings = UsageLedger(), {}
        language = detect_language(question)
        t_start = time.perf_counter()
        with tracing.observe("agent.ask", input={"question": question}) as root:
            final = self.graph.invoke(
                {
                    "question": question,
                    "language": language,
                    "messages": [HumanMessage(question)],
                },
                config={
                    "configurable": {"run": {"ledger": ledger, "timings": timings}},
                    # each round is planner + tools; leave headroom for finish/answer
                    "recursion_limit": 2 * self.settings.agent_max_tool_rounds + 6,
                },
            )
            timings["total"] = (time.perf_counter() - t_start) * 1000
            used = final.get("chunks", [])[: self.settings.agent_max_sources]
            result = AgentResult(
                question=question,
                language=language,
                answer=final["reply"],
                answerable=final["answerable"],
                citations=build_citations(final.get("checks", [])),
                sources=build_sources(used, self.urls) if final["action"] == "answer" else [],
                queries=final.get("queries", []),
                timings_ms={k: round(v, 1) for k, v in timings.items()},
                usage=ledger.as_dict(),
                trace_id=tracing.current_trace_id(),
                action=final["action"],
                tool_calls=[ToolCallRecord(**t) for t in final.get("tool_log", [])],
            )
            root.update(
                output={"action": result.action, "answer": result.answer},
                metadata={
                    "tools": [t.name for t in result.tool_calls],
                    "cost_usd": ledger.cost_usd,
                },
            )
        log.info(
            "agent action=%s tools=%s total=%.0fms cost=$%.5f",
            result.action,
            [t.name for t in result.tool_calls],
            timings["total"],
            ledger.cost_usd,
        )
        return result
