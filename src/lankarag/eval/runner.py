"""Run the golden set through the real pipeline and score it."""

from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from lankarag.config import ROOT, RetrievalConfig, Settings, get_settings
from lankarag.eval import metrics as M
from lankarag.eval.dataset import EvalItem
from lankarag.eval.judge import judge_answer_relevancy, judge_correctness, judge_faithfulness
from lankarag.generation.answer import generate_answer
from lankarag.index.store import load_index
from lankarag.llm.client import LLMClient, UsageLedger
from lankarag.retrieval.retriever import Retriever
from lankarag.text.sinhala import detect_language

log = logging.getLogger(__name__)

RESULTS_DIR = ROOT / "eval" / "results"


@dataclass
class RunConfig:
    index_name: str
    retrieval: RetrievalConfig
    generate: bool = True
    judge: bool = True
    workers: int = 1  # >1 is faster but inflates latency numbers through CPU contention
    label: str = ""

    def describe(self) -> dict:
        return {
            "index": self.index_name,
            **self.retrieval.model_dump(),
            "generate": self.generate,
            "judge": self.judge,
            "label": self.label,
        }


def _eval_item(
    item: EvalItem, retriever: Retriever, cfg: RunConfig, settings: Settings, llm: LLMClient | None
) -> dict:
    ledger, judge_ledger = UsageLedger(), UsageLedger()
    t0 = time.perf_counter()
    res = retriever.retrieve(item.question, cfg.retrieval, ledger=ledger)
    retrieval_ms = (time.perf_counter() - t0) * 1000
    final = [rc.chunk for rc in res.chunks]
    cands = [rc.chunk for rc in res.candidates]

    rec: dict = {
        "id": item.id,
        "language": item.language,
        "type": item.type,
        "answerable_gold": item.answerable,
        "retrieved": [f"{c.doc_id}:{c.section_id}" for c in final],
        "context_recall": M.context_recall(final, item),
        "context_precision": M.context_precision(final, item),
        "mrr": M.reciprocal_rank(final, item),
        "hit": M.hit(final, item) if item.answerable else float("nan"),
        "candidate_recall": M.context_recall(cands, item),
        "retrieval_ms": retrieval_ms,
        "timings_ms": res.timings_ms,
    }
    if not cfg.generate or llm is None:
        return rec

    language = detect_language(item.question)
    t1 = time.perf_counter()
    ans, checks = generate_answer(
        llm,
        settings.generation_model,
        item.question,
        res.chunks,
        language,
        effort=settings.generation_effort,
        max_tokens=settings.max_answer_tokens,
        ledger=ledger,
    )
    rec["total_ms"] = retrieval_ms + (time.perf_counter() - t1) * 1000
    rec["answer"] = ans.answer
    rec["answerable_pred"] = ans.answerable
    rec["citations"] = checks
    rec["citation_grounded"] = (
        sum(c["grounded"] for c in checks) / len(checks) if checks else float("nan")
    )
    rec["cost_usd"] = ledger.cost_usd
    rec["input_tokens"] = ledger.input_tokens
    rec["output_tokens"] = ledger.output_tokens

    if item.answerable:
        rec["false_refusal"] = float(not ans.answerable)
    else:
        rec["hallucinated"] = float(ans.answerable)

    if cfg.judge and ans.answerable:
        contexts = [rc.chunk.context_text for rc in res.chunks]
        jm = settings.judge_model
        rec["faithfulness"], rec["claims"] = judge_faithfulness(
            llm, jm, ans.answer, contexts, judge_ledger
        )
        rec["answer_relevancy"] = judge_answer_relevancy(
            llm, jm, item.question, ans.answer, retriever.index.embedding_model, judge_ledger
        )
        if item.answerable:
            rec["correctness"], rec["correctness_reason"] = judge_correctness(
                llm, jm, item.question, ans.answer, item.reference_answer, judge_ledger
            )
    rec["judge_cost_usd"] = judge_ledger.cost_usd
    return rec


def _agg(records: list[dict]) -> dict:
    def m(key: str) -> float:
        return M.mean([r.get(key) for r in records if key in r])

    out = {
        "n": len(records),
        "context_recall": m("context_recall"),
        "context_precision": m("context_precision"),
        "mrr": m("mrr"),
        "hit_rate": m("hit"),
        "candidate_recall": m("candidate_recall"),
        "retrieval_p50_ms": M.percentile([r["retrieval_ms"] for r in records], 50),
        "retrieval_p95_ms": M.percentile([r["retrieval_ms"] for r in records], 95),
    }
    if any("answer" in r for r in records):
        totals = [r["total_ms"] for r in records if "total_ms" in r]
        costs = [r["cost_usd"] for r in records if "cost_usd" in r]
        out |= {
            "faithfulness": m("faithfulness"),
            "answer_relevancy": m("answer_relevancy"),
            "correctness": m("correctness"),
            "citation_grounded": m("citation_grounded"),
            "hallucination_rate": m("hallucinated"),
            "false_refusal_rate": m("false_refusal"),
            "latency_p50_ms": M.percentile(totals, 50),
            "latency_p95_ms": M.percentile(totals, 95),
            "cost_per_1k_queries_usd": 1000 * M.mean(costs),
            "judge_cost_usd": sum(r.get("judge_cost_usd", 0.0) for r in records),
        }
    return out


def run_eval(
    items: list[EvalItem],
    cfg: RunConfig,
    llm: LLMClient | None = None,
    settings: Settings | None = None,
) -> dict:
    settings = settings or get_settings()
    index = load_index(cfg.index_name)
    retriever = Retriever(index, settings, llm if cfg.retrieval.query_rewrite else None)

    def one(it: EvalItem) -> dict:
        try:
            return _eval_item(it, retriever, cfg, settings, llm)
        except Exception as e:  # one bad item must not sink a 150-item run
            log.exception("item %s failed", it.id)
            return {"id": it.id, "language": it.language, "error": repr(e), "retrieval_ms": 0.0}

    if cfg.workers > 1:
        with ThreadPoolExecutor(cfg.workers) as pool:
            records = list(pool.map(one, items))
    else:
        records = [one(it) for it in items]

    ok = [r for r in records if "error" not in r]
    summary = {
        "config": cfg.describe(),
        "generation_model": settings.generation_model if cfg.generate else None,
        "judge_model": settings.judge_model if cfg.judge else None,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "errors": len(records) - len(ok),
        "overall": _agg(ok),
        "by_language": {
            lang: _agg([r for r in ok if r["language"] == lang]) for lang in ("en", "si")
        },
    }
    return {"summary": summary, "records": records}


def _clean(o):
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


def save_results(result: dict, name: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(_clean(result), ensure_ascii=False, indent=2), "utf-8")
    return path
