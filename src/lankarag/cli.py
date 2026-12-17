"""Command-line entry point: `lankarag <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata

from lankarag.config import RetrievalConfig, get_settings


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpcore", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_download(a) -> None:
    from lankarag.ingest.download import download_corpus

    for p in download_corpus(force=a.force):
        print(p)


def cmd_ingest(a) -> None:
    from lankarag.ingest.pipeline import run_ingestion

    print(json.dumps(run_ingestion(), ensure_ascii=False, indent=2))


def cmd_index(a) -> None:
    from lankarag.index.build import build_index

    for name in a.names or [get_settings().index_name]:
        print(json.dumps(build_index(name, device=get_settings().device), indent=2))


def cmd_ask(a) -> None:
    from lankarag.rag import RAGPipeline

    res = RAGPipeline(index_name=a.index or "").ask(a.question)
    if a.json:
        print(res.model_dump_json(indent=2))
        return
    print(res.answer, "\n")
    for s in res.sources:
        print(f"[{s.n}] {s.label} - {s.title} (pp. {s.pages}, {s.version})")
    bad = [c for c in res.citations if not c.grounded]
    if bad:
        print(f"\n! {len(bad)} citation quote(s) not found verbatim in their source")
    print(f"\n{res.timings_ms['total']:.0f} ms, ${res.usage['cost_usd']:.5f}")


def cmd_agent(a) -> None:
    from lankarag.rag import RAGPipeline

    res = RAGPipeline(index_name=a.index or "").agent.ask(a.question)
    if a.json:
        print(res.model_dump_json(indent=2))
        return
    for t in res.tool_calls:
        print(f"> {t.name}({json.dumps(t.args, ensure_ascii=False)})")
    print(f"\n[{res.action}] {res.answer}\n")
    for s in res.sources:
        print(f"[{s.n}] {s.label} - {s.title} (pp. {s.pages}, {s.version})")
    bad = [c for c in res.citations if not c.grounded]
    if bad:
        print(f"\n! {len(bad)} citation quote(s) not found verbatim in their source")
    print(f"\n{res.timings_ms['total']:.0f} ms, ${res.usage['cost_usd']:.5f}")


def _items(a):
    from lankarag.eval.dataset import load_ci_subset, load_golden

    items = load_golden()
    if a.subset == "ci":
        items = load_ci_subset(items)
    if a.language:
        items = [i for i in items if i.language == a.language]
    if a.limit:
        items = items[: a.limit]
    return items


def cmd_eval(a) -> None:
    from lankarag.eval.runner import RunConfig, run_eval, save_results
    from lankarag.llm.client import get_llm

    s = get_settings()
    cfg = RunConfig(
        index_name=a.index or s.index_name,
        retrieval=RetrievalConfig(
            **{**s.retrieval.model_dump(), **({"query_rewrite": False} if a.no_llm else {})}
        ),
        generate=not a.no_llm,
        judge=not a.no_llm and not a.no_judge,
        workers=a.workers,
        label=a.name,
    )
    res = run_eval(_items(a), cfg, llm=None if a.no_llm else get_llm())
    path = save_results(res, a.name)
    print(json.dumps(res["summary"], indent=2, default=str))
    print(f"\nwrote {path}")


def cmd_ablate(a) -> None:
    from lankarag.eval.ablate import run_ablations
    from lankarag.llm.client import get_llm

    rows = run_ablations(
        _items(a),
        query_rewrite=a.rewrite,
        llm=get_llm() if a.rewrite else None,
        only_groups=set(a.groups) if a.groups else None,
    )
    from lankarag.eval.ablate import to_markdown

    print(to_markdown(rows))


def cmd_gate(a) -> None:
    from lankarag.eval.gate import check, load_baseline

    summary = json.loads(open(a.results, encoding="utf-8").read())["summary"]
    ok, lines = check(summary, load_baseline())
    report = "\n".join(lines)
    print(report)
    if a.markdown:
        with open(a.markdown, "w", encoding="utf-8") as f:
            f.write("### RAG eval gate: " + ("passed ✅" if ok else "FAILED ❌") + "\n\n```\n")
            f.write(report + "\n```\n")
    sys.exit(0 if ok else 1)


def cmd_baseline(a) -> None:
    from lankarag.eval.gate import BASELINE_PATH

    res = json.loads(open(a.results, encoding="utf-8").read())
    BASELINE_PATH.write_text(
        json.dumps(
            {
                "overall": res["summary"]["overall"],
                "config": res["summary"]["config"],
                "timestamp": res["summary"]["timestamp"],
            },
            indent=2,
        )
    )
    print(f"wrote {BASELINE_PATH}")


def cmd_check_golden(a) -> None:
    """Every evidence quote must appear verbatim in its cited section."""
    from lankarag.eval.dataset import describe, load_golden
    from lankarag.ingest.pipeline import load_sections

    def norm(t: str) -> str:
        t = re.sub(r"\n?\[Amendment note:[^\n]*\]", "", t)
        return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip()

    secs = {(s.doc_id, s.section_id): norm(s.text) for s in load_sections()}
    items, bad = load_golden(), 0
    for it in items:
        for ev in it.evidence:
            if norm(ev.quote) not in secs.get((ev.doc_id, ev.section_id), ""):
                bad += 1
                print(f"{it.id}: quote not in {ev.doc_id}:{ev.section_id}: {ev.quote[:70]}")
        if it.answerable and not it.gold_sections:
            bad += 1
            print(f"{it.id}: answerable item without gold sections")
    print(json.dumps(describe(items), ensure_ascii=False))
    sys.exit(1 if bad else 0)


def cmd_serve(a) -> None:
    import uvicorn

    uvicorn.run("lankarag.api.app:app", host=a.host, port=a.port, workers=1)


def main() -> None:
    p = argparse.ArgumentParser(prog="lankarag")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("download", help="fetch corpus PDFs and verify checksums")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=cmd_download)

    sub.add_parser("ingest", help="PDFs -> sections.jsonl").set_defaults(fn=cmd_ingest)

    sp = sub.add_parser("index", help="build index artifacts, e.g. section-512__bge-m3")
    sp.add_argument("names", nargs="*")
    sp.set_defaults(fn=cmd_index)

    sp = sub.add_parser("ask", help="answer one question")
    sp.add_argument("question")
    sp.add_argument("--index")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_ask)

    sp = sub.add_parser("agent", help="answer one question with the LangGraph agent")
    sp.add_argument("question")
    sp.add_argument("--index")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(fn=cmd_agent)

    for name, fn in (("eval", cmd_eval), ("ablate", cmd_ablate)):
        sp = sub.add_parser(name)
        sp.add_argument("--subset", choices=["all", "ci"], default="all")
        sp.add_argument("--language", choices=["en", "si"])
        sp.add_argument("--limit", type=int)
        sp.set_defaults(fn=fn)
        if name == "eval":
            sp.add_argument("--name", default="latest")
            sp.add_argument("--index")
            sp.add_argument("--no-llm", action="store_true", help="retrieval metrics only")
            sp.add_argument("--no-judge", action="store_true")
            sp.add_argument("--workers", type=int, default=1)
        else:
            sp.add_argument("--rewrite", action="store_true", help="use LLM query rewriting")
            sp.add_argument("--groups", nargs="*", choices=["retriever", "chunking", "embedding"])

    sp = sub.add_parser("gate", help="fail if a run regresses against eval/baseline.json")
    sp.add_argument("results")
    sp.add_argument("--markdown")
    sp.set_defaults(fn=cmd_gate)

    sp = sub.add_parser("baseline", help="promote a results file to eval/baseline.json")
    sp.add_argument("results")
    sp.set_defaults(fn=cmd_baseline)

    sub.add_parser("check-golden", help="validate eval/golden.jsonl").set_defaults(
        fn=cmd_check_golden
    )

    sp = sub.add_parser("serve")
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(fn=cmd_serve)

    a = p.parse_args()
    _setup_logging(a.verbose)
    a.fn(a)


if __name__ == "__main__":
    main()
