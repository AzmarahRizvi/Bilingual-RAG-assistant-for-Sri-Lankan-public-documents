# LankaRAG: bilingual RAG over Sri Lankan tax law

Ask questions about the **Inland Revenue Act, No. 24 of 2017** (and its 2021–2026
amendments) in **English or Sinhala**. The service answers with verifiable citations to
sections of the Act, and says *"Not found in the documents"* when the Act doesn't support
an answer.

```
POST /ask {"question": "තක්සේරු වර්ෂයක් යනු කුමක්ද?"}
→ "තක්සේරු වර්ෂයක් යනු අප්‍රේල් 1 වන දින ආරම්භ වී ... [1]"
  sources: [1] දේශීය ආදායම් පනත, No. 24 of 2017, s.20 — පිටු 33
```

<!-- RESULTS -->

## Architecture

```
            ┌──────────── ingestion (offline) ─────────────┐
 IRD PDFs ─▶│ PyMuPDF spans ─▶ FM-Abhaya→Unicode ─▶ layout │─▶ sections.jsonl
 (sha256)   │ tables (find_tables) · OCR fallback          │   (act, §, title, chapter,
            │ section/schedule parser · amendment notes    │    pages, amendment notes)
            └──────────────────────────────────────────────┘
                                   │ chunking (fixed | recursive | section | parent-child)
                                   ▼
               BGE-M3 dense ──▶ Qdrant (HNSW)      BM25 (Sinhala-safe tokenizer)
                                   │                        │
 question ─▶ Claude Haiku rewrite ─┼─ EN + SI + keyword queries
                                   ▼                        ▼
                        Reciprocal Rank Fusion (top 30 per retriever)
                                   ▼
                     bge-reranker-v2-m3 cross-encoder ─▶ top 5
                                   ▼
          Claude Sonnet 5.5 structured output {answerable, answer, citations[quote]}
                                   ▼
          citation quotes verified verbatim against the cited source ─▶ response
                     (Langfuse trace: spans, tokens, cost, latency per stage)
```

| Layer | Choice | Why |
|---|---|---|
| Parsing | PyMuPDF span-level | Need font names (legacy Sinhala) and positions (marginal notes) |
| Embeddings | BAAI/bge-m3 | Multilingual incl. Sinhala, 8k context, strong cross-lingual alignment |
| Vector DB | Qdrant (embedded or server) | HNSW, payload filters, same client for in-process CI and prod |
| Keyword | rank-bm25 + custom tokenizer | `\w` splits Sinhala at vowel signs; tokenise on script ranges |
| Fusion | RRF, k=60 | Rank-based, no score calibration between BM25 and cosine |
| Reranker | bge-reranker-v2-m3 | Multilingual cross-encoder; reads query+passage jointly |
| Generator | Claude Sonnet 5.5, effort `low` | Grounded extraction doesn't need deep reasoning; server-side refusal fallback on |
| Rewrite / judge | Claude Haiku 4.5 | Cheap, structured outputs |
| Tracing | Langfuse (no-op when unconfigured) | Per-stage spans, token usage and cost per query |
| Serving | FastAPI in Docker → AWS App Runner | Models + index baked into the image, no cold dependency on HF |

## The data problems (and what they taught me)

**1. The Sinhala Act isn't Sinhala text.** The IRD's Sinhala PDF is typeset in *FM Abhaya*,
a legacy font that maps Sinhala glyphs onto ASCII code points. The text layer reads
`yjq,a whs;slrejka w;r fnokq ,eìh hq;= h'`; it only *looks* like Sinhala. Any RAG system
that embeds that string retrieves garbage. Ingestion converts **span by span, and only spans
whose font is FM-family**, so section numbers and English set in Times stay intact
([sinhala.py](src/lankarag/text/sinhala.py)). Result: `හවුල් අයිතිකරුවන් අතර බෙදනු ලැබිය යුතු ය.`
The mapping is vendored from [Pandukabhaya](https://github.com/akuruAI/Pandukabhaya) (MIT)
with an override table for glyphs it gets wrong. The ingest report counts orphaned pre-base
vowel signs as a conversion-quality signal (1 in ~300k characters).

**2. The "Unicode" Sinhala amendment is broken differently.** The 2026 amendment is real
Unicode, but its InDesign ToUnicode map duplicates vowel signs (`අංංක` for `අංක`) and leaks
glyph IDs as Latin-Extended characters. Repaired by collapsing repeated dependent signs
(never legitimate in Sinhala orthography) and stripping the junk ranges.

**3. Structure is in the layout, not the text.** Section titles are *marginal notes* in a
smaller font beside the section; in the Sinhala edition they alternate sides on odd/even
pages; the Sinhala schedules are typeset entirely in 8pt (so "smaller than body text"
must be decided per page). The parser ([structure.py](src/lankarag/ingest/structure.py))
recovers all 203 sections + 6 schedules of both principal Acts and all 43 sections of
both amendments, using: a monotonic section-number rule (rejects quoted replacement
sections inside amendment Acts), y-aligned marginal-note attachment, header/footer removal
by (text, height) repetition, and fake-bold overprint de-duplication.

**4. The consolidated Act prints old and new law side by side.** E.g. s.158(2) says refunds
paid within *sixty days* carry no interest, then repeats the subsection with *six months*.
Nothing in the typography marks the superseded text; only a marginal note
(`S 45, 10 of 2021 w.e.f. 01.04.2021`) dates each version. Throwing marginal notes away
(the obvious cleaning step) makes the corpus self-contradictory. Ingestion instead weaves
each dated note into the text at its height:
`… sixty days … [Amendment note: S 45, 10 of 2021 w.e.f. 01.04.2021] (2) … six months …`,
and the generation prompt explains how to read them.

**5. There is no consolidated Sinhala text.** Sinhala users asking about current law
(e.g. 2025 tax bands) must be answered from the English consolidated Act. Query rewriting
emits an English and a Sinhala query; BGE-M3 handles the cross-lingual dense match, and the
English query gives BM25 something to match.

## Agentic RAG (LangGraph)

`/ask` always retrieves. `/agent` first lets a tool-calling planner decide *what to do*,
built as a [LangGraph](https://langchain-ai.github.io/langgraph/) state graph
([agent/graph.py](src/lankarag/agent/graph.py)):

```
START ─▶ planner ─(tool calls)─▶ tools ─▶ planner ─ ... (≤ 4 rounds)
            ├─ ask_clarifying_question ─▶ END   action="clarify"
            ├─ decline ─────────────────▶ END   action="refuse"
            └─ READY ─▶ answer (grounded generator, verified citations) ─▶ END
```

| Tool | What it does |
|---|---|
| `search_tax_law(query)` | the full hybrid retrieval pipeline above; may be called once per sub-question |
| `lookup_section(section_id, language)` | SQL lookup in a SQLite table of the index ("s. 15a", "Third Schedule") |
| `convert_currency(amount, from, to)` | live exchange rate from an external API (open.er-api.com) |
| `ask_clarifying_question(question)` | stop and ask the user, e.g. "how much tax do I pay?" |
| `decline(reason)` | out of scope: other countries, VAT/customs, personal advice |

The planner uses native tool calling through LangChain chat models (Gemini, Claude or
OpenAI, matching `LLM_PROVIDER`), but it never writes the answer. Every chunk the tools
collect goes to the same grounded generator as `/ask`, so citations are still checked
verbatim. Tool facts such as exchange rates go into a separate, non-citable
`<tool_results>` block. Tool failures are returned to the planner as messages instead of
raised, and planner tokens are counted in the same cost ledger and Langfuse trace.
The response adds `action` and the list of `tool_calls`.

## Chunking strategies

All sizes are in XLM-R tokens (Sinhala needs 2–3× more tokens per character than English).

* **fixed**: sliding windows with 12% overlap, structure-blind.
* **recursive**: paragraph → line → sentence → word splits, structure-blind.
* **section**: one chunk per section, long sections packed at subsection boundaries, each
  chunk prefixed with `Act | Section 18 - Deductible amount of financial cost | Chapter II`.
  The header is what lets "(2) The limit shall be…" be found by a question about
  financial-cost limits.
* **parent-child**: ~190-token children embedded for precise matching; the whole section
  (parent) goes to the LLM. Children of one parent are collapsed after fusion.

Structure-blind chunks straddle sections, so they record every section they cover
(`covered_sections`) and evaluation counts a hit on any of them.

## Evaluation

### Golden set ([eval/golden.jsonl](eval/golden.jsonl))

| | English | Sinhala | Total |
|---|---|---|---|
| Answerable (single + multi-section, numeric, conditional, amendments) | 68 | 34 | 102 |
| Cross-lingual (Sinhala question, answer only in English consolidated text) | – | 6 | (incl.) |
| No-answer traps (other laws, near-misses, false premises, nonexistent sections) | 16 | 10 | 26 |
| **Total** | 84 | 44 | **128** |

Each item has gold sections, the acceptable source documents (a Sinhala question about an
unchanged provision may be answered from either language edition), and **verbatim evidence
quotes**. `lankarag check-golden` (run in CI) fails if any quote no longer appears in its
cited section, which catches both annotation errors and ingestion regressions.

> **Provenance, stated plainly:** the items were drafted with LLM assistance against the
> parsed section text, with every evidence quote machine-verified. They have **not yet been
> reviewed by a Sri Lankan tax professional** (`"reviewed": false` on every item). Treat
> the numbers as indicative until that review is done. See *Reviewing the golden set* below.

### Metrics

| Metric | Definition | Judge? |
|---|---|---|
| Context recall@5 | share of gold sections among the top-5 retrieved chunks | no, gold labels |
| Context precision | RAGAS: mean precision@k at each relevant rank | no, gold labels |
| MRR, Recall@30 | first relevant rank; recall before reranking | no |
| Faithfulness | RAGAS: share of the answer's atomic claims supported by the retrieved context | Haiku 4.5 |
| Answer relevancy | RAGAS: cosine(question, questions regenerated from the answer) | Haiku + BGE-M3 |
| Correctness | correct / partial / incorrect vs. the reference answer | Haiku 4.5 |
| Citation grounding | share of cited quotes found verbatim in the cited source | no, string match |
| Hallucination rate | share of no-answer items where the system answered anyway | no |
| False-refusal rate | share of answerable items answered "not found" | no |
| p95 latency, cost / 1k queries | measured per query from the usage ledger | no |

**LLM-as-judge biases and mitigations** ([judge.py](src/lankarag/eval/judge.py)): a Claude
judge grading Claude answers risks *self-preference*; long answers risk *verbosity bias*;
lenient judges accept paraphrase as support. Mitigations: claim-level binary verdicts against
the retrieved text, a required supporting excerpt per "supported" verdict, faithfulness as a
*fraction* (padding lowers it), and every retrieval metric computed from gold labels rather
than a judge. The remaining gap is calibration against human labels, which is the next step.

## Production

```bash
cp .env.example .env               # ANTHROPIC_API_KEY, optional LANGFUSE_* keys
docker compose up --build          # API on :8000 (+ Qdrant server)
curl -s localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"What is the late filing penalty?"}' | jq .answer
```

* `/ask`: answer + sources + citations (with `grounded` flags) + per-stage timings + cost.
* `/agent`: the same response plus `action` (answer / clarify / refuse) and `tool_calls`.
* `/metrics`: rolling p50/p95 latency, not-found rate, cost per 1k queries.
* Every query logs one JSON line (`lankarag.query`) with timings, tokens and cost, and
  produces a Langfuse trace with `rewrite`, `dense_search`, `rerank` and `generate` spans when
  `LANGFUSE_*` keys are set.

**AWS App Runner** ([infra/terraform](infra/terraform)): ECR repo with lifecycle policy,
App Runner service (4 vCPU / 12 GB), API keys in Secrets Manager injected as runtime
secrets, least-privilege instance role. [deploy.yml](.github/workflows/deploy.yml) builds,
pushes and rolls the service via GitHub OIDC (no long-lived AWS keys).

```bash
cd infra/terraform && terraform init && terraform apply
aws secretsmanager put-secret-value --secret-id lankarag/anthropic-api-key --secret-string "$KEY"
```

### CI evaluation gate

[eval-gate.yml](.github/workflows/eval-gate.yml) runs on every PR that touches code, data or
the eval set. It loads the committed index artifacts into an in-memory Qdrant (no
re-embedding), runs a stratified 30-question subset ([eval/ci_subset.txt](eval/ci_subset.txt),
same EN/SI and answerable/no-answer mix as the full set) through the real pipeline, judges
it, and **fails the PR** if any metric regresses beyond its tolerance against
[eval/baseline.json](eval/baseline.json):

| Metric | Max regression | Hard floor |
|---|---|---|
| faithfulness | −0.05 | ≥ 0.80 |
| hallucination rate | +0.10 | ≤ 0.25 |
| context recall | −0.05 | |
| citation grounding | −0.10 | |
| correctness | −0.10 | |

The tolerances are sized for run-to-run noise on 30 items. Results are posted as a PR
comment. Promote a new baseline deliberately with `lankarag baseline eval/results/<run>.json`.

## Running it

```bash
uv sync --extra dev
uv run lankarag download                 # PDFs, sha256-verified against data/corpus.yaml
uv run lankarag ingest                   # -> data/processed/sections.jsonl + ingest_report.json
uv run lankarag index section-512__bge-m3
uv run lankarag ask "How many days make an individual resident in Sri Lanka?"
uv run lankarag agent "Is USD 2,000 a month of foreign employment income taxable?"
uv run lankarag eval --no-llm            # retrieval metrics only, no API key needed
uv run lankarag eval --name full         # full generation + judge run
uv run lankarag ablate                   # retrieval ablation grid -> eval/results/ablations.md
uv run pytest
```

Index names encode the configuration: `<strategy>-<tokens>__<model>`, e.g.
`parent-child-192__bge-m3` or `section-512__me5-large`.

## Reviewing the golden set

The golden set is the most valuable artefact here, and it is only as good as its review.
For each item in `eval/golden.jsonl`:

1. Read the cited section(s) in the PDF (page numbers are in `data/processed/sections.jsonl`).
2. Check the reference answer states the *current* rule, using the amendment notes, and is
   complete.
3. For Sinhala items, check the question reads naturally to a Sinhala-speaking taxpayer.
4. For no-answer items, confirm nothing in the Act answers it, even partly.
5. Set `"reviewed": true` (and fix what's wrong). `lankarag check-golden` re-verifies quotes.

## Limitations

* Corpus is one Act family; CBSL reports, gazettes and other Acts are the next step (OCR
  for scanned gazettes is implemented in `ingest/pdf.py` but not exercised by this corpus).
* Old and new statutory text coexist; the model relies on inlined amendment notes to pick
  the current rule, which a structured "effective-date" field per subsection would do better.
* CPU reranking dominates latency; see the latency table.
* Not legal advice.
