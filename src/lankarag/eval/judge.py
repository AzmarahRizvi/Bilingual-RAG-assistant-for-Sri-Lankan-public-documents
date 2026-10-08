"""LLM-as-judge metrics (RAGAS definitions) with explicit bias mitigations.

Known judge biases and what we do about them:

* Self-preference: a Claude judge may favour Claude answers. The judge never sees which
  system produced the answer, and every verdict is claim-level and binary against the
  retrieved text, which leaves little room for taste. `lankarag judge-calibrate` measures
  agreement with human labels (eval/judge_calibration.jsonl) so drift is visible.
* Verbosity bias: long answers look thorough. Faithfulness is the *fraction* of atomic
  claims supported, so padding with unsupported claims lowers the score.
* Leniency on paraphrase: the judge must point to a supporting sentence for every claim it
  marks supported (`evidence`), which makes "supported" harder to give away.
* Position bias: only matters for pairwise comparisons; all judgments here are pointwise.
* Language: Sinhala answers are judged against Sinhala or English context. The judge is told
  that cross-lingual support counts.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from lankarag.index.embeddings import get_embedder
from lankarag.llm.client import LLMClient, UsageLedger

# ---------------------------------------------------------------------------- faithfulness

FAITHFULNESS_SYSTEM = """You check whether an answer is supported by source excerpts from \
Sri Lankan tax legislation.

1. Split the ANSWER into atomic factual claims (one fact each; ignore citation markers like \
[1] and ignore statements that only say information is missing).
2. For each claim decide if it is directly supported by the SOURCES. A claim is supported \
only if a source states it or it follows from a source with no outside knowledge. Sources \
and answer may be in different languages (English/Sinhala); a translation of a supported \
statement is supported. Numbers, dates, rates and conditions must match exactly.
3. For supported claims, copy the supporting sentence (or part of it) into evidence.
Be strict: if you need knowledge beyond the sources, the claim is not supported."""


class ClaimVerdict(BaseModel):
    claim: str
    supported: bool
    evidence: str = Field(default="", description="supporting source text; empty if none")


class FaithfulnessJudgment(BaseModel):
    claims: list[ClaimVerdict]


def judge_faithfulness(
    llm: LLMClient, model: str, answer: str, contexts: list[str], ledger: UsageLedger | None
) -> tuple[float, list[dict]]:
    sources = "\n\n".join(f"<source {i}>\n{c}\n</source>" for i, c in enumerate(contexts, 1))
    out = llm.parse(
        model=model,
        system=FAITHFULNESS_SYSTEM,
        user=f"<sources>\n{sources}\n</sources>\n\n<answer>\n{answer}\n</answer>",
        output_format=FaithfulnessJudgment,
        max_tokens=4096,
        purpose="judge.faithfulness",
        ledger=ledger,
    )
    claims = [c.model_dump() for c in out.claims]
    if not claims:
        return float("nan"), claims
    return sum(c["supported"] for c in claims) / len(claims), claims


# ------------------------------------------------------------------------ answer relevancy

RELEVANCY_SYSTEM = """Given an answer to a question about Sri Lankan tax law, write 3 \
different questions that this answer would be a direct answer to, in the same language as \
the answer. Also say whether the answer is noncommittal (evasive, vague, or only says the \
information is unavailable)."""


class RelevancyJudgment(BaseModel):
    questions: list[str] = Field(min_length=1)
    noncommittal: bool


def judge_answer_relevancy(
    llm: LLMClient,
    model: str,
    question: str,
    answer: str,
    embedding_model: str,
    ledger: UsageLedger | None,
) -> float:
    """RAGAS answer relevancy: mean cosine(question, questions generated from the answer).

    Measures whether the answer addresses the question asked, not whether it is correct.
    """
    out = llm.parse(
        model=model,
        system=RELEVANCY_SYSTEM,
        user=f"<answer>\n{answer}\n</answer>",
        output_format=RelevancyJudgment,
        max_tokens=1024,
        purpose="judge.relevancy",
        ledger=ledger,
    )
    if out.noncommittal:
        return 0.0
    emb = get_embedder(embedding_model)
    vecs = emb.embed_queries([question, *out.questions])
    return float(np.mean(vecs[1:] @ vecs[0]))


# --------------------------------------------------------------------- answer correctness

CORRECTNESS_SYSTEM = """You grade an answer to a question about Sri Lankan tax law against \
a reference answer written by an expert. Ignore style, length, citation markers and \
language (the answer may be in Sinhala or English).

- correct: states every key fact of the reference (amounts, rates, dates, conditions) and \
nothing that contradicts it.
- partial: some key facts right, others missing; no contradictions.
- incorrect: contradicts the reference, or misses its main point.
Extra correct detail beyond the reference is fine."""


class CorrectnessJudgment(BaseModel):
    verdict: Literal["correct", "partial", "incorrect"]
    reason: str


_CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def judge_correctness(
    llm: LLMClient,
    model: str,
    question: str,
    answer: str,
    reference: str,
    ledger: UsageLedger | None,
) -> tuple[float, str]:
    out = llm.parse(
        model=model,
        system=CORRECTNESS_SYSTEM,
        user=(
            f"<question>\n{question}\n</question>\n<reference>\n{reference}\n</reference>\n"
            f"<answer>\n{answer}\n</answer>"
        ),
        output_format=CorrectnessJudgment,
        max_tokens=1024,
        purpose="judge.correctness",
        ledger=ledger,
    )
    return _CORRECTNESS_SCORE[out.verdict], out.reason
