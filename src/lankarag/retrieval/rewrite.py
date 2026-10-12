"""Query rewriting: turn a conversational question into retrieval queries in both languages.

Why both languages: the only current-law text (the consolidated Act) is English, while the
Sinhala corpus is the Act as enacted in 2017. A Sinhala question therefore has to reach
English chunks. BGE-M3 is cross-lingual, but BM25 is not, so we hand BM25 an English query.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from lankarag.llm.client import LLMClient, UsageLedger

SYSTEM = """You rewrite user questions about Sri Lankan tax law (the Inland Revenue Act, \
No. 24 of 2017 and its amendments) into search queries for a retrieval system over the \
Act's text in English and Sinhala.

Return:
- english: one self-contained English search query using the Act's own terminology \
(e.g. "assessable income", "year of assessment", "qualifying payment", "withholding agent", \
"Third Schedule exempt amounts"). Expand abbreviations (APIT, WHT, PAYE). Keep section \
numbers and amounts from the question.
- sinhala: the same query in formal Sinhala as used in the Sinhala text of the Act \
(e.g. "තක්සේරු වර්ෂය", "බදු අය කළ හැකි ආදායම", "නිදහස් කළ මුදල් ප්‍රමාණ").
- keywords: up to 6 exact terms likely to appear verbatim in the relevant section.

Do not answer the question."""


class RewrittenQuery(BaseModel):
    english: str = Field(description="English search query")
    sinhala: str = Field(description="Sinhala search query")
    keywords: list[str] = Field(default_factory=list, description="verbatim terms")


def rewrite_query(
    llm: LLMClient, model: str, question: str, ledger: UsageLedger | None = None
) -> RewrittenQuery:
    return llm.parse(
        model=model,
        system=SYSTEM,
        user=question,
        output_format=RewrittenQuery,
        max_tokens=2048,
        purpose="rewrite",
        ledger=ledger,
    )
