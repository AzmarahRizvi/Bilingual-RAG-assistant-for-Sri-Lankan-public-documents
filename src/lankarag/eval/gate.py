"""CI evaluation gate: compare a run against the committed baseline and fail on regressions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from lankarag.config import ROOT

BASELINE_PATH = ROOT / "eval" / "baseline.json"


@dataclass(frozen=True)
class Rule:
    metric: str
    higher_is_better: bool
    max_regression: float  # absolute tolerance for run-to-run noise on a ~30-item subset
    floor: float | None = None  # hard limit regardless of baseline


RULES = [
    Rule("faithfulness", True, 0.05, floor=0.80),
    Rule("hallucination_rate", False, 0.10, floor=0.25),
    Rule("context_recall", True, 0.05),
    Rule("citation_grounded", True, 0.10),
    Rule("correctness", True, 0.10),
]


def check(summary: dict, baseline: dict) -> tuple[bool, list[str]]:
    lines, ok = [], True
    cur, base = summary["overall"], baseline["overall"]
    for r in RULES:
        v, b = cur.get(r.metric), base.get(r.metric)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            lines.append(f"? {r.metric}: missing in this run")
            continue
        delta = (v - b) if b is not None else 0.0
        regressed = b is not None and (
            (r.higher_is_better and delta < -r.max_regression)
            or (not r.higher_is_better and delta > r.max_regression)
        )
        below_floor = r.floor is not None and (
            (r.higher_is_better and v < r.floor) or (not r.higher_is_better and v > r.floor)
        )
        status = "FAIL" if regressed or below_floor else "ok"
        ok &= status == "ok"
        base_s = f"{b:.3f}" if b is not None else "n/a"
        why = " (below floor)" if below_floor else " (regression)" if regressed else ""
        lines.append(f"{status:4} {r.metric:20} {v:.3f}  baseline {base_s}  Δ {delta:+.3f}{why}")
    return ok, lines


def load_baseline(path: Path = BASELINE_PATH) -> dict:
    return json.loads(path.read_text("utf-8"))
