"""Plan and operator helpers, run artifact naming, and the store of observed executions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# -- duck-typed plan/operator helpers ----------------------------------------
def iter_operators(plan: Any) -> list[Any]:
    """All operators in a plan, in topological order."""
    try:
        return list(plan)
    except TypeError:
        raise TypeError(f"don't know how to iterate operators of {plan!r}")


def get_op_type(op: Any) -> str:
    """Operator type label: `op.op_type`, else the class name."""
    return getattr(op, "op_type", None) or type(op).__name__


def run_key(query_id: Any, runcount: Any = None) -> str:
    """`Q{id}_{runcount}` (or `Q{id}`): the stem every per-run artifact is named by."""
    return f"Q{query_id}_{runcount}" if runcount is not None else f"Q{query_id}"


def _dump_opt_debug_artifacts(
    results_prefix: Any,
    query_id: int,
    plan_name: str,
    raw_output_df: Any,
    normalized_output_df: Any,
    plan_context: Any,
    quality_result: Any,
    plan_metrics: dict | None = None,
    runcount: Any = None,
    evaluator: Any = None,
    execution: int | None = None,
) -> None:
    """Write a plan's subset output, scorer input and per-op samples under opt_results/ for
    debugging."""
    import json as _json
    import pathlib as _pathlib

    out_dir = _pathlib.Path(results_prefix) / "opt_results" / run_key(query_id, runcount) / str(plan_name)
    if execution is not None:
        out_dir = out_dir / f"e{execution}"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_output_df.to_csv(out_dir / "raw_output.csv", index=False)
    # The scorer's actual input, which for CUAD differs from the output CSV.
    if evaluator is not None:
        evaluator.write_scoring_input(normalized_output_df, out_dir / "normalized_output.json")

    # One record per plan: its score, cost and latency.
    plan_summary: dict[str, Any] = {"plan_name": str(plan_name)}
    plan_summary.update(plan_metrics or {})
    plan_summary.update({
        "quality": quality_result.quality if quality_result is not None else None,
        "quality_note": quality_result.quality_note if quality_result is not None else None,
        "quality_counts": quality_result.quality_counts if quality_result is not None else None,
    })
    (out_dir / "plan_result.json").write_text(_json.dumps(plan_summary, indent=2, default=str))

    per_sem_op_info: dict[str, Any] = {}
    for stage_idx, info in (plan_context.per_sem_op_info if plan_context is not None else {}).items():
        raw_samples = info.get("samples", [])
        per_sem_op_info[str(stage_idx)] = {
            "op_name": info.get("op_name"),
            "op_type": info.get("op_type"),
            "attributes": info.get("attributes"),
            "num_samples": len(raw_samples),
            "samples_preview": [
                {"input": str(inp), "output": str(out) if out is not None else None}
                for inp, out in raw_samples[:3]
            ],
        }
    (out_dir / "per_sem_op_info.json").write_text(_json.dumps(per_sem_op_info, indent=2, default=str))


# -- observed-execution results store -----------------------------------------
@dataclass
class ResultsStore:
    """Append-only log of per-operator, per-input execution stats."""

    rows: list[dict] = field(default_factory=list)

    def append(self, new_rows: list[dict]) -> int:
        self.rows.extend(new_rows)
        return len(new_rows)

    _LARGE_COLS = frozenset({"op_samples", "op_summary", "plan_str"})
    # For the run's metrics: the scorer's own LLM spend is not a plan cost.
    _HIDDEN_COLS = frozenset({"quality_judge_cost"})

    @property
    def df(self):
        """pandas view, without the large blob columns (use get_op_samples() for those)."""
        import pandas as pd

        excluded = self._LARGE_COLS | self._HIDDEN_COLS
        rows = [{k: v for k, v in r.items() if k not in excluded} for r in self.rows]
        return pd.DataFrame(rows)

    def summary(self) -> dict:
        """Counts + mean cost/latency per op_type — a quick orientation aid."""
        by_type: dict[str, dict[str, float]] = {}
        for r in self.rows:
            t = r.get("op_type", "?")
            agg = by_type.setdefault(t, {"n": 0, "cost_usd": 0.0, "latency_s": 0.0})
            agg["n"] += 1
            agg["cost_usd"] += float(r.get("cost_usd", 0.0) or 0.0)
            agg["latency_s"] += float(r.get("latency_s", 0.0) or 0.0)
        for t, agg in by_type.items():
            n = max(agg["n"], 1)
            agg["mean_cost_usd"] = round(agg["cost_usd"] / n, 6)
            agg["mean_latency_s"] = round(agg["latency_s"] / n, 4)
        return {"total_rows": len(self.rows), "by_op_type": by_type}
