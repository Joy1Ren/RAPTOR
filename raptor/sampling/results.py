"""Writes a sampling run's outputs: the subset CSV, its sampling_results.json record, and the
one-shot prompt trace."""
from __future__ import annotations

import json
import os
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

__all__ = [
    "RoundRecord",
    "StratumRecord",
    "CostLedger",
    "SamplingResult",
    "mode_subset_path",
    "write_subset",
    "write_scores_csv",
    "merge_results_json",
    "write_rounds_trace",
]


@dataclass
class CostLedger:
    """The sampler's spend by kind; `total_usd_paid_now` leaves out reused row embeddings."""

    llm: float = 0.0
    embedding_query: float = 0.0
    embedding_rows: float = 0.0
    embedding_rows_sunk: float = 0.0
    n_row_embeddings_computed: int = 0
    n_row_embeddings_reused: int = 0

    llm_latency: float = 0.0
    # `embedding_latency` sums per-call times; `embedding_wall` is elapsed. They differ by about
    # `embed_workers`, recorded alongside.
    embedding_latency: float = 0.0
    embedding_wall: float = 0.0
    # Serial time the cache saved: what the reused vectors took when first computed.
    embedding_sunk_latency: float = 0.0
    scoring_latency: float = 0.0
    # Measured start-to-end, not summed from the components above.
    total_wall: float = 0.0
    embed_workers: int = 1

    def to_json(self, mode: str = "") -> dict:
        paid = self.llm + self.embedding_query + self.embedding_rows
        out: dict = {}
        if mode == "one-shot":
            out["llm_usd"] = round(self.llm, 8)
        out.update({
            "embedding_query_usd": round(self.embedding_query, 8),
            "embedding_rows_usd": round(self.embedding_rows, 8),
            "embedding_rows_usd_sunk": round(self.embedding_rows_sunk, 8),
            "total_usd_paid_now": round(paid, 8),
            "n_row_embeddings_computed": self.n_row_embeddings_computed,
            "n_row_embeddings_reused": self.n_row_embeddings_reused,
        })
        return out

    def latency_json(self, mode: str = "") -> dict:
        out = {}
        if mode == "one-shot":
            out["llm_s"] = round(self.llm_latency, 4)
        out.update({
            "embed_workers": self.embed_workers,
            "embedding_wallclock_s": round(self.embedding_wall, 4),
            "embedding_iterative_s": round(self.embedding_latency, 4),
            # Cold serial cost = iterative + sunk, so a warm-cache record still shows the skipped
            # work.
            "embedding_sunk_s": round(self.embedding_sunk_latency, 4),
            "scoring_s": round(self.scoring_latency, 4),
            # Exceeds the sum of the parts, which miss cache I/O, LLM retries and frame work.
            "total_s": round(self.total_wall, 4),
        })
        return out


@dataclass
class StratumRecord:
    """What one stratum of the plan asked for and retrieved, kept per stratum so pooling does not
    average away differences."""

    m: int
    spec: dict
    label: str = ""
    filter_info: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    chosen_ids: list[str] = field(default_factory=list)
    chosen_scores: list[dict] = field(default_factory=list)

    def to_json(self, mode: str = "") -> dict:
        out = asdict(self)
        if not self.label:
            out.pop("label", None)
        if mode == "baseline":
            out.pop("filter_info", None)
        return out


@dataclass
class RoundRecord:
    round: int
    spec_raw: dict = field(default_factory=dict)
    strata: list[StratumRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    attempts: int = 1
    chosen_ids: list[str] = field(default_factory=list)
    # Uniform top-up rows; they belong to the plan, not to a stratum.
    fill_ids: list[str] = field(default_factory=list)
    llm_cost_usd: float = 0.0
    llm_latency_s: float = 0.0

    def to_json(self, mode: str = "") -> dict:
        """The round's fields this mode can populate (baseline has no LLM fields)."""
        out = asdict(self)
        out["strata"] = [s.to_json(mode) for s in self.strata]
        if not self.fill_ids:
            out.pop("fill_ids", None)
        if mode == "baseline":
            for key in ("spec_raw", "warnings", "attempts", "llm_cost_usd", "llm_latency_s"):
                out.pop(key, None)
        return out


@dataclass
class SamplingResult:
    sampled_ids: list[str]
    subset_path: pathlib.Path
    results_path: pathlib.Path
    scores_path: pathlib.Path
    mode: str
    rounds: list[RoundRecord] = field(default_factory=list)
    stop_reason: str = "accepted"
    cost: CostLedger = field(default_factory=CostLedger)
    record: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.sampled_ids)


def subset_label(mode: str, subset_id: int | None = None) -> str:
    """`one-shot` -> `one-shot-2`: names one of a mode's subsets for a query; without an id, the
    bare mode."""
    return mode if subset_id is None else f"{mode}-{subset_id}"


def mode_subset_path(path: pathlib.Path | str, mode: str) -> pathlib.Path:
    """`Q6_subset.csv` -> `Q6_subset_one-shot.csv`: one subset file per mode."""
    p = pathlib.Path(path)
    return p.with_name(f"{p.stem}_{mode}{p.suffix}")


def write_subset(
    df: pd.DataFrame, id_col: str, sampled_ids: list[str], out_path: pathlib.Path
) -> None:
    """Write the sampled ids, in selection order, to the subset path (id column only)."""
    order = {rid: pos for pos, rid in enumerate(sampled_ids)}
    subset = df[df[id_col].isin(set(order))].copy()
    subset = (
        subset.assign(_ord=subset[id_col].map(order))
        .sort_values("_ord")
        .drop_duplicates(subset=id_col, keep="first")
        .drop(columns="_ord")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subset[[id_col]].to_csv(out_path, index=False)


def write_scores_csv(path: pathlib.Path, frames: list[pd.DataFrame]) -> None:
    """Write every scored row of every round to one CSV."""
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)


def _atomic_write_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def merge_results_json(
    path: pathlib.Path, query_id: str, mode: str, record: dict
) -> None:
    """Merge one record into `results[query_id][mode]`, preserving everything else."""
    results = json.loads(path.read_text()) if path.exists() else {}
    results.setdefault(str(query_id), {})[mode] = record
    _atomic_write_json(path, results)


def write_rounds_trace(path: pathlib.Path, payload: dict) -> None:
    _atomic_write_json(path, payload)
