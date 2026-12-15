"""Benchmark-independent plan scoring. Each benchmark implements the hooks in
benchmarks/*/quality_evaluator.py."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd


@dataclass
class QualityResult:
    quality: float                          # plan quality vs the ground truth (0-1, NaN if failed/N/A)
    quality_note: str | None = None         # human-readable reason when quality is not a real score
    quality_counts: dict | None = None      # TP/FP/FN/TN behind quality, for metrics that have them
    # The scorer's own LLM spend for this score; never an optimization cost.
    quality_judge_cost_usd: float = 0.0


class PlanQualityEvaluator:
    """Loads the ground truth and builds the QualityResult; `score_plan` is the benchmark's hook."""

    def __init__(
        self,
        query_id: int,
        # The subset search-time plans run on; the final evaluation passes its own.
        subset_path: str | Path | None = None,
        normalize_df: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        ground_truth_loader: Callable[[], pd.DataFrame] | None = None,
        ground_truth_path: str | Path | None = None,
    ) -> None:
        self._query_id = query_id
        self._subset_path = Path(subset_path) if subset_path else None
        # Identity when the adapter supplies none.
        self._normalize_df_fn = normalize_df if normalize_df is not None else (lambda df: df)
        # The scorer's own LLM spend (e.g. SummHay's judge): tracked, never an optimization cost.
        # `last_...` is the most recent score_plan call's share.
        self.quality_judge_cost_usd = 0.0
        self.last_quality_judge_cost_usd = 0.0
        self.last_quality_counts = None     # score_plan sets it when its metric has counts
        # SummHay: the last scored summary's insight bullets minus [N_insights]; None elsewhere.
        self.last_bullet_diff = None
        # The adapter's judge, if any; its `.model` and `.reasoning_effort` are recorded with its
        # spend.
        self.quality_judge = getattr(self, "quality_judge", None)
        # Set by evaluate() on each call, for per-plan debug dumps.
        self.last_ground_truth_df: "pd.DataFrame | None" = None

        self._ground_truth_loader = ground_truth_loader
        self._ground_truth_df: "pd.DataFrame | None" = None
        self._ground_truth_loaded = False
        # The benchmark's ground-truth file, passed straight to the scorer.
        self._ground_truth_path = Path(ground_truth_path) if ground_truth_path else None

    # -- public interface ------------------------------------------------

    def evaluate(self, plan_output_df: pd.DataFrame) -> QualityResult:
        """Score a plan's output (already normalized) on the optimization subset."""
        gt_df = self._ground_truth()
        self.last_ground_truth_df = gt_df

        quality = float("nan")
        self.last_quality_counts = None     # score_plan sets it when its metric has counts
        self.last_quality_judge_cost_usd = 0.0
        quality_note = None
        if not self.has_ground_truth(gt_df, self._ground_truth_path):
            # No ground truth: quality stays NaN, with a note the agent sees.
            quality_note = "ground truth is empty or unavailable, so plan quality is N/A"
        else:
            try:
                quality = self.score_plan(
                    plan_output_df, gt_df, self._ground_truth_path, self._subset_path
                )
            except Exception as e:
                print(f"[QualityEvaluator] plan quality evaluation failed: {e}")

        return QualityResult(quality=quality, quality_note=quality_note,
                             quality_counts=self.last_quality_counts,
                             quality_judge_cost_usd=self.last_quality_judge_cost_usd)

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reshape a plan's raw output into what the benchmark's scorer reads."""
        return self._normalize_df_fn(df)

    # -- benchmark hooks (implemented by each adapter) -------------------

    def prompt_fill_values(self, population_path) -> dict[str, str]:
        """Placeholders to fill in operator prompts for this population (e.g. [N_insights]); none by
        default."""
        return {}

    def has_ground_truth(self, *args) -> bool:
        """Whether there is a ground truth to score against; False makes quality NaN."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement has_ground_truth(); see "
            "benchmarks/*/quality_evaluator.py"
        )

    def score_plan(self, *args) -> float:
        """Score a plan's output from 0 to 1. Called as `score_plan(plan_output_df, ground_truth_df,
        ground_truth_path, population_path)`; may set `last_quality_counts`."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement score_plan(); see "
            "benchmarks/*/quality_evaluator.py"
        )

    def write_scoring_input(self, *args) -> None:
        """Write what the scorer reads for a plan's output, for debugging. Called as
        `write_scoring_input(plan_output_df, path)`."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement write_scoring_input(); see "
            "benchmarks/*/quality_evaluator.py"
        )

    # -- ground truth ----------------------------------------------------

    def _ground_truth(self) -> "pd.DataFrame | None":
        """The ground truth as a dataframe, loaded once per run; None for file-based scorers."""
        if not self._ground_truth_loaded:
            self._ground_truth_loaded = True
            if self._ground_truth_loader is not None:
                try:
                    self._ground_truth_df = self._ground_truth_loader()
                except Exception as e:
                    print(f"[QualityEvaluator] ground-truth load failed: {e}")
        return self._ground_truth_df
