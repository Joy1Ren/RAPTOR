from __future__ import annotations

from typing import Callable

from benchmarks.scoring.spans import SPAN_THRESHOLD, span_jaccard


def score_returned_set(returned: dict[str, str], wanted: set[str], judgeable: set[str],
                       gold_spans: dict[str, list[str]] | None = None,
                       span_score: Callable[[list[str], str], float] = span_jaccard,
                       threshold: float = SPAN_THRESHOLD) -> dict:
    """F1 of `returned` against `wanted` over `judgeable`; with `gold_spans`, a hit also needs a
    matching quote."""
    returned_keys = set(returned) & judgeable
    wanted = wanted & judgeable
    found = returned_keys & wanted
    if gold_spans is not None:
        found = {key for key in found
                 if span_score(gold_spans.get(key) or [], returned[key]) > threshold}
    hits = len(found)
    wrong = len(returned_keys - wanted)
    if wanted:
        precision = hits / (hits + wrong) if hits + wrong else 0.0
        recall = hits / len(wanted)
        f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    else:
        f1 = 0.0 if returned_keys else 1.0
    return {"score": f1,
            "counts": identification_counts(judgeable, returned_keys, wanted, found,
                                            reason_checked=gold_spans is not None, threshold=threshold)}


def identification_counts(judgeable: set, returned: set, wanted: set, found: set,
                          reason_checked: bool, threshold: float = SPAN_THRESHOLD) -> dict:
    """TP/FP/FN/TN over the judgeable documents. A qualifying document returned with a quote that
    fails the span check is an FN."""
    missed = len(wanted - returned)
    failed_reason = len((returned & wanted) - found)
    counts = {"TP": len(found), "FP": len(returned - wanted), "FN": missed + failed_reason,
              "TN": len(judgeable - returned - wanted)}
    if reason_checked:
        counts["FN"] = {"total": counts["FN"], "not_returned": missed,
                        f"returned_but_reason_jaccard_at_most_{threshold}": failed_reason}
    return counts
