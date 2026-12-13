"""Build oracle ground truth for optimization subsets ahead of a RAPTOR run.

    python -m raptor.oracle.cli --config benchmarks/sustainability/benchmark.yaml \\
        --use-case sustainability --subset-label one-shot-1 [--query-id 1 2 ...]

Labels the union of the queries' subsets (Q{id}_subset_{label}.csv; every query in
oracle_queries.yaml by default) and writes one ground-truth CSV per query. A later
`benchmarks.run_opt --oracle-gt` run scores its search against that file. Aggregate queries'
placeholders (e.g. [N_insights]) are filled by the benchmark's quality adapter, as in plan prompts.
"""
from __future__ import annotations

import argparse
import importlib
import json

import pandas as pd

from raptor import routing
from raptor.oracle.oracle_label import (
    DEFAULT_ORACLE_MODEL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_WORKERS,
    OracleLabel,
)
from raptor.sampling.results import mode_subset_path


def main() -> None:
    from benchmarks.config import build_context, format_path, load_benchmark, load_query, oracle_paths
    from benchmarks.external_repo import activate

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="benchmark YAML")
    ap.add_argument("--use-case", required=True)
    ap.add_argument("--subset-label", required=True, help="e.g. one-shot-1: labels Q{id}_subset_one-shot-1.csv")
    ap.add_argument("--query-id", nargs="+", default=None, help="default: every query in oracle_queries.yaml")
    ap.add_argument("--scale-factor", type=int, default=None)
    ap.add_argument("--model", default=DEFAULT_ORACLE_MODEL)
    ap.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                    help="items labeled concurrently (default: %(default)s)")
    args = ap.parse_args()
    routing.check_keys()

    benchmark = load_benchmark(args.config)
    use_case_config = benchmark["use_cases"][args.use_case]
    repo_root = activate(benchmark.get("external_repo")) or ""
    context = build_context(benchmark, use_case=args.use_case, scale_factor=args.scale_factor,
                            repo_root=repo_root)
    try:
        paths = oracle_paths(benchmark, args.use_case, context)
    except ValueError as e:
        ap.error(str(e))
    oracle = OracleLabel(**paths, use_case=args.use_case, model=args.model,
                         reasoning_effort=args.reasoning_effort, workers=args.workers)

    dataset = use_case_config["dataset"]
    subsets, sources, images = {}, set(), False
    for qid in args.query_id or list(oracle.spec.queries):
        query_context = {**context, "query_id": qid}
        subset = mode_subset_path(format_path(use_case_config["subset_path"], query_context), args.subset_label)
        if not subset.exists():
            ap.error(f"subset not found: {subset}")
        subsets[qid] = subset
        sources.add(format_path(dataset["directory"], query_context) / dataset["source_csv"].format(**query_context))
        images |= "image" in load_query(use_case_config, query_context)[2]
    if len(sources) > 1:
        ap.error("these queries read different datasets; label them in separate runs")
    (source_csv,) = sources
    id_col = dataset.get("id_col", "idx")
    image_dir = source_csv.parent / dataset.get("image_subdir", "images") if images else None

    prompt_fill = {}
    for qid, subset in subsets.items():
        if oracle.spec.queries[qid].aggregate:
            evaluator_cls = importlib.import_module(benchmark["quality_adapter"]).QualityEvaluator
            evaluator = evaluator_cls(query_id=qid, use_case=args.use_case, scale_factor=args.scale_factor,
                                      subset_path=subset)
            prompt_fill[qid] = evaluator.prompt_fill_values(subset)

    run = oracle.label(subsets, pd.read_csv(source_csv, dtype={id_col: str}), id_col=id_col,
                       image_dir=image_dir, prompt_fill=prompt_fill)
    for qid, path in run.ground_truth.items():
        print(f"Q{qid} -> {path}")
    print(f"results -> {run.results_path}")
    print(json.dumps({k: run.record[k] for k in ("n_items", "n_items_labeled_now", "cache_hit_share",
                                                 "cost", "latency")}, indent=2))


if __name__ == "__main__":
    main()
