"""Run the optimizer agent from a benchmark configuration file.

Benchmark YAML owns query/data/evaluation details and, via `results_prefix`, the segments
of the results path that are benchmark-specific (SemBench keys on use case and scale factor;
CUAD on neither). The constants below own the optimization policy, so the same runner can be
reused for another benchmark by pointing --config elsewhere.

The runner name (--agent_type) is the axis you compare across: it names one optimizer/variant
-- `execute_optimizer_one-shot-1`, `execute_optimizer_random-1`, ... -- and occupies the last segment
of `results_prefix`. Everything below that is this
runner's own layout (trajectory/, metrics/, final_answer/, ...).
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

from benchmarks.config import (
    build_context,
    format_path,
    load_benchmark,
    load_query,
    oracle_paths,
)
from benchmarks.external_repo import activate
from raptor import routing
from raptor.core_agent import IMAGE_DESCRIBER_MODEL, RAPTOR, RoutedClient, ResultsStore
from raptor.oracle import OracleLabel
from raptor.sampling import (
    MODES as SAMPLER_MODES,
    DataSampler,
    mode_subset_path,
    subset_label,
)
from raptor.sampling.constants import (
    DEFAULT_ALPHA,
    DEFAULT_EMBED_WORKERS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SAMPLER_MODEL,
)

# Optimization policy: intentionally kept in code rather than benchmark YAML.
# MODEL = 'openai/gpt-5.6-terra'
MAX_STEPS = 40
# How many times the chosen plan is executed on the FULL dataset once the search ends.
# Whether that happens at all is per-invocation: --final-eval/--no-final-eval.
NUM_FINAL_EVAL_RUNS = 5
# How many times each plan is executed during the search when --lower-variance is on.
EXECUTIONS_PER_PLAN = 3
CHECKER_REASONING_EFFORT = "high"
CHECKER_EVERY = 3


def _report_reused_subset(
    benchmark: dict[str, Any], context: dict[str, Any], subset_path: Path, query_id: int,
    label: str,
) -> None:
    """Say where the pre-existing subset came from, when this run did not build one, so an
    accidental reuse is visible."""
    template = benchmark.get("sampling_results_path")
    if not template:
        print(f"Reusing existing subset: {subset_path}")
        return
    results_path = format_path(template, context)
    record = None
    if results_path.exists():
        # {query_id: {subset label: record}}
        record = json.loads(results_path.read_text()).get(str(query_id), {}).get(label)
    if record:
        cost = record.get("cost", {})
        print(
            f"Reusing existing subset: {subset_path}\n"
            f"  built by: {record.get('mode', '?')} "
            f"({record.get('n_rounds', '?')} round(s), {record.get('stop_reason', '?')}), "
            f"{len(record.get('sampled_ids', []))} rows, "
            f"${cost.get('total_usd_paid_now', 0.0):.4f} paid at sampling time"
        )
    else:
        print(
            f"Reusing existing subset: {subset_path}\n"
            f"  no {label} sampling record for query {query_id} in {results_path}"
        )


def _load_adapter(module_name: str):
    """The benchmark's QualityEvaluator subclass.

    Everything else the engine needs from an adapter -- reshaping a plan's output
    (`evaluator.normalize`), deciding whether a ground truth exists, and scoring -- is reached
    through the evaluator, which is the object that knows its own benchmark."""
    module = importlib.import_module(module_name)
    return module.QualityEvaluator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="benchmark YAML file")
    parser.add_argument("--use-case", required=True)
    parser.add_argument("--query-id", type=int, required=True)
    parser.add_argument(
        "--agent_type",
        required=True,
        help=(
            "runner name: the last segment of results_prefix, and the axis you compare across "
            "(e.g. execute_optimizer_one-shot-1, execute_optimizer_random-1)"
        ),
    )
    # Only benchmarks with a scale-factor axis need this: SemBench keys its dataset, subset,
    # ground-truth, and results paths on it, while CUAD's benchmark.yaml references it nowhere.
    parser.add_argument("--scale-factor", type=int, default=None)
    parser.add_argument("--runcount", type=int, default=1)
    parser.add_argument(
        "--opt-subsample",
        action="store_true",
        help="create or replace the optimization subset before running",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="embedding model baseline and one-shot sampling score rows with (default: %(default)s)",
    )
    parser.add_argument(
        "--core-model",
        default = None,
        help = "model for core optimizer agent"
    )
    parser.add_argument(
        "--use-exploration-checker",
        action=argparse.BooleanOptionalAction,
        default=True,
        help = "whether exploration checker is used to guide optimization"
    )
    parser.add_argument(
        "--exploration-checker-model",
        default = None,
        help = "model for exploration checker"
    )
    parser.add_argument(
        "--data-sampler-model", default=DEFAULT_SAMPLER_MODEL,
        help="model one-shot sampling writes its retrieval spec with (default: %(default)s)",
    )
    parser.add_argument(
        "--image-describer-model", default=IMAGE_DESCRIBER_MODEL,
        help="cheap vision model the agent describes images with",
    )
    parser.add_argument(
        "--sample-method",
        # Every mode, random included, goes through DataSampler -- there is no bypass, so every
        # subset on disk was actually built by a sampler and has a sampling_results.json record.
        choices=list(SAMPLER_MODES),
        required=True,
        help=(
            "subset method used with --opt-subsample. "
            "random = uniform draw; baseline = BM25 + embedding over the raw query, no LLM call; "
            "one-shot = one LLM call writes the retrieval spec"
        ),
    )
    parser.add_argument(
        "--subset-id",
        type=int,
        default=None,
        help=(
            "which of the --sample-method subsets to build or reuse: 2 names "
            "Q{id}_subset_one-shot-2.csv. Omitted, the subset is the unnumbered "
            "Q{id}_subset_one-shot.csv"
        ),
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=(
            "rows in the optimization subset built with --opt-subsample; drives every "
            "--sample-method including random, so subsets stay comparable across modes "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--sample-alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="weight on the sparse (BM25 + keyphrase) half of the sampling score, 0.0-1.0",
    )
    parser.add_argument(
        "--embed-workers",
        type=int,
        default=DEFAULT_EMBED_WORKERS,
        help="concurrent embedding requests during sampling (default: %(default)s)",
    )
    parser.add_argument("--no-image-emb", action="store_true")
    parser.add_argument(
        "--final-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "after the search, execute the selected plan on the full dataset and score it "
            "against the benchmark's real ground truth (default). Pass "
            "--no-final-eval to stop after the search — the metrics entry is still written, "
            "with no run1/run2 full-dataset numbers."
        ),
    )
    parser.add_argument(
        "--no-per-operator-info",
        action="store_true",
        help=(
            "show the agent plan-level results only: no per-operator stats (`op_summary`, "
            "`op_results`) and no per-operator samples (`get_op_samples`). Off by default "
            "(the agent sees per-operator info)."
        ),
    )
    parser.add_argument(
        "--cost-aware-opt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "show the agent and the exploration checker what the search is spending, plus the "
            "optimization subset and full dataset sizes, and tell them to weigh the cost of "
            "one more plan against the full-dataset saving it would buy. Off by default."
        ),
    )
    parser.add_argument(
        "--lower-variance",
        action="store_true",
        help=(
            f"execute every plan {EXECUTIONS_PER_PLAN} times in parallel during the search, show "
            "the agent and the exploration checker each execution plus the mean/std "
            "(`plan_results_agg`), and tell them to prefer lower-variance plans. Off by default."
        ),
    )
    oracle_group = parser.add_mutually_exclusive_group()
    oracle_group.add_argument(
        "--oracle-label",
        action="store_true",
        help="label the optimization subset with the oracle (raptor/oracle) and score the search "
             "against it; the final full-dataset evaluation keeps the benchmark's ground truth",
    )
    oracle_group.add_argument(
        "--oracle-gt",
        action="store_true",
        help="score the search against the subset's existing oracle ground truth",
    )
    args = parser.parse_args()
    routing.check_keys()

    config_path = args.config.resolve()
    benchmark = load_benchmark(config_path)
    use_case_config = benchmark["use_cases"][args.use_case]
    # Resolve the benchmark's external checkout and make its own modules importable. Read-only:
    # nothing this run produces is written there.
    repo_root = activate(benchmark.get("external_repo"))
    # --scale-factor is optional because only some benchmarks have that axis. A benchmark whose
    # path templates DO reference it still needs one -- without this its paths would silently
    # resolve to a literal "sf_None" directory instead of failing here.
    if args.scale_factor is None and "{scale_factor}" in json.dumps(benchmark):
        parser.error(f"{config_path.name} keys its paths on a scale factor — pass --scale-factor.")
    context = build_context(
        benchmark, runner=args.agent_type, use_case=args.use_case,
        scale_factor=args.scale_factor, query_id=args.query_id,
        repo_root=repo_root or "",
    )
    task, eval_metric, modalities = load_query(use_case_config, context)
    dataset_dir = format_path(use_case_config["dataset"]["directory"], context)
    source_csv = dataset_dir / use_case_config["dataset"]["source_csv"].format(**context)
    # One subset file per sampling method and subset id, so neither comparing methods nor
    # rebuilding a method's subset overwrites the subset an earlier run was scored on.
    # `--sample-method` and `--subset-id` therefore also pick WHICH subset a reusing run
    # (no --opt-subsample) optimizes against.
    label = subset_label(args.sample_method, args.subset_id)
    subset_path = mode_subset_path(format_path(use_case_config["subset_path"], context), label)
    ground_truth_path = format_path(use_case_config["ground_truth_path"], context)
    results_prefix = format_path(benchmark["results_prefix"], context)
    final_answer_path = results_prefix / "final_answer" / f"Q{args.query_id}.json"
    if args.opt_subsample:
        # Every mode, random included, runs through DataSampler, which needs an embedding cache
        # and a record of what it selected.
        missing = [k for k in ("sampling_dir", "sampling_results_path") if not benchmark.get(k)]
        if missing:
            parser.error(
                f"{config_path.name} declares no {' or '.join(missing)}, so sampling has "
                "nowhere to cache embeddings or record what it selected."
            )
    if not args.opt_subsample and not subset_path.exists():
        parser.error(
            f"Optimization subset not found: {subset_path}. "
            "Pass --opt-subsample to create it."
        )
    if not source_csv.exists():
        raise FileNotFoundError(f"Query dataset not found: {source_csv}. Run the benchmark extractor first.")

    dataset_config = use_case_config["dataset"]
    # Which column identifies a row is the benchmark's to declare (dataset.id_col).
    id_col = dataset_config.get("id_col", "idx")
    quality_evaluator_cls = _load_adapter(benchmark["quality_adapter"])
    llm = RoutedClient(args.core_model, reasoning_effort="medium", reasoning_summary=True)
    # RAPTOR builds the subset itself from a sampler; without --opt-subsample it is handed the
    # existing one instead.
    sampler = None
    if args.opt_subsample:
        sampler = DataSampler(
            args.sample_method,
            args.sample_size,
            subset_id=args.subset_id,
            llm_model=args.data_sampler_model,
            embedding_model=args.embedding_model,
            alpha=args.sample_alpha,
            embed_workers=args.embed_workers,
            no_image_emb=args.no_image_emb,
            subset_path=subset_path,
            cache_dir=format_path(benchmark["sampling_dir"], context),
            results_path=format_path(benchmark["sampling_results_path"], context),
        )
    else:
        _report_reused_subset(benchmark, context, subset_path, args.query_id, label)

    oracle, subset_gt_path = None, None
    if args.oracle_label or args.oracle_gt:
        try:
            oracle = OracleLabel(**oracle_paths(benchmark, args.use_case, context), use_case=args.use_case)
        except ValueError as e:
            parser.error(str(e))
        if args.oracle_gt:
            subset_gt_path = oracle.ground_truth_file(subset_path)
            if not subset_gt_path.exists():
                parser.error(f"Oracle ground truth not found: {subset_gt_path}. Pass --oracle-label to create it.")
            oracle = None

    agent = RAPTOR(
        llm, max_steps=MAX_STEPS, verbose=True,
        agent_dir=args.agent_type, results_prefix=results_prefix,
        use_case=args.use_case,
        per_operator_info=not args.no_per_operator_info,
        use_checker=args.use_exploration_checker, checker_model=args.exploration_checker_model,
        checker_reasoning_effort=CHECKER_REASONING_EFFORT, checker_every=CHECKER_EVERY,
        cost_aware_opt=args.cost_aware_opt,
        lower_variance=args.lower_variance, executions_per_plan=EXECUTIONS_PER_PLAN,
        image_describer_model=args.image_describer_model,
    )
    answer = agent.run(
        task, plans={}, plan_results=ResultsStore([]), op_results=ResultsStore([]),
        query_info={
            "use_case": args.use_case,
            "scale_factor": args.scale_factor,
            "query_id": args.query_id,
            "eval_metric": eval_metric,
            "run_final_eval": args.final_eval,
            "num_final_eval_runs": NUM_FINAL_EVAL_RUNS,
            "data_dir": str(dataset_dir),
            "gt_path": str(ground_truth_path),
            "dataset_path": str(source_csv),
            "modalities": list(modalities),
            "id_col": id_col,
            "quality_evaluator_cls": quality_evaluator_cls,
            "image_subdir": dataset_config.get("image_subdir", "images"),
            "runcount": args.runcount,
            **({"subset_gt_path": str(subset_gt_path)} if subset_gt_path else {}),
        },
        subset_path=None if sampler else subset_path,
        sampler=sampler,
        oracle=oracle,
    )
    final_answer_path.parent.mkdir(parents=True, exist_ok=True)
    answers = json.loads(final_answer_path.read_text()) if final_answer_path.exists() else {}
    answers[str(args.runcount or 0)] = answer
    final_answer_path.write_text(json.dumps(answers, indent=2))
    print(f"Final answer written to {final_answer_path}")


if __name__ == "__main__":
    main()
