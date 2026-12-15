"""The optimization agent: writes, runs and compares query plans in a sandbox, and returns the best
one."""

from __future__ import annotations

import json
import os
import pathlib
import re
import textwrap
import time
from dataclasses import dataclass
from typing import Any

import palimpzest.query.operators.join as pz_join

from raptor import run_log
from raptor.subsets import load_subset
from raptor.errors import ParseError, StepFailed
from raptor.llm_client import (
    LLMClient,
    RoutedClient,
    patch_litellm_routing,
    set_prompt_fill,
)
from raptor.results_store import (
    ResultsStore,
    get_op_type,
    iter_operators,
    run_key,
)
from raptor.step_parsing import _Step, _first_block_only, _parse_step
from raptor.prompts import (
    _AVAILABLE_MODELS_TEXT,
    _MODEL_CATALOG_FILE,
    _COST_AWARENESS,
    _PHYSICAL_NONSEMANTIC_OPERATORS,
    _PHYSICAL_SEMANTIC_OPERATORS,
    _SYSTEM_TEMPLATE,
    _lower_variance_text,
    _per_op_info_text,
    _quality_metric_section,
    image_describe_system,
)
from raptor.exploration_checker_agent import ExplorationCheckerAgent
from raptor.oracle import OracleLabel
from raptor.sampling import DataSampler
from raptor.tools import (
    ExecutePlanTool,
    ExploreImagesTool,
    ExploreSampleTool,
    ExploreSchemaT,
    GetOpSamplesTool,
    ListFilesTool,
    Tool,
    WritePlanTool,
)

# Cheap vision model `explore_images` pictures are described with.
IMAGE_DESCRIBER_MODEL = "google/gemini-2.5-flash-lite"


@dataclass
class _RunContext:
    """Everything `RAPTOR._setup_run` wires up for the main loop to consume."""
    executor: Any
    system: str
    checker: "ExplorationCheckerAgent | None"
    quality_evaluator: Any
    plan_codes: dict
    plan_results_agg: ResultsStore


class RAPTOR:
    """A bounded tool-loop agent that authors, applies, and refines semantic plans."""
    briefing = textwrap.dedent("""\
        You are a query plan engineer optimizing physical plans for an optimized query system.
        Physical query plans are trees of operators (semantic filters, maps, joins,
        aggregations, scans, projects). Some operators call LLMs and cost real
        dollars and seconds.

        Your goal is to write physical plans, observe cost/latency/quality on a optimization SUBSET
        of the dataset, and iterate to converge on the best cost-quality trade-off that will generalize well
        onto the full dataset. Do not overfit optimizations on to the subset and do not hard code the plan.
        Also consider how cost will scale on the full dataset (e.g., filter selectivity, and the price
        increase for operators whose input exceeds a model's long-prompt threshold).


        Suggested workflow:
        1. Explore the data: call `list_files()` to see available CSVs and folders,
           `explore_schema(filename)` and `explore_sample(filename)` to understand each table's
           columns and format. You ALSO have direct access to the full CSVs via `explore_data(filename)`,
           which returns the whole table as a DataFrame. Pass `subset=True` (on the query's source CSV) to get
           the optimization subset your plans execute on instead, e.g. to compare its composition with the
           full table. Use it to understand the structure of the file(s)
           and compute AGGREGATE statistics — e.g. how many rows contain a keyword/keyphrase, or
           `value_counts()` on a column to gauge how common an item or attribute is. This informs the
           selectivity of your filters, the size of the tables feeding a join, and the class distribution of
           a classification/search task (a rare target vs. common groups). Let it GUIDE how you design plans --
           do not rely on exploration to solve the query and do not hardcode row IDs.
           If the dataset has an `images/` folder, you can inspect a few product images with
           `explore_images(ids, question=None)` (up to 5, selected by the dataset's image id column) — useful to
           judge what a vision operator would work with. Pass `question` to ask the describer a natural-language
           question it must address for every image, on top of its default description. Images are shown once
           and are costly, so inspect just a couple.
        2. Write a plan with `write_plan(code, name, description, optimizations)`.
           - `code` builds a PhysicalPipeline instance and returns it as the last expression.
           - `name` is a string identifier you choose, e.g. "p1", "p2", "p3", ...
             Use a NEW unique name for each new plan — never reuse a name for a different plan.
           - ALWAYS pass `optimizations`, recording which optimizations this plan uses and how far
             each one is pushed (see the write_plan tool description). This is how the record of
             what you have and have not tried stays legible across plans.
           - NEVER hardcode row IDs to identify specific records (e.g. `filter(lambda row: row["id"] in [3, 17, 42])`
             is cheating and invalid). What you learn from exploration may only shape HOW you build a
             general plan, not which records it targets.
           - DO use semantic operators for conditions that need semantic judgment, and prefer
             deterministic, free Python/regex functions in plain `filter` / `map` when a condition
             can be expressed that way — e.g. `filter(lambda row: row["score"] >= 4)`,
             `filter(lambda row: row["description"] in ["settee", "sofa", "couch"])`, or
             `map(lambda row: {"red_freq_count": row["description"].count("red")}, ...)`.
             These are general and save on cost and latency.
           - DO use code-based operators and typed columns (bool, int, list[int]) wherever possible to
             ensure correctness. When an LLM operator outputs several items (e.g., points, entities,
             quotes), give it a list[str] column rather than one str holding them all. When available,
             read values directly from columns (e.g. the "idx" column) instead of parsing long text
             generated by semantic operators.
           - DO start with baseline plans with an inexpensive model (e.g., gpt-6-luna) that have no or minimal cost/quality optimizations to understand
             the range of achievable quality/cost.
           - `plans[name]["plan"]` is populated immediately with the newly written PhysicalPipeline instance.
        3. Execute with `execute_plan(name)`:
           <no_lower_variance>
           - Runs on a reproducible sample of records (same records across all plans).
           - Appends plan-level stats to `plan_results` (cost_usd, latency_s, tokens, quality).
           </no_lower_variance>
           <lower_variance>
           - Executes the plan {n_executions} times, in parallel, on the same reproducible sample
             of records (same records across all plans).
           - Appends one row per execution to `plan_results` (`execution` = 1..{n_executions}), and
             one row per plan to `plan_results_agg` with the mean and std over the executions
             (`quality_avg`, `quality_std`, `cost_avg`, `cost_std`, `latency_wallclock_avg`,
             `latency_wallclock_std`) and `n_unstable_records`, the number of records whose
             output differed between executions.
           </lower_variance>
           <per_op_info>
           - Appends per-operator stats to `op_results` (cost_usd, latency_s, tokens, num_records per op).
           </per_op_info>
           - After execution, `plans[name]["plan"]` is updated with the executed PhysicalPipeline.
        <per_op_info>
        4. Evaluate with `plan_results.df` and `op_results.df`:
        </per_op_info>
        <no_per_op_info>
        4. Evaluate with `plan_results.df`:
        </no_per_op_info>
           - `quality`: 0–1 overall plan quality.
           - `quality_counts`: the breakdown behind `quality` (e.g., TP/FP/FN counts, or per-part scores); see the
             Plan Quality Metric section for what each entry means.
           <lower_variance>
           - Compare plans on `plan_results_agg.df`; use `plan_results.df` to see how the
             individual executions differ.
           </lower_variance>
           <per_op_info>
           - Use `get_op_samples(plan_name, op_name)` — one operator per call — to inspect
             input/output pairs.
           </per_op_info>
        <per_op_info>
        5. Based on `plan_results.df` and `op_results.df`, write ONE new plan and execute it,
        </per_op_info>
        <no_per_op_info>
        5. Based on `plan_results.df`, write ONE new plan and execute it,
        </no_per_op_info>
           then repeat from step 2. Each new plan should embody a NEW optimization idea
           or a COMBINATION of ideas that worked. Make sure to write baseline plans and explore different
           optimization strategies. Levers for lowering cost and latency include:
           swapping to a cheaper/faster model, narrowing `depends_on` to fewer columns, reducing the input length a
           semantic op reads (e.g., truncation or regex windows in a `map`, or BM25 or embedding retrieval with
           rag_map/rag_filter; which approach works best depends on the query), reordering to push selective filters earlier, removing images,
           or changing the logical structure. Levers for increasing quality include: more targeted context
           (e.g., regex windows around the relevant section), being less aggressive with pre-filtering or
           truncation, changing logical structure (e.g. condensing or separating operators, adding cheap
           ensemble/verification operators), or swapping to a more capable model/model family.
           - Don't just hunt for cost cuts that hold quality steady — also spend some plans actively
             trying to raise quality, then weigh whether the resulting cost/latency is worth it.
           - For high-quality plans, make sure to thoroughly explore cost-cutting techniques (e.g., reducing
             context length, model/model family selection) while maintaining quality.
           - Do NOT overfit by fine-tuning a single knob (e.g. the exact truncation length):
             we run on a small subsample and micro-tuning is inefficient and prone to overfitting.
           - Do NOT chase one or two records: spending excessive time and cost on optimizations that only effect one or two records
            may be wasteful. Make changes that may generalize.
           - To prevent falling in a local minimum, make sure to also explore a wider range of the
            optimization space: try different models/model families and different logical structures.
           - Stop and give your final answer when the gains over your current best plan are
             marginal, or you run low on steps.
           - Do not stop while quality is low and there remain optimizations to be explored
             (e.g., logical plan improvements).
        <lower_variance>

        ## Execution variance
        The same plan can score differently each time it is executed, so every plan is executed
        {n_executions} times.
        - Judge plans by `quality_avg`, and weigh the gap between two plans' averages against
          their `quality_std`: a gap is meaningful only if it is large relative to the std.
        - Lower variance is part of the goal. When `quality_avg` and cost are similar, prefer the
          plan with the lower `quality_std`; when that is similar too, prefer the simpler plan.
          Choose your final plan the same way.
        - Start simple. A simple plan is often already stable: measure it and tune its settings
          (wording, model, context) before adding operators. Keep an added operator (a verifier, a
          pre-filter, an ensemble) only if it beats the plan without it by more than the noise.
        - A small `n_unstable_records` means a few borderline records drive the variance:
          compare an operator's samples across executions with `get_op_samples(...,
          execution=k)` and make the wording decide them.
        - Ways to reduce variance, simplest first: state the condition or column description more
          precisely (define the borderline cases, give a short example of what counts and what
          does not), use a stronger model or another model family, or, if those fall short,
          ensemble (use several independent LLM judgments, possibly with different models/wording)
          or per-row verifiers (one call per input row that checks the operator's output against
          that row). Each judgment can also return a short reason column: an aggregator that reads
          the reasons can weigh the judgments, not just count them.
            # Sem_map Example. each judgment adds answer + reason columns; one final sem_map reads only those
            p.sem_map(cols=[{"name": "ans_1", ...}, {"name": "why_1", "type": str, ...}], model=...)  # likewise ans_2/why_2
            p.sem_map(cols=[{"name": "ans", ...}], model=..., depends_on=["ans_1", "why_1", "ans_2", "why_2"])

            # Sem_filter Example. sem_filters iteratively drop rows, so vote with bool sem_map columns instead
            p.sem_map(cols=[{"name": "vote_1", "type": bool, ...}, {"name": "why_1", "type": str, ...}], model=...)  # likewise vote_2/why_2
            p.filter(lambda r: bool(r["vote_1"]) or bool(r["vote_2"]))             # both no: dropped
            p.sem_filter("...", model=..., depends_on=[..., "why_1", "why_2"],    # decides only the splits
                         skip_if=lambda r: bool(r["vote_1"]) and bool(r["vote_2"]))  # both yes: kept

            # Sem_agg Example. sem_agg reasons across rows; keep_inputs=True keeps every input row next to the
            # aggregate, so a per-row sem_map can check each item of the aggregate against that row's content
            p.sem_agg(cols=[{"name": "items", "type": list[str], ...}], agg="...", model=...,
                      depends_on=["idx", "document"], keep_inputs=True)         # every input row + the list of items
            p.map(lambda r: {"numbered": number_items(r["items"])},
                  cols=[{"name": "numbered", "type": str, ...}])                 # "1. ..." per line, so rows can refer to items
            p.sem_map(cols=[{"name": "item_ids", "type": list[int],
                             "description": "numbers of the items this row supports; [] if none"}],
                      model=..., depends_on=["document", "numbered"])            # per row: which items it supports
            p.groupby(["items"], ["list", "list"], ["idx", "item_ids"])         # one row: the items, every row's idx and item_ids
            p.map(lambda r: {"support": keys_by_items(r["list(idx)"], r["list(item_ids)"])},
                  cols=[{"name": "support", "type": dict, ...}])                 # free: {item number: [idx, ...]}; build the output from items + support in code
          An ensemble multiplies that operator's cost; weigh it like any other cost.
        </lower_variance>
        """)

    final_answer_doc = textwrap.dedent("""\
        Emit a JSON object summarizing the best plan:
          {
            "best_plan": {
              "name": "...",
              "rationale": "why this plan wins (cost/quality trade-off)"
            }
          }
        Use plain JSON literals only (no python expressions, no trailing commas).""")

    def __init__(
        self,
        llm: LLMClient,
        *,
        results_prefix: str | pathlib.Path | None = None,
        agent_dir: str = "no_name",
        use_case: str = "use_case",
        max_steps: int = 40,
        max_recover_retries: int = 1,
        context_budget_chars: int = 200_000,
        authorized_imports: list[str] | None = None,
        verbose: bool = True,
        per_operator_info: bool = True,
        use_checker: bool = True,
        checker_model: str | None = None,
        checker_reasoning_effort: str | None = "high",
        checker_every: int = 3,
        max_checker_vetoes: int = 2,
        cost_aware_opt: bool = False,
        lower_variance: bool = False,
        executions_per_plan: int = 3,
        image_describer_model: str = IMAGE_DESCRIBER_MODEL,
    ) -> None:
        self.llm = llm
        self.image_describer_model = image_describer_model
        self.agent_dir = agent_dir
        self.use_case = use_case
        self.results_prefix = pathlib.Path(results_prefix)
        # False hides per-operator stats and samples from the agent.
        self.per_operator_info = per_operator_info
        # Lower variance: run each plan `executions_per_plan` times and show the spread.
        self.lower_variance = lower_variance
        self.n_executions = executions_per_plan if lower_variance else 1
        # The checker reviews exploration every `checker_every` executions and at the final answer;
        # `max_checker_vetoes` caps how often it can send the agent back.
        self.use_checker = use_checker
        self.checker_model = checker_model
        self.checker_reasoning_effort = checker_reasoning_effort
        self.checker_every = checker_every
        self.max_checker_vetoes = max_checker_vetoes
        # Cost-aware: show spend and dataset sizes so the agent weighs one more plan's cost. Off by
        # default.
        self.cost_aware_opt = cost_aware_opt
        self.max_steps = max_steps
        self.max_recover_retries = max_recover_retries
        self.context_budget_chars = context_budget_chars
        # On top of BASE_BUILTIN_MODULES, which already grants re, math, collections, etc.
        self.authorized_imports = authorized_imports or [
            "json", "palimpzest", "pandas", "numpy"
        ]
        self.verbose = verbose
        if not verbose:
            pz_join.print = lambda *a, **k: None  # PZ's per-pair "N JOINED" line
        # Rebuilt per run(); kept on the instance so callers can read it after.
        self.messages: list[dict] = []
        self.reasoning_steps: list[str | None] = []
        self.trajectory_steps: list[dict] = []
        self._pending_images: list[dict] = []  # base64 images staged by explore_images
        # Teardown state if the search dies mid-loop; `_run_saved` makes the teardown run once.
        self._ctx: "_RunContext | None" = None
        self._run_saved: bool = False
        self._current_step: int = 0
        self._optimization_start: float = 0.0
        self.agent_cost_usd: float = 0.0
        self.opt_latency: float = 0.0
        self.execution_cost_usd: float = 0.0
        # The scorer's own LLM spend; tracked, never an optimization cost.
        self.quality_judge_search_cost_usd: float = 0.0
        self.checker_cost_usd: float = 0.0
        self.checker_checks: list[dict] = []
        self.checker_vetoes: int = 0
        # Opt cost at the end of the previous step, so each step's cost is a delta.
        self._prev_opt_cost: float = 0.0
        # Each plan's share of the search cost (see `_attribute_plan_costs`).
        self.plan_search_cost: dict[str, float] = {}
        self._prev_plan_cost_base: float = 0.0
        self._step_plans: dict = {}
        self._step_plans_before: dict = {}
        self._step_rows_before: int = 0
        self._subset_n: int = 0
        self._dataset_n: int = 0

    # -- logging -----------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _run_artifact(self, subdir: str, query_info: dict, suffix: str) -> pathlib.Path:
        """`{results_prefix}/{subdir}/Q{id}_{runcount}{suffix}`, with the directory created."""
        out_dir = self.results_prefix / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{run_key(query_info['query_id'], query_info.get('runcount'))}{suffix}"

    def _save_trajectory_df(self, query_info: dict) -> None:
        """Dump per-step reasoning and assistant responses to CSV."""
        if not self.trajectory_steps:
            return
        import pandas as pd
        out = self._run_artifact("trajectory", query_info, ".csv")
        pd.DataFrame(self.trajectory_steps).to_csv(out, index=False)
        self._log(f"[run] trajectory → {out}")

    def _merge_sub_agent_trajectory(
        self, agent: Any, label: str, step: int, consumed: int
    ) -> int:
        """Interleave a sub-agent's new trajectory rows into the main trajectory, labeled
        `"{step}[{label}]-{k}"`. Returns the updated `consumed` index."""
        if agent is None:
            return consumed
        new_rows = agent.trajectory_steps[consumed:]
        for k, row in enumerate(new_rows, 1):
            merged = dict(row)
            merged["step"] = f"{step}[{label}]-{k}"
            self.trajectory_steps.append(merged)
        return len(agent.trajectory_steps)

    def _save_exploration_checks(self, query_info: dict) -> None:
        """Write this run's exploration-checker verdicts to
        exploration_check/Q{id}_{runcount}.json."""
        if not self.checker_checks:
            return
        out = self._run_artifact("exploration_check", query_info, ".json")
        out.write_text(json.dumps(self.checker_checks, indent=2, default=str))
        self._log(f"[run] exploration checks → {out}")

    def _save_results_df(
        self, results: ResultsStore, query_info: dict, final_answer: dict | None = None,
        results_agg: ResultsStore | None = None,
    ) -> None:
        """Write the plan-level results table, plus per-plan aggregates when plans ran several
        times."""
        if not results.rows:
            return
        out = self._run_artifact("metrics", query_info, "_results.csv")
        df = results.df
        df["use_case"] = query_info["use_case"]
        df["query_id"] = query_info["query_id"]
        best_name = (final_answer or {}).get("best_plan", {}).get("name")
        df["final_selected"] = df["plan_name"] == best_name if best_name else False
        if results_agg is not None and results_agg.rows:
            agg = results_agg.df
            agg["use_case"] = query_info["use_case"]
            agg["query_id"] = query_info["query_id"]
            agg["final_selected"] = agg["plan_name"] == best_name if best_name else False
            agg_out = self._run_artifact("metrics", query_info, "_results_agg.csv")
            agg.to_csv(agg_out, index=False)
            self._log(f"[run] aggregate results table → {agg_out}")
        # re-attach the columns results.df hides from the agent; blobs go at the end
        df["quality_judge_cost"] = [r.get("quality_judge_cost", 0.0) for r in results.rows]
        for col in ["op_summary", "plan_str", "op_samples"]:
            if col not in df.columns:
                df[col] = [r.get(col) for r in results.rows]
        df = df[[col for col in df.columns if col not in ["plan_str", "op_samples"]] + ["plan_str", "op_samples"]]
        df.to_csv(out, index=False)
        self._log(f"[run] results table → {out}")

    # -- prompt assembly ---------------------------------------------------
    def _system_prompt(self, tools: list[Tool], eval_metric: str | None = None) -> str:
        return _lower_variance_text(_per_op_info_text(_SYSTEM_TEMPLATE.format(
            briefing=self.briefing,
            quality_metric=_quality_metric_section(eval_metric),
            tools_doc="\n\n".join(t.doc for t in tools),
            physical_sem_ops="\n".join(f"- {d}" for d in _PHYSICAL_SEMANTIC_OPERATORS.values()),
            physical_nonsem_ops="\n".join(f"- {d}" for d in _PHYSICAL_NONSEMANTIC_OPERATORS.values()),
            available_models=_AVAILABLE_MODELS_TEXT,
            max_steps=self.max_steps,
            cost_awareness=_COST_AWARENESS if self.cost_aware_opt else "",
            final_answer_doc=self.final_answer_doc,
        ), self.per_operator_info), self.lower_variance, self.n_executions)

    def _opening_message(self, task: str, plans: dict, results: ResultsStore) -> str:
        plan_lines = []
        for name, entry in plans.items():
            plan = entry["plan"]
            desc = entry.get("description", "")
            ops = iter_operators(plan)
            op_str = "("+ ",".join(get_op_type(o) for o in ops) +")"
            label = f" — {desc}" if desc else ""
            plan_lines.append(f"  - {name}: [{op_str}]{label}")
        if plan_lines:
            plans_section = "Available plans (`plans` dict):\n" + "\n".join(plan_lines)
        else:
            plans_section = "No plans yet — use write_plan to create the first one."
        summary = results.summary()
        if not self.per_operator_info:
            del summary["by_op_type"]
        return (
            f"{task}\n\n"
            f"{plans_section}\n\n"
            f"Observed-results store summary:\n"
            f"{json.dumps(summary, indent=2)}\n\n"
            f"Begin. Output exactly ONE ```python``` block for your first step — "
            f"a single tool call (e.g. list_files()). Do not write multiple blocks, "
            f"plan ahead in prose, or produce a final answer yet."
        )

    def _trim(self, messages: list[dict]) -> list[dict]:
        budget = self.context_budget_chars
        total = sum(len(m["content"]) for m in messages)
        if total <= budget:
            return messages
        head = [messages[0], {"role": "user", "content": "...(earlier steps truncated)..."}]
        remaining = budget - sum(len(m["content"]) for m in head)
        tail: list[dict] = []
        for m in reversed(messages[1:]):
            if remaining - len(m["content"]) < 0:
                break
            tail.append(m)
            remaining -= len(m["content"])
        dropped = len(messages) - 1 - len(tail)  # originals dropped (excludes kept task message)
        print(
            f"[warning] context budget exceeded ({total:,} > {budget:,} chars); "
            f"trimmed {dropped} older message(s) from the middle of the trajectory "
            f"(task + {len(tail)} most-recent messages kept)."
        )
        return head + tail[::-1]

    # -- setup / teardown --------------------------------------------------
    def _setup_run(
        self,
        task: str,
        plans: dict,
        plan_results: ResultsStore,
        op_results: ResultsStore,
        query_info: dict,
    ) -> _RunContext:
        """Set up the run's evaluator, sandbox, tools, checker and system prompt."""
        patch_litellm_routing()

        from raptor.local_python_executor import LocalPythonExecutor

        plan_codes: dict = {}  # populated by WritePlanTool; shared with ExecutePlanTool
        data_dir = query_info["data_dir"]
        # Images live at <data_dir>/<image_subdir>/<id_col>.jpg.
        id_col = query_info.get("id_col", "idx")
        image_subdir = query_info.get("image_subdir", "images")

        quality_evaluator = None
        quality_evaluator_cls = query_info.get("quality_evaluator_cls")
        if quality_evaluator_cls is not None:
            # Fatal: without an evaluator every plan scores NaN and the run produces no quality.
            try:
                quality_evaluator = quality_evaluator_cls(
                    query_id=query_info["query_id"],
                    use_case=query_info["use_case"],
                    # None for benchmarks without a scale factor.
                    scale_factor=query_info.get("scale_factor"),
                    subset_path=query_info["subset_path"],
                    # The search scores against the oracle's labels when there are some.
                    ground_truth_path=query_info.get("subset_gt_path") or query_info["gt_path"],
                )
            except Exception as e:
                raise RuntimeError(
                    f"{quality_evaluator_cls.__module__}.{quality_evaluator_cls.__name__} could "
                    f"not be constructed for query {query_info['query_id']}: "
                    f"{type(e).__name__}: {e}"
                ) from e
            # The search's plans run over the subset; the full-dataset runs reset this.
            set_prompt_fill(quality_evaluator.prompt_fill_values(query_info["subset_path"]))

        import pandas as pd
        from raptor.physical_pipeline import PhysicalPipeline, keys_by_items, number_items, row_id_str
        try:
            import palimpzest as pz
        except ImportError as exc:
            raise ImportError("palimpzest is required to build plans") from exc

        def load_data(filename: str) -> pd.DataFrame:
            return pd.read_csv(os.path.join(data_dir, filename))

        def add_image_data(pipeline: PhysicalPipeline, col_name: str = "image_file_path"):
            # `col_name` must be new: reusing a column name makes PZ's convert fail on every row.
            pipeline.map(
                udf=lambda row: {col_name: os.path.join(data_dir, image_subdir, row_id_str(row[id_col]) + ".jpg")},
                cols=[{"name": col_name, "type": pz.ImageFilepath, "description": ""}],
            )
            return pipeline

        source_csv = os.path.basename(query_info["dataset_path"])

        def explore_data(filename: str, subset: bool = False) -> pd.DataFrame:
            # Full-table reader for the agent's own exploration; plan code cannot call it.
            if subset:
                if filename != source_csv:
                    raise ValueError(f"The optimization subset is sampled from {source_csv!r} only.")
                return load_subset(query_info["subset_path"], pd.read_csv(os.path.join(data_dir, filename)))
            return pd.read_csv(os.path.join(data_dir, filename))

        # Main-loop sandbox: inspection stores, operator introspection and explore_data, no
        # plan-building helpers.
        variables = {
            "explore_data": explore_data,
            "plans": plans,
            "plan_codes": plan_codes,
            "plan_results": plan_results,
            "iter_operators": iter_operators,
            "get_op_type": get_op_type,
        }
        if self.per_operator_info:
            variables["op_results"] = op_results
        # One row per execute_plan call; shown only in lower-variance runs.
        plan_results_agg = ResultsStore([])
        if self.lower_variance:
            variables["plan_results_agg"] = plan_results_agg

        # Tools for plan code to build a PhysicalPipeline.
        plan_variables = {
            "load_data": load_data,
            "add_image_data": add_image_data,
            "PhysicalPipeline": PhysicalPipeline,
            "pz": pz,
            "re": re,
            "number_items": number_items,
            "keys_by_items": keys_by_items,
        }

        # Images staged by explore_images; the loop describes them as text, never forwards pixels.
        self._pending_images: list[dict] = []
        # A separate cheap vision model, so image exploration stays cheap.
        self._image_describer = RoutedClient(self.image_describer_model, reasoning_effort="low")

        base_tools = [
            ListFilesTool(data_dir),
            ExploreSchemaT(data_dir),
            ExploreSampleTool(data_dir),
            ExploreImagesTool(
                data_dir, self._pending_images,
                subdir=image_subdir, id_col=id_col,
            ),
            *([GetOpSamplesTool(plan_results)] if self.per_operator_info else []),
            ExecutePlanTool(
                plan_codes=plan_codes,
                plans=plans,
                plan_results=plan_results,
                op_results=op_results,
                use_case=query_info["use_case"],
                query_id=query_info["query_id"],
                data_dir=data_dir,
                agent_dir=self.agent_dir,
                quality_evaluator=quality_evaluator,
                scale_factor=query_info.get("scale_factor"),
                results_prefix=self.results_prefix,
                runcount=query_info.get("runcount"),
                eval_metric=query_info.get("eval_metric"),
                subset_path=query_info.get("subset_path"),
                per_operator_info=self.per_operator_info,
                n_executions=self.n_executions,
                plan_results_agg=plan_results_agg,
                # Repeats run on fresh pipelines rebuilt from the plan's code.
                rebuild_pipeline=lambda name: self._fresh_pipeline(name, plan_codes),
                id_col=id_col,
            ),
        ]

        # Main-loop sandbox: the agent's step-by-step python blocks run here.
        executor = LocalPythonExecutor(additional_authorized_imports=self.authorized_imports)
        executor.send_variables(variables)

        # Separate minimal sandbox for plan construction, so plans cannot read results or the
        # dataset directly.
        plan_executor = LocalPythonExecutor(additional_authorized_imports=self.authorized_imports)
        plan_executor.send_variables(plan_variables)
        # Builtins only (float, int, len, ...) and no agent tools, so UDFs can type-cast.
        plan_executor.send_tools({})
        write_plan_tool = WritePlanTool(plan_codes, plans=plans, executor=plan_executor)
        # Used to rebuild a fresh pipeline for each final run.
        self._plan_executor = plan_executor
        # The final evaluation scores through this same object as the search.
        self._quality_evaluator = quality_evaluator

        # The checker reviews the search (what was tried), not individual plans.
        checker: ExplorationCheckerAgent | None = None
        if self.use_checker:
            checker_model = self.checker_model or getattr(self.llm, "model", None)
            if not checker_model:
                raise ValueError(
                    "use_checker=True requires a checker LLM model id: pass checker_model=... to "
                    "RAPTOR, or use an RoutedClient main llm exposing `.model`."
                )
            checker = ExplorationCheckerAgent(
                RoutedClient(checker_model, reasoning_effort=self.checker_reasoning_effort,
                             reasoning_summary=True),
                plans=plans,
                plan_results=plan_results,
                task=task,
                eval_metric=query_info.get("eval_metric"),
                verbose=self.verbose,
                cost_aware=self.cost_aware_opt,
                lower_variance=self.lower_variance,
                n_executions=self.n_executions,
                plan_results_agg=plan_results_agg,
            )

        tools = base_tools + [write_plan_tool]
        executor.send_tools({t.name: t for t in tools})

        system = self._system_prompt(tools, eval_metric=query_info.get("eval_metric"))
        opening = self._opening_message(task, plans, plan_results)
        self.messages = [{"role": "user", "content": opening}]
        self.reasoning_steps = []
        self.trajectory_steps = []
        self._run_saved = False
        self._current_step = 0
        self.agent_cost_usd = 0.0
        self.opt_latency = 0.0
        self.execution_cost_usd = 0.0
        self.quality_judge_search_cost_usd = 0.0
        self.checker_cost_usd = 0.0
        self.checker_checks = []
        self.checker_vetoes = 0
        self._prev_opt_cost = 0.0
        self.plan_search_cost = {}
        self._prev_plan_cost_base = 0.0
        self._step_plans, self._step_plans_before, self._step_rows_before = {}, {}, 0
        # Row counts, not line counts (CUAD text has newlines); scales costs in the budget footer.
        self._subset_n = len(pd.read_csv(query_info["subset_path"]))
        self._dataset_n = len(pd.read_csv(query_info["dataset_path"]))
        self._log(f"\n=== system prompt ({len(system)} chars) ===\n{system}\n")
        self._log(f"=== task ===\n{opening}\n")

        self._ctx = _RunContext(
            executor=executor, system=system, checker=checker,
            quality_evaluator=quality_evaluator, plan_codes=plan_codes,
            plan_results_agg=plan_results_agg,
        )
        return self._ctx

    def _account_costs(
        self,
        plan_results: ResultsStore,
        quality_evaluator: Any,
        checker: "ExplorationCheckerAgent | None" = None,
    ) -> None:
        """Roll up the per-run cost totals (subset execution, checker) onto the instance."""
        self.execution_cost_usd = sum(float(r.get("cost_usd", 0.0) or 0.0) for r in plan_results.rows)
        if checker is not None:
            self.checker_cost_usd = checker.cost_usd
            self.checker_checks = list(checker.checks)

    def _run_config(self) -> dict:
        """Each LLM actor's model, settings and spend, saved in the final answer and
        final_eval.json."""
        return {
            "core_agent": {
                "model": getattr(self.llm, "model", None),
                "reasoning_effort": getattr(self.llm, "reasoning_effort", None),
                "cost_aware_opt": self.cost_aware_opt,
                "per_operator_info": self.per_operator_info,
                "lower_variance": self.lower_variance,
                "executions_per_plan": self.n_executions,
                "model_catalog": _MODEL_CATALOG_FILE,
                "cost": round(self.agent_cost_usd, 6),
            },
            "optimization_checker": {
                "use_checker": self.use_checker,
                "model": self.checker_model or getattr(self.llm, "model", None),
                "reasoning_effort": self.checker_reasoning_effort,
                "check_every": self.checker_every,
                "cost": round(self.checker_cost_usd, 6),
                "n_checks": len(self.checker_checks),
                "n_vetoes": self.checker_vetoes,
            },
        }

    def _quality_judge_entry(self) -> dict:
        """The quality judge's model and spend on the search's plans; not part of `_total_opt_cost`.
        Empty without a judge."""
        judge = getattr(getattr(self, "_quality_evaluator", None), "quality_judge", None)
        if judge is None:
            return {}
        return {"quality_judge": {
            "model": getattr(judge, "model", None),
            "reasoning_effort": getattr(judge, "reasoning_effort", None),
            "search_cost": round(self.quality_judge_search_cost_usd, 6),
        }}

    def _total_opt_cost(self) -> float:
        """Search cost: agent and checker LLM spend plus subset executions (excludes final
        full-dataset runs)."""
        return round(
            self.agent_cost_usd
            + self.checker_cost_usd
            + self.execution_cost_usd,
            6,
        )

    def _cost_snapshot(
        self, ctx: "_RunContext", plan_results: ResultsStore, *, commit: bool = True
    ) -> dict:
        """Spend so far and the cost of the step just finished; `commit=False` reads without closing
        the step."""
        self._account_costs(plan_results, ctx.quality_evaluator, ctx.checker)
        self._attribute_plan_costs(plan_results)
        total = self._total_opt_cost()
        step_cost = total - self._prev_opt_cost
        if commit:
            self._prev_opt_cost = total
            # Recorded even when not cost-aware, so both arms compare step by step.
            self.trajectory_steps[-1]["step_cost_usd"] = round(step_cost, 6)
            self.trajectory_steps[-1]["total_opt_cost_usd"] = total
        return {
            "total_usd": total, "step_usd": step_cost,
            "subset_n": self._subset_n, "dataset_n": self._dataset_n,
            "plan_search_cost": dict(self.plan_search_cost),
        }

    def _start_step_attribution(self, plans: dict, plan_results: ResultsStore) -> None:
        """Snapshot plan and execution counts at step start, for `_attribute_plan_costs`."""
        self._step_plans = plans
        self._step_plans_before = dict(plans)
        self._step_rows_before = len(plan_results.rows)

    def _attribute_plan_costs(self, plan_results: ResultsStore) -> None:
        """Split the core agent and subset-execution spend since the last call evenly over the plans
        this step wrote or executed. Checker spend is never billed to a plan."""
        base = self.agent_cost_usd + self.execution_cost_usd
        delta = base - self._prev_plan_cost_base
        self._prev_plan_cost_base = base
        touched = {n for n, e in self._step_plans.items() if self._step_plans_before.get(n) is not e}
        touched |= {
            r["plan_name"] for r in plan_results.rows[self._step_rows_before:] if r.get("plan_name")
        }
        for name in touched:
            self.plan_search_cost[name] = self.plan_search_cost.get(name, 0.0) + delta / len(touched)

    def _cost_footer(self, budget: dict) -> str:
        """The budget line appended to each observation in a cost-aware run."""
        if not self.cost_aware_opt:
            return ""
        return (
            f"[optimization budget] this step: ${budget['step_usd']:.4f} | "
            f"total search spend so far: ${budget['total_usd']:.4f} (sunk) | "
            f"optimization subset: {budget['subset_n']} records | "
            f"full dataset: {budget['dataset_n']} records"
        )

    def _observe(self, obs: str, log_prefix: str = "") -> None:
        """Pass one observation to the agent and record it in the trajectory and log."""
        self.messages.append({"role": "user", "content": obs})
        self.trajectory_steps[-1]["observation"] = obs
        marker = f"Observation (step {self._current_step}):"
        shown = obs[len(marker):].lstrip() if obs.startswith(marker) else obs
        self._log(
            run_log.header("observation", f"step {self._current_step}") + f"{log_prefix}{shown}"
        )

    def _budget_turn(self, ctx: "_RunContext", plan_results: ResultsStore) -> None:
        """Close the step with the budget line, after the checker runs, so its spend is billed to
        this step."""
        budget = self._cost_snapshot(ctx, plan_results)
        footer = self._cost_footer(budget)
        if not footer:
            return
        self.messages.append({"role": "user", "content": footer})
        self.trajectory_steps[-1]["observation"] = (
            (self.trajectory_steps[-1]["observation"] or "") + "\n\n" + footer
        )
        self._log(footer)

    # -- main loop ---------------------------------------------------------
    def run(
        self,
        task: str,
        plans: dict,
        plan_results: ResultsStore,
        op_results: ResultsStore,
        *,
        query_info: dict | None = None,
        subset_path: str | pathlib.Path | None = None,
        sampler: DataSampler | None = None,
        oracle: OracleLabel | None = None,
    ) -> Any:
        """Search for the best plan and return the final answer. Pass `subset_path` or `sampler`,
        not both; `oracle` replaces the subset ground truth during the search."""
        query_info = query_info if query_info is not None else {}
        query_info = {
            **query_info,
            "subset_path": str(self._resolve_subset(task, query_info, subset_path, sampler)),
        }
        if oracle is not None:
            query_info["subset_gt_path"] = str(self._oracle_ground_truth(oracle, query_info))
        try:
            return self._run_search(
                task, plans, plan_results, op_results, query_info=query_info
            )
        except Exception as exc:
            run_log.log_error("fatal", f"{type(exc).__name__}: {exc}", exc=exc)
            self._save_unfinished_run(exc, plans, plan_results, query_info)
            raise

    def _resolve_subset(
        self, task: str, query_info: dict, subset_path: str | pathlib.Path | None,
        sampler: DataSampler | None,
    ) -> pathlib.Path:
        """The subset path as given, or the one `sampler` (default settings when None) builds
        now."""
        if subset_path is not None and sampler is not None:
            raise ValueError("RAPTOR.run takes subset_path or sampler, not both")
        if subset_path is not None:
            if not pathlib.Path(subset_path).exists():
                raise FileNotFoundError(f"No optimization subset at {subset_path}")
            return pathlib.Path(subset_path)

        import pandas as pd

        sampler = sampler or DataSampler()
        id_col = query_info.get("id_col", "idx")
        modalities = query_info.get("modalities", ["text"])
        image_dir = os.path.join(query_info["data_dir"], query_info.get("image_subdir", "images"))
        return sampler.sample(
            query_id=query_info["query_id"],
            use_case=query_info["use_case"],
            query_text=task,
            # Ids as str so they never round-trip through float.
            df=pd.read_csv(query_info["dataset_path"], dtype={id_col: str}),
            id_col=id_col,
            image_dir=image_dir if "image" in modalities else None,
            # Image-only queries have no text to score.
            text_cols=None if "text" in modalities else [],
            out_dir=self.results_prefix / "sampling",
        ).subset_path

    def _oracle_ground_truth(self, oracle: OracleLabel, query_info: dict) -> pathlib.Path:
        """The subset's ground truth from `oracle`, labeling any items it has not seen."""
        import pandas as pd

        id_col = query_info.get("id_col", "idx")
        image_dir = os.path.join(query_info["data_dir"], query_info.get("image_subdir", "images"))
        qid = str(query_info["query_id"])
        prompt_fill = {}
        query = oracle.spec.queries.get(qid)
        if query is not None and query.aggregate and query_info.get("quality_evaluator_cls"):
            # An aggregate query's placeholders take the values the plans' prompts get.
            evaluator = query_info["quality_evaluator_cls"](
                query_id=query_info["query_id"], use_case=query_info["use_case"],
                scale_factor=query_info.get("scale_factor"), subset_path=query_info["subset_path"])
            prompt_fill[qid] = evaluator.prompt_fill_values(query_info["subset_path"])
        run = oracle.label(
            {qid: query_info["subset_path"]},
            pd.read_csv(query_info["dataset_path"], dtype={id_col: str}),
            id_col=id_col,
            image_dir=image_dir if "image" in query_info.get("modalities", ["text"]) else None,
            prompt_fill=prompt_fill,
        )
        return run.ground_truth[qid]

    def _save_unfinished_run(
        self, exc: Exception, plans: dict, plan_results: ResultsStore, query_info: dict
    ) -> None:
        """Save a search that failed partway. Never raises."""
        ctx = self._ctx
        if ctx is None or self._run_saved:
            return
        try:
            if not self.opt_latency:
                self.opt_latency = time.time() - self._optimization_start
            self._finish_run(
                {"error": f"{type(exc).__name__}: {exc}"},
                ctx, plans, plan_results, query_info, self._current_step,
            )
            self._log(f"[run] search failed at step {self._current_step}; partial results saved")
        except Exception as save_error:
            print(f"[run] could not save the unfinished run: {type(save_error).__name__}: {save_error}")
            run_log.log_error(
                "teardown", f"{type(save_error).__name__}: {save_error}", exc=save_error
            )

    def _run_search(
        self,
        task: str,
        plans: dict,
        plan_results: ResultsStore,
        op_results: ResultsStore,
        *,
        query_info: dict,
    ) -> Any:
        """The step loop; `_setup_run` does the wiring."""
        # Opened before setup so setup failures are logged; also sets the elapsed-time origin.
        optimization_start = run_log.start_run(
            self._run_artifact("error_logs", query_info, ".txt"),
            f"Q{query_info.get('query_id')} rc={query_info.get('runcount')} "
            f"{self.use_case} {self.agent_dir}",
        )
        self._optimization_start = optimization_start
        # Cleared before setup, so a failed setup never saves a previous run's context.
        self._ctx, self._run_saved, self._current_step = None, False, 0

        ctx = self._setup_run(task, plans, plan_results, op_results, query_info)
        executor, system, checker = ctx.executor, ctx.system, ctx.checker

        checker_consumed = 0  # exploration-checker trajectory rows already merged into the main one
        # One entry per execute_plan call, not per repeated execution.
        plan_calls = ctx.plan_results_agg if self.lower_variance else plan_results
        checked_plan_rows = len(plan_calls.rows)  # plans executed as of the last exploration check
        step = 0
        while step < self.max_steps:
            step += 1
            self._current_step = step
            run_log.set_step(step)
            self._start_step_attribution(plans, plan_results)
            try:
                raw = self._llm_step(system)
            except Exception as e:  # LLM transport failure
                self._log(f"[step {step}] LLM error: {e}")
                run_log.log_error("llm", f"{type(e).__name__}: {e}", exc=e)
                raise
            raw, n_cut = _first_block_only(raw)
            self.messages.append({"role": "assistant", "content": raw})
            reasoning = self.reasoning_steps[-1]
            self.trajectory_steps.append(
                {"step": step, "reasoning": reasoning, "assistant": raw, "observation": None}
            )
            if reasoning:
                self._log(run_log.header("reasoning", f"step {step}") + f"{reasoning}\n")
            self._log(run_log.header("assistant", f"step {step}") + f"{raw}\n"
                      + (f"[{n_cut} additional characters beyond first code block removed]\n" if n_cut else ""))

            # parse (with a couple of format-error retries)
            try:
                parsed = self._parse_with_retries(system, raw)
            except ParseError as e:
                run_log.log_error("parse", e.detail, content=e.raw)
                obs = self._clip_observation(f"Observation (step {step}): {e.detail}")
                self._observe(obs, "[parse error] ")
                self._budget_turn(ctx, plan_results)
                continue

            if parsed.code is None:  # final answer
                # Let the checker review first; it may send the agent back while steps remain, at
                # most
                # `max_checker_vetoes` times.
                steps_left = self.max_steps - step
                if (
                    checker is not None
                    and self.checker_vetoes < self.max_checker_vetoes
                    and steps_left >= 3
                ):
                    best = parsed.result.get("best_plan") if isinstance(parsed.result, dict) else None
                    check = checker.check(
                        reason="final-answer",
                        final_plan=best.get("name") if isinstance(best, dict) else None,
                        budget=self._cost_snapshot(ctx, plan_results, commit=False)
                        if self.cost_aware_opt else None,
                    )
                    self.checker_checks = list(checker.checks)
                    if check.underexplored:
                        self.checker_vetoes += 1
                        veto = (
                            "Hold off on finalizing — a review of the optimizations you have "
                            f"explored so far found gaps:\n\n{check.suggestion}\n\n"
                            "Write and execute at least one more plan addressing this, then "
                            f"re-emit your final answer. ({steps_left} steps remain.)"
                        )
                        self.messages.append({"role": "user", "content": veto})
                        self.trajectory_steps[-1]["observation"] = (
                            f"[final answer withheld — exploration check {self.checker_vetoes}/"
                            f"{self.max_checker_vetoes}]\n{veto}"
                        )
                        self._log(veto)
                        # A vetoed step also closes with the budget line.
                        self._budget_turn(ctx, plan_results)
                        # Merge after this step's row is written, or the checker's rows take the
                        # [-1] slot.
                        checker_consumed = self._merge_sub_agent_trajectory(
                            checker, "exploration_checker", step, checker_consumed
                        )
                        continue

                self.opt_latency = time.time()-optimization_start
                self._cost_snapshot(ctx, plan_results)  # close the step for the record
                self._log(f"[final answer] {parsed.result}")
                self.trajectory_steps[-1]["observation"] = f"[final answer] {parsed.result}"
                return self._finish_run(
                    parsed.result, ctx, plans, plan_results, query_info, step,
                    checker_consumed=checker_consumed,
                )

            # execute the python tool-call block
            try:
                out = executor(parsed.code)
            except Exception as e:
                # The agent sees a clipped observation; the log keeps it whole, with traceback and
                # code.
                run_log.log_error(
                    "exec", f"{type(e).__name__}: {e}", content=parsed.code, exc=e
                )
                obs = self._clip_observation(
                    f"Observation (step {step}): exec failed — {type(e).__name__}: {e}"
                )
                self._observe(obs)
                self._budget_turn(ctx, plan_results)
                continue

            obs = self._format_observation(step, out)
            if self._pending_images:
                # Describe staged images as text in this step's observation.
                shown_ids = [img["id"] for img in self._pending_images]
                description = self._describe_images(self._pending_images)
                self._pending_images.clear()
                obs = f"{obs}\n\nImage descriptions (auto-generated) for ids {shown_ids}:\n{description}"
            self._observe(obs)

            # Every `checker_every` executions (not steps), run the checker and pass any gap back.
            if checker is not None and len(plan_calls.rows) - checked_plan_rows >= self.checker_every:
                checked_plan_rows = len(plan_calls.rows)
                check = checker.check(
                    reason="periodic",
                    budget=self._cost_snapshot(ctx, plan_results, commit=False)
                    if self.cost_aware_opt else None,
                )
                self.checker_checks = list(checker.checks)
                if check.underexplored:
                    check_obs = (
                        "[review of the optimizations explored so far]\n"
                        f"{check.suggestion}"
                    )
                    self.messages.append({"role": "user", "content": check_obs})
                    self.trajectory_steps[-1]["observation"] = (
                        (self.trajectory_steps[-1]["observation"] or "") + "\n\n" + check_obs
                    )
                    self._log(check_obs)

            # Close the step after the checker, which this step triggered and paid for.
            self._budget_turn(ctx, plan_results)

            # Merge this step's checker rows into the trajectory.
            checker_consumed = self._merge_sub_agent_trajectory(
                checker, "exploration_checker", step, checker_consumed
            )

        # Out of steps: one forced final turn, without the checker (no steps left to act on it).
        result = self._terminal_turn(system)
        self.opt_latency = time.time() - optimization_start
        return self._finish_run(
            result, ctx, plans, plan_results, query_info, step,
            checker_consumed=checker_consumed,
        )

    def _finish_run(
        self,
        result: Any,
        ctx: _RunContext,
        plans: dict,
        plan_results: ResultsStore,
        query_info: dict,
        step: int,
        *,
        checker_consumed: int = 0,
    ) -> Any:
        """Calculate total costs, annotate the final answer, and save the run, whether it finished
        or ran out of steps."""
        self._run_saved = True
        self._account_costs(plan_results, ctx.quality_evaluator, ctx.checker)
        self.quality_judge_search_cost_usd = float(
            getattr(ctx.quality_evaluator, "quality_judge_cost_usd", 0.0) or 0.0)
        if getattr(ctx.quality_evaluator, "quality_judge", None) is not None:
            self._log(f"[quality judge] search total ${self.quality_judge_search_cost_usd:.4f} "
                      "(scoring spend, not part of the optimization cost)")
        print(
            f"\n=== search done: opt cost ${self._total_opt_cost():.4f} | "
            f"opt latency {self.opt_latency:.1f} s | {len(ctx.plan_codes)} plans written ===\n"
        )
        if isinstance(result, dict):
            result["plan_codes"] = ctx.plan_codes
            result["plan_descriptions"] = {name: entry.get("description", "") for name, entry in plans.items()}
            result["plan_optimizations"] = {name: entry.get("optimizations") for name, entry in plans.items()}
            # Model settings and spend for every actor, including the core agent's own.
            result.update(self._run_config())
        self._save_results_df(
            plan_results, query_info, final_answer=result, results_agg=ctx.plan_results_agg
        )
        self._merge_sub_agent_trajectory(ctx.checker, "exploration_checker", step, checker_consumed)
        self._save_trajectory_df(query_info)
        self._save_exploration_checks(query_info)
        self._run_final_evaluation(result, plans, query_info, ctx.plan_codes, plan_results)
        return result

    # -- helpers -----------------------------------------------------------
    def _describe_images(self, images: list[dict]) -> str:
        """Describe the staged images with the cheap vision model; billed to agent cost."""
        content: list[dict] = [{
            "type": "text",
            "text": f"Describe each of these {len(images)} image(s), one short line each, prefixed with its id:",
        }]
        for img in images:
            content.append({"type": "text", "text": f"id {img['id']}:"})
            content.append({"type": "image_url", "image_url": {"url": img["url"]}})
        question = next((img.get("question") for img in images if img.get("question")), None)
        system = image_describe_system(question)
        try:
            result = self._image_describer.generate(system, [{"role": "user", "content": content}])
        except Exception as e:
            return f"[image description unavailable: {type(e).__name__}: {e}]"
        text, meta = result, {}
        if isinstance(result, tuple):
            text = result[0] if result else ""
            if len(result) >= 3 and isinstance(result[2], dict):
                meta = result[2]
        self.agent_cost_usd += float(meta.get("cost_usd", 0.0) or 0.0)
        return (str(text) or "").strip() or "[no description returned]"

    def _llm_step(self, system: str, extra: list[dict] | None = None) -> str:
        msgs = self._trim(self.messages)
        if extra:
            msgs = msgs + extra
        result = self.llm.generate(system, msgs)
        content = result
        reasoning = None
        meta: dict[str, Any] = {}
        if isinstance(result, tuple):
            if len(result) >= 1:
                content = result[0]
            if len(result) >= 2:
                reasoning = result[1]
            if len(result) >= 3 and isinstance(result[2], dict):
                meta = result[2]
        self.agent_cost_usd += float(meta.get("cost_usd", 0.0) or 0.0)
        self.reasoning_steps.append(reasoning)
        return content

    def _parse_with_retries(self, system: str, raw: str) -> _Step:
        attempt = 0
        text = raw
        while True:
            try:
                return _parse_step(text)
            except ParseError as e:
                if attempt >= self.max_recover_retries:
                    raise
                attempt += 1
                fix = (
                    f"Your previous reply could not be parsed: {e.detail}\n"
                    "Re-send exactly ONE ```python``` or ```json``` fenced block."
                )
                # transient repair exchange (kept in history so the model sees it)
                self.messages.append({"role": "user", "content": fix})
                text, n_cut = _first_block_only(self._llm_step(system))
                if n_cut:
                    self._log(f"[{n_cut} additional characters beyond first code block removed]")
                self.messages.append({"role": "assistant", "content": text})

    _OBS_CHAR_LIMIT = 22_000

    def _format_observation(self, step: int, out: Any) -> str:
        parts = [f"Observation (step {step}):"]
        logs = (getattr(out, "logs", "") or "").strip()
        if logs:
            parts.append(f"[stdout]\n{logs}")
        result = out.output if hasattr(out, "output") else out
        result_s = "" if result is None else str(result).strip()
        if result_s and result_s != logs and result_s not in logs:
            parts.append(f"[result]\n{result_s}")
        if len(parts) == 1:
            parts.append("[no output]")
        return self._clip_observation("\n\n".join(parts))

    def _clip_observation(self, obs: str) -> str:
        """Cap any observation, including errors, at the context budget."""
        limit = self._OBS_CHAR_LIMIT
        if len(obs) <= limit:
            return obs
        hint = (
            " Use get_op_samples(plan_name, op_name) to inspect specific input/output pairs."
            if self.per_operator_info else ""
        )
        return obs[:limit] + f"\n\n[output truncated — {len(obs) - limit} chars omitted.{hint}]"

    def _fresh_pipeline(self, plan_name: str, plan_codes: dict | None):
        """Rebuild a fresh PhysicalPipeline from a plan's code, so repeated final runs share no
        operator state. None if unavailable."""
        code = (plan_codes or {}).get(plan_name)
        executor = getattr(self, "_plan_executor", None)
        if code is None or executor is None:
            return None
        try:
            executor.send_variables({"plan_name": plan_name})
            result = executor(code)
        except Exception as e:
            self._log(f"[final_eval] could not rebuild {plan_name!r} from code: {type(e).__name__}: {e}")
            run_log.log_error(
                "final-eval-rebuild", f"{plan_name}: {type(e).__name__}: {e}", content=code, exc=e
            )
            return None
        return getattr(result, "output", None)

    def _run_final_evaluation(
        self,
        final_answer: Any,
        plans: dict,
        query_info: dict,
        plan_codes: dict | None = None,
        plan_results: "ResultsStore | None" = None,
    ) -> None:
        """Run the chosen plan on the full dataset and record its metrics."""
        query_id = query_info["query_id"]
        scale_factor = query_info.get("scale_factor")
        runcount = query_info.get("runcount")
        run_suffix = run_key(query_id, runcount)

        runs, metric_type, n_runs = {}, "unknown", 0
        best_name = final_answer.get("best_plan", {}).get("name") if isinstance(final_answer, dict) else None
        if not best_name or best_name not in plans:
            self._log(
                f"[final_eval] plan {best_name!r} not in plans — recording the search, "
                "with no full-dataset evaluation"
            )
        elif not query_info.get("run_final_eval", True):
            self._log("[final_eval] run_final_eval=False — skipping the full-dataset evaluation")
        else:
            outcome = self._full_dataset_runs(best_name, plans, query_info, plan_codes, run_suffix)
            if outcome is not None:
                runs, metric_type, n_runs = outcome

        self._write_final_eval_metrics(
            query_id=query_id, runcount=runcount, scale_factor=scale_factor,
            runs=runs, n_runs=n_runs, metric_type=metric_type,
            plan_codes=plan_codes, plan_results=plan_results,
            ground_truth_mode="oracle_subset_ground_truth" if query_info.get("subset_gt_path") else "ground_truth",
        )

    def _full_dataset_runs(
        self,
        best_name: str,
        plans: dict,
        query_info: dict,
        plan_codes: dict | None,
        run_suffix: str,
    ) -> "tuple[dict[str, dict], str, int] | None":
        """Run the chosen plan `num_final_eval_runs` times on the full dataset; None if it cannot be
        scored."""
        gt_path_str = query_info.get("gt_path")
        if not gt_path_str:
            self._log("[final_eval] no gt_path in query_info — skipping")
            return

        import pathlib

        import pandas as pd

        # The benchmark declares the ground-truth file; CUAD uses one file for all queries.
        gt_path = pathlib.Path(gt_path_str)
        if not gt_path.exists():
            self._log(f"[final_eval] ground truth not found at {gt_path} — skipping")
            return

        raw_results_dir = self.results_prefix / "raw_results"
        raw_results_dir.mkdir(parents=True, exist_ok=True)

        # Score through the same QualityEvaluator as the search, against gt_path.
        evaluator = getattr(self, "_quality_evaluator", None)
        if evaluator is None:
            self._log("[final_eval] no quality evaluator — skipping")
            return
        # Score over the full dataset's documents, so dropped documents count against the plan.
        population_path = query_info.get("dataset_path")
        # Loaded once for all final runs; file-based scorers ignore it.
        try:
            gt_df = pd.read_csv(gt_path)
        except Exception as e:
            self._log(f"[final_eval] ground-truth load failed: {type(e).__name__}: {e}")
            gt_df = None

        n_runs = max(1, int(query_info.get("num_final_eval_runs", 1) or 1))
        metric_type = "unknown"
        runs: dict[str, dict] = {}
        fill = evaluator.prompt_fill_values(population_path)
        set_prompt_fill(fill)
        dropped = [token for token in fill if token not in (plan_codes or {}).get(best_name, "")]
        if dropped:
            self._log(f"[final_eval] plan {best_name!r} no longer contains {dropped}: its prompts "
                      "state counts that do not follow the dataset it runs on")
        for final_run in range(1, n_runs + 1):
            # A fresh pipeline per run, so runs are independent.
            pipeline = self._fresh_pipeline(best_name, plan_codes)
            if pipeline is None:
                # Fallback: the stored pipeline; repeated join runs could carry over state.
                pipeline = plans[best_name]["plan"]
            self._log(f"[final_eval] running {best_name!r} on full dataset (run {final_run}/{n_runs})...")
            try:
                result_collection, op_results_full, plan_dict = pipeline.run()
            except Exception as e:
                self._log(f"[final_eval] pipeline.run() failed (run {final_run}): {type(e).__name__}: {e}")
                continue

            results_df = result_collection.to_df()
            # Replace NaN in string columns so evaluators (e.g. adjusted-rand-index) don't crash.
            str_cols = results_df.select_dtypes(include="object").columns
            results_df[str_cols] = results_df[str_cols].fillna("")
            raw_name = f"{run_suffix}_{final_run}"
            results_df.to_csv(raw_results_dir / f"{raw_name}.csv", index=False)
            self._log(f"[final_eval] raw results (run {final_run}) → {raw_results_dir / f'{raw_name}.csv'}")
            eval_df = evaluator.normalize(results_df)

            # Wall-clock time; summing per-op latencies would overcount by the parallelism.
            total_latency = plan_dict.get("latency_s", float("nan"))
            total_cost = sum(r.get("cost_usd", 0) for r in op_results_full)

            quality = float("nan")
            evaluator.last_quality_judge_cost_usd = 0.0
            evaluator.last_bullet_diff = None
            if evaluator.has_ground_truth(gt_df, gt_path):
                try:
                    quality = float(evaluator.score_plan(
                        eval_df, gt_df, gt_path, population_path
                    ))
                    metric_type = query_info.get("eval_metric", metric_type)
                except Exception as e:
                    self._log(f"[final_eval] evaluation failed (run {final_run}): {type(e).__name__}: {e}")
            else:
                self._log(f"[final_eval] no ground truth at {gt_path} — quality is N/A")

            op_errors = plan_dict.get("op_errors")
            if op_errors:
                self._log(f"[final_eval] operator errors (run {final_run}): {op_errors}")
            judge_cost = evaluator.last_quality_judge_cost_usd
            runs[f"run{final_run}"] = {
                "latency": round(total_latency, 4),
                "cost": round(total_cost, 6),
                "quality": quality,
                # the scorer's own LLM spend, not part of `cost`
                **({"quality_judge_cost": round(judge_cost, 6)} if judge_cost else {}),
                **({"bullet_diff": evaluator.last_bullet_diff}
                   if evaluator.last_bullet_diff is not None else {}),
                **({"op_errors": op_errors} if op_errors else {}),
            }
            self._log(f"[final_eval] run {final_run}/{n_runs}: quality {quality:.4f}, "
                      f"cost ${total_cost:.4f}, latency {total_latency:.1f} s")

        return runs, metric_type, n_runs

    def _write_final_eval_metrics(
        self,
        *,
        query_id: Any,
        runcount: Any,
        scale_factor: Any,
        runs: dict,
        n_runs: int,
        metric_type: str,
        plan_codes: dict | None,
        plan_results: "ResultsStore | None",
        ground_truth_mode: str,
    ) -> None:
        """Append this run's entry to metrics/final_eval.json: search-level fields, then
        full-dataset runs under run1, run2, ..."""
        metrics_path = self.results_prefix / "metrics" / "final_eval.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        entry: dict = {}
        if metrics_path.exists():
            try:
                entry = json.loads(metrics_path.read_text())
            except Exception:
                entry = {}
        plans_written = len(plan_codes) if plan_codes is not None else 0
        _executed_rows = [r.get("plan_name") for r in (plan_results.rows if plan_results is not None else []) if r.get("plan_name")]
        # Rows come in complete groups of n_executions (execute_plan appends all or none).
        plans_executed = len(_executed_rows) // self.n_executions
        unique_plans_executed = len(set(_executed_rows))
        metrics_key = run_key(query_id, runcount).removeprefix("Q")
        entry[metrics_key] = {
            "query_id": str(query_id),
            # Only benchmarks with a scale-factor axis (SemBench) record one.
            **({"scale_factor": scale_factor} if scale_factor is not None else {}),
            "metric_type": metric_type,
            # What the search scored plans against; the full-dataset runs always use ground truth.
            "ground_truth_mode": ground_truth_mode,
            # Model settings and spend, grouped by the actor that spent it.
            **self._run_config(),
            # Subset executions of candidate plans.
            "subset_execution_cost": round(self.execution_cost_usd, 6),
            "total_opt_cost": self._total_opt_cost(),
            # Search wall-clock time, excluding the full-dataset runs.
            "total_opt_latency": round(self.opt_latency, 4),
            **self._quality_judge_entry(),
            "plans_written": plans_written,
            "plans_executed": plans_executed,
            "unique_plans_executed": unique_plans_executed,
            **runs,
        }

        # Sort by query_id, then runcount (None first); non-numeric keys last.
        def _entry_sort_key(k: str) -> tuple[float, int]:
            qid_str, _, rc_str = k.partition("_")
            try:
                qid = float(int(qid_str))
            except ValueError:
                return (float("inf"), -1)
            try:
                rc = int(rc_str) if rc_str else -1
            except ValueError:
                rc = -1
            return (qid, rc)

        entry = {k: entry[k] for k in sorted(entry, key=_entry_sort_key)}
        metrics_path.write_text(json.dumps(entry, indent=2))
        detail = (
            f"({len(runs)}/{n_runs} full-dataset run(s) succeeded)" if n_runs
            else "(search only — no full-dataset run)"
        )
        self._log(f"[final_eval] metrics {detail} → {metrics_path}")

    _TERMINAL_PROMPT = (
        "You are out of steps. Do NOT call any tool — emit exactly ONE ```json``` block: "
        "either your best final answer in the required format, or "
        '{"error": "<2-4 sentence note on what you tried and what blocked you>"}.'
    )

    def _terminal_turn(self, system: str) -> Any:
        try:
            text = self._llm_step(system, extra=[{"role": "user", "content": self._TERMINAL_PROMPT}])
            parsed = _parse_step(text)
            if parsed.code is None:
                return parsed.result
        except Exception as e:
            raise StepFailed("max steps without accepted final answer", diagnostic=str(e)) from e
        raise StepFailed("max steps without accepted final answer", diagnostic=text)
