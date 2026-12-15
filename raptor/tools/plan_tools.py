"""Tools for building, storing, executing, and inspecting physical query plans."""

from __future__ import annotations

import pathlib
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from raptor import run_log
from raptor.results_store import ResultsStore, _dump_opt_debug_artifacts
from raptor.physical_pipeline.execution import MAX_OP_SAMPLES
from raptor.prompts import _quality_metric_reminder

from .base import Tool

SAMPLE_FIELD_CHARS = 1000      # per-field cap applied when a sample is STORED
DISPLAY_BUDGET = 9000          # cap on value chars per call when samples are DISPLAYED
RAG_DISPLAY_BUDGET = 20000     # the same, for rag_map/rag_filter
_RAG_OP_TYPES = ("rag_map", "rag_filter")
# Header that rag._format_ranked_chunks puts in front of every retrieved chunk.
_CHUNK_SPLIT = re.compile(r"\n\n(?=\[Chunk rank \d+/\d+, )")
_ELLIPSIS = "…"


def _cap(s: str, limit: int) -> str:
    return s if len(s) <= limit else s[:limit] + _ELLIPSIS


def _record_fields(dr: Any, limit: int = SAMPLE_FIELD_CHARS) -> dict[str, str] | None:
    """{field_name: value} for one DataRecord, values stringified and capped at `limit`; None if the
    record did not pass."""
    if dr is None:
        return None
    try:
        schema_cls = dr.schema if isinstance(dr.schema, type) else type(dr.schema)
        field_names = list(schema_cls.model_fields)
    except Exception:
        return {"<record>": _cap(str(dr), limit)}
    return {k: _cap(str(getattr(dr, k, None)), limit) for k in field_names}


def _retrieved_fields(dr: Any, contexts: dict | None) -> dict[str, list[str]] | None:
    """{field_name: [chunk, ...]} a RAG operator retrieved for this record; None if no retrieval was
    recorded, {} if no field was chunked."""
    from raptor.physical_pipeline.operators.rag import retrieval_context_key
    key = retrieval_context_key(dr)
    view = (contexts or {}).get(key) if key is not None else None
    if view is None:
        return None
    return {
        f: _CHUNK_SPLIT.split(v) for f, v in view.items() if v != getattr(dr, f, None)
    }


def _allocate(lengths: list[int], budget: int) -> list[int]:
    """Split a character budget fairly over values of these lengths."""
    alloc = [0] * len(lengths)
    remaining_budget, remaining_n = budget, len(lengths)
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        share = remaining_budget // remaining_n if remaining_n > 0 else 0
        alloc[i] = min(lengths[i], max(share, 0))
        remaining_budget -= alloc[i]
        remaining_n -= 1
    return alloc


def _unpack_op_samples(entry: Any) -> tuple[str, list]:
    """(op_type, pairs) from a stored op_samples entry, in the current or the older bare-list
    shape."""
    if isinstance(entry, dict):
        return str(entry.get("op_type") or ""), list(entry.get("samples") or [])
    return "", list(entry or [])


class GetOpSamplesTool(Tool):
    name = "get_op_samples"
    doc = f"""\
### get_op_samples(plan_name, op_name, n=3)
Retrieve sample (input, output) pairs of ONE operator of an executed plan from `plan_results`.
`op_name` is `{{plan}}_op{{idx}}_{{op_type}}` (e.g. "p1_op1_rag_map"), the same names `plan_str` and
`op_results` use. Returns at most `n` samples (at most {MAX_OP_SAMPLES} are kept per operator).
For rag_map/rag_filter, the input shows the retrieved chunks the LLM actually received (with
their rank and score) in place of the full field, and the output only the new columns.
For groupby/sem_agg, each sample is one group: the input shows its group_by values and row
count, the output shows every row it produced; with keep_inputs, each aggregation output is
shown once rather than once per input row.
<lower_variance>
Pass `execution=k` (1..{{n_executions}}) for a specific execution's samples; the default is the last one.
</lower_variance>

```python
get_op_samples("p1", "p1_op2_sem_map", n={MAX_OP_SAMPLES})   # up to {MAX_OP_SAMPLES} samples from one operator
```"""

    def __init__(self, plan_results: ResultsStore) -> None:
        self._plan_results = plan_results

    def __call__(self, plan_name: str, op_name: str, n: int = 3, execution: int | None = None) -> str:
        if not op_name or not isinstance(op_name, str):
            return "Pass ONE operator name (e.g. 'p1_op2_sem_map'): get_op_samples shows one operator per call."
        row = next(
            (r for r in reversed(self._plan_results.rows) if r.get("plan_name") == plan_name
             and (execution is None or r.get("execution") == execution)),
            None,
        )
        if row is None:
            if execution is not None:
                return f"No execution {execution} of plan {plan_name!r}."
            available = [r.get("plan_name") for r in self._plan_results.rows]
            return f"No executed plan named {plan_name!r}. Available: {available}"
        samples = row.get("op_samples", {})
        if not samples:
            return f"No op_samples recorded for plan {plan_name!r}."
        if op_name not in samples:
            return f"No operator {op_name!r} in plan {plan_name!r}. Available: {list(samples)}"

        op_type, pairs = _unpack_op_samples(samples[op_name])
        shown = pairs[:n]
        is_rag = op_type in _RAG_OP_TYPES
        budget = RAG_DISPLAY_BUDGET if is_rag else DISPLAY_BUDGET
        # Filters and joins do not rewrite fields, so show only the verdict.
        gate = "filter" if op_type.endswith("filter") else "join condition" if op_type.endswith("join") else None

        # Pass 1: lay out every line. A cell's `parts` is its value, or a retrieved field's chunks.
        rendered: list[tuple[str, str | list[dict]]] = []   # (label, str | list[cell])
        for i, pair in enumerate(shown):
            inp, out = pair.get("input"), pair.get("output")
            in_label = "input"
            if is_rag and "retrieved" in pair and isinstance(inp, dict):
                retrieved = pair["retrieved"]
                if retrieved is None:
                    in_label = "input (no retrieval recorded)"
                elif not retrieved:
                    in_label = "input (no field over chunk_size, sent in full)"
                else:
                    in_label = "input (retrieved chunks)"
                    inp = {**inp, **retrieved}
            if is_rag and isinstance(out, dict) and isinstance(pair.get("input"), dict):
                out = {k: v for k, v in out.items() if k not in pair["input"]}
            rendered.append((f"  [{i}] {in_label}: ", _cells(inp)))
            if gate is not None:
                rendered.append(("       output: ", f"passed {gate}" if out is not None else f"did not pass {gate}"))
            elif isinstance(out, list) and pair.get("input_rows_per_output"):    # keep_inputs sem_agg
                n_in = pair["input_rows_per_output"]
                rendered.append((f"       output ({len(out)} agg output rows x {n_in} input rows = {len(out) * n_in} rows):", ""))
                for j, row in enumerate(out):
                    rendered.append((f"         ({j}) ", _cells(row)))
            elif isinstance(out, list):    # barrier op: every record the group produced
                rendered.append((f"       output ({len(out)} rows):", ""))
                for j, row in enumerate(out):
                    rendered.append((f"         ({j}) ", _cells(row)))
            else:
                rendered.append(("       output: ", _cells(out)))

        # Pass 2: spend the char budget over every value (and every retrieved chunk) printed.
        parts = [(cell, j) for _, payload in rendered if isinstance(payload, list)
                 for cell in payload for j in range(len(cell["parts"]))]
        for (cell, j), alloc in zip(parts, _allocate([len(c["parts"][j]) for c, j in parts], budget)):
            cell["allocs"][j] = alloc

        lines = [
            f"[fields capped at {SAMPLE_FIELD_CHARS} chars when sampled"
            + (" (retrieved chunks are not)" if is_rag else "")
            + f", {budget} chars of values when shown]",
            f"{op_name} ({len(shown)}/{len(pairs)} samples shown):",
        ]
        for label, payload in rendered:
            lines.append(label + (payload if isinstance(payload, str) else _render_cells(payload)))
        return "\n".join(lines)


def _cells(fields: Any) -> str | list[dict]:
    if fields is None:
        return "∅"
    if not isinstance(fields, dict):    # legacy flat-string sample
        return str(fields)
    cells = []
    for k, v in fields.items():
        parts = v if isinstance(v, list) else [v]
        cells.append({"field": k, "parts": parts, "chunked": isinstance(v, list), "allocs": [0] * len(parts)})
    return cells


def _clip(value: str, alloc: int) -> str:
    if alloc >= len(value):
        return repr(value)
    if alloc <= 0:
        return _ELLIPSIS
    return f"{value[:alloc]!r}{_ELLIPSIS}"


def _render_cells(cells: list[dict]) -> str:
    parts = []
    for cell in cells:
        clipped = [_clip(p, a) for p, a in zip(cell["parts"], cell["allocs"])]
        value = "[" + ", ".join(clipped) + "]" if cell["chunked"] else clipped[0]
        parts.append(f"{cell['field']}={value}")
    return "{" + ", ".join(parts) + "}"


class WritePlanTool(Tool):
    name = "write_plan"
    doc = """\
### write_plan(code, plan_name, description="", optimizations=None)
Build and store a physical query plan WITHOUT executing it. `code` is a Python
string that constructs a PhysicalPipeline and returns it as its last expression —
do NOT call `.run()` in the plan code; `execute_plan` handles execution.
`plan_name` is the plan identifier you choose (e.g. "p1"). `description` is a short
high-level label of the plan and the optimizations it embodies
(e.g. "cheap sem_filter on truncated text, then sem_filter on image") — it is
shown back to you in cost/estimate tables and helps you compare optimization ideas.

`optimizations` records WHICH optimizations this plan uses and HOW FAR each one is
pushed. Pass a dict with the top-level keys "improve quality" and/or "reduce cost",
each mapping an optimization name you choose to the extent you took it:

```python
optimizations={
    "improve quality": {"model": "medium",
                        "logical structure": "divide single sem_map into four separate sem_map"},
    "reduce cost": {"input length": "BM25 top-3 × 2,000-char chunks (~6k chars per record)"},
}
```

The structure is free-form — name the optimizations in your own words, and include
only the ones this plan ACTUALLY uses (not every plan reduces cost, not every plan
improves quality). The *extent* is the part that matters: write "medium" / "top-3
chunks" / "4-way split", not just "model" / "truncation", so that how far a knob has
been turned is readable from the record.

After this call, `plans[name]["plan"]` holds the built pipeline,
`plans[name]["description"]` holds your label, and `plans[name]["optimizations"]`
holds what you recorded here.

EVERY column name a `map`/`sem_map`/`rag_map` declares must be NEW — an operator can only ADD
columns, it can never overwrite one that an earlier operator produced. Re-declaring a name is
rejected here.
```python
pipe.rag_map(cols=[{"name": "sender_org_rag", ...}], ...)      # NOT "sender_org"
pipe.sem_map(cols=[{"name": "sender_org_llm", ...}], ...)
pipe.map(lambda r: {"sender_org": r["sender_org_llm"] or r["sender_org_rag"]},
         cols=[{"name": "sender_org", ...}])                   # first use of "sender_org"
```

Use `load_data(filename)` to read the relavent CSV and seed the pipeline's source table.
Use `add_image_data(pipeline: PhysicalPipeline, image_col: str)` to attach images: it adds a NEW
column named `image_col` (type `pz.ImageFilepath`) holding each row's image-file path. `image_col`
is subject to the same rule — it MUST be a fresh column name, not an existing one such as the id
column. Then pass images to a model via `depends_on=["<image_col>"]` on the semantic op.

Plan code can also use two free helpers in `map` functions over list columns:
- `number_items(items)` returns the items as numbered lines ("1. first", "2. second", ...), so an LLM can
  refer to items by number.
- `keys_by_items(keys, lists)` returns, for each item, the keys whose list contains it:
```python
email.map(lambda r: {"emails_by_name": keys_by_items(r["list(emailId)"], r["list(names)"])},
          cols=[{"name": "emails_by_name", "type": dict, "description": "{name: [emailId, ...]}"}])
# list(emailId) = [7, 9], list(names) = [["Jack", "Lily"], ["Lily"]]  ->  {"Jack": [7], "Lily": [7, 9]}
```


```python
write_plan(\"\"\"
email = PhysicalPipeline(plan_name, "emails", load_data("Emails.csv"))
email.sem_filter("this email quotes someone outside of the the sender's company", model=pz.Model.GEMINI_3_8_FLASH)
email.project(["emailId"])
email.limit(5)
email
\"\"\", "p1", description="baseline: single cheap sem_filter on full text",
   optimizations={"reduce cost": {"model": "weak"}})
# `plan_name` is automatically set to the name you pass (here "p1")
# plans["p1"]["plan"] now holds the built `email`pipeline instance.
```"""

    def __init__(self, plan_codes: dict, plans: dict, executor: Any) -> None:
        self._plan_codes = plan_codes
        self._plans = plans
        self._executor = executor

    def __call__(
        self, code: str, plan_name: str, description: str = "", optimizations: Any = None
    ) -> dict:
        try:
            from raptor.physical_pipeline import PhysicalPipeline
        except ImportError:
            from raptor.physical_pipeline import PhysicalPipeline

        self._executor.send_variables({"plan_name": plan_name})
        exec_result = self._executor(code)
        pipeline = exec_result.output
        if not isinstance(pipeline, PhysicalPipeline):
            raise TypeError(
                f"Plan code must return a PhysicalPipeline as its last expression "
                f"(got {type(pipeline).__name__}). Do not call .run() in the plan code."
            )

        self._plan_codes[plan_name] = code
        self._plans[plan_name] = {
            "plan": pipeline, "description": description, "optimizations": optimizations,
        }
        result = {
            "plan_name": plan_name,
            "description": description,
            "optimizations": optimizations,
            "total_plans": len(self._plan_codes),
        }
        if not optimizations:
            result["warning"] = (
                "No `optimizations` recorded for this plan. Pass optimizations={...} naming which "
                "optimizations it uses and how far each is pushed, so the optimizations you have "
                "and haven't tried stay legible across plans."
            )
        return result


class ExecutePlanTool(Tool):
    name = "execute_plan"
    doc = """\
### execute_plan(plan_name)
<per_op_info>
Execute the stored plan `plan_name` on a reproducible sample of records. Plan-level and
operator-level quality, latency, cost, and token usage are appended to `plan_results`
and `op_results`, respectively. After execution, `plans[plan_name]["plan"]` holds the PhysicalPipeline.

Returns a compact summary dict with plan stats and per-operator stats. Key fields:
</per_op_info>
<no_per_op_info>
Execute the stored plan `plan_name` on a reproducible sample of records. Plan-level quality,
latency, cost, and token usage are appended to `plan_results`. After execution,
`plans[plan_name]["plan"]` holds the PhysicalPipeline.

Returns a compact summary dict with plan stats. Key fields:
</no_per_op_info>
<lower_variance>
The plan is executed {n_executions} times in parallel on the same sample. The result holds
`executions` (one summary per execution, with the fields below) followed by `aggregate`, the
plan's new row in `plan_results_agg`.
</lower_variance>
- `quality`: 0–1 overall plan quality, scored against the ground truth. Higher is better.
- `quality_counts` (when present): the breakdown behind `quality` (e.g., TP/FP/FN counts, or
  per-part scores); see the Plan Quality Metric section for what each entry means.
- `cost_usd`, `latency_s`, `input_tokens`, `output_tokens`: aggregated over all ops.
- `op_errors` (only when something went wrong): per operator, the errors it hit, as
  "<count>x <message>". A record whose operator raised (e.g. a Python lambda that failed) was
  dropped from the run; a record whose LLM call failed went on with a failed filter verdict or
  None fields. Either way `quality` reflects the bug, not the plan's idea: fix it and re-run.
- `full_run_price_warnings` (only when it applies): operators whose prompts could pass their
  model's long-prompt threshold on the full dataset, where those calls cost more per token than
  on the subset.
<per_op_info>
To inspect accumulated results use `plan_results.df` and `op_results.df`.
To view sample input/output pairs use `get_op_samples(plan_name, op_name)`, where `op_name` is one
operator name.
</per_op_info>
<no_per_op_info>
To inspect accumulated results use `plan_results.df`.
</no_per_op_info>
```python
execute_plan("p1")
```"""

    def __init__(
        self,
        plan_codes: dict,
        plans: dict,
        plan_results: ResultsStore,
        op_results: ResultsStore,
        use_case: str,
        query_id: int,
        data_dir: str,
        agent_dir: str,
        quality_evaluator: Any,
        scale_factor: int,
        results_prefix: str | pathlib.Path,
        eval_metric: str | None = None,
        subset_path: str | pathlib.Path | None = None,
        runcount: Any = None,
        per_operator_info: bool = True,
        n_executions: int = 1,
        plan_results_agg: ResultsStore | None = None,
        rebuild_pipeline: Callable[[str], Any] | None = None,
        id_col: str = "idx",
    ) -> None:
        import pathlib

        self._per_operator_info = per_operator_info
        self._plan_codes = plan_codes
        self._plans = plans
        self._op_results = op_results
        self._plan_results = plan_results
        self._use_case = use_case
        self._query_id = query_id
        self._data_dir = pathlib.Path(data_dir)
        self._agent_dir = agent_dir
        self._quality_evaluator = quality_evaluator
        self._scale_factor = scale_factor
        self._eval_metric = eval_metric
        self._results_prefix = pathlib.Path(results_prefix)
        self._runcount = runcount
        self._subset_path = pathlib.Path(subset_path) if subset_path else None
        self._n_executions = n_executions
        self._plan_results_agg = plan_results_agg
        self._rebuild_pipeline = rebuild_pipeline
        self._id_col = id_col

    def __call__(self, plan_name: str) -> dict:
        entry = self._plans.get(plan_name)
        if entry is None:
            raise KeyError(
                f"No plan named {plan_name!r}. Call write_plan first. "
                f"Available: {list(self._plans)}"
            )
        if self._subset_path is None:
            raise ValueError(
                "execute_plan needs a datasubset to run on, but no subset_path was supplied. "
                "It comes from the benchmark's `subset_path` (see benchmark.yaml), threaded "
                "through query_info by the runner."
            )

        # One pipeline per execution: a pipeline carries per-run operator state
        pipelines = [entry["plan"]]
        for _ in range(self._n_executions - 1):
            pipeline = self._rebuild_pipeline(plan_name)
            if pipeline is None:
                raise RuntimeError(f"Could not rebuild plan {plan_name!r} for a repeated execution.")
            pipelines.append(pipeline)
        if len(pipelines) == 1:
            runs = [self._run_once(plan_name, pipelines[0])]
        else:
            with ThreadPoolExecutor(max_workers=len(pipelines)) as pool:
                runs = list(pool.map(lambda p: self._run_once(plan_name, p), pipelines))
        entry["plan"] = pipelines[0]

        # Scored one at a time: the evaluator keeps per-call state (last_quality_counts).
        repeated = self._n_executions > 1
        executions = [k if repeated else None for k in range(1, len(pipelines) + 1)]
        scored = [
            self._score(plan_name, run, execution)
            for run, execution in zip(runs, executions)
        ]
        error = next((run[3] for run in runs if run[3] is not None), None)
        if error is not None:
            raise RuntimeError(
                f"Plan {plan_name!r} execution failed: {type(error).__name__}: {error}"
            )

        plan_rows = [
            self._plan_row(plan_name, entry, pipeline, run, quality_result, execution)
            for pipeline, run, (quality_result, _), execution in zip(pipelines, runs, scored, executions)
        ]
        self._plan_results.append(plan_rows)
        if self._per_operator_info:
            for (per_op_list, _, _, _), execution in zip(runs, executions):
                self._op_results.append(
                    [{**o, "execution": execution} for o in per_op_list] if repeated else per_op_list
                )

        summaries = [
            {
                **({"execution": execution} if repeated else {}),
                "plan_summary": self._plan_summary(row, quality_result, repeated),
                **({"op_summary": run[0]} if self._per_operator_info else {}),
            }
            for row, run, (quality_result, _), execution in zip(plan_rows, runs, scored, executions)
        ]
        quality_metric = _quality_metric_reminder(self._eval_metric)
        long_prompt = next((row["long_prompt_warnings"] for row in plan_rows if row.get("long_prompt_warnings")), None)
        warning = {"full_run_price_warnings": long_prompt} if long_prompt else {}
        if repeated:
            agg_row = self._aggregate(plan_name, entry, plan_rows, [out for _, out in scored])
            self._plan_results_agg.append([agg_row])
            return {"executions": summaries, "quality_metric": quality_metric, "aggregate": agg_row, **warning}

        # Remind the agent, on every execution, what `quality` means.
        return {**summaries[0], "quality_metric": quality_metric, **warning}

    def _run_once(self, plan_name: str, pipeline: Any) -> tuple[list, Any, dict, Exception | None]:
        """Execute one pipeline on the subset: (per_op_list, plan_context, plan_dict, error)."""
        try:
            per_op_list, plan_context, plan_dict = pipeline.run_subset(
                subset_path=str(self._subset_path)
            )
            return per_op_list, plan_context, plan_dict, None
        except Exception as e:
            print(f"[execute_plan] plan execution failed for {plan_name}: {type(e).__name__}: {e}")
            run_log.log_error(
                "plan-exec", f"{type(e).__name__}: {e}", content=f"plan={plan_name}", exc=e
            )
            return [], None, {}, e

    def _score(self, plan_name: str, run: tuple, execution: int | None) -> tuple[Any, "pd.DataFrame"]:
        """Score one execution and write its debug artifacts: (quality_result, raw output)."""
        import pandas as pd

        per_op_list, plan_context, plan_dict, _ = run
        raw_output_df = pd.DataFrame(
            plan_context.output_records if plan_context is not None else []
        )
        plan_output_df = (
            self._quality_evaluator.normalize(raw_output_df)
            if self._quality_evaluator is not None else raw_output_df
        )

        quality_result = None
        if self._quality_evaluator is not None:
            try:
                quality_result = self._quality_evaluator.evaluate(plan_output_df)
            except Exception as e:
                print(f"[execute_plan] quality evaluation failed for {plan_name}: {type(e).__name__}: {e}")
                run_log.log_error(
                    "quality-eval", f"{type(e).__name__}: {e}", content=f"plan={plan_name}", exc=e
                )

        try:
            _dump_opt_debug_artifacts(
                self._results_prefix, self._query_id, plan_name,
                raw_output_df, plan_output_df, plan_context, quality_result,
                plan_metrics={
                    "cost_usd": sum(e.get("cost_usd", 0) for e in per_op_list),
                    "latency_s": sum(e.get("latency_s", 0) for e in per_op_list),
                    "wall_latency_s": float(plan_dict.get("latency_s", 0.0) or 0.0),
                    "op_summary": per_op_list,
                },
                runcount=self._runcount,
                evaluator=self._quality_evaluator,
                execution=execution,
            )
        except Exception as e:
            print(f"[execute_plan] opt_results debug dump failed for {plan_name}: {type(e).__name__}: {e}")
            run_log.log_error(
                "debug-dump", f"{type(e).__name__}: {e}", content=f"plan={plan_name}", exc=e
            )
        return quality_result, raw_output_df

    def _plan_row(
        self, plan_name: str, entry: dict, pipeline: Any, run: tuple, quality_result: Any,
        execution: int | None,
    ) -> dict:
        per_op_list, plan_context, plan_dict, _ = run
        # Samples for GetOpSamplesTool, stored per field (capped at SAMPLE_FIELD_CHARS) with
        # op_type;
        # RAG operators also keep their retrieved chunks.
        op_samples: dict[str, dict] = {}
        for _stage_idx, info in plan_context.per_sem_op_info.items():
            op_type = info.get("op_type", "")
            samples = []
            for inp, out in info.get("samples", []):
                if isinstance(inp, list):
                    # Barrier op (groupby/sem_agg): the input is a group (group_by values and row
                    # count), the
                    # output every record it produced.
                    attributes = info.get("attributes", {})
                    group_by = attributes.get("group_by") or []
                    group_input = {col: _cap(str(getattr(inp[0], col, None)), SAMPLE_FIELD_CHARS) for col in group_by}
                    outputs = [_record_fields(dr) for dr in out] if out else None
                    sample = {"input": {**group_input, "rows": str(len(inp))}, "output": outputs}
                    if outputs and attributes.get("keep_inputs"):
                        # Each output is added to every input row: show each output once, generated
                        # columns only.
                        generated = [col["name"] for col in attributes.get("cols", [])]
                        first = {}
                        for dr, row in zip(out, outputs):
                            first.setdefault(dr._cardinality_idx, {col: row.get(col) for col in generated})
                        sample["output"] = list(first.values())
                        sample["input_rows_per_output"] = len(inp)
                    samples.append(sample)
                    continue
                sample = {"input": _record_fields(inp), "output": _record_fields(out)}
                if op_type in _RAG_OP_TYPES:
                    sample["retrieved"] = _retrieved_fields(inp, info.get("retrieval_contexts"))
                samples.append(sample)
            op_samples[info["op_name"]] = {"op_type": op_type, "samples": samples}
        # latency_s: SUM of per-op per-record latencies (serial-equivalent)
        # wall_latency_s: real WALL-CLOCK time of this subset execution
        return {
            "plan_name": plan_name,
            **({"execution": execution} if execution is not None else {}),
            "description": entry.get("description", ""),
            "optimizations": entry.get("optimizations"),
            "plan_str": str(pipeline),
            "cost_usd": sum(e.get("cost_usd", 0) for e in per_op_list),
            "latency_s": sum(e.get("latency_s", 0) for e in per_op_list),
            "wall_latency_s": float(plan_dict.get("latency_s", 0.0) or 0.0),
            "input_tokens": sum(e.get("input_tokens", 0) for e in per_op_list),
            "output_tokens": sum(e.get("output_tokens", 0) for e in per_op_list),
            "quality": quality_result.quality if quality_result is not None else float("nan"),
            "quality_counts": quality_result.quality_counts if quality_result is not None else None,
            # The scorer's own LLM spend; not agent cost.
            "quality_judge_cost": (
                quality_result.quality_judge_cost_usd if quality_result is not None else 0.0
            ),
            **({"op_samples": op_samples} if self._per_operator_info else {}),
            # Per-operator cost/tokens, for the exploration checker's plan blocks.
            **({"op_summary": per_op_list} if self._per_operator_info else {}),
            # Shown in every mode: errors explain a score.
            **({"op_errors": plan_dict["op_errors"]} if plan_dict.get("op_errors") else {}),
            **({"long_prompt_warnings": plan_dict["long_prompt_warnings"]}
               if plan_dict.get("long_prompt_warnings") else {}),
        }

    @staticmethod
    def _plan_summary(plan_row: dict, quality_result: Any, repeated: bool) -> dict:
        # Repeated executions show only the aggregate's description; long_prompt_warnings shows once
        # per call.
        dropped = ("op_samples", "op_summary", "plan_str", "execution", "quality_judge_cost", "long_prompt_warnings") + (("description", "optimizations") if repeated else ())
        summary = {k: v for k, v in plan_row.items() if k not in dropped}
        if summary["quality_counts"] is None:
            del summary["quality_counts"]
        # Explain an N/A quality, so the agent does not read NaN as a failed plan.
        if quality_result is not None and getattr(quality_result, "quality_note", None):
            summary["quality_note"] = quality_result.quality_note
        return summary

    def _aggregate(
        self, plan_name: str, entry: dict, plan_rows: list[dict], outputs: list["pd.DataFrame"]
    ) -> dict:
        import pandas as pd

        df = pd.DataFrame(plan_rows)
        return {
            "plan_name": plan_name,
            "description": entry.get("description", ""),
            "quality_avg": df["quality"].mean(),
            "quality_std": df["quality"].std(),
            "cost_avg": df["cost_usd"].mean(),
            "cost_std": df["cost_usd"].std(),
            "latency_wallclock_avg": df["wall_latency_s"].mean(),
            "latency_wallclock_std": df["wall_latency_s"].std(),
            "n_unstable_records": _n_unstable_records(outputs, self._id_col),
        }


def _n_unstable_records(outputs: list["pd.DataFrame"], id_col: str) -> int | None:
    """How many records' output differs between executions (a missing record counts); None without
    an id column."""
    if any(not df.empty and id_col not in df.columns for df in outputs):
        return None

    def view(df) -> dict:
        rows: dict[str, list] = {}
        for r in df.astype(str).to_dict("records"):
            rows.setdefault(r.pop(id_col), []).append(tuple(sorted(r.items())))
        return {k: sorted(v) for k, v in rows.items()}

    views = [view(df) for df in outputs]
    return sum(len({repr(v.get(i)) for v in views}) > 1 for i in set().union(*views))
