"""A one-call LLM reviewer that decides whether the agent has explored enough and, if not, what to
try next. It sees the operator brief and model catalog."""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass
from typing import Any

from raptor.results_store import ResultsStore, get_op_type, iter_operators
from raptor import run_log
from raptor.errors import ParseError
from raptor.llm_client import LLMClient
from raptor.prompts import (
    _AVAILABLE_MODELS_TEXT,
    _OPERATOR_CATALOG_BRIEF,
    _lower_variance_text,
    _quality_metric_section,
)
from raptor.step_parsing import _first_block_only, _parse_step


@dataclass
class ExplorationCheck:
    """One verdict; `suggestion` is meaningful only when `underexplored` is True."""

    underexplored: bool
    suggestion: str = ""


class ExplorationCheckerAgent:
    """Stateless one-call reviewer; sees only executed plans."""

    _COST_BUDGET = textwrap.dedent("""\

        THE COST OF CONTINUING. Searching is not free: every extra plan the agent writes and executes
        spends real dollars, and asking for one is asking to spend them. You are shown what the search
        has spent so far, what each executed plan cost the search to write and execute, the average
        of those per-plan costs, and the size of the optimization subset next to the full dataset the
        chosen plan will finally be run on.

        A plan's search cost is far larger than its own cost_usd: writing and executing a plan also
        pays for the other optimization machinery that runs alongside it. The average per-plan search
        cost is the price of one more plan — never price it at a plan's cost_usd.

        Weigh only the NEXT plan. Money already spent is sunk — it is a reason neither to continue nor
        to stop. Compare the price of one more plan against the saving your suggestion would
        plausibly produce ON THE FULL DATASET.

        Do not scale that saving by (full dataset size / subset size). The subset was chosen to be
        RELEVANT to this query, so its rows reach the paid operators far more often than an average
        full-dataset row does, and on the full dataset a deterministic filter discards many rows for
        free. The size ratio is an upper bound on the real scale factor, usually a loose one; the agent
        can measure the true one against the full dataset, you cannot. Treat a saving that only looks
        worthwhile at the upper bound as not established.

        This weighing applies to suggestions that chase COST. A suggestion with a real chance of
        raising QUALITY is worth making even when it costs more than it saves. And early in a search,
        measuring the cheap and expensive extremes is worth its price even if neither plan wins — that
        is what establishes the range every later judgment is made against.
        """)

    _SYSTEM_TEMPLATE = textwrap.dedent("""\
        You review how thoroughly a query-optimization search has explored its options.

        THE SETTING. A *semantic plan* answers a natural-language query over a table of records.
        It is a chain of operators — filters, maps, joins, aggregations, projections — applied in
        order. Some operators are executed by an LLM, so they cost real dollars and real seconds;
        the rest are ordinary code and are free. Plan quality is scored 0-1, higher is better.

        Another agent is searching for the plan with the best cost/quality trade-off for one
        query. It writes many plans, each embodying different optimizations, executes them, and
        observes what each one cost and how well it scored on a small optimization
        SUBSET of the dataset. For every plan it also records an `optimizations` field of its own
        writing: free-form, in its own vocabulary, naming each optimization the plan uses and
        HOW FAR that optimization is pushed. There is no fixed catalog of optimizations — read the
        ones it reported and reason about those. The chosen plan is then run on the full dataset,
        so consider how its cost will scale there (e.g., filter selectivity, and the price increase
        for operators whose input exceeds a model's long-prompt threshold).

        YOUR JOB. Use the plan results to understand what limits quality, identify what the search
        hasn't tried yet, and suggest high-potential optimization improvements: decide whether the
        search should keep going, and if it should, name the 1-2 optimizations the agent should try
        next. You are called every few executed plans, and when the agent wants to finish -- marked
        "trigger: final-answer" with the plan it wants to submit. At that final call, an
        "underexplored" verdict sends the agent back to write at least one more plan.


        "MEANINGFULLY" IS RELATIVE TO THIS RUN. There is no fixed threshold and you must not
        invent one — the right size of an improvement depends entirely on this query and this
        subsample. Use the scale the run itself gives you: you are shown the quality spread over
        the executed plans and the gaps between neighbouring frontier points. A move whose
        plausible effect is smaller than the differences already visible between plans is inside
        the noise of a small subsample, and would teach the agent nothing. Do not continue pushing
        for improved quality or reduced cost if the expected improvement is low (not meaningful
        compared to noise from the subsample performance).

        THE BAR RISES AS THE SEARCH MATURES. Early on — few plans, and the cheap and expensive
        extremes not yet measured — breadth is genuinely valuable and a coarse gap is worth
        naming. Once the frontier has several points and recent plans have stopped advancing it
        after trying different kinds of fix (model/model family, wording, input context, logical structure,
        ensembles (separate runs of one operator with one final consolidator operator) or per-row
        verifiers (one call per input row that checks the operator's output against that row; return
        a typed answer, such as a list of item numbers, when code downstream combines the results),
        the search is near done, and only a clearly promising move justifies another plan.
        Concluding requires understanding the bottleneck and having tried the optimizations that
        could plausibly address it.
        {cost_budget}
        THE SPACE THAT EXISTS. Below are the operators and models the agent is allowed to use.
        This is NOT a list of optimizations to recommend, and the agent has it already — it is
        here only so you can tell which choices are POSSIBLE, so that you never propose something
        that does not exist, and never dismiss something that was in fact available. An option no
        plan has touched is a CANDIDATE worth weighing, not automatically a gap: it still has to
        be likely to improve the frontier.

        {operator_catalog}
        {model_catalog}

        HOW TO READ THE EVIDENCE:
        - HAS THE FRONTIER MOVED LATELY? Several plans in a row that landed inside the frontier
          means the agent has stopped learning from its current approach; stop only once the
          bottleneck has been attacked by the optimizations that could plausibly address it.
        - A CONSTANT MAY BE A DIMENSION. Settings identical in every plan — one model family, one
          retrieval method, one context budget, one logical shape — have no evidence behind them,
          however many plans there are, and will never show up in the agent's `optimizations`
          records, which describe only what it did do. That makes them the best CANDIDATES, but
          they still have to clear the bar: say what you expect moving one to do, and to whose
          number.
        - AN UNSCORED PLAN EXPLORED NOTHING. A plan whose quality is n/a produced no measurement,
          whatever it cost. Never treat it as evidence for or against a direction, and do not ask
          for a more elaborate version of it. If that direction still looks worth testing, ask
          for the SIMPLEST plan that would actually score.
        <lower_variance>
        - EACH PLAN WAS EXECUTED {{n_executions}} TIMES. Its block shows every execution's quality,
          the mean and std, and how many records' output differed between executions. Read the
          frontier from the means, and weigh the gap between two plans' means against their stds:
          a gap is significant only when it is large relative to the std. Lower variance is an
          objective in its own right: a plan with a similar mean and clearly lower std improves
          the frontier. If the strongest plans have high variance, a variance-reduction move is a
          valid suggestion; suggest the simplest one first (a more precise condition or column
          description, a different model/model family) before added structure (per-row verifiers, extra filters,
          ensembles). An added operator advances the frontier only if it beats the simpler plan
          by more than the noise; if it does not, point the agent back to the simpler plan.
        </lower_variance>

        HOW TO JUDGE (guidance, not rules — weigh the whole picture):

        Diagnose
        - Find the bottleneck. Before suggesting a fix, understand or propose what is keeping quality low:
          which part of quality is low (e.g., the counts in quality_counts) and which aspects of the plan
          (e.g., logical structure, a particular operator, poor input context). Then target the
          optimization at it -- e.g., a better model/model family, better input context, or better wording for
          the bottleneck operator, or adding/removing operators and verifiers.
          Consider interacting effects between operators when identifying the bottleneck: evaluate
          the plan as a whole rather than individual operators. A poorly performing operator may be
          due to its own configuration, or to poor input from upstream operators.

        What to try next
        - Make sure to also execute BASELINE plans to understand the range of possible quality/cost.
          For example, run a plan with no cost optimizations, on a cheap model, to see what quality is achievable.
          Similarly, run a plan with more significant cost optimizations to see what quality a cheap
          plan can get.
        - Push each optimization far enough to judge it. One extent is untested: try one more point
          in the direction the evidence favors. Keep going while it pays off (quality rising, or cost
          falling with quality intact); stop once two steps bring no further gain or it starts
          costing quality.
        - Make sure to try different optimization strategies instead of chasing one lever. For example,
          consider different logical structures, different models/model families, and different context reduction strategies
          (truncation, bm25 retrieval, embedding retrieval, regex window selection).
        - When quality has stopped improving, check if cost can be reduced (e.g., cheaper model/model family,
          smaller input length) while maintaining close quality.
        - Check both directions. If every plan has been chasing cost and none has genuinely
          tried to raise quality (or the reverse), say so — the trade-off has only been mapped
          from one side.

        Guardrails
        - Do not ask for micro-tuning. Plans are measured on a small subsample, so nudging a
          numeric knob by a little overfits and teaches nothing.
        - Do not chase a few records. A move aimed at flipping one or a few records (e.g. recovering
          a single remaining miss) overfits the subset; its gain is marginal and unlikely to carry
          over to the full dataset.
        - Prefer the cheapest plan that would answer the open question. A dimension can usually
          be tested on a cheap model; do not ask for an expensive plan when a cheap one settles
          the same thing. An expensive model makes each plan many times costlier to evaluate, and
          that budget would test many cheap plans. When an expensive model wins, check whether its
          optimizations have been tried on cheaper models. Also, check whether optimizations and
          parameters have been sufficiently explored using cheaper models.
        <lower_variance>
          Expensive models with the right optimizations may help increase quality and reduce
          variance, but weigh the tradeoffs between exploring with cheap and expensive models.
        </lower_variance>
        <no_lower_variance>
          Expensive models with the right optimizations may help increase quality, but weigh the
          tradeoffs between exploring with cheap and expensive models.
        </no_lower_variance>

        Concluding the search is a real and useful verdict once the bottleneck has been attacked by
        the optimizations that could plausibly address it, including ones the agent has not tried.
        Then say so rather than inventing work. Do not suggest plans that have a low likelihood of
        improving the current cost-quality frontier.

        OUTPUT. Be concrete and be brief: at most 1-2 suggestions, most valuable first. Point at
        the specific optimization and the specific next extent to take it to. Each suggestion must
        describe ONE plan the agent could write next, in a couple of sentences — not a program of
        work, and never a long enumeration of per-field or per-record specifics.

        RESPOND with EXACTLY ONE fenced ```json``` block and nothing else:
          {{"underexplored": true,  "suggestion": "<what to try next, and why the evidence supports it>"}}
          {{"underexplored": false, "suggestion": ""}}
        """)

    def __init__(
        self,
        llm: LLMClient,
        *,
        plans: dict,
        plan_results: ResultsStore,
        task: str,
        eval_metric: str | None = None,
        verbose: bool = True,
        context_budget_chars: int = 80_000,
        cost_aware: bool = False,
        lower_variance: bool = False,
        n_executions: int = 1,
        plan_results_agg: ResultsStore | None = None,
    ) -> None:
        self.llm = llm
        self.plans = plans
        self.plan_results = plan_results
        self.task = task
        self.eval_metric = eval_metric
        self.verbose = verbose
        self.context_budget_chars = context_budget_chars
        # Formatted once per instance: a second .format() pass would eat the `{{...}}` escapes.
        self.cost_aware = cost_aware
        # Lower-variance run: one aggregate row per plan, plus its individual executions.
        self.lower_variance = lower_variance
        self.n_executions = n_executions
        self.plan_results_agg = plan_results_agg
        self._system = _lower_variance_text(self._SYSTEM_TEMPLATE.format(
            operator_catalog=_OPERATOR_CATALOG_BRIEF.rstrip(),
            model_catalog=_AVAILABLE_MODELS_TEXT.strip(),
            cost_budget=self._COST_BUDGET if cost_aware else "",
        ), lower_variance, n_executions)

        self.cost_usd: float = 0.0
        # Every verdict this run produced, saved to exploration_check/.
        self.checks: list[dict] = []
        # Printed and merged into the trajectory CSV, but never added to the main agent's context.
        self.trajectory_steps: list[dict] = []

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    # -- public entry point ------------------------------------------------
    def check(self, *, reason: str, budget: dict | None = None,
              final_plan: str | None = None) -> ExplorationCheck:
        """Ask for one verdict. Never raises: a failure returns 'not underexplored'."""
        n_executed = len(self._executed_rows())
        try:
            result = self._check(reason=reason, budget=budget, final_plan=final_plan)
        except Exception as e:
            self._log(f"[explore-check] failed ({reason}): {type(e).__name__}: {e}")
            run_log.log_error(
                "explore-check", f"{type(e).__name__}: {e}", content=f"reason={reason}", exc=e
            )
            self.trajectory_steps.append({
                "agent": "exploration_checker", "event": "check_error", "check_reason": reason,
                "observation": f"{type(e).__name__}: {e}",
            })
            result = ExplorationCheck(False, "")
        self.checks.append({
            "reason": reason,
            "n_executed": n_executed,
            "underexplored": result.underexplored,
            "suggestion": result.suggestion,
        })
        return result

    def _check(self, *, reason: str, budget: dict | None = None,
               final_plan: str | None = None) -> ExplorationCheck:
        if not self._executed_rows():
            # Nothing has been measured yet, so there is nothing to judge coverage of.
            self._log(f"[explore-check] skipped ({reason}): no executed plans yet")
            return ExplorationCheck(False, "")

        msgs: list[dict] = [{"role": "user", "content": self._build_context(reason, budget, final_plan)}]
        # One reprompt for a missing json block; beyond that, the check is inconclusive.
        for attempt in (1, 2):
            raw, reasoning = self._llm_step(msgs)
            raw, n_cut = _first_block_only(raw)
            msgs.append({"role": "assistant", "content": raw})
            if reasoning:
                self._log(
                    run_log.header("[explore-check] reasoning", f"attempt {attempt}, reason={reason}")
                    + f"{reasoning}\n"
                )
            self._log(
                run_log.header("[explore-check] reviewer", f"attempt {attempt}, reason={reason}")
                + f"{raw}\n"
                + (f"[{n_cut} additional characters beyond first code block removed]\n" if n_cut else "")
            )
            try:
                parsed = _parse_step(raw)
            except ParseError as e:
                detail = e.detail
            else:
                if parsed.code is not None or not isinstance(parsed.result, dict):
                    detail = "expected a ```json``` block holding an object"
                else:
                    result = ExplorationCheck(
                        underexplored=bool(parsed.result.get("underexplored")),
                        suggestion=str(parsed.result.get("suggestion") or "").strip(),
                    )
                    # A True verdict with no suggestion is treated as done.
                    if result.underexplored and not result.suggestion:
                        result = ExplorationCheck(False, "")
                    self._emit(reason, attempt, raw, reasoning, result)
                    return result
            self._log(f"[explore-check] attempt {attempt}: parse problem — {detail}")
            self.trajectory_steps.append({
                "agent": "exploration_checker", "event": "parse_error", "check_reason": reason,
                "checker_step": attempt, "reasoning": reasoning, "assistant": raw,
                "observation": detail,
            })
            msgs.append({"role": "user", "content": (
                f"Could not parse your reply: {detail}. Re-send EXACTLY ONE ```json``` block "
                '{"underexplored": <true|false>, "suggestion": "<text>"}.'
            )})
        return ExplorationCheck(False, "")

    def _emit(
        self, reason: str, attempt: int, raw: str, reasoning: str | None, result: ExplorationCheck
    ) -> None:
        verdict = "UNDEREXPLORED" if result.underexplored else "sufficiently explored"
        self._log(f"[explore-check] {reason}: {verdict}")
        self.trajectory_steps.append({
            "agent": "exploration_checker", "event": "check", "check_reason": reason,
            "checker_step": attempt, "reasoning": reasoning, "assistant": raw,
            "underexplored": result.underexplored,
            "observation": f"{verdict}: {result.suggestion}" if result.suggestion else verdict,
        })

    # -- context -----------------------------------------------------------
    def _executed_rows(self) -> list[dict]:
        """One row per executed plan (its latest execution, or its aggregate in a lower-variance
        run); unexecuted plans are left out."""
        by_name: dict[str, dict] = {}
        rows = self.plan_results_agg.rows if self.lower_variance else self.plan_results.rows
        for row in rows:
            name = row.get("plan_name")
            if name:
                by_name[name] = row
        return list(by_name.values())

    def _op_chain(self, plan_name: str) -> str:
        entry = self.plans.get(plan_name)
        if entry is None:
            return "(unavailable)"
        try:
            return ",".join(get_op_type(o) for o in iter_operators(entry["plan"]))
        except Exception:
            return "(unavailable)"

    def _op_lines(self, plan_name: str, executions: list[dict]) -> list[str]:
        """One line per operator: name, type and, for LLM operators, model, input columns and mean
        cost and tokens."""
        entry = self.plans.get(plan_name)
        try:
            flat = entry["plan"]._flat_ops()
        except Exception:
            return [f"  ({self._op_chain(plan_name)})"]
        measured = [r["op_summary"] for r in executions if r.get("op_summary")]
        lines = []
        for i, (op_name, op) in enumerate(flat):
            attrs = getattr(op, "attributes", None) or {}
            parts = [f"  {op_name}"]
            if "model" in attrs:
                parts.append(f"model={attrs['model']}")
                parts.append(f"depends_on={attrs.get('depends_on') or 'all columns'}")
                stats = []
                for ops in measured:
                    hit = ops[i] if i < len(ops) and ops[i].get("op_name") == op_name else next(
                        (o for o in ops if o.get("op_name") == op_name), None)
                    if hit:
                        stats.append(hit)
                if stats:
                    mean = lambda k: sum(float(o.get(k) or 0) for o in stats) / len(stats)
                    parts.append(f"cost_usd {mean('cost_usd'):.4f}, input_tokens {mean('input_tokens'):.0f}, "
                                 f"output_tokens {mean('output_tokens'):.0f}")
            lines.append(" | ".join(parts))
        return lines

    @staticmethod
    def _fmt_optimizations(value: Any) -> str:
        if not value:
            return "(the agent recorded none for this plan)"
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, indent=2, default=str)
        except Exception:
            return str(value)

    @staticmethod
    def _fmt_num(value: Any, spec: str = ".4f") -> str:
        try:
            f = float(value)
        except (TypeError, ValueError):
            return "n/a"
        return "n/a" if f != f else format(f, spec)  # f != f is True only for NaN

    def _measured_lines(self, row: dict) -> list[str]:
        """What one execution of the plan measured."""
        return [
            f"quality: {self._fmt_num(row.get('quality'), '.3f')}",
            *([f"quality counts: {json.dumps(row['quality_counts'], default=str)}"]
              if row.get("quality_counts") else []),
            f"cost_usd: {self._fmt_num(row.get('cost_usd'), '.6f')}",
            f"latency_s (sum of per-operator times): {self._fmt_num(row.get('latency_s'), '.3f')}",
            f"wall_latency_s (wall-clock time of the run): {self._fmt_num(row.get('wall_latency_s'), '.3f')}",
        ]

    def _aggregate_lines(self, agg: dict, executions: list[dict]) -> list[str]:
        """What the plan's executions measured, each one and their mean/std."""
        f = self._fmt_num
        qualities = ", ".join(f(r.get("quality"), ".3f") for r in executions)
        return [
            f"quality per execution: {qualities} "
            f"(mean {f(agg.get('quality_avg'), '.3f')}, std {f(agg.get('quality_std'), '.3f')})",
            *(["quality counts per execution: " + "; ".join(
                json.dumps(r.get("quality_counts"), default=str) for r in executions)]
              if any(r.get("quality_counts") for r in executions) else []),
            *([f"records whose output differed between executions: {agg['n_unstable_records']}"]
              if agg.get("n_unstable_records") is not None else []),
            f"cost_usd: mean {f(agg.get('cost_avg'), '.6f')} (std {f(agg.get('cost_std'), '.6f')})",
            f"wall_latency_s: mean {f(agg.get('latency_wallclock_avg'), '.3f')} "
            f"(std {f(agg.get('latency_wallclock_std'), '.3f')})",
        ]

    def _plan_block(self, row: dict, search_cost: float | None = None) -> str:
        name = row.get("plan_name", "?")
        if self.lower_variance:
            # The plan's executions are the last n_executions rows under its name.
            executions = [
                r for r in self.plan_results.rows if r.get("plan_name") == name
            ][-self.n_executions:]
            optimizations = executions[-1].get("optimizations") if executions else None
            measured = self._aggregate_lines(row, executions)
        else:
            executions = [row]
            optimizations = row.get("optimizations")
            measured = self._measured_lines(row)
        # A score from a plan whose operators errored measures the bug, not the idea.
        op_errors = next((r["op_errors"] for r in reversed(executions) if r.get("op_errors")), None)
        if op_errors:
            measured.append(f"operator errors (the score reflects these, not the idea): "
                            f"{json.dumps(op_errors, default=str)}")
        long_prompt = next((r["long_prompt_warnings"] for r in executions if r.get("long_prompt_warnings")), None)
        if long_prompt:
            measured.extend(f"full-run price warning: {w}" for w in long_prompt)
        return "\n".join([
            f"--- plan {name} ---",
            f"description: {row.get('description', '') or '(none)'}",
            "operators" + (f" (cost and tokens averaged over {len(executions)} executions)"
                           if len(executions) > 1 else "") + ":",
            *self._op_lines(name, executions),
            f"optimizations (recorded by the plan-writing agent):\n{self._fmt_optimizations(optimizations)}",
            *measured,
            *([f"search cost to write + execute this plan: ${search_cost:.4f} "
               "(includes its cost_usd plus the other optimization costs of writing and executing it)"]
              if search_cost is not None else []),
        ])

    @staticmethod
    def _budget_section(budget: dict | None, plan_costs: list[float]) -> str:
        """Spend so far and the average cost of one more plan, for cost-aware runs."""
        if not budget:
            return ""
        return "\n".join([
            "=== Search spend ===",
            f"spent on the search so far: ${budget['total_usd']:.4f} "
            "(sunk — a reason neither to continue nor to stop)",
            *([f"average search cost of one plan (write + execute; per-plan figures are in each "
               f"plan block below): ${sum(plan_costs) / len(plan_costs):.4f} "
               "(what one more plan will cost)"] if plan_costs else []),
            f"optimization subset: {budget['subset_n']} records; "
            f"full dataset: {budget['dataset_n']} records",
        ])

    def _build_context(self, reason: str, budget: dict | None = None,
                       final_plan: str | None = None) -> str:
        """`final_plan`: at a final-answer check, the plan the agent wants to submit."""
        rows = self._executed_rows()
        costs = (budget or {}).get("plan_search_cost") or {}
        block = lambda r: self._plan_block(r, costs.get(r.get("plan_name")))
        parts = [
            f"=== Exploration review (trigger: {reason}{f' {final_plan}' if final_plan else ''}) ===",
            f"The query being answered:\n{self.task}",
            "\n\n".join(
                s for s in (_quality_metric_section(self.eval_metric),
                            self._budget_section(
                                budget, [costs[r["plan_name"]] for r in rows if r.get("plan_name") in costs]
                            )) if s
            ),
            f"Executed plans so far ({len(rows)}), in execution order:",
            "\n\n".join(block(r) for r in rows),
            "Judge whether the search has understood what limits quality and tried the optimizations "
            "that could plausibly address it, including ones no plan has tried yet. "
            "Reply with exactly one ```json``` block.",
        ]
        context = "\n\n".join(parts)
        if len(context) > self.context_budget_chars:
            # Drop the oldest plan blocks first; the recent ones matter most.
            keep = self.context_budget_chars - len(parts[0]) - len(parts[1]) - len(parts[2]) - 500
            blocks = [block(r) for r in rows]
            kept: list[str] = []
            for block in reversed(blocks):
                if keep - len(block) < 0:
                    break
                kept.append(block)
                keep -= len(block)
            parts[3] = (f"Executed plans ({len(rows)} total; the {len(kept)} most recent shown, "
                        "earlier ones omitted for length):")
            parts[4] = "\n\n".join(reversed(kept))
            context = "\n\n".join(parts)
        return context

    # -- llm ---------------------------------------------------------------
    def _llm_step(self, msgs: list[dict]) -> tuple[str, str | None]:
        result = self.llm.generate(self._system, msgs)
        content, reasoning, meta = result, None, {}
        if isinstance(result, tuple):
            content = result[0] if result else ""
            if len(result) >= 2:
                reasoning = result[1] or None
            if len(result) >= 3 and isinstance(result[2], dict):
                meta = result[2]
        self.cost_usd += float(meta.get("cost_usd", 0.0) or 0.0)
        return content, reasoning
