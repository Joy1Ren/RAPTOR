"""`DataSampler`: build the optimization subset for one query.

Two modes share one scoring core (see `scoring.py` for the formula); a third bypasses it:

  baseline           the raw query text against every column, scored by BM25 + embedding
                     cosine. No LLM call at all.
  one-shot           one LLM call writes the retrieval spec, which is then scored once.
  random             no LLM call, no scoring: a seeded uniform draw of `sample_size` rows,
                     straight out of `_random_ids`. The no-signal floor the others are
                     measured against.

A `DataSampler` holds only the sampling settings; `sample()` takes the query and its table, so
one sampler can be handed to `RAPTOR` and reused across queries.

Any failure -- transport, parse, scoring -- raises, and no subset is written: a random subset
saved under an LLM mode's label would be compared as if that mode had produced it.
"""
from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from raptor.errors import ParseError
from raptor.step_parsing import _parse_step
from raptor.sampling import prompts
from raptor.sampling.constants import (
    DEFAULT_ALPHA,
    DEFAULT_EMBED_WORKERS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_SAMPLE_SIZE,
    DEFAULT_SAMPLER_MODEL,
    DEFAULT_SAMPLER_REASONING_EFFORT,
    IMAGE_FIELD,
    MODES,
    RESULTS_SCHEMA_VERSION,
    SUBSET_SEED,
)
from raptor.sampling.embeddings import EmbeddingCache, EmbeddingClient
from raptor.sampling.filters import compile_filter, filter_mask
from raptor.sampling.results import (
    CostLedger,
    RoundRecord,
    SamplingResult,
    StratumRecord,
    merge_results_json,
    subset_label,
    write_rounds_trace,
    write_scores_csv,
    write_subset,
)
from raptor.sampling.scoring import (
    ScoredPool,
    bm25_scores,
    combine,
    cosine_scores,
    dead_bm25_terms,
    keyphrase_hits,
    select_topk,
    summarize,
)
from raptor.sampling.spec import SamplingSpec, Stratum, validate_plan
from raptor.sampling.text import (
    all_text_columns,
    norm_id_series,
    row_keyphrase_text,
    row_text,
)

__all__ = ["DataSampler"]


@dataclass
class StratumScore:
    """One stratum after scoring: what it asked for, how the pool ranked, what it took."""

    stratum: Stratum
    pool: ScoredPool
    filter_info: dict
    chosen: list[str]
    outside: list[str]


# One reprompt: the contract is a single fenced block, and a model that misses it once usually
# gets it when told. Beyond that, fail rather than keep paying for retries.
_PARSE_ATTEMPTS = 2


class DataSampler:
    def __init__(
        self,
        mode: str = "one-shot",
        sample_size: int = DEFAULT_SAMPLE_SIZE,
        *,
        subset_id: int | None = None,
        llm_model: str = DEFAULT_SAMPLER_MODEL,
        reasoning_effort: str = DEFAULT_SAMPLER_REASONING_EFFORT,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        alpha: float = DEFAULT_ALPHA,
        no_image_emb: bool = False,
        embed_workers: int = DEFAULT_EMBED_WORKERS,
        seed: int = SUBSET_SEED,
        subset_path: str | pathlib.Path | None = None,
        cache_dir: str | pathlib.Path | None = None,
        results_path: str | pathlib.Path | None = None,
        verbose: bool = True,
    ) -> None:
        """Sampling settings only; the query and its table are passed to `sample()`.

        `subset_path`, `cache_dir` and `results_path` say where the subset CSV, the embedding
        cache and sampling_results.json go. Any left unset is placed under the `out_dir` given
        to `sample()`.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

        self.mode = mode
        self.sample_size = sample_size
        # Names this subset among the several one mode can build for a query; its record,
        # trace, and scores are keyed by it so a later subset does not overwrite them.
        self.subset_id = subset_id
        self.subset_label = subset_label(mode, subset_id)
        self.llm_model = llm_model
        self.reasoning_effort = reasoning_effort
        self.embedding_model = embedding_model
        self.alpha = alpha
        self.no_image_emb = no_image_emb
        self.embed_workers = max(1, int(embed_workers))
        # Each subset id draws with its own seed, or every random subset of a query would be the
        # same rows. Id 1 keeps the base seed, so it matches the unnumbered subsets built before ids.
        self.seed = seed if subset_id is None else seed + subset_id - 1
        self.subset_path = subset_path
        self.cache_dir = cache_dir
        self.results_path = results_path
        self.verbose = verbose

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[sampling] {msg}")

    def _log_plan(self, strata: list[Stratum]) -> None:
        """Print every stratum of the plan, with the share of the subset each one claims."""
        if self.mode == "baseline":
            return
        if len(strata) == 1:
            self._log_spec(strata[0].spec)
            return
        for i, st in enumerate(strata, 1):
            name = f" {st.label}" if st.label else ""
            self._log(f"  stratum {i}{name}: {st.m} of {self.sample_size} rows")
            self._log_spec(st.spec)

    def _log_spec(self, spec: SamplingSpec) -> None:
        """Print the retrieval spec the plan will score with.

        Only for one-shot: baseline's spec is always the raw query over every column, so
        echoing it says nothing the mode name has not already said. Components the spec leaves
        empty are shown as `(unused)` rather than omitted, so the log distinguishes "the agent
        chose not to use BM25" from "the log forgot to mention it".
        """
        if self.mode == "baseline":
            return
        on = set(spec.scored_components())

        def line(label: str, value: str, cols: Sequence[str], name: str) -> str:
            if name not in on:
                return f"    {label:<11}= (unused)"
            return f"    {label:<11}= {value}  over {list(cols)}"

        self._log(line("dense", repr(spec.dense_query), spec.cols.dense, "dense"))
        self._log(line("BM25", repr(spec.bm25_query), spec.cols.bm25, "bm25"))
        self._log(line("keyphrases", str(list(spec.keyphrases)), spec.cols.keyphrase, "keyphrase"))
        self._log(f"    {'alpha':<11}= {spec.alpha}")
        if spec.filter:
            self._log(f"    {'filter':<11}= {spec.filter}")

    # ---------------------------------------------------------------- setup
    def _setup(
        self,
        *,
        query_id: int | str,
        use_case: str,
        query_text: str,
        df: pd.DataFrame,
        id_col: str,
        image_dir: str | None,
        text_cols: list[str] | None,
        out_dir: str | pathlib.Path | None,
    ) -> None:
        """Reset the per-query state `sample()` works on and resolve where its output goes."""
        if id_col not in df.columns:
            raise ValueError(f"id_col {id_col!r} is not a column of the given DataFrame")

        def resolve(given: str | pathlib.Path | None, default_name: str) -> pathlib.Path:
            if given is not None:
                return pathlib.Path(given)
            if out_dir is None:
                raise ValueError(
                    "DataSampler has nowhere to write: set subset_path, cache_dir and "
                    "results_path on the sampler, or pass out_dir to sample()"
                )
            return pathlib.Path(out_dir) / default_name

        self.query_id = query_id
        self.use_case = use_case
        self.query_text = query_text
        self.id_col = id_col

        # Never mutate the caller's frame; ids are normalized once, here, so every downstream
        # lookup (cache keys included) agrees on what an id string looks like.
        self.df = df.copy().reset_index(drop=True)
        self.df[id_col] = norm_id_series(self.df[id_col])
        if self.df[id_col].duplicated().any():
            n_dupes = int(self.df[id_col].duplicated().sum())
            self._log(f"dropping {n_dupes} row(s) with duplicate {id_col} values")
            self.df = self.df.drop_duplicates(subset=id_col, keep="first").reset_index(drop=True)

        self.image_dir = image_dir
        self.has_images = bool(image_dir) and not self.no_image_emb
        # `text_cols=[]` means an image-only query: the table carries no scorable text.
        self.text_cols = (
            all_text_columns(self.df, id_col) if text_cols is None else list(text_cols)
        )

        self.subset_out_path = resolve(self.subset_path, f"Q{query_id}_subset_{self.subset_label}.csv")
        self.results_out_path = resolve(self.results_path, "sampling_results.json")
        self.trace_path = (
            self.results_out_path.parent / "rounds" / f"Q{query_id}_{self.subset_label}.json"
        )
        self.scores_path = (
            self.results_out_path.parent / "scores" / f"Q{query_id}_{self.subset_label}_scores.csv"
        )

        self.llm_client = None
        if self.mode == "one-shot":
            from raptor.llm_client import RoutedClient

            self.llm_client = RoutedClient(self.llm_model, reasoning_effort=self.reasoning_effort)
        # random never scores, so it never embeds -- and the embedding client reads its API key
        # at construction, which would demand OPENROUTER_API_KEY for a mode that makes no request.
        self.cache = None
        if self.mode != "random":
            self.cache = EmbeddingCache(
                resolve(self.cache_dir, "") / "cache",
                client=EmbeddingClient(self.embedding_model),
                verbose=self.verbose,
                max_workers=self.embed_workers,
            )

        self.cost = CostLedger()
        self._messages: list[dict] = []
        self._trace: list[dict] = []
        self._score_frames: list[pd.DataFrame] = []

    # ------------------------------------------------------------------ LLM
    def _llm(self, system: str, messages: list[dict]) -> tuple[str, float, float]:
        t0 = time.time()
        result = self.llm_client.generate(system, messages)
        latency = time.time() - t0
        content, meta = result, {}
        if isinstance(result, tuple):
            content = result[0] if result else ""
            if len(result) >= 3 and isinstance(result[2], dict):
                meta = result[2]
        cost = float((meta or {}).get("cost_usd", 0.0) or 0.0)
        self.cost.llm += cost
        self.cost.llm_latency += latency
        return str(content or ""), cost, latency

    def _ask_for_object(self, system: str, user: str, *, label: str) -> tuple[dict | None, int, float, float]:
        """One bounded ask for a single fenced JSON object. Returns (payload, attempts, cost, latency).

        Reprompts only for structural failures -- a missing fence or malformed JSON. Anything
        the object merely gets *wrong* is repaired by `validate_spec` instead, since a repair
        costs nothing and another round trip does.
        """
        self._messages.append({"role": "user", "content": user})
        total_cost = 0.0
        total_latency = 0.0
        for attempt in range(1, _PARSE_ATTEMPTS + 1):
            raw, cost, latency = self._llm(system, self._messages)
            total_cost += cost
            total_latency += latency
            self._messages.append({"role": "assistant", "content": raw})
            self._trace.append({"label": label, "attempt": attempt, "system": system,
                                "user": user if attempt == 1 else None, "reply": raw})
            try:
                step = _parse_step(raw)
            except ParseError as e:
                detail = e.detail
            else:
                if step.code is not None or not isinstance(step.result, dict):
                    detail = "expected a ```json``` block holding an object"
                else:
                    return step.result, attempt, total_cost, total_latency
            self._log(f"{label}: attempt {attempt} unparseable — {detail}")
            self._messages.append({"role": "user", "content": prompts.REPROMPT.format(detail=detail)})
        return None, _PARSE_ATTEMPTS, total_cost, total_latency

    # -------------------------------------------------------------- scoring
    def _score(self, spec: SamplingSpec) -> tuple[ScoredPool, dict, list[str]]:
        """Score one spec. Returns (pool, filter_info, ids_outside_filter)."""
        t0 = time.time()
        # Embedding happens inside this method, so its wall time has to come back out of the
        # scoring figure -- otherwise it lands in both `embedding_wallclock_s` and `scoring_s` and
        # `total_s` reports roughly twice the real duration.
        embed_wall_before = self.cache.embed_wall
        flt, compile_error = compile_filter(spec.filter)
        if compile_error:
            self._log(f"filter {spec.filter!r} did not compile: {compile_error}")
        mask = filter_mask(self.df, flt)
        pool_df = self.df[mask]
        outside = [str(x) for x in self.df.loc[~mask, self.id_col]]
        if pool_df.empty:
            # Nothing survived, so there is nothing to rank. Keep the filter recorded and let
            # the caller fill the whole subset from outside it.
            pool_df = self.df.iloc[0:0]
        filter_info = {
            "expr": spec.filter,
            "applied": flt is not None and not compile_error,
            "compile_error": compile_error,
            "n_pool": int(len(pool_df)),
            "n_total": int(len(self.df)),
            "underfilled": bool(len(pool_df) < self.sample_size),
        }

        ids = [str(x) for x in pool_df[self.id_col]]
        live: list[str] = []
        configured: list[str] = []

        # --- sparse
        bm25_cols = [c for c in spec.cols.bm25 if c != IMAGE_FIELD]
        docs: list[str] = []
        if spec.bm25_query and bm25_cols and ids:
            configured.append("bm25")
            docs = [row_text(row, bm25_cols) for _, row in pool_df.iterrows()]
            bm25_raw = bm25_scores(spec.bm25_query, docs)
            if np.any(bm25_raw != 0.0):
                live.append("bm25")
        else:
            bm25_raw = np.zeros(len(ids))

        kp_cols = [c for c in spec.cols.keyphrase if c != IMAGE_FIELD]
        if spec.keyphrases and kp_cols and ids:
            configured.append("keyphrase")
            padded = [row_keyphrase_text(row, kp_cols) for _, row in pool_df.iterrows()]
            hits, hit_names = keyphrase_hits(spec.keyphrases, padded)
            if np.any(hits > 0):
                live.append("keyphrase")
        else:
            hits, hit_names = np.zeros(len(ids)), [[] for _ in ids]

        # --- dense
        dense_text_cols = [c for c in spec.cols.dense if c != IMAGE_FIELD]
        use_image = IMAGE_FIELD in spec.cols.dense and self.has_images
        dense_parts: list[np.ndarray] = []
        if spec.dense_query and ids and (dense_text_cols or use_image):
            configured.append("dense")
            self.cache.load()
            query_vec = self.cache.embed_query(spec.dense_query)
            if dense_text_cols:
                fp = self.cache.ensure_text(pool_df, dense_text_cols, self.id_col, ids)
                dense_parts.append(cosine_scores(query_vec, self.cache.matrix(fp, ids)))
            if use_image:
                self.cache.ensure_images(ids, self.image_dir)
                dense_parts.append(cosine_scores(query_vec, self.cache.image_matrix(ids)))
        # Mean, not sum: a row with no image should not be pushed to the bottom by a phantom
        # zero simply because the other rows have one.
        if dense_parts:
            dense_raw = np.mean(np.vstack(dense_parts), axis=0)
            if np.any(dense_raw != 0.0):
                live.append("dense")
        else:
            dense_raw = np.zeros(len(ids))

        zero_hit = [p for p in spec.keyphrases if not any(p in names for names in hit_names)]
        pool = combine(
            ids=ids,
            bm25_raw=bm25_raw,
            hits=hits,
            hit_names=hit_names,
            dense_raw=dense_raw,
            alpha=spec.alpha,
            live=live,
            configured=configured,
            dead_terms=dead_bm25_terms(spec.bm25_query, docs) if docs else [],
            zero_hit_keyphrases=zero_hit,
        )
        self.cost.scoring_latency += (
            (time.time() - t0) - (self.cache.embed_wall - embed_wall_before)
        )
        return pool, filter_info, outside

    # ------------------------------------------------------------- selection
    def _score_plan(
        self, strata: list[Stratum]
    ) -> tuple[list[StratumScore], list[str], list[str]]:
        """Score every stratum and take its top-m. Returns (per-stratum, chosen, filled).

        Strata draw in order, each skipping rows an earlier one already claimed, so the subset
        holds `sum(m)` distinct rows rather than letting two overlapping ideas both spend their
        allocation on the same row. A stratum that cannot fill its m from what is left simply
        contributes fewer, and the shortfall is made up once at the end by `_fill`.
        """
        scored: list[StratumScore] = []
        chosen: list[str] = []
        for st in strata:
            pool, filter_info, outside = self._score(st.spec)
            picked = select_topk(pool, st.m, exclude=chosen)
            chosen.extend(picked)
            scored.append(
                StratumScore(stratum=st, pool=pool, filter_info=filter_info,
                             chosen=picked, outside=list(outside))
            )
        # Only rows outside EVERY stratum's filter are candidates for topping up: a row one
        # stratum filtered out may be exactly what another was ranking.
        outside_all = [
            rid for rid in dict.fromkeys(r for ss in scored for r in ss.outside)
            if all(rid in set(ss.outside) for ss in scored)
        ]
        n_ranked = len(chosen)
        topped_up = self._fill(chosen, outside_all)
        return scored, topped_up, topped_up[n_ranked:]

    def _fill(self, chosen: list[str], outside: Sequence[str]) -> list[str]:
        """Top the selection up to `sample_size` with a seeded draw from the unscored rows.

        Reached when a filter leaves fewer than k rows. The filter is kept rather than
        discarded -- its survivors are exactly the rows it was written to find -- and the
        remaining slots are filled uniformly so the subset is never short. A short subset
        would silently change what downstream quality scoring compares.
        """
        if len(chosen) >= self.sample_size:
            return chosen[: self.sample_size]
        picked = set(chosen)
        remaining = [rid for rid in outside if rid not in picked]
        if not remaining:
            remaining = [str(x) for x in self.df[self.id_col] if str(x) not in picked]
        if not remaining:
            return chosen
        rng = np.random.default_rng(self.seed)
        take = min(self.sample_size - len(chosen), len(remaining))
        extra = rng.choice(remaining, size=take, replace=False)
        return chosen + [str(x) for x in extra]

    def _random_ids(self) -> list[str]:
        """A seeded uniform draw of `sample_size` rows."""
        rng = np.random.default_rng(self.seed)
        pool = [str(x) for x in self.df[self.id_col]]
        take = min(self.sample_size, len(pool))
        return [str(x) for x in rng.choice(pool, size=take, replace=False)]

    # ------------------------------------------------------------------ run
    def sample(
        self,
        *,
        query_id: int | str,
        use_case: str,
        query_text: str,
        df: pd.DataFrame,
        id_col: str = "idx",
        image_dir: str | None = None,
        text_cols: list[str] | None = None,
        out_dir: str | pathlib.Path | None = None,
    ) -> SamplingResult:
        """Select `sample_size` rows of `df` for `query_text` and write the subset CSV.

        `image_dir` holds `{id}.jpg` for an image query; `text_cols=[]` marks an image-only one.
        `out_dir` is where any output path left unset on the sampler goes.
        """
        self._setup(
            query_id=query_id, use_case=use_case, query_text=query_text, df=df,
            id_col=id_col, image_dir=image_dir, text_cols=text_cols, out_dir=out_dir,
        )
        # Start-to-end wall clock for the whole run. Measured rather than summed from the
        # component timers: those miss cache load/save, retries, filtering and frame work, so
        # their sum is a lower bound on how long this actually took.
        run_start = time.time()
        sampled, rounds, stop_reason = self._run()
        if not sampled:
            raise RuntimeError(f"Q{self.query_id} [{self.mode}] selected no rows")

        # random never constructs a cache (see _setup): nothing was embedded, so the cost/
        # latency fields stay at CostLedger's zero defaults, which is the accurate answer.
        if self.cache is not None:
            try:
                self.cache.save()
            except Exception as e:
                # Printed regardless of `verbose`: a cache that silently fails to persist means
                # every later query re-pays for embeddings it should have reused.
                print(
                    f"[sampling] WARNING: could not persist the embedding cache at "
                    f"{self.cache.emb_path} ({type(e).__name__}: {e}). The next run will re-embed."
                )

            self.cost.embedding_query = self.cache.query_cost.cost
            self.cost.embedding_rows = self.cache.row_cost.cost
            self.cost.embedding_rows_sunk = self.cache.sunk_cost
            self.cost.embedding_sunk_latency = self.cache.sunk_latency
            self.cost.embedding_latency = self.cache.query_cost.latency + self.cache.row_cost.latency
            self.cost.embedding_wall = self.cache.embed_wall
            self.cost.n_row_embeddings_computed = self.cache.row_cost.n_calls
            self.cost.n_row_embeddings_reused = self.cache.n_reused
        self.cost.embed_workers = self.embed_workers
        self.cost.total_wall = time.time() - run_start

        record = {
            "query_id": str(self.query_id),
            "mode": self.mode,
            "sampler": "DataSampler",
            "schema_version": RESULTS_SCHEMA_VERSION,
            "use_case": self.use_case,
            "embedding_model": self.embedding_model,
            # Which model planned the retrieval, and at what effort. Only one-shot has one, so
            # elsewhere the keys would be nulls standing in for a step that never happened.
            **({"sampler_llm_model": self.llm_model,
                "sampler_reasoning_effort": self.reasoning_effort}
               if self.mode == "one-shot" else {}),
            "id_col": self.id_col,
            "sample_size": self.sample_size,
            "seed": self.seed,
            "no_image_emb": self.no_image_emb,
            "embed_workers": self.embed_workers,
            "n_rows_total": int(len(self.df)),
            "n_rounds": len(rounds),
            "stop_reason": stop_reason,
            "sampled_ids": sampled,
            "cost": self.cost.to_json(self.mode),
            "latency": self.cost.latency_json(self.mode),
            "rounds": [r.to_json(self.mode) for r in rounds],
        }

        write_subset(self.df, self.id_col, sampled, self.subset_out_path)
        merge_results_json(self.results_out_path, str(self.query_id), self.subset_label, record)
        write_scores_csv(self.scores_path, self._score_frames)
        if self._trace:
            write_rounds_trace(
                self.trace_path,
                {"query_id": str(self.query_id), "mode": self.mode, "steps": self._trace},
            )

        self._log(
            f"Q{self.query_id} [{self.mode}] selected {len(sampled)} rows "
            f"({stop_reason}) -> {self.subset_out_path}"
        )
        return SamplingResult(
            sampled_ids=sampled,
            subset_path=self.subset_out_path,
            results_path=self.results_out_path,
            scores_path=self.scores_path,
            mode=self.mode,
            rounds=rounds,
            stop_reason=stop_reason,
            cost=self.cost,
            record=record,
        )

    def _run(self) -> tuple[list[str], list[RoundRecord], str]:
        self._log(f"Starting sampling on mode {self.mode}")
        if self.mode == "random":
            # No LLM, no BM25/embedding scoring, no strata: literally a seeded uniform draw.
            # `rounds` stays empty -- nothing here is a round of anything.
            return self._random_ids(), [], "accepted"

        strata = [
            Stratum(
                spec=SamplingSpec.default(
                    df=self.df,
                    id_col=self.id_col,
                    query_text=self.query_text,
                    alpha=self.alpha,
                    has_images=self.has_images,
                    text_columns=self.text_cols,
                ),
                m=self.sample_size,
            )
        ]
        spec_raw: dict = {}
        warnings: list[str] = []
        attempts = 1
        cost = 0.0
        latency = 0.0
        stop_reason = "accepted"

        if self.mode == "one-shot":
            user = prompts.build_spec_user(
                query_text=self.query_text,
                df=self.df,
                id_col=self.id_col,
                has_images=self.has_images,
                sample_size=self.sample_size,
            )
            payload, attempts, cost, latency = self._ask_for_object(
                prompts.spec_system(self.sample_size), user, label="spec"
            )
            if payload is None:
                self._log("could not get a usable plan; falling back to the baseline spec")
                stop_reason = "parse_failed"
            else:
                spec_raw = payload
                strata, warnings = validate_plan(
                    payload,
                    df=self.df,
                    id_col=self.id_col,
                    query_text=self.query_text,
                    sample_size=self.sample_size,
                    default_alpha=self.alpha,
                    has_images=self.has_images,
                    text_columns=self.text_cols,
                )
                for w in warnings:
                    self._log(f"plan repaired: {w}")

        self._log_plan(strata)

        if not strata:
            # The agent declined to target anything: every row is equally relevant.
            self._log("    no scorer requested — sampling uniformly instead")
            chosen = self._random_ids()
            rounds = [
                RoundRecord(
                    round=1, spec_raw=spec_raw, warnings=warnings, attempts=attempts,
                    chosen_ids=chosen, llm_cost_usd=round(cost, 8),
                    llm_latency_s=round(latency, 4),
                )
            ]
            return chosen, rounds, "random_no_target"

        scored, chosen, filled = self._score_plan(strata)
        rounds = [self._record(1, scored, spec_raw, warnings, attempts, chosen, filled, cost, latency)]
        self._score_frames.append(self._scores_frame(1, scored))
        return chosen, rounds, stop_reason

    def _scores_frame(
        self, index: int, plan: list["StratumScore"]
    ) -> pd.DataFrame:
        """Every scored row of one round, per stratum, with raw and normalized components.

        One block per stratum, since each scores the same pool differently -- a single pooled
        table would have no way to say which spec produced a given score. Ordered by stratum
        then rank so the file opens on the rows that were actually selected. The spec is
        repeated on each row rather than referenced, so the CSV stands alone in a notebook.
        """
        frames: list[pd.DataFrame] = []
        for si, ss in enumerate(plan, 1):
            pool, spec, chosen = ss.pool, ss.stratum.spec, ss.chosen
            selected = set(chosen)
            rank = self._ranks(pool)
            frames.append(pd.DataFrame({
                "round": index,
                "stratum": si,
                "stratum_label": ss.stratum.label,
                "stratum_m": ss.stratum.m,
                self.id_col: pool.ids,
                "rank": rank,
                "bm25_raw": pool.bm25_raw,
                "bm25_norm": pool.bm25_norm,
                "keyphrase_hits": pool.hits.astype(int),
                "keyphrase_matched": [";".join(n) for n in pool.hit_names],
                "cosine_raw": pool.dense_raw,
                "dense_norm": pool.dense_norm,
                "sparse": pool.sparse,
                "score": pool.total,
                "selected": [rid in selected for rid in pool.ids],
                "mode": self.mode,
                "alpha": spec.alpha,
                "sample_size": self.sample_size,
                "embedding_model": self.embedding_model,
                "filter": spec.filter or "",
                "bm25_query": spec.bm25_query,
                "dense_query": spec.dense_query,
                "keyphrases": ";".join(spec.keyphrases),
                "bm25_columns": ";".join(spec.cols.bm25),
                "keyphrase_columns": ";".join(spec.cols.keyphrase),
                "dense_columns": ";".join(spec.cols.dense),
            }).sort_values("rank", ignore_index=True))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    @staticmethod
    def _ranks(pool: ScoredPool) -> np.ndarray:
        """1-based rank of every pool row by descending score."""
        order = np.argsort(-pool.total, kind="stable")
        ranks = np.empty(len(pool.ids), dtype=int)
        ranks[order] = np.arange(1, len(pool.ids) + 1)
        return ranks

    def _chosen_scores(self, pool: ScoredPool, chosen: Sequence[str]) -> list[dict]:
        by_id = {rid: i for i, rid in enumerate(pool.ids)}
        configured = set(pool.configured)
        out: list[dict] = []
        for rid in chosen:
            i = by_id.get(rid)
            if i is None:
                out.append({"id": rid, "source": "fill"})
                continue
            # Same rule as the summary: a subscore from a component that never ran is a
            # structural zero, not a measurement of this row.
            entry = {"id": rid, "total": round(float(pool.total[i]), 6)}
            if "bm25" in configured or "keyphrase" in configured:
                entry["sparse"] = round(float(pool.sparse[i]), 6)
            if "bm25" in configured:
                entry["bm25_norm"] = round(float(pool.bm25_norm[i]), 6)
            if "keyphrase" in configured:
                entry["keyphrase_hits"] = int(pool.hits[i])
            if "dense" in configured:
                entry["dense_norm"] = round(float(pool.dense_norm[i]), 6)
            out.append(entry)
        return out

    def _record(
        self,
        index: int,
        plan: list["StratumScore"],
        spec_raw: dict,
        warnings: list[str],
        attempts: int,
        chosen: list[str],
        fill_ids: list[str],
        cost: float,
        latency: float,
    ) -> RoundRecord:
        return RoundRecord(
            round=index,
            spec_raw=spec_raw,
            strata=[
                StratumRecord(
                    m=ss.stratum.m,
                    label=ss.stratum.label,
                    spec=ss.stratum.spec.to_json(ss.pool.configured),
                    filter_info=ss.filter_info,
                    scores=summarize(ss.pool),
                    chosen_ids=ss.chosen,
                    chosen_scores=self._chosen_scores(ss.pool, ss.chosen),
                )
                for ss in plan
            ],
            warnings=warnings,
            attempts=attempts,
            chosen_ids=chosen,
            fill_ids=fill_ids,
            llm_cost_usd=round(cost, 8),
            llm_latency_s=round(latency, 4),
        )
