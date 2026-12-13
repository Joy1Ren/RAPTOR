"""Oracle ground truth for aggregate queries: a summary's insights and the records that support each.

Per (query, subset): passes A and B each propose the query's N insights, citing records, over the
whole subset; a merge call that does not see the records turns both lists into the final N; then one
call per record decides which of those insights it supports. Pass B sends exactly pass A's prompt,
so it reads the records from cache. Stored under `{oracle_dir}/aggregates/`.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from raptor.oracle import prompts
from raptor.sampling.results import _atomic_write_json
from raptor.subsets import load_subset

if TYPE_CHECKING:
    from raptor.oracle.oracle_label import OracleLabel, OracleQuery

_STRING = {"type": "string"}


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _response_format(name: str, properties: dict) -> dict:
    return {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": _object(properties)}}


def _insight_list(ids: list[str] | None = None) -> dict:
    """{"insights": [{"insight", "documents": [one of ids]}]}, without "documents" when no ids."""
    item = {"insight": _STRING}
    if ids:
        item["documents"] = {"type": "array", "items": {"type": "string", "enum": ids}}
    return {"insights": {"type": "array", "items": _object(item)}}


def _fill(text: str, fill: dict[str, str]) -> str:
    for placeholder, value in fill.items():
        text = text.replace(placeholder, str(value))
    return text


def _check_count(out: dict, n: int) -> None:
    if len(out.get("insights") or []) != n:
        raise ValueError(f"expected exactly {n} insights, got {len(out.get('insights') or [])}")


@dataclass
class _Job:
    q: OracleQuery
    subset_path: Path
    store: Path
    query: str
    n: int
    ids: list[str]
    record: dict


def label_aggregates(oracle: OracleLabel, subsets: dict[str, str | Path], dataset: pd.DataFrame,
                     id_col: str, prompt_fill: dict[str, dict[str, str]]) -> tuple[dict, dict, list]:
    """Ground truth for each aggregate query of `subsets`: (ground-truth paths, per-query stats, per-query
    stored calls). A failed call raises after what is done is stored."""
    rows_by_id = {str(row[id_col]): row for _, row in dataset.drop_duplicates(subset=id_col).iterrows()}
    jobs = []
    for qid, path in subsets.items():
        q = oracle.spec.queries[qid]
        fill = prompt_fill.get(qid, {})
        n_text = _fill(str(q.aggregate["n_insights"]), fill)
        if not n_text.isdigit():
            raise ValueError(f"query {qid}: n_insights is {n_text!r}; pass its value in prompt_fill")
        ids = load_subset(path, dataset)[id_col].astype(str).tolist()
        store = oracle.oracle_dir / "aggregates" / f"{Path(path).stem}.json"
        # Stored calls are reused while the query, guidelines, fill values and subset stay the same.
        key = {"model": oracle.model, "reasoning_effort": oracle.reasoning_effort,
               "spec_hash": q.spec_hash, "fill": fill, "ids": ids}
        record = json.loads(store.read_text()) if store.exists() else None
        if record is None or record["key"] != key:
            record = {"key": key, "passes": {}, "merge": None, "cites": {}, "calls": []}
        jobs.append(_Job(q, Path(path), store, _fill(q.aggregate["query"], fill), int(n_text), ids, record))

    with ThreadPoolExecutor(max_workers=oracle.workers) as pool:
        futures = [pool.submit(_insights, oracle, job, rows_by_id, id_col) for job in jobs]
        for future in as_completed(futures):
            future.result()
    if oracle.verbose:
        print(f"[oracle] insights merged for {len(jobs)} queries", flush=True)

    tasks = [(job, i) for job in jobs for i in job.ids if i not in job.record["cites"]]
    with ThreadPoolExecutor(max_workers=oracle.workers) as pool:
        futures = {pool.submit(_cite, oracle, job, rows_by_id[i], id_col): (job, i) for job, i in tasks}
        try:
            for done, future in enumerate(as_completed(futures), 1):
                job, i = futures[future]
                out, made = future.result()
                job.record["cites"][i] = out
                job.record["calls"] += made
                if oracle.verbose and (done % 10 == 0 or done == len(futures)):
                    print(f"[oracle] {done}/{len(futures)} citation checks", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        finally:
            for job in jobs:
                _atomic_write_json(job.store, job.record)

    ground_truth, stats = {}, {}
    for job in jobs:
        ground_truth[job.q.id], stats[job.q.id] = _write_ground_truth(oracle, job, id_col)
    return ground_truth, stats, {job.q.id: job.record["calls"] for job in jobs}


def _records_parts(oracle: OracleLabel, rows: list[pd.Series], id_col: str) -> list[dict]:
    """Each record under a header naming its id."""
    noun = oracle.spec.record_noun.capitalize()
    return [{"type": "text", "text": f"# {noun} {row[id_col]}\n\n" + oracle._input_parts([row], id_col, None)[0]["text"]}
            for row in rows]


def _insights(oracle: OracleLabel, job: _Job, rows_by_id: dict, id_col: str) -> list[dict]:
    """Passes A and B, then the merge, unless stored."""
    record, calls = job.record, []
    task = prompts.INSIGHT_TASK.format(query=job.query, guidelines=oracle.spec.insight_guidelines,
                                       n=job.n, record_noun=oracle.spec.record_noun)
    messages = oracle._messages(_records_parts(oracle, [rows_by_id[i] for i in job.ids], id_col), task)
    fmt = _response_format("insights", _insight_list(job.ids))
    for name in ("A", "B"):   # in turn, so B reads the records from cache
        if name in record["passes"]:
            continue
        out, made = oracle._call(f"pass_{name.lower()}", oracle._system, messages,
                                 lambda o: _check_count(o, job.n), fmt)
        record["passes"][name] = out
        calls += made

    if record["merge"] is None:
        a, b = record["passes"]["A"]["insights"], record["passes"]["B"]["insights"]
        candidates = lambda tag, items: "\n".join(
            f"{tag}{k} ({len(set(x['documents']))} documents): {x['insight']}" for k, x in enumerate(items, 1))
        user = prompts.MERGE_USER.format(query=job.query, guidelines=oracle.spec.insight_guidelines,
                                         a=candidates("A", a), b=candidates("B", b), n=job.n)
        out, made = oracle._call("merge", prompts.MERGE_SYSTEM, [{"role": "user", "content": user}],
                                 lambda o: _check_count(o, job.n), _response_format("merged", _insight_list()))
        record["merge"] = out
        calls += made
    record["calls"] += calls
    if calls:
        _atomic_write_json(job.store, record)
    return calls


def _cite(oracle: OracleLabel, job: _Job, row: pd.Series, id_col: str) -> tuple[dict, list[dict]]:
    """Which of the merged insights one record supports."""
    insights = job.record["merge"]["insights"]
    task = prompts.CITE_TASK.format(query=job.query, record_noun=oracle.spec.record_noun,
                                    insights="\n".join(f"{k}. {x['insight']}" for k, x in enumerate(insights, 1)))
    verdict = _object({"reasoning": _STRING, "supported": {"type": "boolean"}})
    fmt = _response_format("support", {str(k): verdict for k in range(1, len(insights) + 1)})

    def check(out: dict) -> None:
        missing = [str(k) for k in range(1, len(insights) + 1) if not isinstance(out.get(str(k)), dict)]
        if missing:
            raise ValueError(f"no verdict for insight {', '.join(missing)}")

    return oracle._call("cite", oracle._system, oracle._messages(_records_parts(oracle, [row], id_col), task), check, fmt)


def _write_ground_truth(oracle: OracleLabel, job: _Job, id_col: str) -> tuple[Path, dict]:
    """One row per insight: `insight_id, insight, doc_<id_col>s` (a JSON list of supporting ids)."""
    merged = job.record["merge"]["insights"]
    cites = job.record["cites"]
    rows = []
    for k, insight in enumerate(merged, 1):
        refs = [i for i in job.ids if cites[i][str(k)]["supported"]]
        rows.append({"insight_id": f"{job.q.id}_{k}", "insight": insight["insight"],
                     f"doc_{id_col}s": json.dumps(refs)})
    path = oracle.ground_truth_file(job.subset_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path, {
        "n_items": len(job.ids),
        "n_insights": len(merged),
        "docs_per_insight": [len(json.loads(r[f"doc_{id_col}s"])) for r in rows],
    }
