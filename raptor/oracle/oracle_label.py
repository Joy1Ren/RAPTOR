"""`OracleLabel`: synthetic ground truth for optimization subsets.

Two independent passes of one model answer every condition, field and quote of every query in
oracle_queries.yaml for each item (a record, or a pair of records for a join query). Each query is
then checked on its own: agreed answers are kept, agreed quotes are trimmed by a call that does not
see the input, and disagreements are resolved by a call that does. Items are stored under
`{oracle_dir}/labels/`, so a later subset pays only for items not yet labeled. Aggregate queries
(a summary's insights and their citations) are labeled per subset instead; see aggregate.py.
"""
from __future__ import annotations

import base64
import hashlib
import itertools
import json
import mimetypes
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml
from openai import RateLimitError

from raptor.llm_client import RoutedClient, retry_on_rate_limit
from raptor.oracle import prompts
from raptor.oracle.aggregate import label_aggregates
from raptor.sampling.results import _atomic_write_json
from raptor.subsets import load_subset

DEFAULT_ORACLE_MODEL = "openai/gpt-6-sol"
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_WORKERS = 8
# One reprompt for a reply that does not parse, then fail.
_PARSE_ATTEMPTS = 2

_STAGES = ("pass_a", "pass_b", "tidy", "resolve", "merge", "cite")
_AGGREGATE_STAGES = ("pass_a", "pass_b", "merge", "cite")
_KIND_ANSWER = {"classify": "true or false", "count": "integer or null"}
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def _cost(calls: list[dict], stages: tuple[str, ...] = _STAGES) -> dict:
    cost = {f"{stage}_usd": round(sum(c["cost_usd"] for c in calls if c["stage"] == stage), 6) for stage in stages}
    cost["total_usd"] = round(sum(c["cost_usd"] for c in calls), 6)
    return cost


def _cache_hit_share(calls: list[dict]) -> float | None:
    """Share of pass B's prompt read from cache; low means the cache missed."""
    pass_b = [c for c in calls if c["stage"] == "pass_b"]
    prompt = sum(c["prompt_tokens"] for c in pass_b)
    return round(sum(c["cached_tokens"] for c in pass_b) / prompt, 3) if prompt else None


def _norm_ws(text: str) -> str:
    return " ".join(str(text).split())


def _test(entry) -> tuple[str, Callable[[Any], bool]]:
    """`name` holds when true, `{not: name}` when false, `{name: [min, max]}` when its count is in
    the inclusive range (null = unbounded)."""
    if isinstance(entry, str):
        return entry, lambda answer: answer is True
    ((key, value),) = entry.items()
    if key == "not":
        return value, lambda answer: answer is False
    low, high = value
    return key, lambda answer: (isinstance(answer, int) and not isinstance(answer, bool)
                                and (low is None or answer >= low) and (high is None or answer <= high))


@dataclass(frozen=True)
class OracleQuery:
    id: str
    tests: tuple[tuple[str, Callable[[Any], bool]], ...]
    fields: tuple[str, ...]
    span: dict | None   # {of: condition the quote supports, spec: quote instructions}
    join: dict | None   # {ordered, include_self}; items are pairs of subset rows
    spec_hash: str
    aggregate: dict | None = None   # {query, n_insights}; labeled per subset

    @property
    def conditions(self) -> list[str]:
        return [name for name, _ in self.tests]

    @property
    def quote_key(self) -> str:
        return f"q{self.id}"

    def holds(self, answers: dict) -> bool:
        return all(test(answers.get(name)) for name, test in self.tests)


@dataclass(frozen=True)
class OracleSpec:
    """One use case of an oracle_queries.yaml."""

    record_noun: str
    conditions: dict[str, dict]
    fields: dict[str, dict]
    queries: dict[str, OracleQuery]
    insight_guidelines: str | None = None   # what a good insight is, for aggregate queries

    @classmethod
    def load(cls, path: str | Path, use_case: str) -> OracleSpec:
        config = yaml.safe_load(Path(path).read_text())["use_cases"][use_case]
        conditions = config.get("conditions") or {}
        fields = config.get("fields") or {}
        for name, condition in conditions.items():
            if condition.get("kind") not in _KIND_ANSWER:
                raise ValueError(f"{path}: condition {name!r} needs kind classify or count")
        guidelines = config.get("insight_guidelines")
        queries = {}
        for qid, entry in (config.get("queries") or {}).items():
            qid = str(qid)
            if "aggregate" in entry:
                if set(entry) != {"aggregate"} or set(entry["aggregate"]) != {"query", "n_insights"}:
                    raise ValueError(f"{path}: aggregate query {qid} takes only aggregate: {{query, n_insights}}")
                if not guidelines:
                    raise ValueError(f"{path}: aggregate query {qid} needs the use case's insight_guidelines")
                queries[qid] = OracleQuery(qid, (), (), None, None,
                                           _hash([entry, guidelines, config["record_noun"]]), entry["aggregate"])
                continue
            all_of = entry.get("all_of", [])
            tests = tuple(_test(e) for e in all_of)
            unknown = ([n for n, _ in tests if n not in conditions]
                       + [f for f in entry.get("fields", []) if f not in fields])
            if unknown:
                raise ValueError(f"{path}: query {qid} names undefined {unknown}")
            for e, (name, _) in zip(all_of, tests):
                ranged = isinstance(e, dict) and "not" not in e
                if (conditions[name]["kind"] == "count") != ranged:
                    raise ValueError(f"{path}: query {qid}: {name!r} -- a count condition needs a "
                                     "[min, max] range, and only a count condition takes one")
            if not tests and not entry.get("fields"):
                raise ValueError(f"{path}: query {qid} has neither all_of nor fields")
            span = entry.get("span")
            if span and span["of"] not in [n for n, _ in tests]:
                raise ValueError(f"{path}: query {qid}'s span supports {span['of']!r}, not in all_of")
            queries[qid] = OracleQuery(qid, tests, tuple(entry.get("fields", [])), span,
                                       entry.get("join"), _hash(entry))
        return cls(config["record_noun"], conditions, fields, queries, guidelines)


@dataclass(frozen=True)
class _PassGroup:
    """What one pass answers: everything the record queries (or the join queries) ask."""

    conditions: list[str]
    fields: list[str]
    quoted: list[OracleQuery]
    task: str
    key: dict


@dataclass
class OracleRun:
    ground_truth: dict[str, Path]   # query id -> ground-truth CSV
    record: dict                    # this run's entry in oracle_results.json
    results_path: Path


class OracleLabel:
    def __init__(
        self,
        queries_path: str | Path,
        use_case: str,
        oracle_dir: str | Path,
        ground_truth_path: str,
        *,
        model: str = DEFAULT_ORACLE_MODEL,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        workers: int = DEFAULT_WORKERS,
        verbose: bool = True,
    ) -> None:
        """`ground_truth_path` is a template whose `{subset_stem}` is the subset file's stem."""
        self.spec = OracleSpec.load(queries_path, use_case)
        self.oracle_dir = Path(oracle_dir)
        self.ground_truth_path = ground_truth_path
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.workers = max(1, int(workers))
        self.verbose = verbose
        self._system = prompts.ORACLE_SYSTEM.format(record_noun=self.spec.record_noun)
        self._groups = {pairs: self._pass_group(pairs) for pairs in (False, True)}

    def ground_truth_file(self, subset_path: str | Path) -> Path:
        return Path(self.ground_truth_path.format(subset_stem=Path(subset_path).stem))

    # -- prompts -------------------------------------------------------------
    def _pass_group(self, pairs: bool) -> _PassGroup:
        queries = [q for q in self.spec.queries.values() if not q.aggregate and bool(q.join) == pairs]
        conditions = list(dict.fromkeys(n for q in queries for n in q.conditions))
        fields = list(dict.fromkeys(f for q in queries for f in q.fields))
        quoted = [q for q in queries if q.span]
        items = self._items_block(conditions, fields, quoted)
        task = prompts.PASS_TASK.format(items=items, schema=self._schema(conditions, fields, quoted))
        # Stored passes are reused while what oracle_queries.yaml asks them stays the same.
        key = {"model": self.model, "reasoning_effort": self.reasoning_effort,
               "queries_hash": _hash([self.spec.record_noun, items])}
        return _PassGroup(conditions, fields, quoted, task, key)

    def _items_block(self, conditions: list[str], fields: list[str], quoted: list[OracleQuery]) -> str:
        lines = []
        if conditions:
            lines.append("Conditions:")
            lines += [f"- {n} ({'count' if self.spec.conditions[n]['kind'] == 'count' else 'yes/no'}): "
                      f"{_norm_ws(self.spec.conditions[n]['text'])}" for n in conditions]
        if fields:
            lines.append("Fields:")
            lines += [f"- {f} ({self.spec.fields[f].get('type', 'text')}): "
                      f"{_norm_ws(self.spec.fields[f]['description'])}" for f in fields]
        if quoted:
            lines.append("Quotes:")
            lines += [f"- {q.quote_key} (supports {q.span['of']}): {_norm_ws(q.span['spec'])}" for q in quoted]
        return "\n".join(lines)

    def _schema(self, conditions, fields, quoted, resolve: bool = False) -> str:
        schema: dict = {}
        if conditions:
            schema["conditions"] = {n: {"reasoning": "...", "answer": _KIND_ANSWER[self.spec.conditions[n]["kind"]]}
                                    for n in conditions}
        if fields:
            schema["fields"] = {f: {"reasoning": "...", "value": "..."} for f in fields}
        if quoted:
            schema["spans"] = ["..."] if resolve else {q.quote_key: ["..."] for q in quoted}
        if resolve:
            schema.update(sided_with="A, B or neither", why="...")
        return json.dumps(schema, indent=2)

    @staticmethod
    def _input_parts(rows: list[pd.Series], id_col: str, image_dir: str | Path | None) -> list[dict]:
        """The item as message parts: each record's columns, then its image (as PZ attaches one)."""
        sides = ("# Left record\n", "# Right record\n") if len(rows) == 2 else ("",)
        parts = []
        for side, row in zip(sides, rows):
            text = "\n\n".join(f"## {col}\n{row[col]}" for col in row.index if col != id_col)
            parts.append({"type": "text", "text": side + text})
            if image_dir:
                path = Path(image_dir) / f"{row[id_col]}.jpg"
                mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
                data = base64.b64encode(path.read_bytes()).decode()
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        return parts

    @staticmethod
    def _messages(parts: list[dict], task: str) -> list[dict]:
        """The input before the task, so every call on one item shares a cached prefix."""
        if all(p["type"] == "text" for p in parts):
            return [{"role": "user", "content": "\n\n".join([*(p["text"] for p in parts), task])}]
        return [{"role": "user", "content": [*parts, {"type": "text", "text": task}]}]

    # -- calls ---------------------------------------------------------------
    def _call(self, stage: str, system: str, messages: list[dict], check: Callable[[dict], None],
              response_format: dict | None = None) -> tuple[dict, list[dict]]:
        calls = []
        for attempt in range(1, _PARSE_ATTEMPTS + 1):
            client = RoutedClient(self.model, reasoning_effort=self.reasoning_effort)
            start = time.time()
            content, _, meta = retry_on_rate_limit(
                lambda: client.generate(system, messages, response_format), RateLimitError)
            calls.append({"stage": stage, "latency_s": round(time.time() - start, 3), **meta})
            try:
                match = _FENCE.search(content)
                out = json.loads(match.group(1) if match else content)
                if not isinstance(out, dict):
                    raise ValueError("the reply is not a JSON object")
                check(out)
                return out, calls
            except ValueError as e:
                if attempt == _PARSE_ATTEMPTS:
                    raise ValueError(f"oracle {stage} reply unusable after {attempt} tries: {e}") from e
                messages = [*messages, {"role": "assistant", "content": content},
                            {"role": "user", "content": prompts.REPROMPT.format(detail=e)}]
        raise AssertionError("unreachable")

    def _check_answers(self, out: dict, conditions: list[str], fields: list[str] | tuple[str, ...]) -> None:
        for name in conditions:
            entry = (out.get("conditions") or {}).get(name)
            if not isinstance(entry, dict) or "answer" not in entry:
                raise ValueError(f"condition {name!r} has no answer")
            answer = entry["answer"]
            if self.spec.conditions[name]["kind"] == "count":
                if answer is not None and (isinstance(answer, bool) or not isinstance(answer, int)):
                    raise ValueError(f"condition {name!r} needs an integer or null")
            elif not isinstance(answer, bool):
                raise ValueError(f"condition {name!r} needs true or false")
        for name in fields:
            entry = (out.get("fields") or {}).get(name)
            if not isinstance(entry, dict) or "value" not in entry:
                raise ValueError(f"field {name!r} has no value")

    @staticmethod
    def _check_spans(spans) -> None:
        if not isinstance(spans, list) or not all(isinstance(s, str) for s in spans):
            raise ValueError('"spans" must be a list of strings')

    def _check_pass(self, out: dict, group: _PassGroup) -> None:
        self._check_answers(out, group.conditions, group.fields)
        spans = out.get("spans") or {}
        if not isinstance(spans, dict):
            raise ValueError('"spans" must map each quote to a list of strings')
        for value in spans.values():
            self._check_spans(value)

    def _check_resolve(self, out: dict, q: OracleQuery) -> None:
        self._check_answers(out, q.conditions, q.fields)
        self._check_spans(out.get("spans") or [])

    def _check_tidy(self, out: dict) -> None:
        self._check_spans(out.get("spans"))
        if not out["spans"]:
            raise ValueError('"spans" is empty')

    # -- labeling ------------------------------------------------------------
    def label(
        self,
        subsets: dict[str | int, str | Path],
        dataset: pd.DataFrame,
        *,
        id_col: str = "idx",
        image_dir: str | Path | None = None,
        prompt_fill: dict[str, dict[str, str]] | None = None,
    ) -> OracleRun:
        """Label every item of `subsets` ({query id: subset CSV}, rows drawn from `dataset`) and write
        one ground-truth CSV per query. Raises on any failed item, before any CSV is written.
        `prompt_fill` ({query id: {placeholder: value}}) fills aggregate queries' placeholders."""
        start = time.time()
        missing = [str(q) for q in subsets if str(q) not in self.spec.queries]
        if missing:
            raise KeyError(f"oracle_queries.yaml defines no query {', '.join(missing)} for this use case")
        aggregates = {str(q): p for q, p in subsets.items() if self.spec.queries[str(q)].aggregate}
        subsets = {q: p for q, p in subsets.items() if str(q) not in aggregates}
        if aggregates and image_dir:
            raise ValueError("aggregate queries take text records only")
        rows_by_id = {str(row[id_col]): row for _, row in dataset.drop_duplicates(subset=id_col).iterrows()}

        items: dict[str, tuple[str, ...]] = {}
        wanted: dict[str, list[OracleQuery]] = defaultdict(list)
        keys_by_query: dict[str, list[str]] = {}
        for qid, path in subsets.items():
            q = self.spec.queries[str(qid)]
            ids = load_subset(path, dataset)[id_col].astype(str).tolist()
            keys_by_query[q.id] = []
            for item_ids in self._item_ids(q, ids):
                key = "__".join(item_ids)
                items[key] = item_ids
                wanted[key].append(q)
                keys_by_query[q.id].append(key)

        records, labeled_now = {}, 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {
                pool.submit(self._label_item, key, [rows_by_id[i] for i in ids], wanted[key], id_col, image_dir): key
                for key, ids in items.items()
            }
            try:
                for done, future in enumerate(as_completed(futures), 1):
                    record, new_calls = future.result()
                    records[futures[future]] = record
                    labeled_now += any(c["stage"] == "pass_a" for c in new_calls)
                    if self.verbose and (done % 10 == 0 or done == len(futures)):
                        print(f"[oracle] {done}/{len(futures)} items", flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

        # Every stored call behind this run's files, so labels reused from the store still count what
        # they cost; another query's checks on a shared item do not.
        calls = [c for r in records.values() for c in r["calls"]
                 if c.get("query") is None or c["query"] in {str(q) for q in subsets}]
        ground_truth, per_query = {}, {}
        for qid, path in subsets.items():
            q = self.spec.queries[str(qid)]
            keys = keys_by_query[q.id]
            ground_truth[q.id] = self._write_ground_truth(q, path, keys, items, records, id_col)
            results = [records[k]["queries"][q.id] for k in keys]
            per_query[q.id] = {
                "subset": _display_path(path),
                "ground_truth": _display_path(ground_truth[q.id]),
                "n_items": len(results),
                "n_positive": sum(r["label"] for r in results) if q.tests else None,
                "n_agree": sum(r["route"] == "agree" for r in results),
                "n_tidy": sum(r["route"] == "tidy" for r in results),
                "n_resolved": sum(r["route"] == "resolve" for r in results),
                "n_non_verbatim": sum(not r["verbatim"] for r in results),
                "n_missing_quote": sum(r["spans_missing"] for r in results),
            }
        results_path = self.oracle_dir / "oracle_results.json"
        # Aggregate queries are labeled one by one, so each keeps its own entry and cost until it is
        # labeled again. Record queries share passes and are reported only together, replaced by
        # each run.
        previous = json.loads(results_path.read_text()) if results_path.exists() else {}
        for qid, entry in previous.get("queries", {}).items():
            q = self.spec.queries.get(qid)
            if q is not None and q.aggregate and qid not in aggregates:
                per_query[qid] = entry
        if aggregates:
            truth, stats, calls_by_query = label_aggregates(self, aggregates, dataset, id_col, prompt_fill or {})
            for qid, path in aggregates.items():
                ground_truth[qid] = truth[qid]
                per_query[qid] = {"subset": _display_path(path), "ground_truth": _display_path(truth[qid]),
                                  **stats[qid], "cost": _cost(calls_by_query[qid], _AGGREGATE_STAGES),
                                  "cache_hit_share": _cache_hit_share(calls_by_query[qid]),
                                  "sum_call_s": round(sum(c["latency_s"] for c in calls_by_query[qid]), 2)}

        # The totals cover every query in the file.
        cost, sum_call_s = _cost(calls), sum(c["latency_s"] for c in calls)
        for entry in per_query.values():
            if "sum_call_s" in entry:
                cost = {k: round(v + entry["cost"].get(k, 0), 6) for k, v in cost.items()}
                sum_call_s += entry["sum_call_s"]
        record = {
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "workers": self.workers,
            "n_items": len(items),
            "n_items_labeled_now": labeled_now,
            "n_items_reused": len(items) - labeled_now,
            "queries": dict(sorted(per_query.items(), key=lambda kv: (len(kv[0]), kv[0]))),
            # Of the record queries' shared passes; aggregate queries report their own.
            "cache_hit_share": _cache_hit_share(calls),
            "cost": cost,
            # wall_s is this run's; sum_call_s covers every stored call, like cost.
            "latency": {"wall_s": round(time.time() - start, 2), "sum_call_s": round(sum_call_s, 2)},
        }
        _atomic_write_json(results_path, record)
        return OracleRun(ground_truth, record, results_path)

    @staticmethod
    def _item_ids(q: OracleQuery, ids: list[str]) -> list[tuple[str, ...]]:
        if not q.join:
            return [(i,) for i in ids]
        ordered = bool(q.join.get("ordered"))
        pairs = itertools.permutations(ids, 2) if ordered else itertools.combinations(ids, 2)
        out = [p if ordered else tuple(sorted(p)) for p in pairs]
        if q.join.get("include_self"):
            out += [(i, i) for i in ids]
        return out

    def _label_item(self, key: str, rows: list[pd.Series], queries: list[OracleQuery],
                    id_col: str, image_dir) -> tuple[dict, list[dict]]:
        """Both passes (unless stored), then each query's check (unless stored for its spec)."""
        group = self._groups[bool(queries[0].join)]
        path = self.oracle_dir / "labels" / f"{key}.json"
        record = json.loads(path.read_text()) if path.exists() else None
        parts = self._input_parts(rows, id_col, image_dir)
        new_calls: list[dict] = []
        if record is None or record["key"] != group.key:
            record = {"key": group.key, "ids": [str(r[id_col]) for r in rows],
                      "passes": {}, "queries": {}, "calls": []}
            messages = self._messages(parts, group.task)
            for name in ("A", "B"):   # in turn, so B reads the input from cache
                out, made = self._call(f"pass_{name.lower()}", self._system, messages,
                                       lambda o: self._check_pass(o, group))
                record["passes"][name] = out
                new_calls += made
            record["calls"] += new_calls
            _atomic_write_json(path, record)

        text = _norm_ws("\n\n".join(p["text"] for p in parts if p["type"] == "text"))
        checked = []
        for q in queries:
            if record["queries"].get(q.id, {}).get("spec_hash") == q.spec_hash:
                continue
            result, made = self._check_query(q, record["passes"], parts, text)
            record["queries"][q.id] = {"spec_hash": q.spec_hash, **result}
            record["calls"] = [c for c in record["calls"] if c.get("query") != q.id]
            checked += [{**c, "query": q.id} for c in made]
        if checked:
            record["calls"] += checked
            _atomic_write_json(path, record)
        return record, new_calls + checked

    def _check_query(self, q: OracleQuery, passes: dict, parts: list[dict], text: str) -> tuple[dict, list[dict]]:
        a, b = passes["A"], passes["B"]
        answers_a = {n: a["conditions"][n]["answer"] for n in q.conditions}
        answers_b = {n: b["conditions"][n]["answer"] for n in q.conditions}
        holds = q.holds(answers_a)
        agree = answers_a == answers_b and (not q.fields or not holds or all(
            self._same(f, a["fields"][f]["value"], b["fields"][f]["value"]) for f in q.fields))
        spans_a = (a.get("spans") or {}).get(q.quote_key, []) if q.span else []
        spans_b = (b.get("spans") or {}).get(q.quote_key, []) if q.span else []
        needs_quote = bool(q.span) and holds
        if agree and needs_quote and not (spans_a or spans_b):
            agree = False   # neither pass quoted: let the resolver find one

        calls: list[dict] = []
        if agree:
            result = {"route": "agree", "answers": answers_a,
                      "fields": {f: a["fields"][f]["value"] for f in q.fields},
                      "spans": [], "note": self._note(a, q)}
            if needs_quote:
                reasoning = lambda p: p["conditions"][q.span["of"]].get("reasoning", "")
                user = prompts.TIDY_USER.format(
                    spec=_norm_ws(q.span["spec"]),
                    reasoning_a=reasoning(a), spans_a=json.dumps(spans_a, ensure_ascii=False),
                    reasoning_b=reasoning(b), spans_b=json.dumps(spans_b, ensure_ascii=False))
                out, calls = self._call("tidy", prompts.TIDY_SYSTEM, [{"role": "user", "content": user}],
                                        self._check_tidy)
                result.update(route="tidy", spans=out["spans"])
        else:
            quoted = [q] if q.span else []
            task = prompts.RESOLVE_TASK.format(
                items=self._items_block(q.conditions, list(q.fields), quoted),
                a=self._annotator(a, q), b=self._annotator(b, q),
                schema=self._schema(q.conditions, q.fields, quoted, resolve=True))
            out, calls = self._call("resolve", self._system, self._messages(parts, task),
                                    lambda o: self._check_resolve(o, q))
            answers = {n: out["conditions"][n]["answer"] for n in q.conditions}
            result = {"route": "resolve", "answers": answers,
                      "fields": {f: out["fields"][f]["value"] for f in q.fields},
                      "spans": (out.get("spans") or []) if q.span and q.holds(answers) else [],
                      "note": self._note(out, q),
                      "sided_with": out.get("sided_with"), "why": out.get("why")}
        result["label"] = q.holds(result["answers"])
        result["spans_missing"] = bool(q.span) and result["label"] and not result["spans"]
        result["verbatim"] = all(_norm_ws(s) in text for s in result["spans"])
        return result, calls

    def _same(self, field: str, x, y) -> bool:
        if self.spec.fields[field].get("type") == "number":
            try:
                return float(x) == float(y)
            except (TypeError, ValueError):
                pass
        return _norm_ws(x).casefold() == _norm_ws(y).casefold()

    @staticmethod
    def _note(out: dict, q: OracleQuery) -> str:
        reasons = [f"{n}: {out['conditions'][n].get('reasoning', '')}" for n in q.conditions]
        reasons += [f"{f}: {out['fields'][f].get('reasoning', '')}" for f in q.fields]
        return " | ".join(reasons)

    @staticmethod
    def _annotator(out: dict, q: OracleQuery) -> str:
        view: dict = {"conditions": {n: out["conditions"][n] for n in q.conditions}}
        if q.fields:
            view["fields"] = {f: out["fields"][f] for f in q.fields}
        if q.span:
            view["spans"] = (out.get("spans") or {}).get(q.quote_key, [])
        return json.dumps(view, indent=2, ensure_ascii=False)

    def _write_ground_truth(self, q: OracleQuery, subset_path, keys: list[str],
                            items: dict, records: dict, id_col: str) -> Path:
        """One row per item, negatives included. Record queries use the columns
        `idx, label, [spans], unusable, note, <condition>_answer..., <field>...`."""
        rows = []
        for key in keys:
            r = records[key]["queries"][q.id]
            ids = items[key]
            row: dict = ({f"left_{id_col}": ids[0], f"right_{id_col}": ids[1]} if q.join
                         else {id_col: ids[0]})
            if q.tests:
                row["label"] = r["label"]
            if q.span:
                row["spans"] = json.dumps(r["spans"], ensure_ascii=False)
            if not q.join:
                row["unusable"] = ""
            row["note"] = r["note"]
            row.update({f"{n}_answer": r["answers"][n] for n in q.conditions})
            # A filter+map query's fields describe only the items that pass.
            row.update({f: r["fields"][f] if r["label"] or not q.tests else "" for f in q.fields})
            rows.append(row)
        path = self.ground_truth_file(subset_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)
        return path


def _display_path(path: str | Path) -> str:
    """`path` relative to the working directory (the repo root) when it is inside it."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)
