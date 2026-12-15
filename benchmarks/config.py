"""Load a benchmark.yaml and resolve its path templates."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import yaml

from benchmarks.paths import BENCHMARKS_DIR, RESULTS_DIR

# Directory name under benchmarks/ for each benchmark, keyed by its `name:` in benchmark.yaml.
_BENCHMARK_DIRS = {
    "SemBench": "SemBench",
    "CUAD": "cuad",
    "Summary of a Haystack": "summary_haystack",
    "Sustainability Reports": "sustainability",
}


def benchmark_yaml_path(benchmark: str) -> Path:
    """Accepts either the benchmark's `name:` (SemBench, CUAD) or its directory name."""
    directory = _BENCHMARK_DIRS.get(benchmark, benchmark)
    return BENCHMARKS_DIR / directory / "benchmark.yaml"


def load_benchmark(benchmark: str | Path) -> dict[str, Any]:
    path = Path(benchmark) if str(benchmark).endswith(".yaml") else benchmark_yaml_path(str(benchmark))
    with path.resolve().open() as handle:
        config = yaml.safe_load(handle)
    config["_path"] = str(path.resolve())
    return config


def build_context(
    config: dict[str, Any],
    *,
    runner: str = "",
    use_case: str = "",
    scale_factor: Any = "",
    query_id: Any = "",
    repo_root: str | Path = "",
) -> dict[str, Any]:
    """The substitution context every path template in a benchmark.yaml is formatted against."""
    return {
        "query_id": query_id,
        "scale_factor": scale_factor,
        "benchmark_dir": str(Path(config["_path"]).parent),
        "results_dir": str(RESULTS_DIR),
        "repo_root": str(repo_root),
        "use_case": use_case,
        "runner": runner,
    }


def format_path(template: str, context: dict[str, Any]) -> Path:
    return Path(template.format(**context))


def load_query(config: dict[str, Any], context: dict[str, Any]) -> tuple[str, str, list[str]]:
    """A query's task prompt, metric and modalities from its use-case config."""
    import tomllib

    source = config["query_source"]
    query_id = str(context["query_id"])
    try:
        task = config["task_prompts"][query_id].strip()
        metric = config["query_metrics"][query_id]
    except KeyError as error:
        raise KeyError(
            f"benchmark.yaml is missing the task prompt or evaluation metric for query {query_id}"
        ) from error
    if source["type"] == "toml":
        path = Path(source["path"].format(**context))
        with path.open("rb") as handle:
            query = tomllib.load(handle)
        return task, metric, query["metadata"].get("modalities", [])
    if source["type"] == "text":
        return task, metric, source.get("modalities", ["text"])
    raise ValueError(f"Unsupported query source type: {source['type']!r}")



# benchmark.yaml's optional oracle keys -> OracleLabel's arguments.
_ORACLE_KEYS = {
    "oracle_queries_path": "queries_path",
    "oracle_dir": "oracle_dir",
    "oracle_ground_truth_path": "ground_truth_path",
}


def oracle_paths(config: dict[str, Any], use_case: str, context: dict[str, Any]) -> dict[str, Any]:
    """OracleLabel's path arguments from benchmark.yaml. Raises if a key is missing, so call it only
    when the oracle is used. The ground-truth path keeps `{subset_stem}` for OracleLabel to fill."""
    declared = {**config, **config["use_cases"][use_case]}
    missing = [key for key in _ORACLE_KEYS if not declared.get(key)]
    if missing:
        raise ValueError(f"{Path(config['_path']).name} declares no {', '.join(missing)}")
    context = {**context, "subset_stem": "{subset_stem}"}
    paths = {arg: declared[key].format(**context) for key, arg in _ORACLE_KEYS.items()}
    return {**paths, "queries_path": Path(paths["queries_path"]), "oracle_dir": Path(paths["oracle_dir"])}


def expose_query_data(config: dict[str, Any], context: dict[str, Any]) -> None:
    """Copy only this query's CSV (and images, if it uses them) into the dataset directory the agent
    sees."""
    dataset = config["dataset"]
    data_dir = format_path(dataset["directory"], context)
    shared_dir = data_dir.with_name(f"{data_dir.name}_shared")
    if not shared_dir.exists():
        return
    for csv in data_dir.glob("*.csv"):
        csv.unlink()
    source_csv = dataset["source_csv"].format(**context)
    shutil.copy2(shared_dir / source_csv, data_dir / source_csv)
    image_subdir = dataset.get("image_subdir", "images")
    if (shared_dir / image_subdir).exists():
        shutil.rmtree(data_dir / image_subdir, ignore_errors=True)
        if "image" in load_query(config, context)[2]:
            shutil.copytree(shared_dir / image_subdir, data_dir / image_subdir)


def results_prefix(
    benchmark: str | Path,
    runner: str,
    *,
    use_case: str = "",
    scale_factor: Any = "",
    query_id: Any = "",
) -> Path:
    """Where one (benchmark, use case, scale factor, query, runner) writes its results."""
    config = load_benchmark(benchmark)
    context = build_context(config, runner=runner, use_case=use_case, scale_factor=scale_factor,
                            query_id=query_id)
    return format_path(config["results_prefix"], context)