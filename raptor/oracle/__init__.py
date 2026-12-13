"""Synthetic ground truth for optimization subsets, for running RAPTOR without real labels.

`OracleLabel` answers the queries of a benchmark's oracle_queries.yaml for every item of the given
subsets and writes one ground-truth CSV per (query, subset). `RAPTOR.run(oracle=...)` scores its
search against that file; the final full-dataset evaluation keeps the benchmark's own labels.
`python -m raptor.oracle.cli --config <benchmark.yaml>` builds the files ahead of time.
"""
from raptor.oracle.oracle_label import OracleLabel, OracleQuery, OracleRun, OracleSpec

__all__ = ["OracleLabel", "OracleQuery", "OracleRun", "OracleSpec"]
