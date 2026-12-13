"""LLM-guided selection of the optimization subset.

`RAPTOR` scores every candidate query plan against a small fixed subset of rows rather
than the full table, so that subset decides what the optimizer can see: a subset that misses
the rows a query targets makes every plan look alike. `DataSampler` builds it in one of three
modes:

  baseline           BM25 + embedding cosine over the raw query text. No LLM call.
  one-shot           One LLM call writes a scoring spec -- separate lexical and semantic
                     queries, keyphrases, an optional row filter, and which columns each
                     scorer reads. The default.
  random             A seeded uniform draw of `sample_size` rows. No LLM call, no scoring --
                     the no-signal floor the other two are measured against.

Baseline and one-shot share a single scoring core; they differ only in who writes the spec.

Every run writes the subset CSV (the only artifact the optimizer reads), a per-row scores CSV,
a cost record in sampling_results.json, and — for one-shot — a prompt trace. `RAPTOR.run`
builds the subset itself when it is given a `DataSampler` (or nothing) instead of a subset
path; `python -m raptor.sampling.cli --config <benchmark.yaml>` builds it ahead of time so the
same subset can be optimized against repeatedly.

See `data_sampler.py` for the orchestration and `scoring.py` for the formula.
"""
from raptor.sampling.constants import IMAGE_FIELD, MODES
from raptor.sampling.data_sampler import DataSampler
from raptor.sampling.results import SamplingResult, mode_subset_path, subset_label
from raptor.sampling.spec import SamplingSpec, ScorerColumns

__all__ = [
    "DataSampler",
    "SamplingResult",
    "mode_subset_path",
    "subset_label",
    "SamplingSpec",
    "ScorerColumns",
    "IMAGE_FIELD",
    "MODES",
]
