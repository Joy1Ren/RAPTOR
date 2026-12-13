"""Tunables and defaults for the data sampler.

Following the codebase convention, policy constants live as module-level names rather than in
a shared config file (see `benchmarks/run_opt.py`'s MODEL/MAX_STEPS block).
"""
from __future__ import annotations

# Base seed for the sampler's random draws (random mode, filter top-ups).
SUBSET_SEED = 42

# Rows in the optimization subset when the caller does not say.
DEFAULT_SAMPLE_SIZE = 40

# Model one-shot mode writes its retrieval spec with, and the reasoning effort it is called at.
DEFAULT_SAMPLER_MODEL = "openai/gpt-6-luna"
DEFAULT_SAMPLER_REASONING_EFFORT = "medium"

# Embedding model the sampler scores rows with.
DEFAULT_EMBEDDING_MODEL = "google/gemini-embedding-2"

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_SAMPLE_SIZE",
    "DEFAULT_SAMPLER_MODEL",
    "DEFAULT_SAMPLER_REASONING_EFFORT",
    "SUBSET_SEED",
    "IMAGE_FIELD",
    "MODES",
    "DEFAULT_ALPHA",
    "DEFAULT_EMBED_WORKERS",
    "MAX_KEYPHRASES",
    "PREVIEW_ROWS",
    "PREVIEW_CELL_CHARS",
    "RESULTS_SCHEMA_VERSION",
]

# Pseudo-column naming the image modality. The agent may name it in `dense_columns` alongside
# real columns; it is never a real DataFrame column.
IMAGE_FIELD = "__image__"

# Embedding is network-bound, so concurrency here is close to a linear speedup. Recorded
# with every run: a latency figure means nothing without the worker count behind it.
DEFAULT_EMBED_WORKERS = 10

MODES = ("baseline", "one-shot", "random")

DEFAULT_ALPHA = 0.5

# Beyond a handful, keyphrases stop being a precision signal and turn `sparse` into a raw
# keyword count.
MAX_KEYPHRASES = 12

# The schema preview shown when asking for the spec.
PREVIEW_ROWS = 5
PREVIEW_CELL_CHARS = 100

# Bumped when the sampling_results.json record shape changes incompatibly.
RESULTS_SCHEMA_VERSION = 2
