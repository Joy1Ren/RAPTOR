"""The scoring formula shared by baseline and one-shot:

    dense  = minmax(mean over dense field-groups of cosine(embed(dense_query), group_vec))
    sparse = minmax( minmax(BM25(bm25_query, bm25 docs)) + n_keyphrase_hits )
    score  = alpha*sparse + (1 - alpha)*dense
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from raptor.sampling.text import bm25_tokenize, normalize_phrase

__all__ = [
    "ScoredPool",
    "minmax",
    "bm25_scores",
    "dead_bm25_terms",
    "keyphrase_hits",
    "cosine_scores",
    "combine",
    "select_topk",
    "percentiles",
]

_PERCENTILES = (10, 20, 30, 40, 50, 60, 70, 80, 90)


@dataclass
class ScoredPool:
    """Every per-row quantity the report, the results record, and selection need."""

    ids: list[str]
    bm25_raw: np.ndarray
    bm25_norm: np.ndarray
    hits: np.ndarray
    hit_names: list[list[str]]
    dense_raw: np.ndarray
    dense_norm: np.ndarray
    sparse: np.ndarray
    total: np.ndarray
    alpha: float
    live: list[str] = field(default_factory=list)
    # `configured`: what the spec asked to score; `live`: what came back non-degenerate.
    configured: list[str] = field(default_factory=list)
    dead_terms: list[str] = field(default_factory=list)
    zero_hit_keyphrases: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.ids)


def minmax(x: np.ndarray) -> np.ndarray:
    """Scale to [0,1]; all zeros when every value is equal."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def bm25_scores(query: str, docs: Sequence[str]) -> np.ndarray:
    """BM25 relevance of `query` to each document."""
    if not docs:
        return np.zeros(0, dtype=np.float64)
    tokenized = [bm25_tokenize(d) for d in docs]
    query_tokens = bm25_tokenize(query or "")
    # BM25Okapi divides by the average document length, so an empty corpus would raise.
    if not query_tokens or not any(tokenized):
        return np.zeros(len(docs), dtype=np.float64)
    from rank_bm25 import BM25Okapi

    return np.asarray(BM25Okapi(tokenized).get_scores(query_tokens), dtype=np.float64)


def dead_bm25_terms(query: str, docs: Sequence[str]) -> list[str]:
    """Query terms that appear in no document."""
    query_tokens = list(dict.fromkeys(bm25_tokenize(query or "")))
    if not query_tokens:
        return []
    vocabulary: set[str] = set()
    for doc in docs:
        vocabulary.update(bm25_tokenize(doc))
    return [t for t in query_tokens if t not in vocabulary]


def keyphrase_hits(
    phrases: Sequence[str], padded_texts: Sequence[str]
) -> tuple[np.ndarray, list[list[str]]]:
    """Per row: how many distinct keyphrases matched, and which."""
    n = len(padded_texts)
    if not phrases:
        return np.zeros(n, dtype=np.float64), [[] for _ in range(n)]
    needles = [(p, f" {normalize_phrase(p)} ") for p in phrases if normalize_phrase(p)]
    counts = np.zeros(n, dtype=np.float64)
    names: list[list[str]] = []
    for i, text in enumerate(padded_texts):
        matched = [original for original, needle in needles if needle in text]
        names.append(matched)
        counts[i] = len(matched)
    return counts, names


def cosine_scores(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of one query vector against each row of `matrix`."""
    if matrix.size == 0:
        return np.zeros(matrix.shape[0] if matrix.ndim == 2 else 0, dtype=np.float64)
    q = np.asarray(query_vec, dtype=np.float64)
    qn = float(np.linalg.norm(q))
    if qn == 0.0:
        return np.zeros(matrix.shape[0], dtype=np.float64)
    m = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(m, axis=1)
    # A zero-norm row (nothing embedded) scores 0 rather than producing a nan.
    safe = np.where(norms == 0.0, 1.0, norms)
    # Some BLAS backends (Accelerate) raise spurious FPE flags from matmul; nan_to_num below is
    # the actual guard.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sims = (m @ q) / (safe * qn)
    sims = np.nan_to_num(sims, nan=0.0, posinf=0.0, neginf=0.0)
    return np.where(norms == 0.0, 0.0, sims)


def combine(
    *,
    ids: Sequence[str],
    bm25_raw: np.ndarray,
    hits: np.ndarray,
    hit_names: list[list[str]],
    dense_raw: np.ndarray,
    alpha: float,
    live: Sequence[str],
    configured: Sequence[str] = (),
    dead_terms: Sequence[str] = (),
    zero_hit_keyphrases: Sequence[str] = (),
) -> ScoredPool:
    bm25_norm = minmax(bm25_raw)
    sparse = minmax(bm25_norm + hits)
    dense_norm = minmax(dense_raw)
    has_sparse = bool(np.any(sparse != 0.0))
    has_dense = bool(np.any(dense_norm != 0.0))
    if has_sparse and has_dense:
        total = alpha * sparse + (1.0 - alpha) * dense_norm
    elif has_sparse:
        total = sparse
    elif has_dense:
        total = dense_norm
    else:
        total = np.zeros(len(ids), dtype=np.float64)
    return ScoredPool(
        ids=list(ids),
        bm25_raw=np.asarray(bm25_raw, dtype=np.float64),
        bm25_norm=bm25_norm,
        hits=np.asarray(hits, dtype=np.float64),
        hit_names=hit_names,
        dense_raw=np.asarray(dense_raw, dtype=np.float64),
        dense_norm=dense_norm,
        sparse=sparse,
        total=total,
        alpha=alpha,
        live=list(live),
        configured=list(configured),
        dead_terms=list(dead_terms),
        zero_hit_keyphrases=list(zero_hit_keyphrases),
    )


def select_topk(pool: ScoredPool, k: int, exclude: Sequence[str] = ()) -> list[str]:
    """The k highest-scoring ids not in `exclude`."""
    if k <= 0 or not pool.ids:
        return []
    order = np.argsort(-pool.total, kind="stable")
    if not exclude:
        return [pool.ids[i] for i in order[:k]]
    skip = set(exclude)
    out: list[str] = []
    for i in order:
        rid = pool.ids[i]
        if rid in skip:
            continue
        out.append(rid)
        if len(out) == k:
            break
    return out


def percentiles(x: np.ndarray, ps: Sequence[int] = _PERCENTILES) -> dict[str, float]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return {f"p{p}": 0.0 for p in ps}
    values = np.percentile(arr, ps)
    return {f"p{p}": round(float(v), 6) for p, v in zip(ps, values)}


def summarize(pool: ScoredPool) -> dict:
    """Per-round score summary for the components the spec used."""
    def _range(x: np.ndarray) -> dict[str, float]:
        arr = np.asarray(x, dtype=np.float64)
        if arr.size == 0:
            return {"min": 0.0, "max": 0.0}
        return {"min": round(float(arr.min()), 6), "max": round(float(arr.max()), 6)}

    configured = set(pool.configured)
    out: dict = {"n_pool": len(pool), "live_components": pool.live}
    if "bm25" in configured:
        out["bm25_norm_pct"] = percentiles(pool.bm25_norm)
        out["bm25_raw_range"] = _range(pool.bm25_raw)
        out["dead_bm25_terms"] = pool.dead_terms
    if "keyphrase" in configured:
        histogram: dict[str, int] = {}
        for h in pool.hits.astype(int).tolist():
            histogram[str(h)] = histogram.get(str(h), 0) + 1
        out["keyphrase_hit_histogram"] = histogram
        out["zero_hit_keyphrases"] = pool.zero_hit_keyphrases
    if "dense" in configured:
        out["dense_norm_pct"] = percentiles(pool.dense_norm)
        out["dense_raw_range"] = _range(pool.dense_raw)
    out["total_pct"] = percentiles(pool.total)
    return out
