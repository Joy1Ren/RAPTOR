"""Row-text helpers shared by BM25, keyphrase and embedding scoring."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable, Sequence

import pandas as pd

from raptor.sampling.constants import IMAGE_FIELD

__all__ = [
    "bm25_tokenize",
    "normalize_phrase",
    "row_text",
    "row_keyphrase_text",
    "all_text_columns",
    "resolve_columns",
    "column_fingerprint",
    "norm_id",
    "norm_id_series",
]

_BM25_NON_ALNUM = re.compile(r"[^a-z0-9\s]")


def bm25_tokenize(text: str) -> list[str]:
    """Lowercase, strip non-alphanumeric characters, split on whitespace."""
    return _BM25_NON_ALNUM.sub(" ", text.lower()).split()


_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_phrase(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def row_text(row: pd.Series, cols: Sequence[str]) -> str:
    """A row's text over `cols`, skipping missing cells."""
    parts = []
    for col in cols:
        if col == IMAGE_FIELD or col not in row.index:
            continue
        value = row[col]
        if pd.isna(value):
            continue
        parts.append(str(value))
    return " ".join(parts)


def row_keyphrase_text(row: pd.Series, cols: Sequence[str]) -> str:
    """Normalized, space-padded row text for full-word phrase matching."""
    return f" {normalize_phrase(row_text(row, cols))} "


def all_text_columns(df: pd.DataFrame, id_col: str) -> list[str]:
    """Every non-numeric column except the id column, in DataFrame order."""
    return [
        c
        for c in df.columns
        if c != id_col and not pd.api.types.is_numeric_dtype(df[c])
    ]


def resolve_columns(
    requested: Any,
    *,
    df: pd.DataFrame,
    default: Sequence[str],
    field: str,
    allow_image: bool = False,
    has_images: bool = False,
    allow_empty: bool = False,
) -> tuple[list[str], list[str]]:
    """Validate one scorer's column list. With `allow_empty`, `[]` turns the scorer off."""
    warnings: list[str] = []
    if requested is None or (isinstance(requested, str) and requested.strip().lower() == "all"):
        return list(default), warnings
    if allow_empty and isinstance(requested, (list, tuple)) and len(requested) == 0:
        return [], warnings
    if isinstance(requested, str):
        requested = [requested]
    if not isinstance(requested, (list, tuple)):
        warnings.append(f"{field}: expected a list of column names, got {type(requested).__name__}; used all text columns")
        return list(default), warnings

    known = set(df.columns)
    out: list[str] = []
    for raw in requested:
        name = str(raw)
        if name == IMAGE_FIELD:
            if not allow_image:
                warnings.append(f"{field}: {IMAGE_FIELD} is only valid for dense_columns; dropped")
            elif not has_images:
                warnings.append(f"{field}: {IMAGE_FIELD} dropped, this query has no images")
            else:
                out.append(name)
            continue
        if name not in known:
            warnings.append(f"{field}: unknown column {name!r} dropped")
            continue
        out.append(name)

    # Drop repeats (order kept), so fingerprints are stable.
    out = list(dict.fromkeys(out))
    if not out:
        warnings.append(f"{field}: no usable columns left; used all text columns")
        return list(default), warnings
    return out, warnings


def column_fingerprint(cols: Iterable[str]) -> str:
    """Short hash of an ordered column list."""
    joined = "\x1f".join(str(c) for c in cols)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]


_seen_float_id_warning = False


def norm_id(value: Any) -> str:
    """Normalize an id to a string ('10110.0' -> '10110')."""
    global _seen_float_id_warning
    if isinstance(value, float):
        if value.is_integer():
            if not _seen_float_id_warning:
                _seen_float_id_warning = True
                print(
                    "[sampling] id column holds floats; normalizing e.g. 10110.0 -> '10110' so "
                    "ids match the embedding cache. Read the CSV with dtype={id_col: str} to "
                    "avoid the conversion entirely."
                )
            return str(int(value))
        return str(value)
    return str(value)


def norm_id_series(series: pd.Series) -> pd.Series:
    return series.map(norm_id)
