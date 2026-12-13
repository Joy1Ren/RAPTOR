"""System prompt and user-message builder for one-shot mode's spec call."""
from __future__ import annotations

import pandas as pd

from raptor.sampling.constants import (
    IMAGE_FIELD,
    MAX_KEYPHRASES,
    PREVIEW_CELL_CHARS,
    PREVIEW_ROWS,
)

__all__ = [
    "SCORING_EXPLAINER",
    "SPEC_SYSTEM",
    "spec_system",
    "REPROMPT",
    "build_spec_user",
    "schema_block",
    "preview_block",
]


# Shown to the model in the spec prompt, so the scores it is choosing between come with the
# formula that produces them.
SCORING_EXPLAINER = """\
Every row that survives the filter is scored:

  bm25_norm = minmax(BM25(bm25_query, text of bm25_columns))
  hits      = how many DISTINCT keyphrases appear in keyphrase_columns (each counts once)
  sparse    = minmax(bm25_norm + hits)
  dense     = minmax(cosine(embed(dense_query), embedding of dense_columns))
  score     = alpha * sparse + (1 - alpha) * dense

The k highest-scoring rows become the subset. Both `sparse` and `dense` are rescaled to [0,1],
so alpha genuinely trades one against the other.

Any scorer can be turned OFF by leaving its query empty ("") or its columns empty ([]). A
scorer that is off is dropped from the formula rather than contributing zero, and the remaining
half is used on its own -- so dense-only retrieval is `score = dense`, not `(1-alpha) * dense`.
Turn one off when it would only add noise.

Turning ALL of them off is a legitimate answer. It means "this query gives no reason to prefer
one row over another", and the subset is then drawn uniformly at random."""


_SPEC_FIELDS = """\
  "filter":            a Python boolean expression over a variable named `row`, e.g.
                       "row[\\"price\\"] <= 500", or null. Use ONLY deterministic column
                       predicates -- comparisons, membership. Never anything requiring an
                       image or free text to be understood; that is what the other fields
                       are for.
                       Its job is to DROP ROWS THAT CARRY NO USABLE SIGNAL for this query:
                       rows the query's own stated precondition excludes, or rows that cannot
                       be judged at all because the field the query is about is missing or
                       empty. It is NOT a relevance filter. Do not use it to narrow the table
                       to rows you expect to match -- ranking relevance is what the three
                       scorers are for, and a row that clearly does not match is useful
                       evidence, not noise. Filtered rows are deleted from the pool outright
                       and can never be selected or scored. Prefer null when unsure.
  "bm25_query":        a phrase of the distinct, discriminative KEYWORDS to match on. Lexical,
                       not grammatical -- no query framing, no instructions. "" turns BM25 off.
  "keyphrases":        up to a few exact phrases. Each one that appears in a row adds a full
                       point, so these are strong "this row contains the thing" signals. Use
                       0-4; beyond that the score degenerates into a keyword count. [] uses none.
  "dense_query":       a fluent descriptive phrase for the embedding model. This should NOT be
                       the same string as bm25_query -- it can carry compound meaning and
                       relationships that a bag of keywords cannot. "" turns the dense half off.
  "bm25_columns":      which columns BM25 reads. [] turns BM25 off; omit the field for all
                       text columns.
  "keyphrase_columns": which columns the keyphrases are matched against.
  "dense_columns":     which columns are embedded and compared to dense_query.
  "alpha":             0.0-1.0, the weight on the sparse (lexical) half. 0.5 is a fair start;
                       raise it when the query hinges on specific words, lower it when it
                       hinges on meaning.
  "rationale":         one or two sentences on why this spec should find the right rows."""


_SHARED_GUIDANCE = """\
Choosing columns matters. The three scorers do not have to read the same columns, and they do
not all have to run -- an image-only question has nothing for BM25 to match, and a question
about meaning rather than wording is often better served by the dense half alone.

DECIDE FIRST WHETHER TARGETING HELPS AT ALL. Many tasks apply to every row equally or can perform well
on any random subset. When that is the case, return every field empty:

  {"filter": null, "bm25_query": "", "dense_query": "", "keyphrases": [],
   "bm25_columns": [], "keyphrase_columns": [], "dense_columns": [], "alpha": 0.5,
   "rationale": "the reasoning"}

You are NOT expected to always find something to target, and an empty spec is not a failure or
a non-answer.

Write dense_query as PURELY POSITIVE -- only what you want.Drop the excluded thing entirely, or
express it as a `filter` instead.
  good: "a black leather couch"      bad: "a couch that is not green"
  good: "a coffee table"               bad: "a table, excluding desks"

BM25 scores are relative to the rows being ranked, so a term that appears in every row carries
almost no weight, and a term in no row carries none at all. Prefer distinctive words.

FILTER NARROWLY OR NOT AT ALL. The sampled subset is what a downstream optimizer measures candidate
query plans on. A filter that pre-narrows to likely matches throws away useful signal from ambiguous
rows or clearly negative rows. Only use a filter to remove irrelevant rows (e.g., not the type of
datapoint that the query is about)."""


_STRATA_GUIDANCE = """\
ONE PLAN, ONE OR SEVERAL STRATA. The default is a single spec that takes all {k} rows. But a
query sometimes needs several *different kinds* of row represented, and a single ranking cannot
deliver that: whichever idea scores highest takes every slot, and the others are squeezed out
entirely. When that is the case, split the subset into strata and say how many rows each gets.

Reach for strata when the query:
  - names two or more distinct conditions, categories or cases that a plan must handle;
  - compares or relates groups, so the subset needs members of each;
  - has an obvious majority case plus rarer ones worth testing against;

Use one stratum when the query is about a single idea. More strata is not better -- each one
gets fewer rows, and a stratum with one or two rows is a weak sample of anything.

  {"strata": [
     {"label": "<short name>", "m": <rows>, ...spec fields...},
     {"label": "<short name>", "m": <rows>, ...spec fields...}
   ]}

The "m" values MUST sum to exactly {k}, the total subset size. Each stratum has its own
filter, queries, columns and alpha -- they are independent retrievals over the same table. A
row already taken by an earlier stratum is skipped by later ones, so strata never duplicate
rows; overlapping strata just means the later ones reach further down their own ranking.

Give every stratum a short "label" naming the idea it covers, so the rows it selects can be
read back against your intent."""


SPEC_SYSTEM = f"""\
You choose how to retrieve a small, informative evaluation subset for a data query.

A downstream optimizer compares candidate query plans by running them on a subset of a large
table. Your job is to write a retrieval spec that surfaces at least a few rows
that the query is actually about. Not all retrievals need to be successful -- some queries
have few rows that are relevant.

{SCORING_EXPLAINER}

{_STRATA_GUIDANCE}

Return EXACTLY ONE fenced ```json``` block. Either a single spec:

{{
{_SPEC_FIELDS}
}}

or a stratified plan, where each entry carries those same fields plus "m" and "label":

{{"strata": [{{"label": "...", "m": <rows>, ...}}, ...]}}

{_SHARED_GUIDANCE}

Keyphrases match whole words contiguously: "crew neck" matches "a crew neck tee" but not "a
crew of sailors", and "dress" does not match "dressing". At most {MAX_KEYPHRASES} are kept.

Emit the JSON block and nothing else."""


def spec_system(sample_size: int) -> str:
    """SPEC_SYSTEM with the subset size filled in.

    The allocation constraint has to name a real number -- "the m values must sum to 10" is a
    rule a model can check itself against, while "must sum to k" is one it can only guess at.
    """
    return SPEC_SYSTEM.replace("{k}", str(sample_size))


REPROMPT = (
    "Could not parse your reply: {detail}. Re-send EXACTLY ONE ```json``` block holding a "
    "single object, with no text outside the block."
)


def schema_block(df: pd.DataFrame, id_col: str, *, has_images: bool) -> str:
    lines = [f"  {c} ({df[c].dtype})" for c in df.columns]
    if has_images:
        lines.append(
            f"  {IMAGE_FIELD} (image) — the row's picture. Valid only in dense_columns; it is "
            "embedded and compared to dense_query like any other field."
        )
    return "Columns:\n" + "\n".join(lines)


def preview_block(
    df: pd.DataFrame, *, n_rows: int = PREVIEW_ROWS, cell_chars: int = PREVIEW_CELL_CHARS
) -> str:
    """The first `n_rows` rows, one `column: value` line each, every cell capped.

    One line per column rather than a single truncated `str(row.to_dict())`: on a wide table
    the dict form spends its whole budget on the first two or three columns and silently drops
    the rest, which is exactly the information needed to choose columns.
    """
    chunks = []
    for pos, (_, row) in enumerate(df.head(n_rows).iterrows(), start=1):
        lines = [f"row {pos}:"]
        for col in df.columns:
            value = row[col]
            rendered = "<NA>" if pd.isna(value) else str(value)
            if len(rendered) > cell_chars:
                rendered = f"{rendered[:cell_chars]}… (+{len(rendered) - cell_chars:,} chars)"
            lines.append(f"  {col}: {rendered}")
        chunks.append("\n".join(lines))
    return (
        f"First {len(chunks)} rows (each value truncated to {cell_chars} chars):\n"
        + "\n".join(chunks)
    )


def build_spec_user(
    *,
    query_text: str,
    df: pd.DataFrame,
    id_col: str,
    has_images: bool,
    sample_size: int,
    n_rows: int = PREVIEW_ROWS,
    cell_chars: int = PREVIEW_CELL_CHARS,
) -> str:
    return "\n\n".join([
        f"Query:\n{query_text}",
        schema_block(df, id_col, has_images=has_images),
        preview_block(df, n_rows=n_rows, cell_chars=cell_chars),
        f"The table has {len(df):,} rows; {sample_size} of them will be selected.\n"
        "Return the JSON plan.",
    ])
