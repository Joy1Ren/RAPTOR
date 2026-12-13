"""Prompt templates for the oracle. The benchmark-specific text (conditions, fields, quote
instructions, aggregate queries and insight guidelines) comes from oracle_queries.yaml.

Every call that carries the input sends ORACLE_SYSTEM, then the input, then its task, so passes and
resolves share a cached prefix.
"""
from __future__ import annotations

ORACLE_SYSTEM = """\
You are an expert annotator producing ground-truth labels for {record_noun}s. Read the entire \
input carefully before answering: the evidence may be anywhere in it. Ground your answer from the input."""

PASS_TASK = """\
Answer every item below about the input above.

{items}

For each condition, write "reasoning" first, then "answer":
- reasoning: Concisely explain the decision and point to the parts of the input it rests on. Do not \
repeat a quote you give under "spans".
- answer: for a yes/no condition, true if it holds and false if not. For a count, the integer the \
condition describes, or null if the input does not report it; say in the reasoning what you counted.
For each field, write "reasoning", then "value".
For each quote whose condition you answered true, give a list of quotes that follow its \
instructions, each copied verbatim from the input. Otherwise give an empty list.

Reply with one ```json block:
{schema}"""

RESOLVE_TASK = """\
Two annotators answered the items below about the input above independently, and they disagree. \
Decide the final answers yourself from the input; treat their reasoning only as leads.

{items}

Annotator A:
{a}

Annotator B:
{b}

Answer in the same way as the annotators: "reasoning" first, then "answer" (or "value" for a \
field). If the quote's condition holds, give one quote, or two if they cover different passages \
that each satisfy its instructions, copied character for character from the input and trimmed \
of irrelevant text but never below what its instructions require. Also give "sided_with" ("A", \
"B" or "neither") and "why" (one or two sentences).

Reply with one ```json block:
{schema}"""

TIDY_SYSTEM = """\
You tidy the quotes that support a ground-truth label. You are given the instructions a quote must \
follow and the quotes two annotators gave, with their reasoning. Remove text before and after a \
quote only where it is irrelevant, and never trim below what the instructions require: read alone, \
the quote must still state the fact and justify the verdict, so keep the complete phrase or \
sentence (or list line) it sits in. When unsure, keep more. Never add, reword or join text. If the \
quotes cover the same passage, return one quote. If they cover different passages that each \
satisfy the instructions, return both.

Reply with one ```json block:
{"spans": ["..."]}"""

TIDY_USER = """\
Quote instructions: {spec}

Annotator A reasoning: {reasoning_a}
Annotator A quotes: {spans_a}

Annotator B reasoning: {reasoning_b}
Annotator B quotes: {spans_b}"""

REPROMPT = "Your reply could not be used: {detail}. Reply again with one ```json block in the format asked."

# -- aggregate queries: replies follow a strict JSON schema --------------------------------------

INSIGHT_TASK = """\
{query}

What makes a good insight:
{guidelines}

Give exactly {n} insights. For each, write the insight, then list in "documents" the id of every \
{record_noun} above that supports it."""

MERGE_SYSTEM = """\
You merge two annotators' candidate insights into the final ground-truth insights of a summary. \
You do not see the documents; each candidate shows how many documents its annotator cited for it."""

MERGE_USER = """\
Query:
{query}

What makes a good insight:
{guidelines}

Annotator A:
{a}

Annotator B:
{b}

Return exactly {n} insights:
- Two candidates that make the same main point become one insight. Keep the fuller version: its \
concrete details and any reason, effect or significance either gives, unless they conflict; where \
they conflict, keep the version cited by more documents.
- Choose points both annotators found first, then points cited by more documents.
- Split a candidate only when it joins ideas that could each stand as their own insight; drop one \
that is too broad or off the topic.
- Write each insight as one sentence, using only what the candidates say."""

CITE_TASK = """\
Query:
{query}

Insights:
{insights}

For each insight, decide whether the {record_noun} above supports it. It does if it states the \
insight's main point, in any wording; it need not repeat every detail. It does not if it only \
touches the same topic, or makes a different point about it. Judge each insight on its own: a \
{record_noun} may support several or none. Write "reasoning" (one sentence) first, then \
"supported"."""
