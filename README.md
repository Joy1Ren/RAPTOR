# RAPTOR

## Overview
RAPTOR is an agent-driven optimization framework that searches for the best high-quality, low-cost plan. RATPOR iteratively makes tool calls to explore the underlying dataset, write new plans, analyze current plan performance over an optimization subset, and reason over its search trajectory to identify the next high-potential search step. RATPOR can effectively identify high performing plans while incurring low optimization overhead.

<!-- diagram -->

## Installation

Requires Python 3.12+.

```bash
git clone https://github.com/Joy1Ren/RAPTOR.git
cd RAPTOR
pip install -e .                # RAPTOR only
pip install -r requirements.txt # RAPTOR + what the included benchmarks need
```

Set your API keys (OpenAI models go to OpenAI, all others through OpenRouter):

```bash
export OPENAI_API_KEY=...
export OPENROUTER_API_KEY=...
```

## Running an optimization

All runs go through `benchmarks/run_opt.py`, from the repository root. `--agent_type` names the
run; results are written under `results/`.

**With the data sampler** — build a new optimization subset before the search
(`--sample-method` is `one-shot`, `baseline` or `random`):

```bash
python -m benchmarks.run_opt \
    --config benchmarks/cuad/benchmark.yaml \
    --use-case cuad --query-id 2 \
    --agent_type my_run \
    --opt-subsample --sample-method one-shot --sample-size 40
```

**Without the data sampler** — reuse an existing subset (here
`datasubset_opt/Q2_subset_one-shot-1.csv`):

```bash
python -m benchmarks.run_opt \
    --config benchmarks/cuad/benchmark.yaml \
    --use-case cuad --query-id 2 \
    --agent_type my_run \
    --sample-method one-shot --subset-id 1
```

**With oracle labels** — when you have no ground truth, `--oracle-label` labels the
optimization subset with an LLM oracle and scores the search against those labels:

```bash
python -m benchmarks.run_opt \
    --config benchmarks/sustainability/benchmark.yaml \
    --use-case sustainability --query-id 1 \
    --agent_type my_run \
    --sample-method one-shot --subset-id 1 \
    --oracle-label
```

Run `python -m benchmarks.run_opt --help` for all options.

## Using your own data

To run RAPTOR on your own data, add a benchmark folder under `benchmarks/`. A benchmark folder holds a `benchmark.yaml` (queries, dataset and ground-truth
paths), a `quality_evaluator.py` (how a plan's output is scored), and your dataset. 


## Papers

<!-- TODO -->
Experimental results can be found in this Google Drive folder: https://drive.google.com/drive/folders/1s3ILh2eFhORKjDoxKvZyFBVJRyE0NxaC?usp=sharing