from __future__ import annotations

from pathlib import Path

BENCHMARKS_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARKS_DIR.parent
WORKSPACE_ROOT = REPO_ROOT.parent
RESULTS_DIR = REPO_ROOT / "results"
ANALYSIS_DIR = REPO_ROOT / "analysis"
