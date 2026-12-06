"""Command-line entry point for reproducible local analysis generation."""
from __future__ import annotations

import json

from .artifacts import run_analysis


def main() -> int:
    result = run_analysis()
    print(json.dumps(result["manifest"], indent=2, default=str))
    print("\nHoldout model metrics")
    print(result["metrics"].to_string(index=False))
    print("\nLinear feature ablation")
    print(result["ablation"].to_string(index=False))
    print("\nRandom forest permutation importance")
    print(result["importance"].to_string(index=False))
    return 0
