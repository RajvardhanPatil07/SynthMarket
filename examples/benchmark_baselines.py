"""Run the leakage-safe Model Arena on a dated CSV or a simulated fixture."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from synthmarket.benchmark import run_research_benchmark
from synthmarket.research import STATISTICAL_MODELS, sample_market


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="Dated CSV containing positive prices")
    parser.add_argument("--close-column", default="Close")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--paths", type=int, default=20)
    parser.add_argument("--models", nargs="+", default=list(STATISTICAL_MODELS))
    args = parser.parse_args()
    if args.csv:
        frame = pd.read_csv(args.csv, index_col=0, parse_dates=True)[[args.close_column]]
        source = "user-provided CSV"
    else:
        frame = sample_market()[["Close"]]
        source = "simulated fixture, not real market data"
    result = run_research_benchmark(
        frame, args.models, seeds=(args.seed, args.seed + 1, args.seed + 2),
        n_paths=args.paths, horizon=min(30, int(len(frame) * .15) - 2),
    )
    print(json.dumps({"source": source, **result}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
