"""CLI: python tools/analyze_gex_snapshot.py --csv data/options_snapshot.csv --spot 2600"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gamma_data import SnapshotError, load_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a timestamped options CSV snapshot.")
    parser.add_argument("--csv", required=True, help="Path to options-chain CSV.")
    parser.add_argument("--underlying-price", "--spot", dest="underlying_price", required=True, type=float,
                        help="Underlying futures/spot price in the same units as strikes.")
    parser.add_argument("--pricing-model", choices=("black76", "black_scholes"), default="black76",
                        help="black76 for options on futures (default); black_scholes for spot options.")
    parser.add_argument("--max-age-minutes", type=int, default=30)
    parser.add_argument("--min-contracts", type=int, default=5)
    parser.add_argument("--output", help="Optional JSON output path.")
    args = parser.parse_args()

    try:
        report = load_snapshot(
            args.csv,
            args.underlying_price,
            max_age_seconds=args.max_age_minutes * 60,
            min_contracts=args.min_contracts,
            pricing_model=args.pricing_model,
        ).to_dict()
    except (SnapshotError, ValueError) as exc:
        print(f"GEX INPUT REJECTED: {exc}", file=sys.stderr)
        return 2

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
