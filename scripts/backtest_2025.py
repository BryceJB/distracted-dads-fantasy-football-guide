"""Run and export the 2025 first-breakout development backtest."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fantasy_draft.backtesting import backtest_breakout_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=PROJECT_ROOT / "data" / "cache" / "breakout_2012_2026.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "output" / "backtests",
    )
    args = parser.parse_args()

    if not args.snapshot.is_file():
        raise FileNotFoundError(
            f"Model snapshot not found: {args.snapshot}. Run scripts/refresh_data.py first."
        )

    data = pd.read_parquet(args.snapshot)
    result = backtest_breakout_model(data, test_season=2025)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    exports = {
        "2025_overall.csv": result.overall,
        "2025_by_position.csv": result.by_position,
        "2025_top_k.csv": result.top_k,
        "2025_predictions.csv": result.predictions,
        "2025_walk_forward_validation.csv": result.model_validation,
    }
    for filename, frame in exports.items():
        frame.to_csv(args.output_dir / filename, index=False)

    summary = result.overall.iloc[0]
    print(
        "2025 development backtest | "
        f"players={int(summary['players'])} | positives={int(summary['positives'])} | "
        f"ROC AUC={summary['roc_auc']:.3f} | AP={summary['average_precision']:.3f} | "
        f"AP lift={summary['ap_lift']:.2f}x | Brier={summary['brier_score']:.4f}"
    )
    print("\nBy position")
    print(result.by_position.to_string(index=False))
    print("\nOverall top-K")
    print(
        result.top_k[result.top_k["scope"].eq("overall")][
            ["requested_k", "true_positives", "precision", "recall"]
        ].to_string(index=False)
    )
    print(f"\nExports written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
