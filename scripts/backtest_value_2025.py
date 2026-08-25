"""Run the retrospective 2025 FFC-ADP value-model development backtest."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_draft.sources import fetch_ffc_adp
from fantasy_draft.value_backtesting import (
    RETROSPECTIVE_LABEL,
    run_historical_value_backtest,
)


SEASON = 2025
LEAGUE_TEAMS = 12
SNAPSHOT_PATH = ROOT / "data" / "cache" / "breakout_2012_2026.parquet"
OUTPUT_DIR = ROOT / "output" / "analysis"


def main() -> None:
    if not SNAPSHOT_PATH.is_file():
        raise FileNotFoundError(
            f"Model snapshot is missing: {SNAPSHOT_PATH}. Run scripts/refresh_data.py first."
        )

    # Network and cache behavior stays here; the backtest core receives only
    # dataframes and therefore remains deterministic and testable.
    market = fetch_ffc_adp("ppr", LEAGUE_TEAMS, SEASON)
    snapshot = pd.read_parquet(SNAPSHOT_PATH)
    result = run_historical_value_backtest(
        snapshot,
        market.frame,
        season=SEASON,
        league_teams=LEAGUE_TEAMS,
        importance_repeats=0,
        driver_count=0,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "players": OUTPUT_DIR / "value_backtest_2025_players.csv",
        "summary": OUTPUT_DIR / "value_backtest_2025_summary.csv",
        "by_round": OUTPUT_DIR / "value_backtest_2025_by_round.csv",
        "value_buckets": OUTPUT_DIR / "value_backtest_2025_value_buckets.csv",
        "model_validation": OUTPUT_DIR / "value_backtest_2025_model_validation.csv",
    }
    result.players.to_csv(outputs["players"], index=False)
    result.summary.to_csv(outputs["summary"], index=False)
    result.by_round.to_csv(outputs["by_round"], index=False)
    result.by_value_bucket.to_csv(outputs["value_buckets"], index=False)
    result.model_validation.to_csv(outputs["model_validation"], index=False)

    summary = result.summary.iloc[0]
    print(RETROSPECTIVE_LABEL)
    print(
        f"FFC market rows: {int(summary['market_players'])} | "
        f"model coverage: {summary['model_coverage']:.1%} | "
        f"outcome coverage: {summary['outcome_coverage']:.1%} | "
        f"positive-edge precision: {summary['model_value_precision']:.1%}"
    )
    print(f"Market source: {market.source_url}")
    for path in outputs.values():
        print(path)


if __name__ == "__main__":
    main()
