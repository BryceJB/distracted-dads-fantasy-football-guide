from __future__ import annotations

import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_draft.assessments import add_position_tiers, assign_ranking_tiers, build_risk_assessment
from fantasy_draft.modeling import train_breakout_model
from fantasy_draft.pdf_reports import build_risk_assessment_pdf, build_tiered_rankings_pdf
from fantasy_draft.rankings import aggregate_rankings, normalize_rankings
from fantasy_draft.sources import (
    fetch_fantasypros_adp,
    fetch_fantasypros_rankings,
    fetch_ffc_adp,
    fetch_gng_rankings,
    fetch_mfl_adp,
    fetch_sleeper_rankings,
)


OUTPUT_DIR = ROOT / "output" / "pdf"
MODEL_SNAPSHOT = ROOT / "data" / "cache" / "breakout_2012_2026.parquet"


def main() -> None:
    season = 2026
    scoring = "PPR"
    teams = 12
    results = [
        fetch_ffc_adp("ppr", teams, season),
        fetch_gng_rankings("ppr"),
        fetch_sleeper_rankings(),
    ]
    if os.environ.get("INCLUDE_MFL_SOURCE", "").strip().lower() in {"1", "true", "yes"}:
        results.append(fetch_mfl_adp("ppr", teams, season))
    fantasypros_key = os.environ.get("FANTASYPROS_API_KEY", "cache-only")
    for fetcher in (fetch_fantasypros_rankings, fetch_fantasypros_adp):
        try:
            results.append(fetcher(fantasypros_key, season, scoring))
        except Exception as exc:
            print(f"Skipping cached FantasyPros export: {exc}")

    normalized = [normalize_rankings(result.frame, result.spec.label) for result in results]
    weights = {
        str(frame["source"].iloc[0]): 0.75 if "Sleeper" in str(frame["source"].iloc[0]) else 1.0
        for frame in normalized
    }
    board = aggregate_rankings(normalized, weights)
    tiered = assign_ranking_tiers(board, max_tier_size=teams, min_rank_gap=2.0)
    tiered = add_position_tiers(tiered, max_tier_size=teams, min_rank_gap=2.0)
    source_names = tuple(result.spec.label for result in results)

    if not MODEL_SNAPSHOT.exists():
        raise FileNotFoundError(f"Model snapshot is missing: {MODEL_SNAPSHOT}")
    model_result = train_breakout_model(pd.read_parquet(MODEL_SNAPSHOT), season)
    assessment = build_risk_assessment(tiered, model_result.predictions)
    ranked = assessment[assessment["aggregate_rank"].notna()]
    unranked = (
        assessment[assessment["aggregate_rank"].isna()]
        .sort_values("breakout_probability", ascending=False, na_position="last")
        .head(25)
    )
    risk_report = pd.concat([ranked, unranked], ignore_index=True, sort=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tier_path = OUTPUT_DIR / "tiered_rankings_2026_ppr.pdf"
    risk_path = OUTPUT_DIR / "breakout_risk_assessment_2026.pdf"
    tier_path.write_bytes(
        build_tiered_rankings_pdf(
            tiered,
            season=season,
            scoring=scoring,
            league_teams=teams,
            source_names=source_names,
        )
    )
    risk_path.write_bytes(
        build_risk_assessment_pdf(
            risk_report,
            season=season,
            scoring=scoring,
            source_names=source_names,
            importance=model_result.importance,
            validation=model_result.validation,
        )
    )
    print(f"Wrote {tier_path} ({len(tiered)} players)")
    print(f"Wrote {risk_path} ({len(risk_report)} rows)")


if __name__ == "__main__":
    main()
