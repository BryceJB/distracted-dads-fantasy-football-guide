"""Build the all-player draft-value PDF from cached/live project sources."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tomllib

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fantasy_draft.assessments import (
    add_position_tiers,
    assign_ranking_tiers,
    build_value_assessment,
)
from fantasy_draft.pdf_reports import build_value_assessment_pdf
from fantasy_draft.rankings import (
    aggregate_rankings,
    attach_adp_consensus,
    normalize_rankings,
)
from fantasy_draft.sources import (
    fetch_fantasypros_adp,
    fetch_fantasypros_rankings,
    fetch_ffc_adp,
    fetch_gng_rankings,
    fetch_mfl_adp,
    fetch_sleeper_rankings,
)
from fantasy_draft.success_modeling import train_success_model


OUTPUT_DIR = ROOT / "output" / "pdf"
ANALYSIS_DIR = ROOT / "output" / "analysis"
MODEL_SNAPSHOT = ROOT / "data" / "cache" / "breakout_2012_2026.parquet"


def _fantasypros_key() -> str:
    environment_key = os.environ.get("FANTASYPROS_API_KEY", "").strip()
    if environment_key:
        return environment_key
    secrets_path = ROOT / ".streamlit" / "secrets.toml"
    if not secrets_path.is_file():
        return ""
    try:
        payload = tomllib.loads(secrets_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return ""
    return str(payload.get("FANTASYPROS_API_KEY", "")).strip()


def _aggregate_board(season: int, teams: int) -> tuple[pd.DataFrame, tuple[str, ...]]:
    results = [
        fetch_ffc_adp("ppr", teams, season),
        fetch_gng_rankings("ppr"),
        fetch_sleeper_rankings(),
    ]
    if os.environ.get("INCLUDE_MFL_SOURCE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        results.append(fetch_mfl_adp("ppr", teams, season))
    fantasypros_key = _fantasypros_key()
    if fantasypros_key:
        for fetcher in (fetch_fantasypros_rankings, fetch_fantasypros_adp):
            try:
                results.append(fetcher(fantasypros_key, season, "PPR"))
            except Exception as exc:
                print(f"Skipping FantasyPros export: {exc}")

    normalized = [
        normalize_rankings(result.frame, result.spec.label) for result in results
    ]
    weights = {
        str(frame["source"].iloc[0]): (
            0.75 if "Sleeper" in str(frame["source"].iloc[0]) else 1.0
        )
        for frame in normalized
    }
    board = aggregate_rankings(normalized, weights)
    adp_frames = [
        frame
        for frame, result in zip(normalized, results, strict=True)
        if result.spec.kind == "adp"
    ]
    board = attach_adp_consensus(board, adp_frames, weights)
    board = assign_ranking_tiers(board, max_tier_size=teams, min_rank_gap=2.0)
    board = add_position_tiers(board, max_tier_size=teams, min_rank_gap=2.0)
    return board, tuple(result.spec.label for result in results)


def main() -> None:
    season = 2026
    teams = 12
    if not MODEL_SNAPSHOT.is_file():
        raise FileNotFoundError(
            f"Model snapshot is missing: {MODEL_SNAPSHOT}. Run scripts/refresh_data.py first."
        )

    board, source_names = _aggregate_board(season, teams)
    model_result = train_success_model(pd.read_parquet(MODEL_SNAPSHOT), season)
    assessment = build_value_assessment(
        board, model_result.predictions, league_teams=teams
    )
    ranked = assessment[assessment["aggregate_rank"].notna()].copy()
    unranked = (
        assessment[assessment["aggregate_rank"].isna()]
        .sort_values(
            ["success_percentile", "predicted_ppg"],
            ascending=[False, False],
            na_position="last",
        )
        .head(25)
    )
    report_rows = pd.concat([ranked, unranked], ignore_index=True, sort=False)
    case_path = ANALYSIS_DIR / "jsn_2025_summary.csv"
    case_study = pd.read_csv(case_path) if case_path.is_file() else pd.DataFrame()
    backtest_paths = {
        "summary": ANALYSIS_DIR / "value_backtest_2025_summary.csv",
        "buckets": ANALYSIS_DIR / "value_backtest_2025_value_buckets.csv",
        "rounds": ANALYSIS_DIR / "value_backtest_2025_by_round.csv",
        "players": ANALYSIS_DIR / "value_backtest_2025_players.csv",
    }
    backtest_summary = (
        pd.read_csv(backtest_paths["summary"])
        if backtest_paths["summary"].is_file()
        else pd.DataFrame()
    )
    backtest_buckets = (
        pd.read_csv(backtest_paths["buckets"])
        if backtest_paths["buckets"].is_file()
        else pd.DataFrame()
    )
    backtest_rounds = (
        pd.read_csv(backtest_paths["rounds"])
        if backtest_paths["rounds"].is_file()
        else pd.DataFrame()
    )
    if not case_study.empty and backtest_paths["players"].is_file():
        backtest_players = pd.read_csv(backtest_paths["players"])
        jsn_market = backtest_players[
            backtest_players["market_player"]
            .astype(str)
            .str.contains("Jaxon Smith-Njigba", case=False, na=False)
        ]
        if not jsn_market.empty:
            for column in (
                "market_adp",
                "market_position_rank",
                "model_position_edge",
                "actual_position_edge",
                "hit",
            ):
                case_study.loc[case_study.index[0], column] = jsn_market.iloc[0].get(
                    column
                )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUTPUT_DIR / "all_round_value_assessment_2026.pdf"
    csv_path = ANALYSIS_DIR / "all_round_value_assessment_2026.csv"
    pdf_path.write_bytes(
        build_value_assessment_pdf(
            report_rows,
            season=season,
            scoring="PPR",
            league_teams=teams,
            source_names=source_names,
            importance=model_result.importance,
            validation=model_result.validation,
            drivers=model_result.player_drivers,
            case_study=case_study,
            value_backtest_summary=backtest_summary,
            value_backtest_buckets=backtest_buckets,
            value_backtest_rounds=backtest_rounds,
        )
    )
    report_rows.to_csv(csv_path, index=False)
    print(f"Wrote {pdf_path} ({len(report_rows)} rows)")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
