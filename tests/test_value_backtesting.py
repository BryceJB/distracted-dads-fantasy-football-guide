from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fantasy_draft.value_backtesting import (
    RETROSPECTIVE_LABEL,
    evaluate_value_backtest,
    normalize_ffc_adp,
    run_historical_value_backtest,
)


def test_normalize_ffc_adp_uses_audited_name_position_and_ignores_team_and_bye():
    raw = pd.DataFrame(
        {
            "player_id": [1, 2, 3],
            "name": ["Alpha Receiver", "Hollywood Brown", "Joshua Palmer"],
            "position": ["WR", "WR", "WR"],
            "team": ["FUT", "FA", "BUF"],
            "bye": [99, 0, 7],
            "adp": [1.2, 13.0, 25.0],
            "adp_formatted": ["1.01", "2.01", "3.01"],
            "times_drafted": [100, 90, 80],
            "stdev": [1.0, 2.0, 3.0],
        }
    )

    result = normalize_ffc_adp(raw, league_teams=12)

    assert "team" not in result
    assert "bye" not in result
    assert result["market_round"].tolist() == [1, 2, 3]
    assert result["market_position_rank"].tolist() == [1, 2, 3]
    assert result.loc[1, "join_player_key"] == "marquise brown"
    assert result.loc[2, "join_player_key"] == "josh palmer"
    assert result.loc[1:, "alias_applied"].all()
    assert set(result.loc[1:, "match_method"]) == {"explicit_alias_plus_position"}


def test_value_backtest_reports_edges_hits_coverage_rounds_and_top_buckets():
    market = pd.DataFrame(
        {
            "name": ["Alpha Receiver", "Hollywood Brown", "Zero Receiver", "No Match"],
            "position": ["WR"] * 4,
            "team": ["NEW", "FA", "OLD", "XXX"],
            "bye": [1, 2, 3, 4],
            "adp": [1.0, 13.0, 25.0, 37.0],
        }
    )
    snapshot = pd.DataFrame(
        {
            "player": ["Alpha Receiver", "Marquise Brown", "Zero Receiver"],
            "position": ["WR"] * 3,
            "season": [2025] * 3,
            "fantasy_points_ppr_per_game_next": [10.0, 20.0, 0.0],
            "fantasy_points_next": [170.0, 340.0, 0.0],
            "games_next": [17.0, 17.0, 0.0],
            "position_rank_next": [3.0, 1.0, np.nan],
            "position_ppg_rank_next": [3.0, 1.0, np.nan],
        }
    )
    predictions = pd.DataFrame(
        {
            "player": ["Alpha Receiver", "Marquise Brown", "Zero Receiver"],
            "position": ["WR"] * 3,
            "season": [2025] * 3,
            "predicted_ppg": [12.0, 18.0, 5.0],
            "predicted_position_rank": [2.0, 1.0, 3.0],
        }
    )

    result = evaluate_value_backtest(
        snapshot,
        market,
        predictions,
        season=2025,
        league_teams=12,
        top_n_buckets=(1, 2),
    )
    players = result.players.set_index("market_player")
    summary = result.summary.iloc[0]

    assert players.loc["Hollywood Brown", "model_position_edge"] == 1
    assert players.loc["Hollywood Brown", "actual_position_edge"] == 1
    assert bool(players.loc["Hollywood Brown", "hit"])
    assert players.loc["Hollywood Brown", "model_player"] == "Marquise Brown"
    assert not bool(players.loc["Alpha Receiver", "hit"])
    assert bool(players.loc["Zero Receiver", "actual_rank_imputed_as_worst"])
    assert not bool(players.loc["Zero Receiver", "hit"])
    assert pd.isna(players.loc["No Match", "hit"])
    assert summary["market_players"] == 4
    assert summary["model_covered"] == 3
    assert summary["outcome_covered"] == 3
    assert summary["scored_players"] == 3
    assert summary["model_coverage"] == pytest.approx(0.75)
    assert summary["model_value_targets"] == 1
    assert summary["model_value_precision"] == pytest.approx(1.0)
    assert result.by_round["market_round"].tolist() == [1, 2, 3, 4]
    top_one = result.by_value_bucket.set_index("value_bucket").loc["Top 1"]
    assert top_one["precision"] == pytest.approx(1.0)
    assert result.label == RETROSPECTIVE_LABEL
    assert result.players["retrospective_only"].all()
    assert not result.players["probability_calibrated"].any()


def _training_snapshot() -> pd.DataFrame:
    rows = []
    for season in range(2021, 2026):
        for index in range(12):
            prior_ppg = 4.0 + index * 0.7 + (season - 2021) * 0.1
            target = prior_ppg * 0.8 + index * 0.05
            rows.append(
                {
                    "player": f"Receiver {index:02d}",
                    "gsis_id": f"WR-{index:02d}",
                    "position": "WR",
                    "season": season,
                    "age": 21 + index % 8,
                    "prior_fantasy_points_ppr_per_game": prior_ppg,
                    "fantasy_points_ppr_per_game_next": target,
                    "fantasy_points_next": target * 17,
                    "games_next": 17,
                    "position_rank_next": 12 - index,
                    "position_ppg_rank_next": 12 - index,
                }
            )
    return pd.DataFrame(rows)


def test_run_historical_value_backtest_trains_prior_seasons_and_scores_market():
    snapshot = _training_snapshot()
    market = pd.DataFrame(
        {
            "player": [f"Receiver {index:02d}" for index in range(8)],
            "position": ["WR"] * 8,
            "rank": np.arange(1, 9, dtype=float),
        }
    )

    result = run_historical_value_backtest(
        snapshot,
        market,
        season=2025,
        positions=["WR"],
        min_train_seasons=2,
        importance_repeats=0,
        driver_count=0,
        top_n_buckets=(3,),
    )

    assert len(result.players) == 8
    assert result.summary.loc[0, "model_coverage"] == pytest.approx(1.0)
    assert result.model_predictions["season"].eq(2025).all()
    assert set(result.model_validation["test_season"]).issubset({2023, 2024})
    assert "prior_fantasy_points_ppr_per_game" in result.model_features
