import numpy as np
import pandas as pd

from fantasy_draft.assessments import build_value_assessment
from fantasy_draft.success_modeling import train_success_model


def _success_rows() -> pd.DataFrame:
    rows = []
    for season in range(2018, 2023):
        for player_index in range(30):
            prior_ppg = 3.0 + player_index * 0.35 + (season - 2018) * 0.15
            team_quality = 10.0 + (player_index * 7) % 90
            schedule_ease = 5.0 + (player_index * 11) % 95
            target = (
                0.72 * prior_ppg
                + 0.018 * team_quality
                + 0.012 * schedule_ease
                + (player_index % 4) * 0.2
            )
            rows.append(
                {
                    "player": f"Receiver {player_index:02d}",
                    "gsis_id": f"WR-{player_index:02d}",
                    "position": "WR",
                    "season": season,
                    "age": 21 + player_index % 10,
                    "draft_pick": 10 + player_index * 4,
                    "prior_position_rank": 30 - player_index,
                    "prior_fantasy_points_ppr_per_game": prior_ppg,
                    "prior_targets_per_game": 2.0 + player_index * 0.2,
                    "team_prior_offense_percentile": team_quality,
                    "sos_ease_percentile": schedule_ease,
                    "has_team_context": 1,
                    "has_sos": 1,
                    "had_prior_starter_finish": int(player_index >= 15),
                    "fantasy_points_ppr_per_game_next": (
                        np.nan if season == 2022 else target
                    ),
                    "future_points": 9999,
                }
            )
    return pd.DataFrame(rows)


def test_success_model_scores_established_players_and_explains_drivers():
    result = train_success_model(
        _success_rows(),
        predict_season=2022,
        positions=["WR"],
        min_train_seasons=2,
        importance_repeats=1,
        driver_count=3,
    )

    assert len(result.predictions) == 30
    assert result.predictions["predicted_ppg"].ge(0).all()
    assert result.predictions["predicted_position_rank"].notna().all()
    assert result.predictions["success_percentile"].between(0, 100).all()
    assert result.predictions["probability_beat_expected_rank"].isna().all() if "probability_beat_expected_rank" in result.predictions else True
    established = result.predictions.set_index("player").loc["Receiver 20"]
    assert established["had_prior_starter_finish"] == 1
    assert pd.notna(established["predicted_ppg"])
    assert len(result.player_drivers) == 90
    assert set(result.player_drivers["importance_rank"]) == {1, 2, 3}
    assert set(result.player_drivers["direction"]).issubset(
        {"raises projection", "lowers projection", "neutral"}
    )
    assert not result.oof_predictions.empty
    assert "future_points" not in result.features
    assert "team_prior_offense_percentile" in result.features
    assert "sos_ease_percentile" in result.features


def test_value_assessment_defines_breakout_as_beating_market_cost():
    model = train_success_model(
        _success_rows(),
        predict_season=2022,
        positions=["WR"],
        min_train_seasons=2,
        importance_repeats=0,
        driver_count=0,
    )
    predictions = model.predictions.copy()
    players_by_model = predictions.sort_values("predicted_ppg", ascending=False)[
        "player"
    ].tolist()
    # Put the model's favorite receiver at market WR10 while retaining a full
    # unique board. This creates an explicit all-player value opportunity.
    market_order = players_by_model[1:10] + [players_by_model[0]] + players_by_model[10:]
    board = pd.DataFrame(
        {
            "player": market_order,
            "position": "WR",
            "team": "TST",
            "aggregate_rank": np.arange(1, 31),
            "consensus_rank": np.arange(1, 31, dtype=float),
        }
    )

    assessment = build_value_assessment(board, predictions, league_teams=12)
    favorite = assessment.set_index("player").loc[players_by_model[0]]

    assert favorite["position_rank"] == 10
    assert favorite["predicted_position_rank"] == 1
    assert favorite["position_rank_value"] == 9
    assert favorite["draft_slot_value"] == 9
    assert favorite["probability_beat_expected_rank"] > 0.5
    assert favorite["value_score"] > 50
    assert favorite["breakout_probability"] == favorite[
        "probability_beat_expected_rank"
    ]
    assert assessment["is_established"].any()
    assert assessment["breakout_eligible"].all()


def test_value_assessment_centers_market_aligned_players_at_fifty_percent():
    board = pd.DataFrame(
        {
            "player": ["WR One", "WR Two", "WR Three"],
            "position": ["WR"] * 3,
            "team": ["TST"] * 3,
            "aggregate_rank": [1, 2, 3],
            "consensus_rank": [1.0, 2.0, 3.0],
            "adp": [2.0, 15.0, 28.0],
            "adp_sources": [2, 2, 2],
        }
    )
    predictions = pd.DataFrame(
        {
            "player": ["WR One", "WR Two", "WR Three"],
            "position": ["WR"] * 3,
            "predicted_ppg": [20.0, 12.0, 7.0],
            "predicted_position_rank": [1, 2, 3],
            "prediction_error_std": [2.0, 2.0, 2.0],
        }
    )

    result = build_value_assessment(board, predictions, league_teams=12)

    assert result["probability_beat_expected_rank"].tolist() == [0.5, 0.5, 0.5]
    assert result["value_category"].eq("Market aligned").all()
    assert result["risk_score"].eq(0).all()
    assert result["opportunity_score"].eq(0).all()
    assert result.loc[result["position_rank"].eq(1), "value_category"].iloc[0] == "Market aligned"


def test_value_assessment_does_not_invent_sparse_rank_boundaries():
    board = pd.DataFrame(
        {
            "player": ["A", "B", "Missing One", "Missing Two", "C"],
            "position": ["WR"] * 5,
            "team": ["TST"] * 5,
            "aggregate_rank": [1, 2, 3, 4, 5],
            "consensus_rank": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    predictions = pd.DataFrame(
        {
            "player": ["A", "B", "C"],
            "position": ["WR"] * 3,
            "predicted_ppg": [15.0, 10.0, 5.0],
            "predicted_position_rank": [1, 2, 3],
            "prediction_error_std": [2.0, 2.0, 2.0],
        }
    )

    result = build_value_assessment(board, predictions).set_index("player")

    assert pd.isna(result.loc["C", "probability_beat_expected_rank"])
    assert result.loc["C", "value_category"] == "No model score"


def test_success_model_resolves_temporary_and_official_ids_for_same_player():
    data = _success_rows()
    duplicate = data[
        data["season"].eq(2022) & data["player"].eq("Receiver 00")
    ].copy()
    duplicate["gsis_id"] = "00-0099999"
    duplicate["is_rookie"] = 1
    data = pd.concat([data, duplicate], ignore_index=True)

    result = train_success_model(
        data,
        predict_season=2022,
        positions=["WR"],
        min_train_seasons=2,
        importance_repeats=0,
        driver_count=0,
    )

    receiver = result.predictions[result.predictions["player"].eq("Receiver 00")]
    assert len(receiver) == 1
    assert receiver.iloc[0]["gsis_id"] == "00-0099999"
