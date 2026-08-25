from pathlib import Path

import pandas as pd

from fantasy_draft.modeling import train_breakout_model


def test_model_scores_current_season_without_future_columns():
    data = pd.read_csv(Path(__file__).parents[1] / "data" / "demo_player_seasons.csv")
    result = train_breakout_model(data, 2025)
    assert len(result.predictions) == 6
    assert result.predictions["breakout_probability"].between(0, 1).all()
    assert "breakout" not in result.features


def test_model_rejects_team_identifiers_even_when_nullable_strings():
    data = pd.read_csv(Path(__file__).parents[1] / "data" / "demo_player_seasons.csv")
    data["prior_team"] = pd.Series(
        ["BUF" if index % 2 else pd.NA for index in range(len(data))],
        dtype="string",
    )

    result = train_breakout_model(data, 2025)

    assert len(result.predictions) == 6
    assert "prior_team" not in result.features


def test_model_uses_an_explicit_preseason_allowlist():
    data = pd.read_csv(Path(__file__).parents[1] / "data" / "demo_player_seasons.csv")
    data["prior_games"] = 16
    data["ngs_receiving_avg_cushion"] = 4.5
    data["has_ngs_receiving"] = 1
    data["future_points"] = 999
    data["actual_games"] = 17
    data["team_next"] = "TST"
    data["draft_year"] = data["season"] - 1
    data["rookie_season"] = data["season"] - 1

    result = train_breakout_model(data, 2025)

    assert "prior_games" in result.features
    assert "ngs_receiving_avg_cushion" in result.features
    assert "has_ngs_receiving" in result.features
    assert {
        "future_points",
        "actual_games",
        "team_next",
        "draft_year",
        "rookie_season",
    }.isdisjoint(result.features)


def test_model_does_not_score_players_with_a_prior_starter_finish():
    data = pd.read_csv(Path(__file__).parents[1] / "data" / "demo_player_seasons.csv")
    data["had_prior_starter_finish"] = 0
    current_index = data.index[data["season"].eq(2025)][0]
    established_player = data.loc[current_index, "player"]
    data.loc[current_index, "had_prior_starter_finish"] = 1

    result = train_breakout_model(data, 2025)
    established = result.predictions.set_index("player").loc[established_player]

    assert not bool(established["breakout_eligible"])
    assert pd.isna(established["breakout_probability"])
    assert pd.isna(established["prediction_rank"])


def test_model_is_row_order_invariant_and_uses_held_out_importance():
    data = pd.read_csv(Path(__file__).parents[1] / "data" / "demo_player_seasons.csv")

    ordered = train_breakout_model(data, 2025)
    shuffled = train_breakout_model(data.sample(frac=1, random_state=7), 2025)

    ordered_probability = ordered.predictions.set_index("player")[
        "breakout_probability"
    ].sort_index()
    shuffled_probability = shuffled.predictions.set_index("player")[
        "breakout_probability"
    ].sort_index()
    pd.testing.assert_series_equal(ordered_probability, shuffled_probability)
    assert ordered.validation["test_season"].max() < 2025
    assert ordered.importance["validation_season"].nunique() == 1
    assert ordered.importance["validation_season"].iloc[0] < 2025
    assert set(ordered.thresholds["position"]) == {"GLOBAL", "QB", "RB", "WR", "TE"}
