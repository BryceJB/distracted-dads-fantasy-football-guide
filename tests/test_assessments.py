import pandas as pd
import pytest

from fantasy_draft.assessments import add_position_tiers, assign_ranking_tiers, build_risk_assessment


def _board(players, ranks):
    return pd.DataFrame(
        {
            "aggregate_rank": range(1, len(players) + 1),
            "player": players,
            "team": ["TST"] * len(players),
            "position": ["WR"] * len(players),
            "consensus_rank": ranks,
            "rank_std": [2.0] * len(players),
            "sources": [3] * len(players),
        }
    )


def test_assign_ranking_tiers_sorts_and_breaks_at_consensus_cliffs():
    board = _board(
        ["Ten", "One", "Two", "Three", "Eleven", "Twelve", "Thirty"],
        [10, 1, 2, 3, 11, 12, 30],
    )

    result = assign_ranking_tiers(board, min_tier_size=3, max_tier_size=6)

    assert result["consensus_rank"].tolist() == [1, 2, 3, 10, 11, 12, 30]
    assert result["tier"].tolist() == [1, 1, 1, 2, 2, 2, 3]
    assert result["tier_label"].tolist() == [
        "Tier 1",
        "Tier 1",
        "Tier 1",
        "Tier 2",
        "Tier 2",
        "Tier 2",
        "Tier 3",
    ]
    assert result.loc[0, ["tier_rank", "tier_size", "tier_start_rank", "tier_end_rank"]].tolist() == [
        1,
        3,
        1,
        3,
    ]


def test_assign_ranking_tiers_uses_size_limit_without_splitting_ties():
    board = _board([f"P{rank}" for rank in [1, 2, 3, 3, 4, 5, 6]], [1, 2, 3, 3, 4, 5, 6])

    result = assign_ranking_tiers(board, min_tier_size=2, max_tier_size=3, min_rank_gap=100)

    assert result["tier"].tolist() == [1, 1, 1, 1, 2, 2, 2]
    assert result.groupby("consensus_rank")["tier"].nunique().eq(1).all()


def test_assign_ranking_tiers_rejects_invalid_rank_data():
    board = _board(["Good", "Bad"], [1, 0])

    with pytest.raises(ValueError, match="positive"):
        assign_ranking_tiers(board)


def test_add_position_tiers_ranks_and_tiers_each_position_independently():
    board = pd.DataFrame(
        {
            "aggregate_rank": [1, 2, 3, 4, 5, 6, 7, 8],
            "player": ["QB One", "RB One", "QB Two", "RB Two", "QB Three", "RB Three", "QB Four", "RB Four"],
            "team": ["TST"] * 8,
            "position": ["QB", "RB"] * 4,
            "consensus_rank": [1, 2, 3, 4, 5, 6, 30, 31],
            "rank_std": [1.0] * 8,
            "sources": [4] * 8,
        }
    )

    result = add_position_tiers(
        assign_ranking_tiers(board, min_tier_size=2, max_tier_size=8),
        min_tier_size=2,
        max_tier_size=8,
        min_rank_gap=10,
    )

    qb = result[result["position"].eq("QB")].sort_values("position_rank")
    rb = result[result["position"].eq("RB")].sort_values("position_rank")
    assert qb["position_rank"].tolist() == [1, 2, 3, 4]
    assert rb["position_rank"].tolist() == [1, 2, 3, 4]
    assert qb["position_tier"].tolist() == [1, 1, 1, 2]
    assert rb["position_tier"].tolist() == [1, 1, 1, 2]
    assert qb["position_tier_label"].tolist()[-1] == "QB Tier 2"


def test_risk_percentiles_are_position_relative():
    board = pd.DataFrame(
        {
            "aggregate_rank": [1, 2, 3, 4],
            "player": ["QB Early", "RB Early", "QB Late", "RB Late"],
            "team": ["TST"] * 4,
            "position": ["QB", "RB", "QB", "RB"],
            "consensus_rank": [1, 2, 100, 101],
            "rank_std": [1.0] * 4,
            "sources": [4] * 4,
        }
    )
    predictions = pd.DataFrame(
        {
            "player": ["QB Early", "RB Early", "QB Late", "RB Late"],
            "position": ["QB", "RB", "QB", "RB"],
            "breakout_probability": [0.20, 0.90, 0.80, 0.10],
            "prior_position_rank": [40, 40, 40, 40],
            "has_prior_season": [1, 1, 1, 1],
        }
    )

    result = build_risk_assessment(board, predictions).set_index("player")

    assert result.loc["QB Early", "market_percentile"] == pytest.approx(100)
    assert result.loc["RB Early", "market_percentile"] == pytest.approx(100)
    assert result.loc["QB Late", "market_percentile"] == pytest.approx(0)
    assert result.loc["RB Late", "market_percentile"] == pytest.approx(0)
    assert result.loc["QB Late", "breakout_percentile"] == pytest.approx(100)
    assert result.loc["RB Early", "breakout_percentile"] == pytest.approx(100)
    assert result.loc["QB Early", "breakout_percentile"] == pytest.approx(0)
    assert result.loc["RB Late", "breakout_percentile"] == pytest.approx(0)


def test_risk_assessment_handles_established_value_caution_and_unmatched_players():
    board = _board(
        ["Established Star", "Risky Rookie", "Plain Player", "Unscored Player", "Late Sleeper"],
        [2, 10, 50, 70, 100],
    )
    predictions = pd.DataFrame(
        {
            "player": [
                "Established Star",
                "Risky Rookie",
                "Plain Player",
                "Late Sleeper",
                "Unranked Player",
            ],
            "position": ["WR"] * 5,
            "breakout_probability": [0.05, 0.10, 0.50, 0.90, 0.95],
            "prior_position_rank": [3, 50, 40, 50, 60],
            "has_prior_season": [1, 0, 1, 1, 1],
        }
    )

    result = build_risk_assessment(board, predictions).set_index("player")

    assert result.loc["Established Star", "risk_category"] == "Established - breakout model secondary"
    assert result.loc["Established Star", "risk_level"] == "Not applicable"
    assert pd.isna(result.loc["Established Star", "risk_score"])
    assert result.loc["Risky Rookie", "risk_category"] == "Model caution"
    assert result.loc["Late Sleeper", "risk_category"] == "Breakout value"
    assert result.loc["Unscored Player", "risk_category"] == "No model score"
    assert result.loc["Unranked Player", "risk_category"] == "Unranked breakout watch"
    assert result.loc["Late Sleeper", "value_gap"] > 0
    assert result.loc["Risky Rookie", "value_gap"] < 0
    assert "first starter-tier finish" in result.loc["Established Star", "rationale"]


def test_risk_assessment_requires_context_before_calling_low_breakout_score_risk():
    board = _board(["Market Favorite", "Late Target"], [1, 100])
    predictions = pd.DataFrame(
        {
            "player": ["Market Favorite", "Late Target"],
            "position": ["WR", "WR"],
            "breakout_probability": [0.1, 0.9],
        }
    )

    result = build_risk_assessment(board, predictions).set_index("player")

    assert result.loc["Market Favorite", "risk_category"] == "Model disagreement - context needed"
    assert result.loc["Market Favorite", "risk_level"] == "Context needed"
    assert "not yet a downside forecast" in result.loc["Market Favorite", "rationale"]


def test_established_history_takes_precedence_over_an_intentionally_blank_score():
    board = _board(["Established Veteran"], [12])
    predictions = pd.DataFrame(
        {
            "player": ["Established Veteran"],
            "position": ["WR"],
            "breakout_probability": [float("nan")],
            "had_prior_starter_finish": [1],
            "breakout_eligible": [False],
            "has_prior_season": [1],
        }
    )

    result = build_risk_assessment(board, predictions).iloc[0]

    assert result["risk_category"] == "Established - breakout model secondary"
    assert result["risk_level"] == "Not applicable"
    assert bool(result["is_established"])
    assert not bool(result["breakout_eligible"])
    assert "earlier starter-tier finish" in result["rationale"]


def test_risk_assessment_normalizes_names_and_preserves_inputs():
    board = _board(["Marvin Harrison Jr."], [20])
    predictions = pd.DataFrame(
        {
            "player": ["Marvin Harrison"],
            "position": ["WR"],
            "breakout_probability": [0.7],
            "has_prior_season": [1],
            "prior_position_rank": [30],
        }
    )
    original_board = board.copy(deep=True)

    result = build_risk_assessment(board, predictions)

    assert len(result) == 1
    assert result.loc[0, "breakout_probability"] == pytest.approx(0.7)
    pd.testing.assert_frame_equal(board, original_board)


def test_risk_assessment_rejects_invalid_probabilities():
    board = _board(["Player"], [1])
    predictions = pd.DataFrame(
        {"player": ["Player"], "position": ["WR"], "breakout_probability": [1.2]}
    )

    with pytest.raises(ValueError, match="between 0 and 1"):
        build_risk_assessment(board, predictions)
