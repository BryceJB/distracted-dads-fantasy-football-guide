from __future__ import annotations

import pandas as pd

from fantasy_draft.pdf_reports import (
    build_risk_assessment_pdf,
    build_tiered_rankings_pdf,
    build_value_assessment_pdf,
)


def _tiered_board(players: int = 40) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "aggregate_rank": range(1, players + 1),
            "player": [f"Player {index}" for index in range(1, players + 1)],
            "team": ["TST"] * players,
            "position": [["QB", "RB", "WR", "TE"][index % 4] for index in range(players)],
            "consensus_rank": [index + 0.4 for index in range(1, players + 1)],
            "rank_std": [2.5] * players,
            "best_rank": range(1, players + 1),
            "worst_rank": range(4, players + 4),
            "sources": [5] * players,
            "tier": [(index // 10) + 1 for index in range(players)],
            "tier_label": [f"Tier {(index // 10) + 1}" for index in range(players)],
        }
    )


def test_tiered_rankings_pdf_is_valid_pdf_bytes_for_multipage_board():
    output = build_tiered_rankings_pdf(
        _tiered_board(80),
        season=2026,
        scoring="PPR",
        league_teams=12,
        source_names=("Source A", "Source B", "Source C"),
    )

    assert output.startswith(b"%PDF-")
    assert output.endswith(b"%%EOF\n")
    assert len(output) > 8_000


def test_risk_assessment_pdf_handles_categories_and_missing_scores():
    board = _tiered_board(36)
    categories = [
        "Breakout value",
        "Model caution",
        "Established - breakout model secondary",
        "Market aligned",
    ]
    assessment = board.assign(
        breakout_probability=[None if index == 0 else (index + 1) / 50 for index in range(36)],
        breakout_percentile=[index * 2.5 for index in range(36)],
        market_percentile=[100 - index * 2.5 for index in range(36)],
        value_gap=[index - 18 for index in range(36)],
        risk_score=[index * 2 for index in range(36)],
        opportunity_score=[72 - index for index in range(36)],
        risk_category=[categories[index % len(categories)] for index in range(36)],
        recommendation=["Review draft cost and role before selecting."] * 36,
    )
    importance = pd.DataFrame(
        {"feature": ["age", "prior_targets"], "importance": [0.03, 0.02], "std": [0.01, 0.01]}
    )
    validation = pd.DataFrame(
        {
            "test_season": [2025],
            "players": [500],
            "roc_auc": [0.71],
            "average_precision": [0.22],
            "base_rate": [0.12],
        }
    )

    output = build_risk_assessment_pdf(
        assessment,
        season=2026,
        scoring="PPR",
        source_names=("Source A", "Source B"),
        importance=importance,
        validation=validation,
    )

    assert output.startswith(b"%PDF-")
    assert output.endswith(b"%%EOF\n")
    assert len(output) > 7_000


def test_value_assessment_pdf_includes_model_context_and_case_study():
    board = _tiered_board(40)
    assessment = board.assign(
        position_rank=[(index // 4) + 1 for index in range(40)],
        position_tier=[(index // 12) + 1 for index in range(40)],
        predicted_ppg=[22 - index * 0.25 for index in range(40)],
        prior_ppg=[20 - index * 0.20 for index in range(40)],
        predicted_ppg_change=[2 - index * 0.05 for index in range(40)],
        predicted_position_rank=[(index // 4) + 1 for index in range(40)],
        position_rank_value=[0] * 40,
        draft_slot_value=[3 - index % 7 for index in range(40)],
        probability_beat_expected_rank=[0.8 - index * 0.01 for index in range(40)],
        value_score=[80 - index for index in range(40)],
        team_prior_offense_rank=[1 + index % 32 for index in range(40)],
        sos_ease_rank=[1 + (index * 3) % 32 for index in range(40)],
        sos_ease_percentile=[90 - index for index in range(40)],
        value_category=[
            ["Round-winning value", "Value target", "Market aligned", "Overdraft risk"][
                index % 4
            ]
            for index in range(40)
        ],
        recommendation=["Draft relative to cost and roster need."] * 40,
    )
    importance = pd.DataFrame(
        [
            {
                "position": position,
                "feature": "prior_fantasy_points_ppr_per_game",
                "importance": 0.25,
                "std": 0.04,
                "validation_season": 2025,
            }
            for position in ("QB", "RB", "WR", "TE")
        ]
    )
    validation = pd.DataFrame(
        [
            {
                "position": position,
                "test_season": 2025,
                "players": 100,
                "mae": 2.5,
                "rmse": 3.2,
                "r2": 0.55,
                "spearman": 0.68,
            }
            for position in ("QB", "RB", "WR", "TE")
        ]
    )
    drivers = pd.DataFrame(
        [
            {
                "position": position,
                "feature": "prior_targets_per_game",
                "absolute_effect": 1.2,
            }
            for position in ("QB", "RB", "WR", "TE")
        ]
    )
    case_study = pd.DataFrame(
        [
            {
                "prior_ppg": 14.88,
                "predicted_ppg": 14.19,
                "actual_ppg": 21.17,
                "ppg_prediction_error": 6.98,
                "prior_targets": 137,
                "prior_receiving_yards": 1130,
                "team_prior_offense_rank": 19,
                "sos_ease_rank": 7,
                "prior_target_share": 0.241,
                "actual_target_share": 0.358,
                "prior_air_yards_share": 0.288,
                "actual_air_yards_share": 0.487,
                "actual_targets": 163,
                "actual_receiving_yards": 1793,
            }
        ]
    )

    output = build_value_assessment_pdf(
        assessment,
        season=2026,
        scoring="PPR",
        source_names=("Source A", "Source B"),
        importance=importance,
        validation=validation,
        drivers=drivers,
        case_study=case_study,
    )

    assert output.startswith(b"%PDF-")
    assert output.endswith(b"%%EOF\n")
    assert len(output) > 10_000
