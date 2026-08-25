import numpy as np
import pandas as pd

from fantasy_draft.data_pipeline import (
    assemble_breakout_dataset,
    schedules_url,
    team_stats_url,
    weekly_player_stats_url,
)
from fantasy_draft.team_context import build_team_context_features


def _team_stats(
    team: str,
    season: int,
    *,
    passing_epa: float,
    rushing_epa: float,
    games: int = 10,
    attempts: int = 100,
    sacks_suffered: int = 10,
    carries: int = 100,
    passing_yards: int = 2_000,
    rushing_yards: int = 1_000,
    passing_tds: int = 15,
    rushing_tds: int = 8,
) -> dict:
    return {
        "season": season,
        "season_type": "REG",
        "team": team,
        "games": games,
        "attempts": attempts,
        "sacks_suffered": sacks_suffered,
        "carries": carries,
        "passing_yards": passing_yards,
        "rushing_yards": rushing_yards,
        "passing_tds": passing_tds,
        "rushing_tds": rushing_tds,
        "passing_epa": passing_epa,
        "rushing_epa": rushing_epa,
    }


def _allowed(
    defense: str,
    season: int,
    points: float,
    game_id: str,
    *,
    player: str | None = None,
    position: str = "WR",
) -> dict:
    return {
        "season": season,
        "season_type": "REG",
        "game_id": game_id,
        "player_id": player or f"{defense}-{game_id}",
        "position": position,
        "opponent_team": defense,
        "fantasy_points_ppr": points,
    }


def _schedule(
    season: int,
    home: str,
    away: str,
    *,
    game_type: str = "REG",
    **outcome_fields: object,
) -> dict:
    return {
        "season": season,
        "game_type": game_type,
        "home_team": home,
        "away_team": away,
        **outcome_fields,
    }


def test_prior_year_team_offense_is_shifted_to_the_target_year():
    team_stats = pd.DataFrame(
        [
            _team_stats("AAA", 2024, passing_epa=80, rushing_epa=20),
            _team_stats("BBB", 2024, passing_epa=10, rushing_epa=-10),
        ]
    )
    empty_schedule = pd.DataFrame(
        columns=["season", "game_type", "home_team", "away_team"]
    )

    result = build_team_context_features(
        {2024: team_stats},
        {},
        empty_schedule,
        target_seasons=[2025],
        positions=["WR"],
    ).set_index("context_team")

    assert set(result["season"]) == {2025}
    assert result.loc["AAA", "team_prior_games"] == 10
    assert result.loc["AAA", "team_prior_plays_per_game"] == 21
    assert np.isclose(result.loc["AAA", "team_prior_pass_rate"], 110 / 210)
    assert np.isclose(
        result.loc["AAA", "team_prior_offensive_epa_per_play"], 100 / 210
    )
    assert result.loc["AAA", "has_team_context"] == 1


def test_upcoming_schedule_uses_only_prior_year_opponent_ppr_allowed():
    weekly = pd.DataFrame(
        [
            _allowed("BBB", 2024, 10, "B1", player="B-one"),
            _allowed("BBB", 2024, 30, "B1", player="B-two"),
            _allowed("CCC", 2024, 20, "C1"),
            # Target-year defensive results are intentionally extreme poison.
            _allowed("BBB", 2025, 9_999, "B2"),
            _allowed("CCC", 2025, 9_999, "C2"),
        ]
    )
    schedules = pd.DataFrame(
        [
            _schedule(2025, "AAA", "BBB", home_score=99, away_score=0),
            _schedule(2025, "CCC", "AAA", home_score=0, away_score=99),
            _schedule(2024, "AAA", "DDD"),
            _schedule(2025, "AAA", "DDD", game_type="POST"),
        ]
    )

    result = build_team_context_features(
        {
            2024: pd.DataFrame(
                [
                    _team_stats("AAA", 2024, passing_epa=30, rushing_epa=10),
                    _team_stats("BBB", 2024, passing_epa=20, rushing_epa=5),
                    _team_stats("CCC", 2024, passing_epa=10, rushing_epa=0),
                ]
            )
        },
        {2024: weekly, 2025: weekly[weekly["season"].eq(2025)]},
        schedules,
        target_seasons=[2025],
        positions=["WR"],
    )
    aaa = result.set_index(["context_team", "position"]).loc[("AAA", "WR")]

    assert aaa["sos_games"] == 2
    assert aaa["sos_opponent_ppr_allowed_per_game"] == 30
    assert aaa["has_sos"] == 1


def test_offense_and_schedule_ease_rank_in_the_intuitive_direction():
    team_stats = pd.DataFrame(
        [
            _team_stats("AAA", 2024, passing_epa=90, rushing_epa=30),
            _team_stats("EAS", 2024, passing_epa=40, rushing_epa=10),
            _team_stats("HRD", 2024, passing_epa=20, rushing_epa=0),
            _team_stats("BBB", 2024, passing_epa=-20, rushing_epa=-20),
        ]
    )
    weekly = pd.DataFrame(
        [
            _allowed("EAS", 2024, 50, "E1"),
            _allowed("AAA", 2024, 20, "A1"),
            _allowed("HRD", 2024, 5, "H1"),
            _allowed("BBB", 2024, 15, "B1"),
        ]
    )
    schedules = pd.DataFrame(
        [
            _schedule(2025, "AAA", "EAS"),
            _schedule(2025, "BBB", "HRD"),
        ]
    )

    result = build_team_context_features(
        {2024: team_stats},
        {2024: weekly},
        schedules,
        target_seasons=[2025],
        positions=["WR"],
    ).set_index(["context_team", "position"])
    strong_easy = result.loc[("AAA", "WR")]
    weak_hard = result.loc[("BBB", "WR")]

    assert strong_easy["team_prior_offense_rank"] < weak_hard[
        "team_prior_offense_rank"
    ]
    assert strong_easy["team_prior_offense_percentile"] > weak_hard[
        "team_prior_offense_percentile"
    ]
    assert strong_easy["sos_opponent_ppr_allowed_per_game"] > weak_hard[
        "sos_opponent_ppr_allowed_per_game"
    ]
    assert strong_easy["sos_ease_rank"] < weak_hard["sos_ease_rank"]
    assert strong_easy["sos_ease_percentile"] > weak_hard[
        "sos_ease_percentile"
    ]


def test_target_season_results_and_stats_cannot_change_preseason_context():
    prior_team_rows = [
        _team_stats("AAA", 2024, passing_epa=50, rushing_epa=10),
        _team_stats("BBB", 2024, passing_epa=20, rushing_epa=0),
    ]
    prior_weekly_rows = [
        _allowed("AAA", 2024, 15, "A1"),
        _allowed("BBB", 2024, 35, "B1"),
    ]

    def build_with_target_poison(poison: float, home_score: int) -> pd.DataFrame:
        # Target-season rows are mixed into the nominal prior-season frames to
        # enforce both the mapping-key and row-level season filters.
        team_rows = prior_team_rows + [
            _team_stats("AAA", 2025, passing_epa=poison, rushing_epa=poison),
            _team_stats("BBB", 2025, passing_epa=-poison, rushing_epa=-poison),
        ]
        weekly_rows = prior_weekly_rows + [
            _allowed("AAA", 2025, poison, "A2"),
            _allowed("BBB", 2025, poison, "B2"),
        ]
        schedule = pd.DataFrame(
            [
                _schedule(
                    2025,
                    "AAA",
                    "BBB",
                    home_score=home_score,
                    away_score=100 - home_score,
                    result=2 * home_score - 100,
                    total=100,
                    temp=poison,
                    wind=poison,
                )
            ]
        )
        return build_team_context_features(
            {2024: pd.DataFrame(team_rows)},
            {2024: pd.DataFrame(weekly_rows)},
            schedule,
            target_seasons=[2025],
            positions=["WR"],
        )

    first = build_with_target_poison(1_000, 100)
    second = build_with_target_poison(9_000, 0)

    pd.testing.assert_frame_equal(first, second)


def test_data_pipeline_joins_historical_context_on_prior_team_not_outcome_team():
    player_stats = {
        2024: pd.DataFrame(
            [
                {
                    "player_id": "P1",
                    "player_display_name": "Team Changer",
                    "position": "WR",
                    "recent_team": "AAA",
                    "season": 2024,
                    "games": 17,
                    "targets": 80,
                    "fantasy_points_ppr": 120,
                }
            ]
        ),
        2025: pd.DataFrame(
            [
                {
                    "player_id": "P1",
                    "player_display_name": "Team Changer",
                    "position": "WR",
                    "recent_team": "BBB",
                    "season": 2025,
                    "games": 17,
                    "targets": 110,
                    "fantasy_points_ppr": 210,
                }
            ]
        ),
    }
    players = pd.DataFrame(
        [
            {
                "gsis_id": "P1",
                "display_name": "Team Changer",
                "position": "WR",
                "latest_team": "BBB",
                "status": "ACT",
                "birth_date": "2000-01-01",
                "height": 72,
                "weight": 200,
                "rookie_season": 2024,
                "last_season": 2025,
                "draft_year": 2024,
                "draft_round": 2,
                "draft_pick": 50,
            }
        ]
    )
    team_stats = pd.DataFrame(
        [
            _team_stats("AAA", 2024, passing_epa=60, rushing_epa=20),
            _team_stats("BBB", 2024, passing_epa=10, rushing_epa=0),
        ]
    )
    weekly = pd.DataFrame(
        [
            _allowed("AAA", 2024, 15, "A1"),
            _allowed("BBB", 2024, 35, "B1"),
        ]
    )
    schedules = pd.DataFrame([_schedule(2025, "AAA", "BBB")])

    result = assemble_breakout_dataset(
        player_stats,
        players,
        team_stats_by_season={2024: team_stats},
        weekly_player_stats_by_season={2024: weekly},
        schedules=schedules,
        include_current_candidates=False,
        positions=["WR"],
    ).set_index("gsis_id")
    player = result.loc["P1"]

    assert player["season"] == 2025
    assert player["prior_team"] == "AAA"
    assert player["team_next"] == "BBB"
    assert player["context_team"] == "AAA"
    assert player["team_prior_offense_rank"] == 1
    assert player["sos_opponent_ppr_allowed_per_game"] == 35
    assert player["has_team_context"] == 1
    assert player["has_sos"] == 1


def test_team_context_url_helpers_match_nflverse_assets():
    assert team_stats_url(2025).endswith(
        "/stats_team/stats_team_reg_2025.parquet"
    )
    assert weekly_player_stats_url(2025).endswith(
        "/stats_player/stats_player_week_2025.parquet"
    )
    assert schedules_url() == (
        "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
    )
