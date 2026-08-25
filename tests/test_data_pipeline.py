from pathlib import Path

import numpy as np
import pandas as pd

from fantasy_draft.data_pipeline import (
    assemble_breakout_dataset,
    download_cached,
    ngs_url,
    players_url,
    stats_url,
)


def _players(rows: list[dict]) -> pd.DataFrame:
    defaults = {
        "position": "WR",
        "latest_team": "AAA",
        "status": "ACT",
        "birth_date": "2000-01-01",
        "height": 72,
        "weight": 200,
        "rookie_season": 2023,
        "last_season": 2025,
        "draft_year": 2023,
        "draft_round": 2,
        "draft_pick": 50,
    }
    return pd.DataFrame([{**defaults, **row} for row in rows])


def test_target_rows_use_prior_year_stats_and_clear_breakout_definition():
    stats_2023 = pd.DataFrame(
        [
            {
                "player_id": "A",
                "player_display_name": "Emerging Receiver",
                "position": "WR",
                "recent_team": "AAA",
                "season": 2023,
                "targets": 80,
                "receiving_yards": 700,
                "fantasy_points_ppr": 100,
            },
            {
                "player_id": "B",
                "player_display_name": "Established Receiver",
                "position": "WR",
                "recent_team": "BBB",
                "season": 2023,
                "targets": 120,
                "receiving_yards": 1_200,
                "fantasy_points_ppr": 220,
            },
        ]
    )
    stats_2024 = pd.DataFrame(
        [
            {
                "player_id": "A",
                "player_display_name": "Emerging Receiver",
                "position": "WR",
                "recent_team": "AAA",
                "season": 2024,
                "targets": 140,
                "receiving_yards": 1_400,
                "fantasy_points_ppr": 260,
            },
            {
                "player_id": "B",
                "player_display_name": "Established Receiver",
                "position": "WR",
                "recent_team": "BBB",
                "season": 2024,
                "targets": 100,
                "receiving_yards": 900,
                "fantasy_points_ppr": 180,
            },
            {
                "player_id": "C",
                "player_display_name": "Rookie Receiver",
                "position": "WR",
                "recent_team": "CCC",
                "season": 2024,
                "targets": 65,
                "receiving_yards": 600,
                "fantasy_points_ppr": 110,
            },
        ]
    )
    players = _players(
        [
            {"gsis_id": "A", "display_name": "Emerging Receiver"},
            {"gsis_id": "B", "display_name": "Established Receiver"},
            {
                "gsis_id": "C",
                "display_name": "Rookie Receiver",
                "rookie_season": 2024,
                "draft_year": 2024,
            },
        ]
    )
    ngs_receiving = pd.DataFrame(
        [
            {
                "player_gsis_id": "A",
                "season": 2023,
                "season_type": "REG",
                "week": 0,
                "targets": 80,
                "avg_separation": 3.2,
            },
            {
                "player_gsis_id": "A",
                "season": 2023,
                "season_type": "REG",
                "week": 1,
                "targets": 10,
                "avg_separation": 9.9,
            },
            {
                "player_gsis_id": "A",
                "season": 2023,
                "season_type": "POST",
                "week": 0,
                "targets": 90,
                "avg_separation": 8.8,
            },
        ]
    )

    result = assemble_breakout_dataset(
        {2023: stats_2023, 2024: stats_2024},
        players,
        {"receiving": ngs_receiving},
        include_current_candidates=False,
        starter_cutoffs={"WR": 1},
    )

    assert set(result["season"]) == {2024}
    emerging = result.set_index("gsis_id").loc["A"]
    established = result.set_index("gsis_id").loc["B"]
    rookie = result.set_index("gsis_id").loc["C"]

    assert emerging["prior_targets"] == 80
    assert emerging["prior_team"] == "AAA"
    assert emerging["team_next"] == "AAA"
    assert emerging["fantasy_points_next"] == 260
    assert emerging["ngs_receiving_avg_separation"] == 3.2
    assert emerging["has_ngs_receiving"] == 1
    assert emerging["breakout"] == 1
    assert established["breakout"] == 0
    assert rookie["has_prior_season"] == 0
    assert rookie["breakout"] == 0
    assert "targets" not in result.columns
    assert "receiving_yards" not in result.columns


def test_breakout_is_only_a_players_first_observed_starter_finish():
    stats_2022 = pd.DataFrame(
        [
            {
                "player_id": "RETURN",
                "player_display_name": "Returning Star",
                "position": "WR",
                "recent_team": "AAA",
                "season": 2022,
                "fantasy_points_ppr": 220,
            },
            {
                "player_id": "RIVAL",
                "player_display_name": "Veteran Rival",
                "position": "WR",
                "recent_team": "BBB",
                "season": 2022,
                "fantasy_points_ppr": 120,
            },
            {
                "player_id": "DEPTH",
                "player_display_name": "Depth Receiver",
                "position": "WR",
                "recent_team": "CCC",
                "season": 2022,
                "fantasy_points_ppr": 90,
            },
        ]
    )
    stats_2023 = pd.DataFrame(
        [
            {
                "player_id": "RIVAL",
                "player_display_name": "Veteran Rival",
                "position": "WR",
                "recent_team": "BBB",
                "season": 2023,
                "fantasy_points_ppr": 220,
            },
            {
                "player_id": "DEPTH",
                "player_display_name": "Depth Receiver",
                "position": "WR",
                "recent_team": "CCC",
                "season": 2023,
                "fantasy_points_ppr": 180,
            },
            {
                "player_id": "RETURN",
                "player_display_name": "Returning Star",
                "position": "WR",
                "recent_team": "AAA",
                "season": 2023,
                "fantasy_points_ppr": 50,
            },
            {
                "player_id": "FIRST",
                "player_display_name": "First-Time Breakout",
                "position": "WR",
                "recent_team": "DDD",
                "season": 2023,
                "fantasy_points_ppr": 40,
            },
        ]
    )
    stats_2024 = pd.DataFrame(
        [
            {
                "player_id": "RETURN",
                "player_display_name": "Returning Star",
                "position": "WR",
                "recent_team": "AAA",
                "season": 2024,
                "fantasy_points_ppr": 250,
            },
            {
                "player_id": "FIRST",
                "player_display_name": "First-Time Breakout",
                "position": "WR",
                "recent_team": "DDD",
                "season": 2024,
                "fantasy_points_ppr": 230,
            },
            {
                "player_id": "RIVAL",
                "player_display_name": "Veteran Rival",
                "position": "WR",
                "recent_team": "BBB",
                "season": 2024,
                "fantasy_points_ppr": 100,
            },
            {
                "player_id": "DEPTH",
                "player_display_name": "Depth Receiver",
                "position": "WR",
                "recent_team": "CCC",
                "season": 2024,
                "fantasy_points_ppr": 90,
            },
        ]
    )
    players = _players(
        [
            {
                "gsis_id": "RETURN",
                "display_name": "Returning Star",
                "rookie_season": 2022,
            },
            {
                "gsis_id": "RIVAL",
                "display_name": "Veteran Rival",
                "rookie_season": 2022,
            },
            {
                "gsis_id": "DEPTH",
                "display_name": "Depth Receiver",
                "rookie_season": 2022,
            },
            {
                "gsis_id": "FIRST",
                "display_name": "First-Time Breakout",
                "rookie_season": 2023,
            },
        ]
    )

    result = assemble_breakout_dataset(
        {2022: stats_2022, 2023: stats_2023, 2024: stats_2024},
        players,
        include_current_candidates=False,
        starter_cutoffs={"WR": 2},
    )
    target_2024 = result[result["season"].eq(2024)].set_index("gsis_id")

    assert target_2024.loc["RETURN", "prior_position_rank"] == 3
    assert target_2024.loc["RETURN", "position_rank_next"] == 1
    assert target_2024.loc["RETURN", "had_prior_starter_finish"] == 1
    assert target_2024.loc["RETURN", "breakout"] == 0
    assert target_2024.loc["FIRST", "prior_position_rank"] == 4
    assert target_2024.loc["FIRST", "position_rank_next"] == 2
    assert target_2024.loc["FIRST", "had_prior_starter_finish"] == 0
    assert target_2024.loc["FIRST", "breakout"] == 1


def test_prior_year_candidate_without_target_stats_is_retained_as_negative():
    stats_2023 = pd.DataFrame(
        [
            {
                "player_id": "PLAYS",
                "player_display_name": "Active Runner",
                "position": "RB",
                "recent_team": "AAA",
                "season": 2023,
                "games": 17,
                "carries": 200,
                "fantasy_points_ppr": 180,
            },
            {
                "player_id": "ABSENT",
                "player_display_name": "Absent Runner",
                "position": "RB",
                "recent_team": "BBB",
                "season": 2023,
                "games": 15,
                "carries": 80,
                "fantasy_points_ppr": 90,
            },
        ]
    )
    stats_2024 = pd.DataFrame(
        [
            {
                "player_id": "PLAYS",
                "player_display_name": "Active Runner",
                "position": "RB",
                "recent_team": "AAA",
                "season": 2024,
                "games": 17,
                "carries": 240,
                "fantasy_points_ppr": 230,
            }
        ]
    )
    players = _players(
        [
            {
                "gsis_id": "PLAYS",
                "display_name": "Active Runner",
                "position": "RB",
                "rookie_season": 2022,
            },
            {
                "gsis_id": "ABSENT",
                "display_name": "Absent Runner",
                "position": "RB",
                "rookie_season": 2022,
            },
        ]
    )

    result = assemble_breakout_dataset(
        {2023: stats_2023, 2024: stats_2024},
        players,
        include_current_candidates=False,
        starter_cutoffs={"RB": 1},
    ).set_index("gsis_id")

    assert set(result.index) == {"PLAYS", "ABSENT"}
    assert result.loc["ABSENT", "prior_games"] == 15
    assert result.loc["ABSENT", "prior_carries"] == 80
    assert result.loc["ABSENT", "team_next"] == "BBB"
    assert result.loc["ABSENT", "fantasy_points_next"] == 0
    assert np.isnan(result.loc["ABSENT", "position_rank_next"])
    assert result.loc["ABSENT", "breakout"] == 0


def test_prior_games_and_rate_features_are_computed_from_prior_season_only():
    stats_2023 = pd.DataFrame(
        [
            {
                "player_id": "RATE",
                "player_display_name": "Rate Tester",
                "position": "QB",
                "recent_team": "AAA",
                "season": 2023,
                "games": 10,
                "fantasy_points": 100,
                "fantasy_points_ppr": 150,
                "attempts": 200,
                "passing_yards": 1_500,
                "passing_tds": 10,
                "carries": 100,
                "rushing_yards": 500,
                "rushing_tds": 5,
                "targets": 80,
                "receptions": 60,
                "receiving_yards": 900,
                "receiving_tds": 6,
            },
            {
                "player_id": "ZERO",
                "player_display_name": "Zero Denominators",
                "position": "QB",
                "recent_team": "BBB",
                "season": 2023,
                "games": 0,
                "fantasy_points": 0,
                "fantasy_points_ppr": 0,
                "attempts": 0,
                "passing_yards": 0,
                "passing_tds": 0,
                "carries": 0,
                "rushing_yards": 0,
                "rushing_tds": 0,
                "targets": 0,
                "receptions": 0,
                "receiving_yards": 0,
                "receiving_tds": 0,
            },
        ]
    )
    stats_2024 = pd.DataFrame(
        [
            {
                "player_id": "RATE",
                "player_display_name": "Rate Tester",
                "position": "QB",
                "recent_team": "AAA",
                "season": 2024,
                "games": 17,
                "fantasy_points_ppr": 300,
            },
            {
                "player_id": "ZERO",
                "player_display_name": "Zero Denominators",
                "position": "QB",
                "recent_team": "BBB",
                "season": 2024,
                "games": 17,
                "fantasy_points_ppr": 10,
            },
        ]
    )
    players = _players(
        [
            {
                "gsis_id": "RATE",
                "display_name": "Rate Tester",
                "position": "QB",
                "rookie_season": 2022,
            },
            {
                "gsis_id": "ZERO",
                "display_name": "Zero Denominators",
                "position": "QB",
                "rookie_season": 2022,
            },
        ]
    )

    result = assemble_breakout_dataset(
        {2023: stats_2023, 2024: stats_2024},
        players,
        include_current_candidates=False,
    ).set_index("gsis_id")
    rate = result.loc["RATE"]

    assert rate["prior_games"] == 10
    assert np.isclose(rate["prior_fantasy_points_per_game"], 10)
    assert np.isclose(rate["prior_fantasy_points_ppr_per_game"], 15)
    assert np.isclose(rate["prior_attempts_per_game"], 20)
    assert np.isclose(rate["prior_carries_per_game"], 10)
    assert np.isclose(rate["prior_targets_per_game"], 8)
    assert np.isclose(rate["prior_receptions_per_game"], 6)
    assert np.isclose(rate["prior_passing_yards_per_attempt"], 7.5)
    assert np.isclose(rate["prior_rushing_yards_per_carry"], 5)
    assert np.isclose(rate["prior_receiving_yards_per_target"], 11.25)
    assert np.isclose(rate["prior_receiving_yards_per_reception"], 15)
    assert np.isclose(rate["prior_passing_td_rate"], 0.05)
    assert np.isclose(rate["prior_rushing_td_rate"], 0.05)
    assert np.isclose(rate["prior_receiving_td_rate"], 0.075)

    zero_rate_columns = [
        "prior_fantasy_points_per_game",
        "prior_fantasy_points_ppr_per_game",
        "prior_attempts_per_game",
        "prior_carries_per_game",
        "prior_targets_per_game",
        "prior_receptions_per_game",
        "prior_passing_yards_per_attempt",
        "prior_rushing_yards_per_carry",
        "prior_receiving_yards_per_target",
        "prior_receiving_yards_per_reception",
        "prior_passing_td_rate",
        "prior_rushing_td_rate",
        "prior_receiving_td_rate",
    ]
    assert result.loc["ZERO", zero_rate_columns].isna().all()


def test_current_candidates_include_rookies_and_keep_ngs_nullable():
    stats_2025 = pd.DataFrame(
        [
            {
                "player_id": "VET",
                "player_display_name": "Veteran Runner",
                "position": "RB",
                "team": "AAA",
                "season": 2025,
                "carries": 175,
                "rushing_yards": 800,
                "fantasy_points_ppr": 170,
            }
        ]
    )
    players = _players(
        [
            {
                "gsis_id": "VET",
                "display_name": "Veteran Runner",
                "position": "RB",
                "rookie_season": 2022,
                "last_season": 2025,
            },
            {
                "gsis_id": "ROOK",
                "display_name": "Rookie Runner",
                "position": "RB",
                "latest_team": "BBB",
                "rookie_season": 2026,
                "last_season": 2026,
                "draft_year": 2026,
                "draft_round": 1,
                "draft_pick": 20,
            },
        ]
    )
    ngs_rushing = pd.DataFrame(
        [
            {
                "player_gsis_id": "VET",
                "season": 2025,
                "season_type": "REG",
                "week": 0,
                "rush_attempts": 175,
                "rush_yards_over_expected_per_att": 0.35,
            }
        ]
    )

    result = assemble_breakout_dataset(
        {2025: stats_2025},
        players,
        {"rushing": ngs_rushing},
        predict_season=2026,
    ).set_index("gsis_id")

    assert set(result.index) == {"VET", "ROOK"}
    assert result.loc["VET", "prior_carries"] == 175
    assert result.loc["VET", "has_ngs_rushing"] == 1
    assert result.loc["VET", "ngs_rushing_rush_yards_over_expected_per_att"] == 0.35
    assert result.loc["ROOK", "has_prior_season"] == 0
    assert result.loc["ROOK", "has_ngs_rushing"] == 0
    assert result.loc["ROOK", "is_rookie"] == 1
    assert np.isnan(result.loc["ROOK", "prior_carries"])
    assert np.isnan(
        result.loc["ROOK", "ngs_rushing_rush_yards_over_expected_per_att"]
    )
    assert result["breakout"].isna().all()


def test_cached_download_skips_network_for_nonempty_file(tmp_path: Path):
    cached = tmp_path / "players.parquet"
    cached.write_bytes(b"already here")

    class NetworkMustNotRun:
        def get(self, *args, **kwargs):  # pragma: no cover - assertion path
            raise AssertionError("network should not be called for a cache hit")

    result = download_cached(
        "https://example.test/players.parquet",
        cached,
        session=NetworkMustNotRun(),
    )

    assert result == cached
    assert cached.read_bytes() == b"already here"


def test_release_urls_match_current_nflverse_assets():
    assert stats_url(2025).endswith(
        "/stats_player/stats_player_reg_2025.parquet"
    )
    assert players_url().endswith("/players/players.parquet")
    assert ngs_url("passing").endswith(
        "/nextgen_stats/ngs_passing.parquet"
    )
