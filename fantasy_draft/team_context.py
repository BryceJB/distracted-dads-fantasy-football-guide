"""Leakage-safe team environment and strength-of-schedule features.

For a target season ``Y`` the offense features in this module come from the
player's team in ``Y-1``.  Strength of schedule uses the opponents scheduled
for ``Y`` but grades those defenses only with position-level fantasy points
allowed in ``Y-1``.  The schedule is therefore forward-looking while the
opponent-quality measurement remains preseason safe.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


TEAM_CONTEXT_FEATURES = (
    "team_prior_games",
    "team_prior_plays_per_game",
    "team_prior_pass_rate",
    "team_prior_passing_yards_per_game",
    "team_prior_rushing_yards_per_game",
    "team_prior_total_yards_per_game",
    "team_prior_touchdowns_per_game",
    "team_prior_passing_epa_per_dropback",
    "team_prior_rushing_epa_per_carry",
    "team_prior_offensive_epa_per_play",
    "team_prior_offense_rank",
    "team_prior_offense_percentile",
    "sos_games",
    "sos_opponent_ppr_allowed_per_game",
    "sos_ease_rank",
    "sos_ease_percentile",
    "has_team_context",
    "has_sos",
)

_POSITION_ALIASES = {"HB": "RB", "FB": "RB", "TB": "RB"}


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(
        frame.get(column, pd.Series(np.nan, index=frame.index)),
        errors="coerce",
    )


def _safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    top = pd.to_numeric(numerator, errors="coerce")
    bottom = pd.to_numeric(denominator, errors="coerce")
    return top.div(bottom.where(bottom.gt(0))).replace([np.inf, -np.inf], np.nan)


def _normalize_position(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .str.upper()
        .str.strip()
        .replace(_POSITION_ALIASES)
    )


def _prepare_team_offense(frame: pd.DataFrame, source_season: int) -> pd.DataFrame:
    """Convert one regular-season team summary into target-season features."""

    if frame is None or frame.empty:
        return pd.DataFrame(columns=["season", "context_team"])
    if "team" not in frame:
        raise ValueError("Team stats must include a team column.")

    data = frame.copy()
    if "season" in data:
        data = data[
            pd.to_numeric(data["season"], errors="coerce").eq(int(source_season))
        ].copy()
    if "season_type" in data:
        data = data[
            data["season_type"].astype("string").str.upper().eq("REG")
        ].copy()
    if data.empty:
        return pd.DataFrame(columns=["season", "context_team"])

    # Release summaries are normally unique by team-season.  Grouping keeps
    # injected/test data deterministic if duplicate rows are supplied.
    numeric_columns = [
        "games",
        "attempts",
        "carries",
        "sacks_suffered",
        "passing_yards",
        "rushing_yards",
        "passing_tds",
        "rushing_tds",
        "passing_epa",
        "rushing_epa",
    ]
    data["team"] = data["team"].astype("string").str.upper().str.strip()
    for column in numeric_columns:
        data[column] = _numeric(data, column)
    grouped = data.groupby("team", as_index=False, dropna=False)[numeric_columns].sum(
        min_count=1
    )

    games = grouped["games"]
    dropbacks = grouped["attempts"] + grouped["sacks_suffered"].fillna(0)
    plays = dropbacks + grouped["carries"]
    total_yards = grouped["passing_yards"] + grouped["rushing_yards"]
    total_epa = grouped["passing_epa"] + grouped["rushing_epa"]

    result = pd.DataFrame(
        {
            "season": int(source_season) + 1,
            "context_team": grouped["team"],
            "team_prior_games": games,
            "team_prior_plays_per_game": _safe_rate(plays, games),
            "team_prior_pass_rate": _safe_rate(dropbacks, plays),
            "team_prior_passing_yards_per_game": _safe_rate(
                grouped["passing_yards"], games
            ),
            "team_prior_rushing_yards_per_game": _safe_rate(
                grouped["rushing_yards"], games
            ),
            "team_prior_total_yards_per_game": _safe_rate(total_yards, games),
            "team_prior_touchdowns_per_game": _safe_rate(
                grouped["passing_tds"] + grouped["rushing_tds"], games
            ),
            "team_prior_passing_epa_per_dropback": _safe_rate(
                grouped["passing_epa"], dropbacks
            ),
            "team_prior_rushing_epa_per_carry": _safe_rate(
                grouped["rushing_epa"], grouped["carries"]
            ),
            "team_prior_offensive_epa_per_play": _safe_rate(total_epa, plays),
        }
    )
    quality = result["team_prior_offensive_epa_per_play"]
    result["team_prior_offense_rank"] = quality.rank(
        method="min", ascending=False
    )
    result["team_prior_offense_percentile"] = quality.rank(
        method="average", pct=True, ascending=True
    ).mul(100)
    result["has_team_context"] = np.int8(1)
    return result


def _prepare_defense_allowance(
    frame: pd.DataFrame, source_season: int, positions: set[str]
) -> pd.DataFrame:
    """Summarize prior-year PPR points allowed by defense and position."""

    required = {"position", "opponent_team", "fantasy_points_ppr"}
    if frame is None or frame.empty:
        return pd.DataFrame(
            columns=[
                "source_season",
                "defense_team",
                "position",
                "defense_ppr_allowed_per_game",
            ]
        )
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            "Weekly player stats are missing: " + ", ".join(sorted(missing))
        )

    data = frame.copy()
    if "season" in data:
        data = data[
            pd.to_numeric(data["season"], errors="coerce").eq(int(source_season))
        ].copy()
    if "season_type" in data:
        data = data[
            data["season_type"].astype("string").str.upper().eq("REG")
        ].copy()
    data["position"] = _normalize_position(data["position"])
    data = data[data["position"].isin(positions)].copy()
    data["defense_team"] = (
        data["opponent_team"].astype("string").str.upper().str.strip()
    )
    data["fantasy_points_ppr"] = pd.to_numeric(
        data["fantasy_points_ppr"], errors="coerce"
    ).fillna(0.0)
    if "game_id" in data:
        game_key = "game_id"
    elif "week" in data:
        game_key = "week"
    else:
        data["_game"] = np.arange(len(data))
        game_key = "_game"

    allowed = (
        data.groupby(["defense_team", "position"], as_index=False)
        .agg(
            allowed_points=("fantasy_points_ppr", "sum"),
            defense_games=(game_key, "nunique"),
        )
    )
    allowed["defense_ppr_allowed_per_game"] = _safe_rate(
        allowed["allowed_points"], allowed["defense_games"]
    )
    allowed["source_season"] = int(source_season)
    return allowed[
        [
            "source_season",
            "defense_team",
            "position",
            "defense_ppr_allowed_per_game",
        ]
    ]


def _schedule_opponents(
    schedules: pd.DataFrame, target_seasons: set[int]
) -> pd.DataFrame:
    required = {"season", "home_team", "away_team"}
    missing = required - set(schedules.columns)
    if missing:
        raise ValueError("Schedules are missing: " + ", ".join(sorted(missing)))
    data = schedules.copy()
    data["season"] = pd.to_numeric(data["season"], errors="coerce")
    data = data[data["season"].isin(target_seasons)].copy()
    if "game_type" in data:
        data = data[
            data["game_type"].astype("string").str.upper().eq("REG")
        ].copy()
    if data.empty:
        return pd.DataFrame(columns=["season", "context_team", "opponent_team"])

    home = data[["season", "home_team", "away_team"]].rename(
        columns={"home_team": "context_team", "away_team": "opponent_team"}
    )
    away = data[["season", "away_team", "home_team"]].rename(
        columns={"away_team": "context_team", "home_team": "opponent_team"}
    )
    opponents = pd.concat([home, away], ignore_index=True)
    for column in ("context_team", "opponent_team"):
        opponents[column] = (
            opponents[column].astype("string").str.upper().str.strip()
        )
    return opponents


def build_team_context_features(
    team_stats_by_season: Mapping[int, pd.DataFrame],
    weekly_player_stats_by_season: Mapping[int, pd.DataFrame],
    schedules: pd.DataFrame,
    *,
    target_seasons: Sequence[int],
    positions: Sequence[str] = ("QB", "RB", "WR", "TE"),
) -> pd.DataFrame:
    """Return one preseason-safe context row per season/team/position."""

    targets = {int(season) for season in target_seasons}
    normalized_positions = {
        _POSITION_ALIASES.get(str(position).upper(), str(position).upper())
        for position in positions
    }
    if not targets:
        return pd.DataFrame(columns=["season", "context_team", "position"])

    offense_frames = [
        _prepare_team_offense(frame, int(source_season))
        for source_season, frame in sorted(team_stats_by_season.items())
        if int(source_season) + 1 in targets
    ]
    offense = (
        pd.concat(offense_frames, ignore_index=True, sort=False)
        if offense_frames
        else pd.DataFrame(columns=["season", "context_team"])
    )

    defense_frames = [
        _prepare_defense_allowance(
            frame, int(source_season), normalized_positions
        )
        for source_season, frame in sorted(weekly_player_stats_by_season.items())
        if int(source_season) + 1 in targets
    ]
    defense = (
        pd.concat(defense_frames, ignore_index=True, sort=False)
        if defense_frames
        else pd.DataFrame(
            columns=[
                "source_season",
                "defense_team",
                "position",
                "defense_ppr_allowed_per_game",
            ]
        )
    )

    opponents = _schedule_opponents(schedules, targets)
    if opponents.empty:
        sos = pd.DataFrame(columns=["season", "context_team", "position"])
    else:
        position_frame = pd.DataFrame(
            {"position": sorted(normalized_positions), "_join": 1}
        )
        expanded = opponents.assign(_join=1).merge(position_frame, on="_join").drop(
            columns="_join"
        )
        expanded["source_season"] = expanded["season"].astype(int) - 1
        expanded = expanded.merge(
            defense,
            left_on=["source_season", "opponent_team", "position"],
            right_on=["source_season", "defense_team", "position"],
            how="left",
        )
        sos = (
            expanded.groupby(
                ["season", "context_team", "position"], as_index=False
            )
            .agg(
                sos_games=("opponent_team", "size"),
                sos_opponent_ppr_allowed_per_game=(
                    "defense_ppr_allowed_per_game",
                    "mean",
                ),
            )
        )
        sos["sos_ease_rank"] = sos.groupby(
            ["season", "position"], dropna=False
        )["sos_opponent_ppr_allowed_per_game"].rank(
            method="min", ascending=False
        )
        sos["sos_ease_percentile"] = sos.groupby(
            ["season", "position"], dropna=False
        )["sos_opponent_ppr_allowed_per_game"].rank(
            method="average", pct=True, ascending=True
        ).mul(100)
        sos["has_sos"] = (
            sos["sos_opponent_ppr_allowed_per_game"].notna().astype("int8")
        )

    if sos.empty and offense.empty:
        return pd.DataFrame(columns=["season", "context_team", "position"])
    if sos.empty:
        position_frame = pd.DataFrame(
            {"position": sorted(normalized_positions), "_join": 1}
        )
        result = offense.assign(_join=1).merge(position_frame, on="_join").drop(
            columns="_join"
        )
    else:
        result = sos.merge(
            offense,
            on=["season", "context_team"],
            how="left",
            validate="many_to_one",
        )

    for flag in ("has_team_context", "has_sos"):
        if flag not in result:
            result[flag] = np.int8(0)
        result[flag] = result[flag].eq(1).astype("int8")
    ordered = ["season", "context_team", "position"]
    ordered.extend(column for column in TEAM_CONTEXT_FEATURES if column in result)
    return result[ordered].sort_values(
        ["season", "context_team", "position"]
    ).reset_index(drop=True)


__all__ = ["TEAM_CONTEXT_FEATURES", "build_team_context_features"]
