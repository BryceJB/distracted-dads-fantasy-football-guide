"""Build leakage-safe player-season data from public nflverse releases.

The returned frame is organized around a *target* season.  For a row whose
``season`` is Y, every column beginning with ``prior_`` or ``ngs_`` comes from
season Y-1.  Outcome columns end in ``_next`` and the current prediction season
has null outcomes and a null ``breakout`` label.

The nflverse data repository is generally distributed under CC BY 4.0.  Some
upstream data has additional terms, so applications that redistribute the data
should retain attribution and review the relevant upstream terms.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import pandas as pd
import requests

from .team_context import TEAM_CONTEXT_FEATURES, build_team_context_features


NFLVERSE_RELEASE_ROOT = (
    "https://github.com/nflverse/nflverse-data/releases/download"
)
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache"
DEFAULT_POSITIONS = ("QB", "RB", "WR", "TE")
DEFAULT_STARTER_CUTOFFS = {"QB": 12, "RB": 24, "WR": 24, "TE": 12}
USER_AGENT = "DistractedDadsFantasyFootballGuide/1.0 (personal research; nflverse data client)"


# Offensive fields that are useful for fantasy modeling.  Restricting the
# feature set avoids feeding kicker/IDP columns and stringified kick lists into
# the offensive breakout model while remaining tolerant of schema additions.
PRIOR_STAT_COLUMNS = (
    "games",
    "fantasy_points",
    "fantasy_points_ppr",
    "completions",
    "attempts",
    "passing_yards",
    "passing_tds",
    "passing_interceptions",
    "sacks_suffered",
    "sack_yards_lost",
    "sack_fumbles",
    "sack_fumbles_lost",
    "passing_air_yards",
    "passing_yards_after_catch",
    "passing_first_downs",
    "passing_epa",
    "passing_cpoe",
    "passing_2pt_conversions",
    "pacr",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "rushing_fumbles",
    "rushing_fumbles_lost",
    "rushing_first_downs",
    "rushing_epa",
    "rushing_2pt_conversions",
    "receptions",
    "targets",
    "receiving_yards",
    "receiving_tds",
    "receiving_fumbles",
    "receiving_fumbles_lost",
    "receiving_air_yards",
    "receiving_yards_after_catch",
    "receiving_first_downs",
    "receiving_epa",
    "receiving_2pt_conversions",
    "racr",
    "target_share",
    "air_yards_share",
    "wopr",
)

ENGINEERED_STAT_COLUMNS = (
    "fantasy_points_per_game",
    "fantasy_points_ppr_per_game",
    "attempts_per_game",
    "carries_per_game",
    "targets_per_game",
    "receptions_per_game",
    "passing_yards_per_attempt",
    "rushing_yards_per_carry",
    "receiving_yards_per_target",
    "receiving_yards_per_reception",
    "passing_td_rate",
    "rushing_td_rate",
    "receiving_td_rate",
)

PLAYER_METADATA_COLUMNS = (
    "birth_date",
    "height",
    "weight",
    "rookie_season",
    "last_season",
    "draft_year",
    "draft_round",
    "draft_pick",
)

NGS_IDENTITY_COLUMNS = {
    "season",
    "week",
    "season_type",
    "game_type",
    "player_gsis_id",
    "gsis_id",
    "player_display_name",
    "player_first_name",
    "player_last_name",
    "player_short_name",
    "player_position",
    "player_jersey_number",
    "team_abbr",
}

NGS_VOLUME_COLUMNS = {
    "passing": ("attempts", "completions"),
    "rushing": ("rush_attempts",),
    "receiving": ("targets", "receptions"),
}

_POSITION_ALIASES = {
    "HB": "RB",
    "FB": "RB",
    "TB": "RB",
}


def stats_url(season: int) -> str:
    """Return the nflverse regular-season player summary URL for ``season``."""

    return (
        f"{NFLVERSE_RELEASE_ROOT}/stats_player/"
        f"stats_player_reg_{int(season)}.parquet"
    )


def players_url() -> str:
    """Return the current nflverse player identity/metadata URL."""

    return f"{NFLVERSE_RELEASE_ROOT}/players/players.parquet"


def ngs_url(stat_type: str) -> str:
    """Return the nflverse all-season Next Gen Stats URL."""

    if stat_type not in NGS_VOLUME_COLUMNS:
        valid = ", ".join(sorted(NGS_VOLUME_COLUMNS))
        raise ValueError(f"Unknown NGS stat type {stat_type!r}; expected {valid}.")
    return f"{NFLVERSE_RELEASE_ROOT}/nextgen_stats/ngs_{stat_type}.parquet"


def team_stats_url(season: int) -> str:
    """Return the nflverse regular-season team summary URL for ``season``."""

    return (
        f"{NFLVERSE_RELEASE_ROOT}/stats_team/"
        f"stats_team_reg_{int(season)}.parquet"
    )


def weekly_player_stats_url(season: int) -> str:
    """Return the nflverse weekly player-stat URL used for defensive splits."""

    return (
        f"{NFLVERSE_RELEASE_ROOT}/stats_player/"
        f"stats_player_week_{int(season)}.parquet"
    )


def schedules_url() -> str:
    """Return nflverse's maintained past-and-future schedule CSV."""

    return "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"


def download_cached(
    url: str,
    destination: str | Path,
    *,
    refresh: bool = False,
    timeout: int = 120,
    session: requests.Session | None = None,
) -> Path:
    """Download ``url`` atomically unless a non-empty cached file exists."""

    path = Path(destination)
    if not refresh and path.is_file() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    client: Any = session or requests
    temporary_path: Path | None = None
    try:
        with client.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            stream=True,
        ) as response:
            response.raise_for_status()
            with NamedTemporaryFile(
                mode="wb", prefix=f".{path.name}.", suffix=".part", dir=path.parent,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        temporary.write(chunk)

        if temporary_path is None or temporary_path.stat().st_size == 0:
            raise OSError(f"Downloaded an empty file from {url}")
        temporary_path.replace(path)
        return path
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _read_release_parquet(
    url: str,
    cache_dir: Path,
    *,
    refresh: bool,
    session: requests.Session | None,
    parquet_reader: Callable[[Path], pd.DataFrame],
) -> pd.DataFrame:
    cache_path = cache_dir / url.rsplit("/", maxsplit=1)[-1]
    local_path = download_cached(
        url, cache_path, refresh=refresh, session=session
    )
    try:
        return parquet_reader(local_path)
    except Exception:
        # A prior interrupted process may have left a corrupt cache.  Re-fetch
        # once before surfacing the parsing error.
        if refresh:
            raise
        local_path = download_cached(
            url, cache_path, refresh=True, session=session
        )
        return parquet_reader(local_path)


def load_nflverse_frames(
    seasons: Sequence[int],
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    session: requests.Session | None = None,
    parquet_reader: Callable[[Path], pd.DataFrame] = pd.read_parquet,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame, dict[str, pd.DataFrame]]:
    """Download and load the source frames required by the breakout pipeline."""

    years = sorted({int(season) for season in seasons})
    if not years:
        raise ValueError("At least one stats season is required.")
    cache_path = Path(cache_dir)

    stats_by_season = {
        season: _read_release_parquet(
            stats_url(season),
            cache_path,
            refresh=refresh,
            session=session,
            parquet_reader=parquet_reader,
        )
        for season in years
    }
    players = _read_release_parquet(
        players_url(),
        cache_path,
        refresh=refresh,
        session=session,
        parquet_reader=parquet_reader,
    )
    ngs = {
        stat_type: _read_release_parquet(
            ngs_url(stat_type),
            cache_path,
            refresh=refresh,
            session=session,
            parquet_reader=parquet_reader,
        )
        for stat_type in NGS_VOLUME_COLUMNS
    }
    return stats_by_season, players, ngs


def load_team_context_frames(
    seasons: Sequence[int],
    *,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    session: requests.Session | None = None,
    parquet_reader: Callable[[Path], pd.DataFrame] = pd.read_parquet,
    csv_reader: Callable[[Path], pd.DataFrame] = pd.read_csv,
) -> tuple[dict[int, pd.DataFrame], dict[int, pd.DataFrame], pd.DataFrame]:
    """Download prior-team summaries, weekly position data, and schedules."""

    years = sorted({int(season) for season in seasons})
    if not years:
        raise ValueError("At least one team-context season is required.")
    cache_path = Path(cache_dir)
    team_stats = {
        season: _read_release_parquet(
            team_stats_url(season),
            cache_path,
            refresh=refresh,
            session=session,
            parquet_reader=parquet_reader,
        )
        for season in years
    }
    weekly_player_stats = {
        season: _read_release_parquet(
            weekly_player_stats_url(season),
            cache_path,
            refresh=refresh,
            session=session,
            parquet_reader=parquet_reader,
        )
        for season in years
    }
    schedule_path = download_cached(
        schedules_url(),
        cache_path / "games.csv",
        refresh=refresh,
        session=session,
    )
    try:
        schedules = csv_reader(schedule_path)
    except Exception:
        if refresh:
            raise
        schedule_path = download_cached(
            schedules_url(),
            cache_path / "games.csv",
            refresh=True,
            session=session,
        )
        schedules = csv_reader(schedule_path)
    return team_stats, weekly_player_stats, schedules


def _normalize_position(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.upper().str.strip()
    return normalized.replace(_POSITION_ALIASES)


def _first_available_column(frame: pd.DataFrame, names: Sequence[str]) -> str:
    for name in names:
        if name in frame.columns:
            return name
    raise ValueError(f"Expected one of these columns: {', '.join(names)}")


def _prepare_stats_frame(frame: pd.DataFrame, season: int) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(
            columns=["gsis_id", "season", "player", "position", "team"]
        )

    data = frame.copy()
    id_column = _first_available_column(data, ("player_id", "gsis_id"))
    name_column = _first_available_column(
        data, ("player_display_name", "player_name", "display_name")
    )
    position_column = _first_available_column(
        data, ("position", "position_group")
    )

    if "season" in data:
        parsed_season = pd.to_numeric(data["season"], errors="coerce")
        data = data[parsed_season.eq(int(season))].copy()
    data["season"] = int(season)
    data["gsis_id"] = data[id_column].astype("string")
    data["player"] = data[name_column].astype("string")
    data["position"] = _normalize_position(data[position_column])
    team_column = next(
        (column for column in ("recent_team", "team") if column in data),
        None,
    )
    data["team"] = (
        data[team_column].astype("string")
        if team_column is not None
        else pd.Series(pd.NA, index=data.index, dtype="string")
    )

    keep = ["gsis_id", "season", "player", "position", "team"]
    for column in PRIOR_STAT_COLUMNS:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
            keep.append(column)

    data = data[keep]
    data = data[data["gsis_id"].notna()].copy()
    # Summary releases are normally unique by player-season.  In the rare case
    # of multiple rows (for example after a mid-season team change), keep the
    # row carrying the most total PPR production so joins remain one-to-one.
    sort_column = (
        "fantasy_points_ppr"
        if "fantasy_points_ppr" in data
        else next((col for col in PRIOR_STAT_COLUMNS if col in data), None)
    )
    if sort_column is not None:
        data = data.sort_values(sort_column, ascending=False, na_position="last")
    return data.drop_duplicates(["gsis_id", "season"], keep="first")


def _prepare_ngs_summary(
    frame: pd.DataFrame | None,
    stat_type: str,
    seasons: set[int],
) -> pd.DataFrame:
    flag_column = f"has_ngs_{stat_type}"
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["gsis_id", "season", flag_column])

    data = frame.copy()
    id_column = _first_available_column(data, ("player_gsis_id", "gsis_id"))
    if "season" not in data or "week" not in data:
        raise ValueError(f"NGS {stat_type} data must include season and week.")

    data["season"] = pd.to_numeric(data["season"], errors="coerce")
    data["week"] = pd.to_numeric(data["week"], errors="coerce")
    data = data[data["season"].isin(seasons) & data["week"].eq(0)].copy()
    season_type_column = next(
        (column for column in ("season_type", "game_type") if column in data),
        None,
    )
    if season_type_column is not None:
        data = data[
            data[season_type_column].astype("string").str.upper().eq("REG")
        ].copy()

    data["gsis_id"] = data[id_column].astype("string")
    data = data[data["gsis_id"].notna()].copy()
    volume_column = next(
        (column for column in NGS_VOLUME_COLUMNS[stat_type] if column in data),
        None,
    )
    if volume_column is not None:
        data["_ngs_volume"] = pd.to_numeric(
            data[volume_column], errors="coerce"
        ).fillna(-1)
        data = data.sort_values("_ngs_volume", ascending=False)
    data = data.drop_duplicates(["gsis_id", "season"], keep="first")

    metric_columns = [
        column
        for column in data.columns
        if column not in NGS_IDENTITY_COLUMNS and column != "_ngs_volume"
    ]
    result = data[["gsis_id", "season"]].copy()
    for column in metric_columns:
        result[f"ngs_{stat_type}_{column}"] = pd.to_numeric(
            data[column], errors="coerce"
        )
    result[flag_column] = np.int8(1)
    return result


def _rank_within_position(
    frame: pd.DataFrame, points_column: str
) -> pd.Series:
    return frame.groupby(["season", "position"], dropna=False)[
        points_column
    ].rank(method="min", ascending=False)


def _safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    top = pd.to_numeric(numerator, errors="coerce")
    bottom = pd.to_numeric(denominator, errors="coerce")
    return top.div(bottom.where(bottom.gt(0))).replace([np.inf, -np.inf], np.nan)


def _add_rate_features(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    games = data.get("games", pd.Series(np.nan, index=data.index))
    per_game = {
        "fantasy_points": "fantasy_points_per_game",
        "fantasy_points_ppr": "fantasy_points_ppr_per_game",
        "attempts": "attempts_per_game",
        "carries": "carries_per_game",
        "targets": "targets_per_game",
        "receptions": "receptions_per_game",
    }
    for source, destination in per_game.items():
        values = data.get(source, pd.Series(np.nan, index=data.index))
        data[destination] = _safe_rate(values, games)

    rate_specs = {
        "passing_yards_per_attempt": ("passing_yards", "attempts"),
        "rushing_yards_per_carry": ("rushing_yards", "carries"),
        "receiving_yards_per_target": ("receiving_yards", "targets"),
        "receiving_yards_per_reception": ("receiving_yards", "receptions"),
        "passing_td_rate": ("passing_tds", "attempts"),
        "rushing_td_rate": ("rushing_tds", "carries"),
        "receiving_td_rate": ("receiving_tds", "targets"),
    }
    for destination, (numerator, denominator) in rate_specs.items():
        data[destination] = _safe_rate(
            data.get(numerator, pd.Series(np.nan, index=data.index)),
            data.get(denominator, pd.Series(np.nan, index=data.index)),
        )
    return data


def _make_prior_features(
    stats: pd.DataFrame,
    ngs: Mapping[str, pd.DataFrame],
    starter_cutoffs: Mapping[str, int],
) -> pd.DataFrame:
    data = _add_rate_features(stats)
    data["position_rank"] = _rank_within_position(
        data, "fantasy_points_ppr"
    )
    starter_cutoff = data["position"].map(starter_cutoffs)
    starter_finish = data["position_rank"].le(starter_cutoff) & starter_cutoff.notna()
    data = data.sort_values(["gsis_id", "season"], kind="mergesort")
    data["had_prior_starter_finish"] = (
        starter_finish.loc[data.index]
        .groupby(data["gsis_id"], dropna=False)
        .cummax()
        .astype("int8")
    )

    source_seasons = set(data["season"].dropna().astype(int))
    for stat_type in NGS_VOLUME_COLUMNS:
        summary = _prepare_ngs_summary(
            ngs.get(stat_type), stat_type, source_seasons
        )
        data = data.merge(summary, on=["gsis_id", "season"], how="left")
        flag = f"has_ngs_{stat_type}"
        data[flag] = data[flag].eq(1).astype("int8")

    rename = {
        "team": "prior_team",
        "position": "prior_position",
        "position_rank": "prior_position_rank",
    }
    rename.update(
        {
            column: f"prior_{column}"
            for column in PRIOR_STAT_COLUMNS + ENGINEERED_STAT_COLUMNS
            if column in data
        }
    )
    data = data.rename(columns=rename)
    data["season"] = data["season"].astype(int) + 1
    data["has_prior_season"] = np.int8(1)
    keep = [
        "gsis_id",
        "season",
        "prior_team",
        "prior_position",
        "prior_position_rank",
        "had_prior_starter_finish",
        "has_prior_season",
    ]
    keep.extend(column for column in data if column.startswith("prior_") and column not in keep)
    keep.extend(column for column in data if column.startswith("ngs_"))
    keep.extend(column for column in data if column.startswith("has_ngs_"))
    return data[list(dict.fromkeys(keep))]


def _make_outcomes(stats: pd.DataFrame) -> pd.DataFrame:
    points = (
        stats["fantasy_points_ppr"]
        if "fantasy_points_ppr" in stats
        else pd.Series(np.nan, index=stats.index)
    )
    games = pd.to_numeric(
        stats.get("games", pd.Series(np.nan, index=stats.index)),
        errors="coerce",
    )
    outcomes = stats[["gsis_id", "season", "player", "position", "team"]].copy()
    outcomes = outcomes.rename(
        columns={"position": "outcome_position", "team": "team_next"}
    )
    outcomes["fantasy_points_next"] = pd.to_numeric(points, errors="coerce")
    outcomes["games_next"] = games
    outcomes["fantasy_points_ppr_per_game_next"] = _safe_rate(
        outcomes["fantasy_points_next"], outcomes["games_next"]
    )
    rank_frame = outcomes.rename(columns={"outcome_position": "position"})
    outcomes["position_rank_next"] = _rank_within_position(
        rank_frame, "fantasy_points_next"
    )
    outcomes["position_ppg_rank_next"] = _rank_within_position(
        rank_frame, "fantasy_points_ppr_per_game_next"
    )
    return outcomes


def _prepare_player_metadata(players: pd.DataFrame) -> pd.DataFrame:
    if players.empty:
        return pd.DataFrame(columns=["gsis_id", "metadata_player", "metadata_position"])

    data = players.copy()
    id_column = _first_available_column(data, ("gsis_id", "player_id"))
    name_column = _first_available_column(
        data, ("display_name", "player_display_name", "player_name")
    )
    position_column = _first_available_column(
        data, ("position", "position_group")
    )
    result = pd.DataFrame(
        {
            "gsis_id": data[id_column].astype("string"),
            "metadata_player": data[name_column].astype("string"),
            "metadata_position": _normalize_position(data[position_column]),
        }
    )
    for column in PLAYER_METADATA_COLUMNS:
        if column in data:
            result[column] = data[column]
    if "latest_team" in data:
        result["latest_team"] = data["latest_team"].astype("string")
    elif "team" in data:
        result["latest_team"] = data["team"].astype("string")
    else:
        result["latest_team"] = pd.Series(pd.NA, index=data.index, dtype="string")
    result["status"] = (
        data["status"].astype("string").str.upper()
        if "status" in data
        else pd.Series(pd.NA, index=data.index, dtype="string")
    )
    return result[result["gsis_id"].notna()].drop_duplicates("gsis_id")


def _historical_candidates(
    prior: pd.DataFrame,
    metadata: pd.DataFrame,
    seasons: set[int],
    positions: set[str],
) -> pd.DataFrame:
    """Approximate preseason cohorts from prior-year players plus rookies.

    Historical roster snapshots are not available in the source bundle.  This
    cohort intentionally avoids target-season participation: veterans enter by
    appearing in Y-1, while rookies enter from their documented rookie season.
    Players who record no target-season statistics remain eligible negatives.
    """

    veterans = prior[prior["season"].isin(seasons)].copy()
    veterans["player"] = pd.NA
    veterans["position"] = veterans["prior_position"]
    veterans["team_next"] = veterans["prior_team"]

    rookie_year = pd.to_numeric(
        metadata.get("rookie_season", pd.Series(np.nan, index=metadata.index)),
        errors="coerce",
    )
    rookies = metadata[
        rookie_year.isin(seasons) & metadata["metadata_position"].isin(positions)
    ].copy()
    rookies = pd.DataFrame(
        {
            "gsis_id": rookies["gsis_id"],
            "season": rookie_year.loc[rookies.index].astype(int),
            "player": rookies["metadata_player"],
            "position": rookies["metadata_position"],
            "team_next": rookies["latest_team"],
        }
    )
    candidate_frames = [
        frame.dropna(axis="columns", how="all")
        for frame in (veterans, rookies)
        if not frame.empty
    ]
    if not candidate_frames:
        return pd.DataFrame(columns=["gsis_id", "season", "player", "position", "team_next"])
    candidates = pd.concat(candidate_frames, ignore_index=True, sort=False)
    for column in ("player", "position", "team_next"):
        if column not in candidates:
            candidates[column] = pd.NA
    return candidates.drop_duplicates(["gsis_id", "season"], keep="first")


def _current_candidates(
    metadata: pd.DataFrame,
    predict_season: int,
    positions: set[str],
) -> pd.DataFrame:
    if metadata.empty:
        return pd.DataFrame(
            columns=["gsis_id", "season", "player", "position", "team_next"]
        )

    data = metadata.copy()
    data = data[data["metadata_position"].isin(positions)].copy()
    team = data["latest_team"].astype("string").str.strip()
    has_team = team.notna() & team.ne("") & ~team.str.upper().isin(
        {"FA", "N/A", "NA", "UNK"}
    )
    excluded_statuses = {"RET", "CUT", "UFA", "NWT", "TRC", "TRD", "TRL", "TRT"}
    eligible_status = ~data["status"].fillna("").isin(excluded_statuses)

    if "last_season" in data:
        last_season = pd.to_numeric(data["last_season"], errors="coerce")
    else:
        last_season = pd.Series(np.nan, index=data.index)
    if "rookie_season" in data:
        rookie_season = pd.to_numeric(data["rookie_season"], errors="coerce")
    else:
        rookie_season = pd.Series(np.nan, index=data.index)
    recently_active = last_season.ge(predict_season - 1) | rookie_season.eq(
        predict_season
    )
    # If a players release lacks last_season, team/status still gives a useful
    # current universe.  When last_season is present, use it to remove retirees.
    season_eligible = recently_active | (last_season.isna() & rookie_season.isna())
    data = data[has_team & eligible_status & season_eligible].copy()

    return pd.DataFrame(
        {
            "gsis_id": data["gsis_id"],
            "season": int(predict_season),
            "player": data["metadata_player"],
            "position": data["metadata_position"],
            "team_next": data["latest_team"],
        }
    ).drop_duplicates("gsis_id")


def derive_breakout_label(
    frame: pd.DataFrame,
    starter_cutoffs: Mapping[str, int] = DEFAULT_STARTER_CUTOFFS,
) -> pd.Series:
    """Label a player's first observed finish inside a position's starter tier.

    A breakout is 1 when the target-season finish is QB/TE top 12 or RB/WR
    top 24 (configurable) and the player has never reached that tier in any
    earlier season available to the dataset.  With the production window this
    means "first observed since 2012"; careers beginning before that date are
    left-censored. Rows without a known target outcome remain null.
    """

    outcome_position = frame.get(
        "outcome_position", pd.Series(pd.NA, index=frame.index)
    )
    outcome_position = outcome_position.where(outcome_position.notna(), frame["position"])
    cutoff = outcome_position.map(starter_cutoffs)
    next_rank = pd.to_numeric(frame["position_rank_next"], errors="coerce")
    known_outcome = pd.to_numeric(
        frame["fantasy_points_next"], errors="coerce"
    ).notna() & cutoff.notna()
    reached_tier = next_rank.le(cutoff)
    had_prior_starter = pd.to_numeric(
        frame.get(
            "had_prior_starter_finish", pd.Series(0, index=frame.index)
        ),
        errors="coerce",
    ).fillna(0).eq(1)
    label = (reached_tier & ~had_prior_starter).astype(float)
    return label.where(known_outcome)


def _add_metadata_features(
    rows: pd.DataFrame, metadata: pd.DataFrame
) -> pd.DataFrame:
    data = rows.merge(metadata, on="gsis_id", how="left")
    data["player"] = data["player"].fillna(data["metadata_player"])
    data["position"] = data["position"].fillna(data["metadata_position"])

    for column in ("height", "weight", "rookie_season", "draft_year", "draft_round", "draft_pick"):
        if column not in data:
            data[column] = np.nan
        data[column] = pd.to_numeric(data[column], errors="coerce")

    birth_date = pd.to_datetime(data.get("birth_date"), errors="coerce")
    target_date = pd.to_datetime(
        data["season"].astype("Int64").astype("string") + "-09-01",
        errors="coerce",
    )
    data["age"] = ((target_date - birth_date).dt.days / 365.2425).round(1)
    data["experience"] = (
        pd.to_numeric(data["season"], errors="coerce") - data["rookie_season"]
    ).clip(lower=0)
    data["is_rookie"] = (
        data["rookie_season"].eq(pd.to_numeric(data["season"], errors="coerce"))
    ).astype("int8")
    data["is_undrafted"] = (
        data["draft_year"].notna()
        & data["draft_round"].isna()
        & data["draft_pick"].isna()
    ).astype("int8")
    return data.drop(
        columns=[
            "metadata_player",
            "metadata_position",
            "latest_team",
            "status",
            "birth_date",
            "last_season",
        ],
        errors="ignore",
    )


def assemble_breakout_dataset(
    stats_by_season: Mapping[int, pd.DataFrame],
    players: pd.DataFrame,
    ngs: Mapping[str, pd.DataFrame] | None = None,
    *,
    team_stats_by_season: Mapping[int, pd.DataFrame] | None = None,
    weekly_player_stats_by_season: Mapping[int, pd.DataFrame] | None = None,
    schedules: pd.DataFrame | None = None,
    predict_season: int | None = None,
    include_current_candidates: bool = True,
    positions: Sequence[str] = DEFAULT_POSITIONS,
    starter_cutoffs: Mapping[str, int] = DEFAULT_STARTER_CUTOFFS,
) -> pd.DataFrame:
    """Assemble leakage-safe target-season rows from already-loaded frames."""

    if not stats_by_season:
        raise ValueError("stats_by_season cannot be empty.")
    normalized_positions = {
        _POSITION_ALIASES.get(str(position).upper(), str(position).upper())
        for position in positions
    }
    prepared_stats = [
        _prepare_stats_frame(frame, int(season))
        for season, frame in sorted(stats_by_season.items())
    ]
    stats = pd.concat(prepared_stats, ignore_index=True, sort=False)
    stats = stats[stats["position"].isin(normalized_positions)].copy()
    if stats.empty:
        raise ValueError("No QB/RB/WR/TE rows were found in the stats data.")
    if "fantasy_points_ppr" not in stats:
        raise ValueError("Player stats must include fantasy_points_ppr.")

    metadata = _prepare_player_metadata(players)
    prior = _make_prior_features(stats, ngs or {}, starter_cutoffs)
    outcomes = _make_outcomes(stats)
    target_seasons_with_prior_data = {
        int(season) + 1 for season in stats_by_season
    }
    completed_target_seasons = set(
        outcomes.loc[
            outcomes["season"].isin(target_seasons_with_prior_data), "season"
        ].astype(int)
    )
    historical = _historical_candidates(
        prior, metadata, completed_target_seasons, normalized_positions
    )
    outcome_payload = outcomes[
        outcomes["season"].isin(completed_target_seasons)
    ].rename(
        columns={"player": "outcome_player", "team_next": "outcome_team"}
    )
    historical = historical.merge(
        outcome_payload,
        on=["gsis_id", "season"],
        how="left",
        validate="one_to_one",
    )
    historical["player"] = historical["outcome_player"].where(
        historical["outcome_player"].notna(), historical["player"]
    )
    historical["team_next"] = historical["outcome_team"].where(
        historical["outcome_team"].notna(), historical["team_next"]
    )
    # Completed-season candidates who recorded no offensive statistics are
    # genuine negatives, not missing labels. Their position rank stays blank.
    historical["fantasy_points_next"] = pd.to_numeric(
        historical["fantasy_points_next"], errors="coerce"
    ).fillna(0.0)
    historical["games_next"] = pd.to_numeric(
        historical.get("games_next"), errors="coerce"
    ).fillna(0.0)
    historical["fantasy_points_ppr_per_game_next"] = pd.to_numeric(
        historical.get("fantasy_points_ppr_per_game_next"), errors="coerce"
    ).fillna(0.0)
    historical = historical.drop(
        columns=["outcome_player", "outcome_team"], errors="ignore"
    )

    rows = [historical] if not historical.empty else []
    if predict_season is not None and include_current_candidates:
        current = _current_candidates(
            metadata, int(predict_season), normalized_positions
        )
        if current.empty:
            # Fall back to last-year participants if the players release does
            # not expose enough current roster fields to identify candidates.
            current = prior[prior["season"].eq(int(predict_season))][
                ["gsis_id", "season", "prior_position", "prior_team"]
            ].copy()
            current["player"] = pd.NA
            current["position"] = current["prior_position"]
            current["team_next"] = current["prior_team"]
            current = current.drop(columns=["prior_position", "prior_team"])
        current = current.merge(
            prior[prior["season"].eq(int(predict_season))],
            on=["gsis_id", "season"],
            how="left",
        )
        current["fantasy_points_next"] = np.nan
        current["games_next"] = np.nan
        current["fantasy_points_ppr_per_game_next"] = np.nan
        current["position_rank_next"] = np.nan
        current["position_ppg_rank_next"] = np.nan
        rows.append(current)

    if not rows:
        raise ValueError("No historical or current candidate rows were assembled.")
    result = pd.concat(rows, ignore_index=True, sort=False)
    result = _add_metadata_features(result, metadata)
    if (
        team_stats_by_season
        and weekly_player_stats_by_season
        and schedules is not None
        and not schedules.empty
    ):
        context = build_team_context_features(
            team_stats_by_season,
            weekly_player_stats_by_season,
            schedules,
            target_seasons=sorted(result["season"].dropna().astype(int).unique()),
            positions=sorted(normalized_positions),
        )
        result["context_team"] = result.get(
            "prior_team", pd.Series(pd.NA, index=result.index)
        ).astype("string")
        if predict_season is not None:
            current_mask = pd.to_numeric(
                result["season"], errors="coerce"
            ).eq(int(predict_season))
            current_team = result.get(
                "team_next", pd.Series(pd.NA, index=result.index)
            ).astype("string")
            result.loc[current_mask, "context_team"] = current_team.loc[
                current_mask
            ].where(
                current_team.loc[current_mask].notna(),
                result.loc[current_mask, "context_team"],
            )
        result["context_team"] = (
            result["context_team"].str.upper().str.strip()
        )
        result = result.merge(
            context,
            on=["season", "context_team", "position"],
            how="left",
            validate="many_to_one",
        )
    else:
        result["context_team"] = result.get(
            "prior_team", pd.Series(pd.NA, index=result.index)
        ).astype("string")
    result["has_prior_season"] = result["has_prior_season"].eq(1).astype("int8")
    result["had_prior_starter_finish"] = (
        pd.to_numeric(
            result.get(
                "had_prior_starter_finish", pd.Series(0, index=result.index)
            ),
            errors="coerce",
        )
        .fillna(0)
        .eq(1)
        .astype("int8")
    )
    first_observed_season = min(int(season) for season in stats_by_season)
    result["career_history_complete"] = (
        pd.to_numeric(result["rookie_season"], errors="coerce")
        .ge(first_observed_season)
        .fillna(False)
        .astype("int8")
    )
    for stat_type in NGS_VOLUME_COLUMNS:
        flag = f"has_ngs_{stat_type}"
        if flag not in result:
            result[flag] = np.int8(0)
        result[flag] = result[flag].eq(1).astype("int8")
    for flag in ("has_team_context", "has_sos"):
        if flag not in result:
            result[flag] = np.int8(0)
        result[flag] = result[flag].eq(1).astype("int8")

    result["breakout"] = derive_breakout_label(result, starter_cutoffs)
    result["season"] = pd.to_numeric(result["season"], errors="raise").astype(int)
    result = result.sort_values(
        ["season", "position", "fantasy_points_next", "player"],
        ascending=[True, True, False, True],
        na_position="last",
    ).drop_duplicates(["gsis_id", "season"], keep="first")

    identifiers = ["player", "gsis_id", "season", "position", "team_next"]
    metadata_features = [
        "age",
        "experience",
        "is_rookie",
        "is_undrafted",
        "height",
        "weight",
        "rookie_season",
        "draft_year",
        "draft_round",
        "draft_pick",
        "has_prior_season",
        "had_prior_starter_finish",
        "career_history_complete",
    ]
    prior_features = [
        column for column in result if column.startswith("prior_")
    ]
    ngs_features = [column for column in result if column.startswith("ngs_")]
    ngs_flags = [column for column in result if column.startswith("has_ngs_")]
    context_features = [
        "context_team",
        *(column for column in TEAM_CONTEXT_FEATURES if column in result),
    ]
    outcomes_columns = [
        "fantasy_points_next",
        "games_next",
        "fantasy_points_ppr_per_game_next",
        "position_rank_next",
        "position_ppg_rank_next",
        "breakout",
    ]
    ordered = (
        identifiers
        + metadata_features
        + prior_features
        + ngs_features
        + ngs_flags
        + context_features
        + outcomes_columns
    )
    ordered = [column for column in dict.fromkeys(ordered) if column in result]
    return result[ordered].reset_index(drop=True)


def build_breakout_dataset(
    *,
    start_season: int = 2012,
    last_completed_season: int = 2025,
    predict_season: int | None = 2026,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    refresh: bool = False,
    include_current_candidates: bool = True,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Download nflverse sources and build the production breakout dataset."""

    if start_season > last_completed_season:
        raise ValueError("start_season must not be after last_completed_season.")
    if predict_season is not None and predict_season - 1 > last_completed_season:
        raise ValueError(
            "The season immediately before predict_season must be downloaded."
        )

    seasons = list(range(int(start_season), int(last_completed_season) + 1))
    stats, players, ngs = load_nflverse_frames(
        seasons,
        cache_dir=cache_dir,
        refresh=refresh,
        session=session,
    )
    team_stats, weekly_player_stats, schedules = load_team_context_frames(
        seasons,
        cache_dir=cache_dir,
        refresh=refresh,
        session=session,
    )
    return assemble_breakout_dataset(
        stats,
        players,
        ngs,
        team_stats_by_season=team_stats,
        weekly_player_stats_by_season=weekly_player_stats,
        schedules=schedules,
        predict_season=predict_season,
        include_current_candidates=include_current_candidates,
    )


__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_STARTER_CUTOFFS",
    "assemble_breakout_dataset",
    "build_breakout_dataset",
    "derive_breakout_label",
    "download_cached",
    "load_nflverse_frames",
    "load_team_context_frames",
    "ngs_url",
    "players_url",
    "schedules_url",
    "stats_url",
    "team_stats_url",
    "weekly_player_stats_url",
]
