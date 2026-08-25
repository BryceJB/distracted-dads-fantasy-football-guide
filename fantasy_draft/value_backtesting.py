"""Retrospective market-value backtests for the all-player performance model.

The functions in this module deliberately keep market-data retrieval outside
the modeling core.  Fantasy Football Calculator data is joined to nflverse
rows only through an audited normalized player name plus fantasy position;
provider team and bye fields are never used because historical pages may show
current metadata.

This is a retrospective development backtest.  Its ``value_score`` is a
signed, uncalibrated ranking heuristic and must not be presented as a betting
probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .rankings import clean_player_name
from .success_modeling import DEFAULT_POSITIONS, train_success_model


RETROSPECTIVE_LABEL = (
    "Retrospective development backtest; market comparisons and value scores "
    "are uncalibrated."
)

# These are deliberate, reviewable identity decisions rather than fuzzy joins.
DEFAULT_FFC_ALIASES: dict[str, str] = {
    "hollywood brown": "marquise brown",
    "joshua palmer": "josh palmer",
}

_POSITIONS = frozenset(DEFAULT_POSITIONS)


@dataclass
class ValueBacktestResult:
    """Tables produced by one historical value-model replay."""

    players: pd.DataFrame
    summary: pd.DataFrame
    by_round: pd.DataFrame
    by_value_bucket: pd.DataFrame
    model_validation: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_features: list[str] = field(default_factory=list)
    label: str = RETROSPECTIVE_LABEL


def _canonical_position(values: pd.Series) -> pd.Series:
    positions = values.astype("string").str.upper().str.strip()
    return positions.str.extract(r"(QB|RB|WR|TE)", expand=False).fillna("")


def _normalized_aliases(aliases: Mapping[str, str] | None) -> dict[str, str]:
    source = DEFAULT_FFC_ALIASES if aliases is None else aliases
    normalized: dict[str, str] = {}
    for source_name, target_name in source.items():
        source_key = clean_player_name(source_name)
        target_key = clean_player_name(target_name)
        if not source_key or not target_key:
            raise ValueError("Alias names cannot be blank.")
        normalized[source_key] = target_key
    return normalized


def _identity_frame(
    frame: pd.DataFrame,
    *,
    player_column: str,
    position_column: str,
    aliases: Mapping[str, str],
) -> pd.DataFrame:
    result = frame.copy()
    result["_raw_player_key"] = result[player_column].map(clean_player_name)
    result["_join_player_key"] = result["_raw_player_key"].replace(dict(aliases))
    result["_join_position"] = _canonical_position(result[position_column])
    invalid = result["_join_player_key"].eq("") | result["_join_position"].eq("")
    if invalid.any():
        raise ValueError("Player and position must identify a QB, RB, WR, or TE.")
    duplicate = result.duplicated(["_join_player_key", "_join_position"], keep=False)
    if duplicate.any():
        examples = result.loc[duplicate, player_column].astype(str).head(3).tolist()
        raise ValueError(
            "Data must contain one row per normalized player and position; "
            f"duplicates include: {', '.join(examples)}"
        )
    return result


def normalize_ffc_adp(
    adp: pd.DataFrame,
    *,
    league_teams: int = 12,
    aliases: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Normalize an FFC adapter or raw API frame without retaining team/bye.

    The existing adapter exposes average pick as ``rank`` while the raw API
    calls it ``adp``.  Both forms are accepted.  Output intentionally excludes
    provider team and bye metadata from both identity and analysis.
    """

    if league_teams < 2:
        raise ValueError("league_teams must be at least 2.")
    player_column = "player" if "player" in adp else "name" if "name" in adp else None
    rank_column = "adp" if "adp" in adp else "rank" if "rank" in adp else None
    if player_column is None or rank_column is None or "position" not in adp:
        raise ValueError("FFC ADP needs player/name, position, and adp/rank columns.")

    normalized_aliases = _normalized_aliases(aliases)
    market = pd.DataFrame(
        {
            "market_player": adp[player_column].astype("string").str.strip(),
            "position": _canonical_position(adp["position"]),
            "market_adp": pd.to_numeric(adp[rank_column], errors="coerce"),
        }
    )
    for column in (
        "source_player_id",
        "player_id",
        "adp_formatted",
        "times_drafted",
        "source_rank_std",
        "stdev",
        "high",
        "low",
    ):
        if column in adp:
            market[column] = adp[column].to_numpy()

    valid = (
        market["market_player"].notna()
        & market["market_player"].ne("")
        & market["position"].isin(_POSITIONS)
        & market["market_adp"].notna()
        & np.isfinite(market["market_adp"])
        & market["market_adp"].gt(0)
    )
    market = market.loc[valid].copy()
    if market.empty:
        raise ValueError("FFC ADP contains no valid QB/RB/WR/TE rows.")

    market = _identity_frame(
        market,
        player_column="market_player",
        position_column="position",
        aliases=normalized_aliases,
    )
    market["market_player_key"] = market["_raw_player_key"]
    market["join_player_key"] = market["_join_player_key"]
    market["alias_applied"] = market["market_player_key"].ne(
        market["join_player_key"]
    )
    market["match_method"] = np.where(
        market["alias_applied"],
        "explicit_alias_plus_position",
        "normalized_name_plus_position",
    )
    market = market.sort_values(
        ["market_adp", "market_player", "position"], kind="mergesort"
    ).reset_index(drop=True)
    market["market_overall_rank"] = (
        market["market_adp"].rank(method="min", ascending=True).astype("Int64")
    )
    market["market_position_rank"] = (
        market.groupby("position", sort=False)["market_adp"]
        .rank(method="min", ascending=True)
        .astype("Int64")
    )
    market["market_round"] = np.ceil(market["market_adp"] / league_teams).astype(
        "Int64"
    )
    market["league_teams"] = int(league_teams)
    return market.drop(columns=["_raw_player_key", "_join_player_key", "_join_position"])


def _prepare_predictions(
    predictions: pd.DataFrame,
    *,
    season: int,
    aliases: Mapping[str, str],
) -> pd.DataFrame:
    required = {"player", "position", "predicted_ppg", "predicted_position_rank"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError("Model predictions are missing: " + ", ".join(sorted(missing)))
    data = predictions.copy()
    if "season" in data:
        data = data[pd.to_numeric(data["season"], errors="coerce").eq(season)].copy()
    data = _identity_frame(
        data,
        player_column="player",
        position_column="position",
        aliases=aliases,
    )
    output = pd.DataFrame(
        {
            "join_player_key": data["_join_player_key"],
            "position": data["_join_position"],
            "model_player": data["player"],
            "predicted_ppg": pd.to_numeric(data["predicted_ppg"], errors="coerce"),
            "predicted_position_rank": pd.to_numeric(
                data["predicted_position_rank"], errors="coerce"
            ),
        }
    )
    for column in (
        "prediction_error_std",
        "prediction_interval_low_80",
        "prediction_interval_high_80",
    ):
        if column in data:
            output[column] = pd.to_numeric(data[column], errors="coerce")
    return output


def _prepare_outcomes(
    snapshot: pd.DataFrame,
    *,
    season: int,
    aliases: Mapping[str, str],
) -> tuple[pd.DataFrame, dict[str, float]]:
    required = {
        "player",
        "position",
        "season",
        "fantasy_points_ppr_per_game_next",
        "position_rank_next",
    }
    missing = required - set(snapshot.columns)
    if missing:
        raise ValueError("Snapshot outcomes are missing: " + ", ".join(sorted(missing)))
    data = snapshot[
        pd.to_numeric(snapshot["season"], errors="coerce").eq(season)
    ].copy()
    if data.empty:
        raise ValueError(f"Snapshot has no rows for season {season}.")
    data = _identity_frame(
        data,
        player_column="player",
        position_column="position",
        aliases=aliases,
    )
    reported_rank = pd.to_numeric(data["position_rank_next"], errors="coerce")
    numeric_position = data["_join_position"]
    worst_observed = (
        reported_rank.groupby(numeric_position).max().add(1.0).to_dict()
    )
    position_rows = data.groupby(numeric_position).size().add(1.0).to_dict()
    worst_rank = {
        position: float(worst_observed.get(position, position_rows[position]))
        if pd.notna(worst_observed.get(position, np.nan))
        else float(position_rows[position])
        for position in position_rows
    }

    output = pd.DataFrame(
        {
            "join_player_key": data["_join_player_key"],
            "position": data["_join_position"],
            "actual_player": data["player"],
            "actual_ppg": pd.to_numeric(
                data["fantasy_points_ppr_per_game_next"], errors="coerce"
            ),
            "actual_position_rank_reported": reported_rank,
        }
    )
    optional = {
        "fantasy_points_next": "actual_ppr_points",
        "games_next": "actual_games",
        "position_ppg_rank_next": "actual_ppg_position_rank",
    }
    for source, destination in optional.items():
        if source in data:
            output[destination] = pd.to_numeric(data[source], errors="coerce")
    return output, worst_rank


def _rate(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else np.nan


def _group_metrics(frame: pd.DataFrame) -> dict[str, int | float]:
    market_players = int(len(frame))
    model_covered = int(frame["model_covered"].sum())
    outcome_covered = int(frame["outcome_covered"].sum())
    scored = frame["scored"].fillna(False).astype(bool)
    scored_players = int(scored.sum())
    hit = frame["hit"].fillna(False).astype(bool)
    outcome_hit = hit & frame["outcome_covered"]
    model_target = frame["model_value_target"].fillna(False).astype(bool) & scored
    model_value_hits = model_target & hit
    return {
        "market_players": market_players,
        "model_covered": model_covered,
        "model_coverage": _rate(model_covered, market_players),
        "outcome_covered": outcome_covered,
        "outcome_coverage": _rate(outcome_covered, market_players),
        "scored_players": scored_players,
        "scored_coverage": _rate(scored_players, market_players),
        "actual_hits": int(outcome_hit.sum()),
        "actual_hit_rate": _rate(int(outcome_hit.sum()), outcome_covered),
        "model_value_targets": int(model_target.sum()),
        "model_value_hits": int(model_value_hits.sum()),
        "model_value_precision": _rate(int(model_value_hits.sum()), int(model_target.sum())),
    }


def _value_buckets(
    players: pd.DataFrame,
    top_n_buckets: Sequence[int],
) -> pd.DataFrame:
    scored = players[players["scored"]].sort_values(
        ["value_score", "market_adp", "market_player"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    rows: list[dict[str, object]] = []
    seen: set[int] = set()
    for requested in top_n_buckets:
        size = min(max(int(requested), 1), len(scored))
        if size == 0 or size in seen:
            continue
        seen.add(size)
        sample = scored.head(size)
        hits = int(sample["hit"].fillna(False).astype(bool).sum())
        rows.append(
            {
                "value_bucket": f"Top {size}",
                "players": size,
                "hits": hits,
                "precision": _rate(hits, size),
                "mean_value_score": float(sample["value_score"].mean()),
                "mean_model_position_edge": float(
                    sample["model_position_edge"].mean()
                ),
                "mean_actual_position_edge": float(
                    sample["actual_position_edge"].mean()
                ),
            }
        )
    positive = scored[scored["model_value_target"]]
    if not positive.empty:
        hits = int(positive["hit"].fillna(False).astype(bool).sum())
        rows.append(
            {
                "value_bucket": "All positive model edges",
                "players": int(len(positive)),
                "hits": hits,
                "precision": _rate(hits, len(positive)),
                "mean_value_score": float(positive["value_score"].mean()),
                "mean_model_position_edge": float(
                    positive["model_position_edge"].mean()
                ),
                "mean_actual_position_edge": float(
                    positive["actual_position_edge"].mean()
                ),
            }
        )
    if not scored.empty:
        hits = int(scored["hit"].fillna(False).astype(bool).sum())
        rows.append(
            {
                "value_bucket": "All scored",
                "players": int(len(scored)),
                "hits": hits,
                "precision": _rate(hits, len(scored)),
                "mean_value_score": float(scored["value_score"].mean()),
                "mean_model_position_edge": float(
                    scored["model_position_edge"].mean()
                ),
                "mean_actual_position_edge": float(
                    scored["actual_position_edge"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def evaluate_value_backtest(
    snapshot: pd.DataFrame,
    ffc_adp: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    season: int = 2025,
    league_teams: int = 12,
    aliases: Mapping[str, str] | None = None,
    top_n_buckets: Sequence[int] = (10, 25, 50),
) -> ValueBacktestResult:
    """Join market, model, and outcomes and calculate retrospective value hits."""

    season = int(season)
    normalized_aliases = _normalized_aliases(aliases)
    market = normalize_ffc_adp(
        ffc_adp, league_teams=league_teams, aliases=normalized_aliases
    )
    model = _prepare_predictions(
        predictions, season=season, aliases=normalized_aliases
    )
    outcomes, worst_rank = _prepare_outcomes(
        snapshot, season=season, aliases=normalized_aliases
    )
    players = market.merge(
        model,
        on=["join_player_key", "position"],
        how="left",
        validate="one_to_one",
    ).merge(
        outcomes,
        on=["join_player_key", "position"],
        how="left",
        validate="one_to_one",
    )

    players["model_covered"] = (
        players["predicted_ppg"].notna()
        & players["predicted_position_rank"].notna()
    )
    players["outcome_covered"] = players["actual_ppg"].notna()
    players["scored"] = players["model_covered"] & players["outcome_covered"]
    players["actual_position_rank"] = players[
        "actual_position_rank_reported"
    ]
    missing_known_rank = (
        players["outcome_covered"] & players["actual_position_rank"].isna()
    )
    players.loc[missing_known_rank, "actual_position_rank"] = players.loc[
        missing_known_rank, "position"
    ].map(worst_rank)
    players["actual_rank_imputed_as_worst"] = missing_known_rank

    players["model_position_edge"] = pd.to_numeric(
        players["market_position_rank"], errors="coerce"
    ) - pd.to_numeric(players["predicted_position_rank"], errors="coerce")
    players["actual_position_edge"] = pd.to_numeric(
        players["market_position_rank"], errors="coerce"
    ) - pd.to_numeric(players["actual_position_rank"], errors="coerce")
    market_position_rank = pd.to_numeric(
        players["market_position_rank"], errors="coerce"
    )
    players["value_score"] = (
        100.0 * players["model_position_edge"] / market_position_rank
    )
    players["model_value_target"] = (
        players["scored"] & players["model_position_edge"].gt(0)
    )
    players["hit"] = pd.Series(pd.NA, index=players.index, dtype="boolean")
    players.loc[players["outcome_covered"], "hit"] = players.loc[
        players["outcome_covered"], "actual_position_edge"
    ].gt(0)
    players["retrospective_only"] = True
    players["probability_calibrated"] = False
    players["backtest_label"] = RETROSPECTIVE_LABEL

    summary_row = {
        "season": season,
        "league_teams": int(league_teams),
        **_group_metrics(players),
        "label": RETROSPECTIVE_LABEL,
    }
    summary = pd.DataFrame([summary_row])

    round_rows: list[dict[str, object]] = []
    for market_round, group in players.groupby("market_round", sort=True):
        round_rows.append(
            {
                "market_round": int(market_round),
                **_group_metrics(group),
                "label": RETROSPECTIVE_LABEL,
            }
        )
    by_round = pd.DataFrame(round_rows)
    by_value_bucket = _value_buckets(players, top_n_buckets)
    if not by_value_bucket.empty:
        by_value_bucket["label"] = RETROSPECTIVE_LABEL

    players = players.sort_values(
        ["market_adp", "market_player", "position"], kind="mergesort"
    ).reset_index(drop=True)
    return ValueBacktestResult(
        players=players,
        summary=summary,
        by_round=by_round,
        by_value_bucket=by_value_bucket,
        model_predictions=predictions.copy(),
    )


def run_historical_value_backtest(
    snapshot: pd.DataFrame,
    ffc_adp: pd.DataFrame,
    *,
    season: int = 2025,
    league_teams: int = 12,
    aliases: Mapping[str, str] | None = None,
    positions: Sequence[str] = DEFAULT_POSITIONS,
    min_train_seasons: int = 3,
    importance_repeats: int = 0,
    driver_count: int = 0,
    top_n_buckets: Sequence[int] = (10, 25, 50),
) -> ValueBacktestResult:
    """Train only on seasons before ``season`` and replay that market season.

    ``train_success_model`` excludes the prediction season from its historical
    training rows.  Target-season outcomes remain available only to the
    evaluation join after predictions have been produced.
    """

    model = train_success_model(
        snapshot,
        predict_season=int(season),
        positions=positions,
        min_train_seasons=min_train_seasons,
        importance_repeats=importance_repeats,
        driver_count=driver_count,
    )
    result = evaluate_value_backtest(
        snapshot,
        ffc_adp,
        model.predictions,
        season=int(season),
        league_teams=league_teams,
        aliases=aliases,
        top_n_buckets=top_n_buckets,
    )
    result.model_validation = model.validation.copy()
    result.model_predictions = model.predictions.copy()
    result.model_features = list(model.features)
    return result


__all__ = [
    "DEFAULT_FFC_ALIASES",
    "RETROSPECTIVE_LABEL",
    "ValueBacktestResult",
    "evaluate_value_backtest",
    "normalize_ffc_adp",
    "run_historical_value_backtest",
]
