"""Export a non-causal Jaxon Smith-Njigba 2025 success-model case study."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_SNAPSHOT = (
    PROJECT_ROOT / "data" / "cache" / "breakout_2012_2026.parquet"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "analysis"
PLAYER_ID = "00-0038543"
PLAYER_NAME = "Jaxon Smith-Njigba"
TARGET_SEASON = 2025


def _first_present(
    records: Iterable[pd.Series], names: Iterable[str], default: Any = np.nan
) -> Any:
    """Return the first non-null named value across a sequence of records."""

    for name in names:
        for record in records:
            if name in record.index and pd.notna(record[name]):
                return record[name]
    return default


def _numeric(value: Any) -> float:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(parsed) if pd.notna(parsed) else np.nan


def _team_value(season: int, column: str, team: str = "SEA") -> float:
    """Read one cached regular-season team total when it is available."""

    path = DEFAULT_SNAPSHOT.parent / f"stats_team_reg_{int(season)}.parquet"
    if not path.is_file():
        return np.nan
    frame = pd.read_parquet(path, columns=["team", column])
    match = frame[frame["team"].astype("string").str.upper().eq(team)]
    return _numeric(match.iloc[0][column]) if not match.empty else np.nan


def _player_rows(
    frame: pd.DataFrame, *, season: int | None = None
) -> pd.DataFrame:
    mask = pd.Series(False, index=frame.index)
    if "gsis_id" in frame:
        mask |= frame["gsis_id"].astype("string").eq(PLAYER_ID).fillna(False)
    if "player" in frame:
        normalized = (
            frame["player"]
            .astype("string")
            .str.replace("’", "'", regex=False)
            .str.strip()
            .str.casefold()
        )
        mask |= normalized.eq(PLAYER_NAME.casefold()).fillna(False)
    if season is not None:
        if "season" not in frame:
            return frame.iloc[0:0].copy()
        mask &= pd.to_numeric(frame["season"], errors="coerce").eq(int(season))
    return frame.loc[mask].copy()


def _single_player_row(
    frame: pd.DataFrame, *, season: int, label: str
) -> pd.Series:
    matches = _player_rows(frame, season=season)
    if matches.empty:
        raise ValueError(f"{label} has no {PLAYER_NAME} row for {season}.")
    if len(matches) > 1:
        sort_columns = [
            column
            for column in ("success_percentile", "trajectory_rating", "predicted_ppg")
            if column in matches
        ]
        if sort_columns:
            matches = matches.sort_values(
                sort_columns, ascending=False, na_position="last", kind="mergesort"
            )
    return matches.iloc[0]


def _context_value(
    prediction: pd.Series, source: pd.Series, aliases: Iterable[str]
) -> Any:
    return _first_present((prediction, source), aliases)


def _format_change(before: float, after: float, digits: int = 2) -> str:
    if not np.isfinite(before) or not np.isfinite(after):
        return "unavailable"
    change = after - before
    return f"{before:.{digits}f} -> {after:.{digits}f} ({change:+.{digits}f})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if not args.snapshot.is_file():
        raise FileNotFoundError(
            f"Model snapshot not found: {args.snapshot}. Run scripts/refresh_data.py first."
        )

    try:
        from fantasy_draft.success_modeling import train_success_model
    except ImportError as exc:
        raise RuntimeError(
            "fantasy_draft.success_modeling is not available yet. "
            "Add that module before running this case study."
        ) from exc

    frame = pd.read_parquet(args.snapshot)
    result = train_success_model(frame, predict_season=TARGET_SEASON)
    predictions = getattr(result, "predictions", None)
    if not isinstance(predictions, pd.DataFrame) or predictions.empty:
        raise ValueError("The success model returned no prediction rows.")

    prediction = _single_player_row(
        predictions, season=TARGET_SEASON, label="Success-model predictions"
    )
    source = _single_player_row(
        frame, season=TARGET_SEASON, label="Model snapshot"
    )
    following_matches = _player_rows(frame, season=TARGET_SEASON + 1)
    following = (
        following_matches.iloc[0]
        if not following_matches.empty
        else pd.Series(dtype="object")
    )

    prior_ppg = _numeric(
        _first_present(
            (prediction, source),
            ("prior_ppg", "prior_fantasy_points_ppr_per_game"),
        )
    )
    prior_ppr = _numeric(
        _first_present((source,), ("prior_fantasy_points_ppr",))
    )
    actual_ppg = _numeric(
        _first_present(
            (source, following),
            (
                "fantasy_points_ppr_per_game_next",
                "prior_fantasy_points_ppr_per_game",
            ),
        )
    )
    actual_ppr = _numeric(
        _first_present(
            (source, following),
            ("fantasy_points_next", "prior_fantasy_points_ppr"),
        )
    )
    actual_games = _numeric(
        _first_present((source, following), ("games_next", "prior_games"))
    )
    actual_position_rank = _numeric(
        _first_present(
            (source,), ("position_ppg_rank_next", "position_rank_next")
        )
    )
    predicted_ppg = _numeric(prediction.get("predicted_ppg"))
    predicted_change = _numeric(prediction.get("predicted_ppg_change"))
    if not np.isfinite(predicted_change) and np.isfinite(predicted_ppg) and np.isfinite(prior_ppg):
        predicted_change = predicted_ppg - prior_ppg
    actual_change = (
        actual_ppg - prior_ppg
        if np.isfinite(actual_ppg) and np.isfinite(prior_ppg)
        else np.nan
    )

    team_context_aliases = {
        "prior_team": ("prior_team",),
        "target_team_recorded": ("team_next", "team"),
        "team_prior_offense_rank": ("team_prior_offense_rank",),
        "team_prior_offense_percentile": ("team_prior_offense_percentile",),
        "sos_ease_rank": ("sos_ease_rank",),
        "sos_ease_percentile": ("sos_ease_percentile",),
        "sos_opponent_ppr_allowed_per_game": (
            "sos_opponent_ppr_allowed_per_game",
        ),
    }
    context = {
        output_name: _context_value(prediction, source, aliases)
        for output_name, aliases in team_context_aliases.items()
    }
    team_detail_available = pd.notna(context["team_prior_offense_rank"])
    sos_available = pd.notna(context["sos_ease_rank"])

    summary = pd.DataFrame(
        [
            {
                "player": prediction.get("player", PLAYER_NAME),
                "gsis_id": prediction.get("gsis_id", source.get("gsis_id", PLAYER_ID)),
                "position": prediction.get("position", source.get("position", "WR")),
                "prediction_season": TARGET_SEASON,
                "prior_season": TARGET_SEASON - 1,
                "prior_games": _numeric(source.get("prior_games")),
                "prior_targets": _numeric(source.get("prior_targets")),
                "prior_receptions": _numeric(source.get("prior_receptions")),
                "prior_receiving_yards": _numeric(
                    source.get("prior_receiving_yards")
                ),
                "prior_receiving_tds": _numeric(source.get("prior_receiving_tds")),
                "prior_target_share": _numeric(source.get("prior_target_share")),
                "prior_air_yards_share": _numeric(
                    source.get("prior_air_yards_share")
                ),
                "prior_fantasy_points_ppr": prior_ppr,
                "prior_ppg": prior_ppg,
                "predicted_ppg": predicted_ppg,
                "predicted_ppg_change": predicted_change,
                "predicted_position_rank": _numeric(
                    prediction.get("predicted_position_rank")
                ),
                "success_percentile": _numeric(prediction.get("success_percentile")),
                "improvement_percentile": _numeric(
                    prediction.get("improvement_percentile")
                ),
                "trajectory_rating": _numeric(prediction.get("trajectory_rating")),
                "actual_games": actual_games,
                "actual_fantasy_points_ppr": actual_ppr,
                "actual_ppg": actual_ppg,
                "actual_ppg_change": actual_change,
                "ppg_prediction_error": (
                    actual_ppg - predicted_ppg
                    if np.isfinite(actual_ppg) and np.isfinite(predicted_ppg)
                    else np.nan
                ),
                "actual_position_rank": actual_position_rank,
                "actual_targets": _numeric(following.get("prior_targets")),
                "actual_receptions": _numeric(following.get("prior_receptions")),
                "actual_receiving_yards": _numeric(
                    following.get("prior_receiving_yards")
                ),
                "actual_receiving_tds": _numeric(
                    following.get("prior_receiving_tds")
                ),
                "actual_target_share": _numeric(
                    following.get("prior_target_share")
                ),
                "actual_air_yards_share": _numeric(
                    following.get("prior_air_yards_share")
                ),
                "team_pass_attempts_2024": _team_value(2024, "attempts"),
                "team_pass_attempts_2025": _team_value(2025, "attempts"),
                "team_targets_2024": _team_value(2024, "targets"),
                "team_targets_2025": _team_value(2025, "targets"),
                **context,
                "team_context_available": team_detail_available,
                "sos_context_available": sos_available,
                "context_note": (
                    "Dated team/SOS context was found in the snapshot."
                    if team_detail_available or sos_available
                    else "Only player and team identifiers are available; no dated team-volume or SOS context was inferred."
                ),
                "interpretation_note": (
                    "Predictions and driver effects are model associations, not causal estimates."
                ),
            }
        ]
    )

    expected_driver_columns = [
        "player",
        "position",
        "season",
        "feature",
        "feature_value",
        "reference_value",
        "predicted_ppg_effect",
        "direction",
        "importance_rank",
    ]
    driver_source = getattr(result, "player_drivers", pd.DataFrame())
    if isinstance(driver_source, pd.DataFrame) and not driver_source.empty:
        drivers = _player_rows(driver_source, season=TARGET_SEASON)
    else:
        drivers = pd.DataFrame(columns=expected_driver_columns)
    for column in expected_driver_columns:
        if column not in drivers:
            drivers[column] = pd.NA
    drivers = drivers[expected_driver_columns + [
        column for column in drivers if column not in expected_driver_columns
    ]].copy()
    drivers["interpretation_note"] = (
        "Predictive model effect relative to its reference value; not a causal contribution."
    )
    if "importance_rank" in drivers:
        drivers["importance_rank"] = pd.to_numeric(
            drivers["importance_rank"], errors="coerce"
        )
        drivers = drivers.sort_values(
            ["importance_rank", "feature"], na_position="last", kind="mergesort"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "jsn_2025_summary.csv"
    drivers_path = args.output_dir / "jsn_2025_drivers.csv"
    summary.to_csv(summary_path, index=False)
    drivers.to_csv(drivers_path, index=False)

    actual_targets = _numeric(following.get("prior_targets"))
    actual_yards = _numeric(following.get("prior_receiving_yards"))
    comparison_parts = [
        f"PPR/game {_format_change(prior_ppg, actual_ppg)}",
        f"PPR points {_format_change(prior_ppr, actual_ppr, 1)}",
    ]
    prior_targets = _numeric(source.get("prior_targets"))
    if np.isfinite(prior_targets) and np.isfinite(actual_targets):
        comparison_parts.append(
            f"targets {_format_change(prior_targets, actual_targets, 0)}"
        )
    prior_yards = _numeric(source.get("prior_receiving_yards"))
    if np.isfinite(prior_yards) and np.isfinite(actual_yards):
        comparison_parts.append(
            f"receiving yards {_format_change(prior_yards, actual_yards, 0)}"
        )
    print(f"{PLAYER_NAME} actual 2024 -> 2025 | " + " | ".join(comparison_parts))
    if np.isfinite(predicted_ppg):
        print(
            "2025 success model | "
            f"predicted PPR/game={predicted_ppg:.2f} | "
            f"actual PPR/game={actual_ppg:.2f} | "
            "predictive estimate only; no causal claim"
        )
    print(f"Summary: {summary_path.resolve()}")
    print(f"Drivers: {drivers_path.resolve()}")


if __name__ == "__main__":
    main()
