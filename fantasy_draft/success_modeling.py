"""Position-specific next-season fantasy scoring models.

This is the project's primary player-value model.  It estimates next-season
PPR points per game for every player, including established players, using
only the explicit preseason-safe feature allowlist maintained by
``fantasy_draft.modeling``.  The older first-breakout classifier remains a
secondary diagnostic.

The player driver table is deliberately described as *non-causal*.  Each
effect is the change in one fitted model's prediction when a single player
value is replaced with the corresponding position-training median or mode;
it is not evidence that changing the football statistic would cause the
reported scoring change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .modeling import (
    CATEGORICAL_FEATURES,
    PREDICTION_CONTEXT,
    _normalize_model_inputs,
    _safe_feature_columns,
)
from .rankings import clean_player_name


TARGET_COLUMN = "fantasy_points_ppr_per_game_next"
DEFAULT_POSITIONS = ("QB", "RB", "WR", "TE")
DRIVER_COUNT = 5


@dataclass
class SuccessModelResult:
    """Outputs from the position-specific next-season PPG models."""

    predictions: pd.DataFrame
    validation: pd.DataFrame
    importance: pd.DataFrame
    drivers: pd.DataFrame
    oof_predictions: pd.DataFrame
    features: list[str]

    @property
    def player_drivers(self) -> pd.DataFrame:
        """Compatibility alias with an explicit, report-friendly name."""

        return self.drivers


def _make_regression_pipeline(feature_columns: list[str]) -> Pipeline:
    categorical = [
        column for column in feature_columns if column in CATEGORICAL_FEATURES
    ]
    numeric = [column for column in feature_columns if column not in categorical]
    transformers: list[tuple[str, object, list[str]]] = []
    if categorical:
        transformers.append(
            (
                "category",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="most_frequent", keep_empty_features=True
                            ),
                        ),
                        (
                            "encode",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                categorical,
            )
        )
    if numeric:
        transformers.append(
            (
                "numeric",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
                numeric,
            )
        )
    transformer = ColumnTransformer(transformers, remainder="drop")
    regressor = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=150,
        max_leaf_nodes=7,
        min_samples_leaf=5,
        l2_regularization=2.0,
        random_state=42,
    )
    return Pipeline([("features", transformer), ("model", regressor)])


def _position_percentile(values: pd.Series) -> pd.Series:
    """Map the lowest value to 0 and the highest to 100 within a position."""

    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.notna()
    result = pd.Series(np.nan, index=values.index, dtype=float)
    count = int(valid.sum())
    if count == 0:
        return result
    if count == 1:
        result.loc[valid] = 100.0
        return result
    ranks = numeric.loc[valid].rank(method="average", ascending=True)
    result.loc[valid] = (ranks - 1.0).div(count - 1.0).mul(100.0)
    return result


def _spearman(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Spearman correlation without requiring a direct SciPy dependency."""

    actual_rank = pd.Series(actual, dtype=float).rank(method="average")
    predicted_rank = pd.Series(predicted, dtype=float).rank(method="average")
    value = actual_rank.corr(predicted_rank)
    return float(value) if pd.notna(value) else np.nan


def _validation_row(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    position: str,
    test_season: int,
    training_players: int,
) -> dict[str, float | int | str]:
    residual = np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float)
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    r2 = (
        float(r2_score(actual, predicted))
        if len(actual) >= 2 and np.unique(actual).size >= 2
        else np.nan
    )
    return {
        "position": position,
        "test_season": int(test_season),
        "training_players": int(training_players),
        "players": int(len(actual)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": rmse,
        "r2": r2,
        "spearman": _spearman(actual, predicted),
    }


def _held_out_importance(
    pipeline: Pipeline | None,
    test: pd.DataFrame | None,
    feature_columns: list[str],
    *,
    position: str,
    repeats: int,
) -> pd.DataFrame:
    columns = [
        "position",
        "feature",
        "importance",
        "std",
        "validation_season",
        "scoring",
    ]
    if pipeline is None or test is None or test.empty or repeats < 1:
        return pd.DataFrame(columns=columns)
    permuted = permutation_importance(
        pipeline,
        test[feature_columns],
        test[TARGET_COLUMN].astype(float),
        scoring="neg_mean_absolute_error",
        n_repeats=int(repeats),
        random_state=42,
    )
    return (
        pd.DataFrame(
            {
                "position": position,
                "feature": feature_columns,
                # Positive values are the increase in held-out MAE when the
                # feature is shuffled, expressed in fantasy PPG.
                "importance": permuted.importances_mean,
                "std": permuted.importances_std,
                "validation_season": int(test["season"].iloc[0]),
                "scoring": "held-out MAE increase (PPG)",
            }
        )
        .sort_values(["importance", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )


def _training_references(
    training: pd.DataFrame, feature_columns: list[str]
) -> dict[str, Any]:
    references: dict[str, Any] = {}
    for feature in feature_columns:
        values = training[feature]
        if feature in CATEGORICAL_FEATURES:
            mode = values.dropna().mode()
            references[feature] = mode.iloc[0] if not mode.empty else np.nan
        else:
            numeric = pd.to_numeric(values, errors="coerce").dropna()
            references[feature] = (
                numeric.median() if not numeric.empty else np.nan
            )
    return references


def _plain_scalar(value: Any) -> Any:
    if value is pd.NA or value is None:
        return np.nan
    if isinstance(value, np.generic):
        return value.item()
    return value


def _player_drivers(
    pipeline: Pipeline,
    current: pd.DataFrame,
    feature_columns: list[str],
    references: dict[str, Any],
    predicted_ppg: np.ndarray,
    *,
    position: str,
    top_n: int = DRIVER_COUNT,
) -> pd.DataFrame:
    identity_columns = [
        column
        for column in ("player", "gsis_id", "position", "season")
        if column in current
    ]
    columns = [
        *identity_columns,
        "driver_rank",
        "importance_rank",
        "feature",
        "feature_value",
        "reference_value",
        "predicted_ppg_effect",
        "absolute_effect",
        "direction",
        "interpretation",
    ]
    if current.empty or not feature_columns or top_n < 1:
        return pd.DataFrame(columns=columns)

    feature_matrix = current[feature_columns]
    effects = np.zeros((len(current), len(feature_columns)), dtype=float)
    for feature_index, feature in enumerate(feature_columns):
        perturbed = feature_matrix.copy()
        perturbed[feature] = references[feature]
        reference_prediction = np.maximum(0.0, pipeline.predict(perturbed))
        effects[:, feature_index] = predicted_ppg - reference_prediction

    rows: list[dict[str, Any]] = []
    selected_count = min(int(top_n), len(feature_columns))
    for row_offset, (_, player_row) in enumerate(current.iterrows()):
        ordered_features = np.argsort(
            -np.abs(effects[row_offset]), kind="stable"
        )[:selected_count]
        identity = {
            column: _plain_scalar(player_row[column])
            for column in identity_columns
        }
        identity["position"] = position
        for driver_rank, feature_index in enumerate(ordered_features, start=1):
            feature = feature_columns[int(feature_index)]
            effect = float(effects[row_offset, int(feature_index)])
            rows.append(
                {
                    **identity,
                    "driver_rank": driver_rank,
                    "importance_rank": driver_rank,
                    "feature": feature,
                    "feature_value": _plain_scalar(player_row[feature]),
                    "reference_value": _plain_scalar(references[feature]),
                    "predicted_ppg_effect": effect,
                    "absolute_effect": abs(effect),
                    "direction": (
                        "raises projection"
                        if effect > 0
                        else "lowers projection" if effect < 0 else "neutral"
                    ),
                    "interpretation": "non-causal one-feature baseline perturbation",
                }
            )
    return pd.DataFrame(rows, columns=columns)


def _prior_ppg(frame: pd.DataFrame) -> pd.Series:
    if "prior_fantasy_points_ppr_per_game" in frame:
        return pd.to_numeric(
            frame["prior_fantasy_points_ppr_per_game"], errors="coerce"
        )
    if {"prior_fantasy_points_ppr", "prior_games"}.issubset(frame.columns):
        points = pd.to_numeric(frame["prior_fantasy_points_ppr"], errors="coerce")
        games = pd.to_numeric(frame["prior_games"], errors="coerce")
        return points.div(games.where(games.gt(0)))
    return pd.Series(np.nan, index=frame.index, dtype=float)


def _deduplicate_current_market_identities(frame: pd.DataFrame) -> pd.DataFrame:
    """Choose one row when upstream IDs duplicate one current market player.

    nflverse occasionally carries a temporary rookie identifier alongside the
    player's official GSIS identifier.  Ranking feeds expose only a name and
    position, so retaining both records makes the market join ambiguous.  An
    official ``00-`` GSIS ID wins, followed by a row explicitly marked rookie,
    a row with prior history, and finally the most complete feature row.
    """

    result = frame.copy()
    result["_market_player_key"] = result["player"].map(clean_player_name)
    result["_official_gsis"] = (
        result.get("gsis_id", pd.Series("", index=result.index))
        .astype("string")
        .str.startswith("00-", na=False)
        .astype(int)
    )
    result["_rookie_priority"] = pd.to_numeric(
        result.get("is_rookie", pd.Series(0, index=result.index)), errors="coerce"
    ).fillna(0)
    result["_history_priority"] = pd.to_numeric(
        result.get("has_prior_season", pd.Series(0, index=result.index)),
        errors="coerce",
    ).fillna(0)
    result["_feature_completeness"] = result.notna().sum(axis=1)
    result = result.sort_values(
        [
            "_market_player_key",
            "position",
            "_official_gsis",
            "_rookie_priority",
            "_history_priority",
            "_feature_completeness",
            "gsis_id" if "gsis_id" in result else "player",
        ],
        ascending=[True, True, False, False, False, False, True],
        kind="mergesort",
    )
    result = result.drop_duplicates(
        ["_market_player_key", "position"], keep="first"
    )
    return result.drop(
        columns=[
            "_market_player_key",
            "_official_gsis",
            "_rookie_priority",
            "_history_priority",
            "_feature_completeness",
        ]
    )


def train_success_models(
    frame: pd.DataFrame,
    predict_season: int | None = None,
    *,
    positions: Sequence[str] = DEFAULT_POSITIONS,
    min_train_seasons: int = 3,
    importance_repeats: int = 3,
    driver_count: int = DRIVER_COUNT,
) -> SuccessModelResult:
    """Fit chronological position regressors and score ``predict_season``.

    ``predicted_ppg_change`` treats a missing prior PPG as zero so rookies and
    players without prior production still receive an improvement percentile.
    The original ``prior_ppg`` remains null in the returned predictions.
    """

    required = {"player", "position", "season", TARGET_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Success-model data is missing: {', '.join(sorted(missing))}"
        )
    if min_train_seasons < 1:
        raise ValueError("min_train_seasons must be at least 1.")
    if importance_repeats < 0:
        raise ValueError("importance_repeats cannot be negative.")
    if driver_count < 0:
        raise ValueError("driver_count cannot be negative.")

    data = frame.copy()
    data["season"] = pd.to_numeric(data["season"], errors="coerce")
    data["position"] = data["position"].astype("string").str.upper().str.strip()
    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    data.loc[~np.isfinite(data[TARGET_COLUMN]), TARGET_COLUMN] = np.nan
    if predict_season is None:
        predict_season = int(data["season"].max())
    predict_season = int(predict_season)
    canonical_positions = tuple(
        dict.fromkeys(
            str(position).upper().strip()
            for position in positions
            if str(position).strip()
        )
    )
    if not canonical_positions:
        raise ValueError("positions must contain at least one position.")

    # Future rows cannot influence feature discovery or preprocessing.
    data = data[
        data["season"].le(predict_season)
        & data["position"].isin(canonical_positions)
    ].copy()
    feature_columns = _safe_feature_columns(data)
    if not feature_columns:
        raise ValueError("No documented preseason-safe feature columns were found.")
    data = _normalize_model_inputs(data, feature_columns)
    stable_sort = [
        column
        for column in ("season", "position", "player", "gsis_id")
        if column in data
    ]
    data = data.sort_values(stable_sort, kind="mergesort").reset_index(drop=True)

    current_all = _deduplicate_current_market_identities(
        data[data["season"].eq(predict_season)].copy()
    )
    if current_all.empty:
        raise ValueError("No rows exist for the prediction season.")

    prediction_frames: list[pd.DataFrame] = []
    validation_rows: list[dict[str, float | int | str]] = []
    importance_frames: list[pd.DataFrame] = []
    driver_frames: list[pd.DataFrame] = []
    oof_frames: list[pd.DataFrame] = []

    for position in canonical_positions:
        historical = data[
            data["position"].eq(position)
            & data["season"].lt(predict_season)
            & data[TARGET_COLUMN].notna()
        ].copy()
        current = current_all[current_all["position"].eq(position)].copy()
        if current.empty:
            continue
        seasons = sorted(
            int(season) for season in historical["season"].dropna().unique()
        )
        if len(seasons) < min_train_seasons or historical.empty:
            raise ValueError(
                f"{position} needs at least {min_train_seasons} historical target seasons."
            )

        latest_pipeline: Pipeline | None = None
        latest_test: pd.DataFrame | None = None
        for test_season in seasons[min_train_seasons:]:
            training_fold = historical[historical["season"].lt(test_season)]
            test_fold = historical[historical["season"].eq(test_season)]
            if training_fold.empty or test_fold.empty:
                continue
            fold_pipeline = _make_regression_pipeline(feature_columns)
            fold_pipeline.fit(
                training_fold[feature_columns], training_fold[TARGET_COLUMN]
            )
            fold_prediction = np.maximum(
                0.0, fold_pipeline.predict(test_fold[feature_columns])
            )
            validation_rows.append(
                _validation_row(
                    test_fold[TARGET_COLUMN].to_numpy(dtype=float),
                    fold_prediction,
                    position=position,
                    test_season=test_season,
                    training_players=len(training_fold),
                )
            )
            fold_oof = test_fold[
                [
                    column
                    for column in ("player", "gsis_id", "position", "season")
                    if column in test_fold
                ]
            ].copy()
            fold_oof["actual_ppg"] = test_fold[TARGET_COLUMN].to_numpy(dtype=float)
            fold_oof["predicted_ppg"] = fold_prediction
            fold_oof["residual_ppg"] = (
                fold_oof["actual_ppg"] - fold_oof["predicted_ppg"]
            )
            oof_frames.append(fold_oof)
            latest_pipeline = fold_pipeline
            latest_test = test_fold

        importance_frames.append(
            _held_out_importance(
                latest_pipeline,
                latest_test,
                feature_columns,
                position=position,
                repeats=importance_repeats,
            )
        )

        final_pipeline = _make_regression_pipeline(feature_columns)
        final_pipeline.fit(historical[feature_columns], historical[TARGET_COLUMN])
        predicted_ppg = np.maximum(
            0.0, final_pipeline.predict(current[feature_columns])
        )

        prediction_columns = ["player", "position", "season"]
        prediction_columns.extend(
            column
            for column in PREDICTION_CONTEXT
            if column in current and column not in prediction_columns
        )
        prediction_columns.extend(
            column
            for column in (
                "context_team",
                "team_prior_offense_rank",
                "team_prior_offense_percentile",
                "sos_ease_rank",
                "sos_ease_percentile",
                "sos_opponent_ppr_allowed_per_game",
                "has_team_context",
                "has_sos",
            )
            if column in current and column not in prediction_columns
        )
        position_predictions = current[prediction_columns].copy()
        position_predictions["predicted_ppg"] = predicted_ppg
        position_predictions["prior_ppg"] = _prior_ppg(current).to_numpy()
        position_predictions["predicted_ppg_change"] = (
            position_predictions["predicted_ppg"]
            - position_predictions["prior_ppg"].fillna(0.0)
        )
        position_oof = [
            fold for fold in oof_frames if not fold.empty and fold["position"].eq(position).all()
        ]
        if position_oof:
            residuals = pd.concat(position_oof, ignore_index=True)[
                "residual_ppg"
            ].dropna()
        else:
            residuals = pd.Series(dtype=float)
        error_std = float(residuals.std(ddof=1)) if len(residuals) > 1 else np.nan
        lower_residual = float(residuals.quantile(0.10)) if not residuals.empty else np.nan
        upper_residual = float(residuals.quantile(0.90)) if not residuals.empty else np.nan
        position_predictions["prediction_error_std"] = error_std
        position_predictions["prediction_interval_low_80"] = np.maximum(
            0.0, predicted_ppg + lower_residual
        )
        position_predictions["prediction_interval_high_80"] = np.maximum(
            0.0, predicted_ppg + upper_residual
        )
        prediction_frames.append(position_predictions)

        references = _training_references(historical, feature_columns)
        driver_frames.append(
            _player_drivers(
                final_pipeline,
                current,
                feature_columns,
                references,
                predicted_ppg,
                position=position,
                top_n=driver_count,
            )
        )

    if not prediction_frames:
        raise ValueError("No position had both historical training and current rows.")

    predictions = pd.concat(prediction_frames, ignore_index=True, sort=False)
    predictions["predicted_position_rank"] = (
        predictions.groupby("position", sort=False)["predicted_ppg"]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )
    predictions["position_predicted_rank"] = predictions[
        "predicted_position_rank"
    ]
    predictions["success_percentile"] = predictions.groupby(
        "position", group_keys=False, sort=False
    )["predicted_ppg"].transform(_position_percentile)
    predictions["improvement_percentile"] = predictions.groupby(
        "position", group_keys=False, sort=False
    )["predicted_ppg_change"].transform(_position_percentile)
    predictions["trajectory_rating"] = (
        0.65 * predictions["success_percentile"]
        + 0.35 * predictions["improvement_percentile"]
    )
    predictions = predictions.sort_values(
        ["trajectory_rating", "predicted_ppg", "player"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    validation = pd.DataFrame(validation_rows)
    if not validation.empty:
        validation = validation.sort_values(
            ["test_season", "position"], kind="mergesort"
        ).reset_index(drop=True)
    importance = pd.concat(
        [frame for frame in importance_frames if not frame.empty],
        ignore_index=True,
        sort=False,
    ) if any(not frame.empty for frame in importance_frames) else pd.DataFrame(
        columns=[
            "position",
            "feature",
            "importance",
            "std",
            "validation_season",
            "scoring",
        ]
    )
    drivers = pd.concat(
        [frame for frame in driver_frames if not frame.empty],
        ignore_index=True,
        sort=False,
    ) if any(not frame.empty for frame in driver_frames) else pd.DataFrame()
    oof_predictions = (
        pd.concat(oof_frames, ignore_index=True, sort=False)
        if oof_frames
        else pd.DataFrame(
            columns=[
                "player",
                "gsis_id",
                "position",
                "season",
                "actual_ppg",
                "predicted_ppg",
                "residual_ppg",
            ]
        )
    )

    return SuccessModelResult(
        predictions=predictions,
        validation=validation,
        importance=importance,
        drivers=drivers,
        oof_predictions=oof_predictions,
        features=feature_columns,
    )


# Singular alias for callers that think of the four regressors as one model.
train_success_model = train_success_models


__all__ = [
    "DEFAULT_POSITIONS",
    "DRIVER_COUNT",
    "SuccessModelResult",
    "TARGET_COLUMN",
    "train_success_model",
    "train_success_models",
]
