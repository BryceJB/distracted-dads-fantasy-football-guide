"""Chronological, leakage-resistant breakout modeling.

The production model is intentionally conservative about what it treats as a
feature. It accepts documented preseason metadata, prior-season conventional
statistics, and prior-season Next Gen Stats. Outcome fields, target-season
identifiers, teams, and arbitrary uploaded columns are never inferred as safe.

The tree shape and moderate positive-class weight were selected using rolling
2017--2024 validation. Probabilities are then sigmoid-calibrated from pooled
out-of-fold predictions, and breakout signals use thresholds learned separately
inside each fantasy position when enough historical positives are available.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .data_pipeline import ENGINEERED_STAT_COLUMNS, PRIOR_STAT_COLUMNS
from .team_context import TEAM_CONTEXT_FEATURES


SAFE_BASE_FEATURES = {
    "position",
    "age",
    "experience",
    "is_rookie",
    "is_undrafted",
    "height",
    "weight",
    "draft_round",
    "draft_pick",
    "has_prior_season",
    "career_history_complete",
}

# The bundled demo predates the nflverse feature names. These aliases are
# explicitly documented as preseason inputs rather than accepted by pattern.
SAFE_LEGACY_FEATURES = {
    "prior_ppg",
    "snap_share",
    "target_share",
    "opportunities",
    "years_experience",
    "team_change",
}

SAFE_PRIOR_FEATURES = {
    "prior_position",
    "prior_position_rank",
    *(f"prior_{column}" for column in PRIOR_STAT_COLUMNS),
    *(f"prior_{column}" for column in ENGINEERED_STAT_COLUMNS),
}

SAFE_TEAM_CONTEXT_FEATURES = set(TEAM_CONTEXT_FEATURES)

CATEGORICAL_FEATURES = {"position", "prior_position"}
PREDICTION_CONTEXT = (
    "gsis_id",
    "team_next",
    "prior_position_rank",
    "has_prior_season",
    "is_rookie",
    "had_prior_starter_finish",
    "career_history_complete",
)


@dataclass
class ModelResult:
    predictions: pd.DataFrame
    importance: pd.DataFrame
    validation: pd.DataFrame
    features: list[str]
    thresholds: pd.DataFrame = field(default_factory=pd.DataFrame)
    calibration: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass
class _SigmoidCalibrator:
    model: LogisticRegression | None = None

    def transform(self, probability: np.ndarray | pd.Series) -> np.ndarray:
        raw = np.asarray(probability, dtype=float)
        clipped = np.clip(raw, 1e-6, 1 - 1e-6)
        if self.model is None:
            return clipped
        logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return self.model.predict_proba(logit)[:, 1]


def derive_breakout_target(frame: pd.DataFrame) -> pd.Series:
    """Return a binary breakout target while preserving unknown future rows."""

    if "breakout" in frame:
        return pd.to_numeric(frame["breakout"], errors="coerce")
    if "fantasy_points_next" in frame:
        points = pd.to_numeric(frame["fantasy_points_next"], errors="coerce")
        by_season_position = frame.assign(_points=points).groupby(
            ["season", "position"]
        )["_points"]
        return by_season_position.transform(
            lambda values: (values >= values.quantile(0.75)).astype(float)
        ).where(points.notna())
    if "ppg_next" in frame:
        ppg = pd.to_numeric(frame["ppg_next"], errors="coerce")
        return (ppg >= 12).astype(float).where(ppg.notna())
    raise ValueError("Add a breakout, fantasy_points_next, or ppg_next column.")


def _safe_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Select only documented preseason fields from the scoped data."""

    allowed: list[str] = []
    for column in frame.columns:
        lower = column.lower()
        safe_ngs = lower.startswith(
            ("ngs_passing_", "ngs_rushing_", "ngs_receiving_", "has_ngs_")
        )
        if (
            column in SAFE_BASE_FEATURES
            or column in SAFE_LEGACY_FEATURES
            or column in SAFE_PRIOR_FEATURES
            or column in SAFE_TEAM_CONTEXT_FEATURES
            or safe_ngs
        ):
            allowed.append(column)
    return allowed


def _eligibility_mask(frame: pd.DataFrame) -> pd.Series:
    if "had_prior_starter_finish" not in frame:
        return pd.Series(True, index=frame.index, dtype=bool)
    prior_starter = pd.to_numeric(
        frame["had_prior_starter_finish"], errors="coerce"
    ).fillna(0)
    return prior_starter.ne(1)


def _normalize_model_inputs(
    frame: pd.DataFrame, feature_columns: list[str]
) -> pd.DataFrame:
    data = frame.copy()
    for column in feature_columns:
        if column in CATEGORICAL_FEATURES:
            values = data[column].astype(object)
            data[column] = values.where(pd.notna(values), np.nan)
        else:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    # The many schema-driven conversions above can fragment a wide nflverse
    # frame; copy once so later model/context columns are cheap to add.
    return data.copy()


def _make_pipeline(frame: pd.DataFrame, feature_columns: list[str]) -> Pipeline:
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
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=250,
        max_leaf_nodes=7,
        min_samples_leaf=30,
        l2_regularization=2.0,
        class_weight={0: 1.0, 1: 3.0},
        random_state=42,
    )
    return Pipeline([("features", transformer), ("model", model)])


def _fit_calibrator(target: np.ndarray, probability: np.ndarray) -> _SigmoidCalibrator:
    if len(target) < 30 or np.unique(target).size < 2:
        return _SigmoidCalibrator()
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    model = LogisticRegression(C=10.0, max_iter=2_000, random_state=42)
    model.fit(logit, np.asarray(target, dtype=int))
    # A negative slope would reverse rankings and means the calibration sample
    # is not trustworthy. Preserve the honest raw model in that rare case.
    if float(model.coef_[0, 0]) <= 0:
        return _SigmoidCalibrator()
    return _SigmoidCalibrator(model)


def _metric_row(
    target: np.ndarray,
    probability: np.ndarray,
    *,
    test_season: int,
) -> dict[str, float | int]:
    clipped = np.clip(np.asarray(probability, dtype=float), 1e-9, 1 - 1e-9)
    actual = np.asarray(target, dtype=int)
    base_rate = float(actual.mean())
    average_precision = float(average_precision_score(actual, clipped))
    return {
        "test_season": int(test_season),
        "players": int(len(actual)),
        "positives": int(actual.sum()),
        "roc_auc": float(roc_auc_score(actual, clipped)),
        "average_precision": average_precision,
        "base_rate": base_rate,
        "ap_lift": float(average_precision / base_rate),
        "brier_score": float(brier_score_loss(actual, clipped)),
        "log_loss": float(log_loss(actual, clipped, labels=[0, 1])),
    }


def _best_fbeta_threshold(
    target: np.ndarray,
    probability: np.ndarray,
    *,
    beta: float = 0.5,
    min_signals: int = 5,
) -> float:
    actual = np.asarray(target, dtype=int)
    scores = np.asarray(probability, dtype=float)
    if len(actual) == 0 or actual.sum() == 0:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(actual, scores)
    if len(thresholds) == 0:
        return 0.5
    selected = np.asarray([(scores >= threshold).sum() for threshold in thresholds])
    beta_squared = beta**2
    denominator = beta_squared * precision[:-1] + recall[:-1]
    fbeta = np.divide(
        (1 + beta_squared) * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    fbeta[selected < min(min_signals, len(actual))] = -1
    if np.all(fbeta < 0):
        return float(np.quantile(scores, 0.9))
    best = np.flatnonzero(fbeta == np.nanmax(fbeta))
    # Prefer the higher threshold when F-beta ties so the displayed signal is
    # precision-oriented rather than an overly broad watch list.
    return float(thresholds[int(best[-1])])


def _learn_thresholds(oof: pd.DataFrame) -> pd.DataFrame:
    if oof.empty:
        return pd.DataFrame(
            [{"position": "GLOBAL", "threshold": 0.5, "source": "fallback"}]
        )
    target = oof["breakout"].astype(int).to_numpy()
    probability = oof["calibrated_probability"].to_numpy(dtype=float)
    global_threshold = _best_fbeta_threshold(target, probability)
    rows: list[dict[str, object]] = [
        {
            "position": "GLOBAL",
            "threshold": global_threshold,
            "players": len(oof),
            "positives": int(target.sum()),
            "source": "pooled chronological OOF",
        }
    ]
    positions = oof["position"].astype("string").str.upper().str.strip()
    for position in ("QB", "RB", "WR", "TE"):
        subset = oof[positions.eq(position)]
        positives = int(subset["breakout"].sum())
        if len(subset) >= 100 and positives >= 12:
            threshold = _best_fbeta_threshold(
                subset["breakout"].astype(int).to_numpy(),
                subset["calibrated_probability"].to_numpy(dtype=float),
            )
            source = "position chronological OOF"
        else:
            threshold = global_threshold
            source = "global sparse-position fallback"
        rows.append(
            {
                "position": position,
                "threshold": threshold,
                "players": len(subset),
                "positives": positives,
                "source": source,
            }
        )
    return pd.DataFrame(rows)


def _held_out_importance(
    pipeline: Pipeline | None,
    test: pd.DataFrame | None,
    feature_columns: list[str],
) -> pd.DataFrame:
    columns = ["feature", "importance", "std", "validation_season"]
    if pipeline is None or test is None or test.empty:
        return pd.DataFrame(columns=columns)
    perm = permutation_importance(
        pipeline,
        test[feature_columns],
        test["breakout"].astype(int),
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
    )
    return (
        pd.DataFrame(
            {
                "feature": feature_columns,
                "importance": perm.importances_mean,
                "std": perm.importances_std,
                "validation_season": int(test["season"].iloc[0]),
            }
        )
        .sort_values(["importance", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )


def train_breakout_model(
    frame: pd.DataFrame, predict_season: int | None = None
) -> ModelResult:
    """Fit on seasons before ``predict_season`` and score that season.

    Established players are returned for report matching but receive a blank
    first-breakout probability and ``breakout_eligible=False``. This prevents
    a low first-breakout score from being misread as a failure prediction.
    """

    required = {"player", "season", "position"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Model data is missing: {', '.join(sorted(missing))}")

    data = frame.copy()
    data["season"] = pd.to_numeric(data["season"], errors="coerce")
    if predict_season is None:
        predict_season = int(data["season"].max())
    predict_season = int(predict_season)

    # Future rows cannot influence feature discovery, type normalization,
    # calibration, or thresholds for a historical backtest.
    data = data[data["season"].le(predict_season)].copy()
    data["breakout"] = derive_breakout_target(data)
    invalid_targets = data.loc[
        data["breakout"].notna() & ~data["breakout"].isin([0, 1]), "breakout"
    ]
    if not invalid_targets.empty:
        raise ValueError("The breakout target must contain only 0, 1, or blank values.")

    feature_columns = _safe_feature_columns(data)
    if not feature_columns:
        raise ValueError("No documented preseason-safe feature columns were found.")
    data = _normalize_model_inputs(data, feature_columns)
    data["_eligible"] = _eligibility_mask(data)
    stable_sort = [
        column
        for column in ("season", "position", "player", "gsis_id")
        if column in data
    ]
    data = data.sort_values(stable_sort, kind="mergesort").reset_index(drop=True)

    historical = data[
        data["season"].lt(predict_season)
        & data["breakout"].notna()
        & data["_eligible"]
    ].copy()
    current = data[data["season"].eq(predict_season)].copy()
    if historical["breakout"].nunique() < 2 or current.empty:
        raise ValueError(
            "Need at least two eligible historical target classes and rows for the prediction season."
        )

    validation_raw: list[pd.DataFrame] = []
    latest_pipeline: Pipeline | None = None
    latest_test: pd.DataFrame | None = None
    seasons = sorted(
        int(season) for season in historical["season"].dropna().unique()
    )
    first_validation_index = 4 if len(seasons) >= 5 else 1
    for season in seasons[first_validation_index:]:
        train = historical[historical["season"].lt(season)]
        test = historical[historical["season"].eq(season)]
        if train["breakout"].nunique() < 2 or test["breakout"].nunique() < 2:
            continue
        pipeline = _make_pipeline(train, feature_columns)
        pipeline.fit(train[feature_columns], train["breakout"].astype(int))
        probability = pipeline.predict_proba(test[feature_columns])[:, 1]
        fold = test[["season", "position", "breakout"]].copy()
        fold["raw_probability"] = probability
        validation_raw.append(fold)
        latest_pipeline = pipeline
        latest_test = test

    if validation_raw:
        oof = pd.concat(validation_raw, ignore_index=True)
        calibrator = _fit_calibrator(
            oof["breakout"].astype(int).to_numpy(),
            oof["raw_probability"].to_numpy(dtype=float),
        )
        oof["calibrated_probability"] = calibrator.transform(
            oof["raw_probability"].to_numpy(dtype=float)
        )
        validation = pd.DataFrame(
            [
                _metric_row(
                    fold["breakout"].astype(int).to_numpy(),
                    fold["calibrated_probability"].to_numpy(dtype=float),
                    test_season=int(season),
                )
                for season, fold in oof.groupby("season", sort=True)
            ]
        )
        thresholds = _learn_thresholds(oof)
        calibration = pd.DataFrame(
            [
                {
                    "method": (
                        "sigmoid"
                        if calibrator.model is not None
                        else "identity fallback"
                    ),
                    "oof_players": len(oof),
                    "oof_seasons": oof["season"].nunique(),
                    "actual_rate": oof["breakout"].mean(),
                    "raw_mean_probability": oof["raw_probability"].mean(),
                    "calibrated_mean_probability": oof[
                        "calibrated_probability"
                    ].mean(),
                }
            ]
        )
    else:
        oof = pd.DataFrame()
        calibrator = _SigmoidCalibrator()
        validation = pd.DataFrame()
        thresholds = _learn_thresholds(oof)
        calibration = pd.DataFrame(
            [
                {
                    "method": "identity fallback",
                    "oof_players": 0,
                    "oof_seasons": 0,
                }
            ]
        )

    importance = _held_out_importance(
        latest_pipeline, latest_test, feature_columns
    )

    final_pipeline = _make_pipeline(historical, feature_columns)
    final_pipeline.fit(
        historical[feature_columns], historical["breakout"].astype(int)
    )

    prediction_columns = ["player", "position", "season"]
    prediction_columns.extend(
        column for column in PREDICTION_CONTEXT if column in current
    )
    predictions = current[prediction_columns].copy()
    predictions["breakout_eligible"] = current["_eligible"].astype(bool).to_numpy()
    predictions["raw_breakout_probability"] = np.nan
    predictions["breakout_probability"] = np.nan
    eligible_current = current["_eligible"].to_numpy(dtype=bool)
    if eligible_current.any():
        raw_probability = final_pipeline.predict_proba(
            current.loc[current["_eligible"], feature_columns]
        )[:, 1]
        predictions.loc[
            eligible_current, "raw_breakout_probability"
        ] = raw_probability
        predictions.loc[
            eligible_current, "breakout_probability"
        ] = calibrator.transform(raw_probability)

    global_threshold = float(
        thresholds.loc[
            thresholds["position"].eq("GLOBAL"), "threshold"
        ].iloc[0]
    )
    position_thresholds = thresholds.set_index("position")["threshold"].to_dict()
    canonical_position = (
        predictions["position"].astype("string").str.upper().str.strip()
    )
    predictions["breakout_threshold"] = canonical_position.map(
        position_thresholds
    ).fillna(global_threshold)
    predictions["breakout_signal"] = (
        predictions["breakout_eligible"]
        & predictions["breakout_probability"].ge(
            predictions["breakout_threshold"]
        )
    )
    predictions["model_identity_rows"] = predictions.groupby(
        ["player", "position"], dropna=False
    )["player"].transform("size")

    prediction_sort = ["breakout_probability", "player", "position"]
    prediction_ascending = [False, True, True]
    if "gsis_id" in predictions:
        prediction_sort.append("gsis_id")
        prediction_ascending.append(True)
    predictions = (
        predictions.sort_values(
            prediction_sort,
            ascending=prediction_ascending,
            na_position="last",
            kind="mergesort",
        )
        .drop_duplicates(["player", "position"], keep="first")
        .reset_index(drop=True)
    )
    eligible_output = predictions["breakout_eligible"]
    predictions["prediction_rank"] = pd.Series(
        pd.NA, index=predictions.index, dtype="Int64"
    )
    predictions.loc[eligible_output, "prediction_rank"] = np.arange(
        1, int(eligible_output.sum()) + 1
    )
    predictions["position_prediction_rank"] = (
        predictions["breakout_probability"]
        .groupby(
            predictions["position"].astype("string").str.upper().str.strip(),
            dropna=False,
        )
        .rank(method="first", ascending=False)
        .where(eligible_output)
        .astype("Int64")
    )

    return ModelResult(
        predictions=predictions,
        importance=importance,
        validation=validation,
        features=feature_columns,
        thresholds=thresholds,
        calibration=calibration,
    )


__all__ = ["ModelResult", "derive_breakout_target", "train_breakout_model"]
