"""Leakage-safe chronological holdout evaluation for the breakout model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from .modeling import ModelResult, derive_breakout_target, train_breakout_model


DEFAULT_ELIGIBLE_POSITIONS = ("QB", "RB", "WR", "TE")
DEFAULT_TOP_K = (10, 25, 50, 100)


@dataclass
class BacktestResult:
    """Player predictions and summary tables from one chronological holdout."""

    test_season: int
    predictions: pd.DataFrame
    overall: pd.DataFrame
    by_position: pd.DataFrame
    top_k: pd.DataFrame
    model_validation: pd.DataFrame
    features: list[str]


def _normalize_positions(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().str.upper()


def _breakout_eligibility_mask(frame: pd.DataFrame) -> pd.Series:
    if "had_prior_starter_finish" not in frame:
        return pd.Series(True, index=frame.index, dtype=bool)
    prior_starter = pd.to_numeric(
        frame["had_prior_starter_finish"], errors="coerce"
    ).fillna(0)
    return prior_starter.ne(1)


def _validated_top_k(values: Sequence[int]) -> tuple[int, ...]:
    normalized: set[int] = set()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("top_k values must be positive integers.")
        parsed = int(value)
        if parsed <= 0:
            raise ValueError("top_k values must be positive integers.")
        normalized.add(parsed)
    if not normalized:
        raise ValueError("top_k must contain at least one positive integer.")
    return tuple(sorted(normalized))


def _metric_row(actual: pd.Series, probability: pd.Series) -> dict[str, float | int]:
    y_true = pd.to_numeric(actual, errors="raise").astype(int)
    y_score = pd.to_numeric(probability, errors="raise").astype(float)
    players = int(len(y_true))
    positives = int(y_true.sum())
    base_rate = float(y_true.mean()) if players else np.nan

    roc_auc = (
        float(roc_auc_score(y_true, y_score))
        if y_true.nunique() == 2
        else np.nan
    )
    average_precision = (
        float(average_precision_score(y_true, y_score))
        if positives > 0
        else np.nan
    )
    ap_lift = (
        average_precision / base_rate
        if np.isfinite(average_precision) and base_rate > 0
        else np.nan
    )

    return {
        "players": players,
        "positives": positives,
        "base_rate": base_rate,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "ap_lift": ap_lift,
        "brier_score": float(brier_score_loss(y_true, y_score)),
        "log_loss": float(log_loss(y_true, y_score, labels=[0, 1])),
    }


def _choose_join_columns(
    labels: pd.DataFrame, predictions: pd.DataFrame
) -> list[str]:
    if "gsis_id" in labels and "gsis_id" in predictions:
        label_ids = labels["gsis_id"].astype("string").str.strip()
        prediction_ids = predictions["gsis_id"].astype("string").str.strip()
        if label_ids.notna().all() and label_ids.ne("").all():
            labels["gsis_id"] = label_ids
            predictions["gsis_id"] = prediction_ids
            if labels["gsis_id"].duplicated().any():
                raise ValueError("Eligible test rows contain duplicate gsis_id values.")
            if predictions.loc[
                predictions["gsis_id"].notna() & predictions["gsis_id"].ne(""),
                "gsis_id",
            ].duplicated().any():
                raise ValueError("Model predictions contain duplicate gsis_id values.")
            return ["gsis_id"]

    keys = ["player", "position"]
    if not set(keys).issubset(labels) or not set(keys).issubset(predictions):
        raise ValueError(
            "Backtest rows need a shared gsis_id or unique player and position."
        )
    if labels.duplicated(keys).any() or predictions.duplicated(keys).any():
        raise ValueError(
            "Player-position identities must be unique when gsis_id is unavailable."
        )
    return keys


def _ranked_evaluation_rows(
    labels: pd.DataFrame, predictions: pd.DataFrame
) -> pd.DataFrame:
    scored = predictions.copy()
    scored["position"] = _normalize_positions(scored["position"])
    scored["breakout_probability"] = pd.to_numeric(
        scored["breakout_probability"], errors="coerce"
    )
    invalid_probability = ~scored["breakout_probability"].between(0, 1)
    if scored["breakout_probability"].isna().any() or invalid_probability.any():
        raise ValueError("Breakout probabilities must be finite values between 0 and 1.")

    evaluation_labels = labels.copy()
    join_columns = _choose_join_columns(evaluation_labels, scored)
    label_map = evaluation_labels[
        join_columns + ["actual_breakout", "evaluation_position"]
    ]
    ranked = scored.merge(
        label_map,
        on=join_columns,
        how="inner",
        validate="one_to_one",
    )
    if len(ranked) != len(evaluation_labels):
        matched = len(ranked)
        eligible = len(evaluation_labels)
        raise ValueError(
            f"Model returned predictions for {matched} of {eligible} eligible test rows."
        )

    ranked["position"] = ranked["evaluation_position"]
    ranked = ranked.drop(columns="evaluation_position")
    ranked["actual_breakout"] = ranked["actual_breakout"].astype(int)
    tie_breakers = [
        column for column in ("player", "position", "gsis_id") if column in ranked
    ]
    ranked = ranked.sort_values(
        ["breakout_probability", *tie_breakers],
        ascending=[False, *([True] * len(tie_breakers))],
        kind="stable",
    ).reset_index(drop=True)
    ranked["overall_model_rank"] = np.arange(1, len(ranked) + 1)
    # ``prediction_rank`` is the concise report-facing name; retain the
    # explicit overall name alongside it for callers comparing both ranks.
    ranked["prediction_rank"] = ranked["overall_model_rank"]
    ranked["position_model_rank"] = (
        ranked.groupby("position", sort=False).cumcount() + 1
    )
    return ranked


def _top_k_rows(
    ranked: pd.DataFrame, top_k: tuple[int, ...]
) -> pd.DataFrame:
    groups: list[tuple[str, str | pd.NA, pd.DataFrame]] = [
        ("overall", pd.NA, ranked)
    ]
    groups.extend(
        ("position", str(position), group)
        for position, group in ranked.groupby("position", sort=True)
    )

    rows: list[dict[str, object]] = []
    for scope, position, group in groups:
        ordered = group.sort_values(
            ["breakout_probability", "overall_model_rank"],
            ascending=[False, True],
        )
        population_positives = int(ordered["actual_breakout"].sum())
        base_rate = float(ordered["actual_breakout"].mean())
        for requested_k in top_k:
            selected = ordered.head(requested_k)
            selected_count = int(len(selected))
            true_positives = int(selected["actual_breakout"].sum())
            precision = (
                true_positives / selected_count if selected_count else np.nan
            )
            recall = (
                true_positives / population_positives
                if population_positives > 0
                else np.nan
            )
            min_probability = (
                float(selected["breakout_probability"].min())
                if selected_count
                else np.nan
            )
            rows.append(
                {
                    "scope": scope,
                    "position": position,
                    "requested_k": requested_k,
                    "selected": selected_count,
                    "population_positives": population_positives,
                    "true_positives": true_positives,
                    "precision_at_k": precision,
                    "recall_at_k": recall,
                    "precision": precision,
                    "recall": recall,
                    "min_probability": min_probability,
                    "precision_lift": (
                        precision / base_rate if base_rate > 0 else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def backtest_breakout_model(
    frame: pd.DataFrame,
    test_season: int,
    *,
    eligible_positions: Sequence[str] = DEFAULT_ELIGIBLE_POSITIONS,
    top_k: Sequence[int] = DEFAULT_TOP_K,
    trainer: Callable[..., ModelResult] = train_breakout_model,
) -> BacktestResult:
    """Fit on seasons before ``test_season`` and score its known outcomes.

    Rows after the holdout season are removed before target derivation, feature
    discovery, preprocessing, or fitting.  Holdout labels remain in the copied
    frame because :func:`train_breakout_model` explicitly trains only on rows
    whose season is earlier than ``predict_season``; the labels are joined to
    predictions only after the trainer returns.
    """

    required = {"player", "position", "season"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Backtest data is missing: {', '.join(sorted(missing))}")
    if isinstance(test_season, bool) or not isinstance(test_season, Integral):
        raise ValueError("test_season must be an integer.")
    parsed_test_season = int(test_season)
    positions = {
        str(position).strip().upper()
        for position in eligible_positions
        if str(position).strip()
    }
    if not positions:
        raise ValueError("eligible_positions must contain at least one position.")
    parsed_top_k = _validated_top_k(top_k)

    data = frame.copy()
    data["season"] = pd.to_numeric(data["season"], errors="coerce")
    data["position"] = _normalize_positions(data["position"])
    snapshot = data[
        data["season"].le(parsed_test_season) & data["position"].isin(positions)
    ].copy()
    if snapshot.empty:
        raise ValueError("No eligible rows exist on or before the test season.")

    target = derive_breakout_target(snapshot)
    if "breakout" not in snapshot:
        if "fantasy_points_next" in snapshot:
            target = target.where(
                pd.to_numeric(
                    snapshot["fantasy_points_next"], errors="coerce"
                ).notna()
            )
        elif "ppg_next" in snapshot:
            target = target.where(
                pd.to_numeric(snapshot["ppg_next"], errors="coerce").notna()
            )
    invalid_target = target.notna() & ~target.isin([0, 1])
    if invalid_target.any():
        raise ValueError("The breakout target must contain only 0, 1, or blank values.")
    snapshot["breakout"] = target

    test_rows = snapshot[snapshot["season"].eq(parsed_test_season)].copy()
    test_rows["actual_breakout"] = test_rows["breakout"]
    test_rows = test_rows[
        test_rows["actual_breakout"].notna()
        & _breakout_eligibility_mask(test_rows)
    ].copy()
    if test_rows.empty:
        raise ValueError("The test season has no labeled eligible rows.")
    test_rows["evaluation_position"] = test_rows["position"]

    model_result = trainer(snapshot, predict_season=parsed_test_season)
    model_predictions = model_result.predictions.copy()
    if "breakout_eligible" in model_predictions:
        model_predictions = model_predictions[
            model_predictions["breakout_eligible"].fillna(False).eq(True)
        ].copy()
    ranked = _ranked_evaluation_rows(test_rows, model_predictions)

    training = snapshot[
        snapshot["season"].lt(parsed_test_season)
        & snapshot["breakout"].notna()
        & _breakout_eligibility_mask(snapshot)
    ]
    overall_metrics = _metric_row(
        ranked["actual_breakout"], ranked["breakout_probability"]
    )
    overall_metrics.update(
        {
            "test_season": parsed_test_season,
            "train_start_season": int(training["season"].min()),
            "train_end_season": int(training["season"].max()),
            "training_players": int(len(training)),
            "training_positives": int(training["breakout"].sum()),
        }
    )
    overall = pd.DataFrame([overall_metrics])

    by_position_rows: list[dict[str, object]] = []
    for position, group in ranked.groupby("position", sort=True):
        metrics = _metric_row(
            group["actual_breakout"], group["breakout_probability"]
        )
        by_position_rows.append(
            {"test_season": parsed_test_season, "position": position, **metrics}
        )
    by_position = pd.DataFrame(by_position_rows)

    return BacktestResult(
        test_season=parsed_test_season,
        predictions=ranked,
        overall=overall,
        by_position=by_position,
        top_k=_top_k_rows(ranked, parsed_top_k),
        model_validation=model_result.validation.copy(),
        features=list(model_result.features),
    )


run_holdout_backtest = backtest_breakout_model


__all__ = [
    "BacktestResult",
    "DEFAULT_ELIGIBLE_POSITIONS",
    "DEFAULT_TOP_K",
    "backtest_breakout_model",
    "run_holdout_backtest",
]
