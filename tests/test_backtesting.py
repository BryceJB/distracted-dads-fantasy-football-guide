import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from fantasy_draft.backtesting import backtest_breakout_model
from fantasy_draft.modeling import ModelResult


def _backtest_frame() -> pd.DataFrame:
    rows = []
    for season in (2022, 2023, 2024):
        for index, (position, breakout) in enumerate(
            (("QB", 0), ("QB", 1), ("RB", 0), ("RB", 1))
        ):
            rows.append(
                {
                    "player": f"Historical {season} {index}",
                    "gsis_id": f"H-{season}-{index}",
                    "position": position,
                    "season": season,
                    "prior_volume": season + index,
                    "breakout": breakout,
                }
            )

    test_probabilities = (0.9, 0.8, 0.7, 0.1, 0.6, 0.4)
    test_labels = (1, 0, 1, 0, np.nan, 1)
    test_positions = ("QB", "QB", "RB", "RB", "WR", "K")
    for index, (position, breakout, probability) in enumerate(
        zip(test_positions, test_labels, test_probabilities, strict=True)
    ):
        rows.append(
            {
                "player": f"Test {index}",
                "gsis_id": f"T-{index}",
                "position": position,
                "season": 2025,
                "prior_volume": index,
                "breakout": breakout,
                "stub_probability": probability,
            }
        )
    rows.append(
        {
            "player": "Future Leakage Trap",
            "gsis_id": "FUTURE",
            "position": "QB",
            "season": 2026,
            "prior_volume": 999_999,
            "breakout": np.nan,
            "stub_probability": 1.0,
        }
    )
    return pd.DataFrame(rows)


def _recording_trainer(calls: list[pd.DataFrame]):
    def trainer(frame: pd.DataFrame, predict_season: int) -> ModelResult:
        calls.append(frame.copy())
        current = frame[frame["season"].eq(predict_season)].copy()
        predictions = current[["player", "gsis_id", "position", "season"]]
        predictions = predictions.assign(
            breakout_probability=current["stub_probability"].fillna(0.5).to_numpy()
        )
        return ModelResult(
            predictions=predictions,
            importance=pd.DataFrame(),
            validation=pd.DataFrame({"test_season": [2024], "roc_auc": [0.5]}),
            features=["prior_volume"],
        )

    return trainer


def test_backtest_slices_future_and_scores_only_labeled_eligible_rows():
    calls: list[pd.DataFrame] = []
    result = backtest_breakout_model(
        _backtest_frame(),
        2025,
        eligible_positions=("QB", "RB", "WR"),
        top_k=(1, 2),
        trainer=_recording_trainer(calls),
    )

    assert len(calls) == 1
    assert calls[0]["season"].max() == 2025
    assert "FUTURE" not in calls[0]["gsis_id"].tolist()
    assert set(calls[0]["position"]) == {"QB", "RB", "WR"}
    assert result.predictions["gsis_id"].tolist() == ["T-0", "T-1", "T-2", "T-3"]
    assert result.predictions["actual_breakout"].tolist() == [1, 0, 1, 0]
    assert result.features == ["prior_volume"]
    pd.testing.assert_frame_equal(
        result.model_validation,
        pd.DataFrame({"test_season": [2024], "roc_auc": [0.5]}),
    )


def test_overall_and_position_metrics_match_sklearn():
    result = backtest_breakout_model(
        _backtest_frame(),
        2025,
        eligible_positions=("QB", "RB"),
        top_k=(2,),
        trainer=_recording_trainer([]),
    )
    actual = np.array([1, 0, 1, 0])
    probability = np.array([0.9, 0.8, 0.7, 0.1])
    overall = result.overall.iloc[0]

    assert overall["players"] == 4
    assert overall["positives"] == 2
    assert overall["base_rate"] == pytest.approx(0.5)
    assert overall["roc_auc"] == pytest.approx(roc_auc_score(actual, probability))
    assert overall["average_precision"] == pytest.approx(
        average_precision_score(actual, probability)
    )
    assert overall["ap_lift"] == pytest.approx(
        average_precision_score(actual, probability) / 0.5
    )
    assert overall["brier_score"] == pytest.approx(
        brier_score_loss(actual, probability)
    )
    assert overall["log_loss"] == pytest.approx(
        log_loss(actual, probability, labels=[0, 1])
    )
    assert overall["train_start_season"] == 2022
    assert overall["train_end_season"] == 2024
    assert overall["training_players"] == 12
    assert overall["training_positives"] == 6

    by_position = result.by_position.set_index("position")
    assert set(by_position.index) == {"QB", "RB"}
    assert by_position.loc["QB", "roc_auc"] == pytest.approx(1.0)
    assert by_position.loc["RB", "roc_auc"] == pytest.approx(1.0)
    assert by_position.loc["QB", "average_precision"] == pytest.approx(1.0)
    assert by_position.loc["RB", "average_precision"] == pytest.approx(1.0)


def test_top_k_reports_overall_and_position_precision_and_recall():
    result = backtest_breakout_model(
        _backtest_frame(),
        2025,
        eligible_positions=("QB", "RB"),
        top_k=(1, 2),
        trainer=_recording_trainer([]),
    )
    top_k = result.top_k

    overall_one = top_k[
        top_k["scope"].eq("overall") & top_k["requested_k"].eq(1)
    ].iloc[0]
    overall_two = top_k[
        top_k["scope"].eq("overall") & top_k["requested_k"].eq(2)
    ].iloc[0]
    qb_two = top_k[
        top_k["position"].eq("QB") & top_k["requested_k"].eq(2)
    ].iloc[0]
    rb_one = top_k[
        top_k["position"].eq("RB") & top_k["requested_k"].eq(1)
    ].iloc[0]

    assert overall_one["precision_at_k"] == pytest.approx(1.0)
    assert overall_one["precision"] == pytest.approx(1.0)
    assert overall_one["recall_at_k"] == pytest.approx(0.5)
    assert overall_one["recall"] == pytest.approx(0.5)
    assert overall_one["min_probability"] == pytest.approx(0.9)
    assert overall_two["true_positives"] == 1
    assert overall_two["precision_at_k"] == pytest.approx(0.5)
    assert overall_two["recall_at_k"] == pytest.approx(0.5)
    assert qb_two["precision_at_k"] == pytest.approx(0.5)
    assert qb_two["recall_at_k"] == pytest.approx(1.0)
    assert rb_one["precision_at_k"] == pytest.approx(1.0)
    assert rb_one["recall_at_k"] == pytest.approx(1.0)


def test_ranked_predictions_include_overall_and_position_ranks():
    result = backtest_breakout_model(
        _backtest_frame(),
        2025,
        eligible_positions=("QB", "RB"),
        top_k=(1,),
        trainer=_recording_trainer([]),
    )

    ranked = result.predictions.set_index("gsis_id")
    assert ranked.loc["T-0", "overall_model_rank"] == 1
    assert ranked.loc["T-0", "prediction_rank"] == 1
    assert ranked.loc["T-1", "overall_model_rank"] == 2
    assert ranked.loc["T-2", "overall_model_rank"] == 3
    assert ranked.loc["T-0", "position_model_rank"] == 1
    assert ranked.loc["T-1", "position_model_rank"] == 2
    assert ranked.loc["T-2", "position_model_rank"] == 1
    assert ranked.loc["T-3", "position_model_rank"] == 2


def test_backtest_integrates_with_the_production_trainer_api():
    rows = []
    for season in (2021, 2022, 2023, 2024, 2025):
        for index in range(8):
            rows.append(
                {
                    "player": f"Player {index}",
                    "gsis_id": f"P-{index}",
                    "position": "QB" if index < 4 else "RB",
                    "season": season,
                    "prior_signal": float(index + season % 3),
                    "breakout": int(index in {1, 5}),
                }
            )
    result = backtest_breakout_model(
        pd.DataFrame(rows), 2025, top_k=(2,)
    )

    assert len(result.predictions) == 8
    assert result.predictions["breakout_probability"].between(0, 1).all()
    assert result.overall.loc[0, "test_season"] == 2025
    assert result.model_validation["test_season"].max() <= 2024


def test_established_players_are_excluded_from_scoring_and_training_counts():
    frame = _backtest_frame()
    frame["had_prior_starter_finish"] = 0
    frame.loc[frame["gsis_id"].eq("T-1"), "had_prior_starter_finish"] = 1
    frame.loc[
        frame["gsis_id"].eq("H-2022-0"), "had_prior_starter_finish"
    ] = 1

    def eligibility_trainer(frame: pd.DataFrame, predict_season: int) -> ModelResult:
        current = frame[frame["season"].eq(predict_season)].copy()
        eligible = current["had_prior_starter_finish"].ne(1)
        predictions = current[["player", "gsis_id", "position", "season"]].copy()
        predictions["breakout_eligible"] = eligible.to_numpy()
        predictions["breakout_probability"] = current["stub_probability"].where(
            eligible
        ).to_numpy()
        return ModelResult(
            predictions,
            pd.DataFrame(),
            pd.DataFrame(),
            ["prior_volume"],
        )

    result = backtest_breakout_model(
        frame,
        2025,
        eligible_positions=("QB", "RB"),
        trainer=eligibility_trainer,
    )

    assert result.predictions["gsis_id"].tolist() == ["T-0", "T-2", "T-3"]
    assert result.predictions["breakout_probability"].notna().all()
    assert result.overall.loc[0, "players"] == 3
    assert result.overall.loc[0, "training_players"] == 11
    assert result.overall.loc[0, "training_positives"] == 6
    assert set(result.top_k["requested_k"]) == {10, 25, 50, 100}


def test_single_class_position_keeps_defined_metrics_and_nan_auc():
    frame = _backtest_frame()
    frame.loc[
        frame["season"].eq(2025) & frame["position"].eq("RB"), "breakout"
    ] = 0
    result = backtest_breakout_model(
        frame,
        2025,
        eligible_positions=("QB", "RB"),
        top_k=(5,),
        trainer=_recording_trainer([]),
    )

    rb = result.by_position.set_index("position").loc["RB"]
    assert np.isnan(rb["roc_auc"])
    assert np.isnan(rb["average_precision"])
    assert np.isfinite(rb["brier_score"])
    assert np.isfinite(rb["log_loss"])
    rb_top = result.top_k[result.top_k["position"].eq("RB")].iloc[0]
    assert rb_top["selected"] == 2
    assert np.isnan(rb_top["recall_at_k"])


@pytest.mark.parametrize("invalid_top_k", [(), (0,), (-1,), (1.5,), (True,)])
def test_invalid_top_k_is_rejected(invalid_top_k):
    with pytest.raises(ValueError, match="positive integer"):
        backtest_breakout_model(
            _backtest_frame(),
            2025,
            top_k=invalid_top_k,
            trainer=_recording_trainer([]),
        )


def test_missing_prediction_fails_instead_of_biasing_metrics():
    def incomplete_trainer(frame: pd.DataFrame, predict_season: int) -> ModelResult:
        current = frame[
            frame["season"].eq(predict_season) & frame["breakout"].notna()
        ].iloc[:-1]
        predictions = current[["player", "gsis_id", "position", "season"]].copy()
        predictions["breakout_probability"] = 0.5
        return ModelResult(predictions, pd.DataFrame(), pd.DataFrame(), [])

    with pytest.raises(ValueError, match="eligible test rows"):
        backtest_breakout_model(
            _backtest_frame(),
            2025,
            eligible_positions=("QB", "RB"),
            top_k=(1,),
            trainer=incomplete_trainer,
        )
