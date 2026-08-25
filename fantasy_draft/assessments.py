"""Deterministic draft tiers and market-versus-model assessments.

``build_value_assessment`` is the primary all-player workflow: it compares a
next-season performance projection with consensus position rank and ADP at
every draft cost.  ``build_risk_assessment`` retains the older first-starter
classifier as an explicitly secondary diagnostic.

All percentile, gap, risk, and opportunity columns use a 0--100 scale.  A
positive ``value_gap`` means the breakout model ranks a player more favorably
than the aggregate market does.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import erf, sqrt

import numpy as np
import pandas as pd

from .rankings import clean_player_name


DEFAULT_STARTER_CUTOFFS: dict[str, int] = {
    "QB": 12,
    "RB": 24,
    "WR": 24,
    "TE": 12,
}

TIER_COLUMNS = [
    "tier",
    "tier_label",
    "tier_rank",
    "tier_size",
    "tier_start_rank",
    "tier_end_rank",
]

POSITION_TIER_COLUMNS = [
    "position_rank",
    "position_tier",
    "position_tier_label",
    "position_tier_rank",
    "position_tier_size",
]

RISK_REPORT_COLUMNS = [
    "player",
    "team",
    "position",
    "position_rank",
    "position_tier",
    "position_tier_label",
    "aggregate_rank",
    "consensus_rank",
    "tier",
    "tier_label",
    "breakout_probability",
    "breakout_eligible",
    "breakout_signal",
    "breakout_threshold",
    "breakout_percentile",
    "market_percentile",
    "value_gap",
    "risk_score",
    "opportunity_score",
    "player_status",
    "is_established",
    "risk_category",
    "risk_level",
    "opportunity_level",
    "recommendation",
    "rationale",
]

VALUE_REPORT_COLUMNS = [
    "player",
    "team",
    "position",
    "aggregate_rank",
    "consensus_rank",
    "adp",
    "adp_sources",
    "position_rank",
    "adp_position_rank",
    "expected_position_rank",
    "tier",
    "position_tier",
    "predicted_ppg",
    "prior_ppg",
    "predicted_ppg_change",
    "predicted_position_rank",
    "model_implied_overall_rank",
    "model_implied_adp",
    "expected_draft_slot",
    "model_implied_draft_slot",
    "position_rank_value",
    "consensus_position_rank_value",
    "adp_position_rank_value",
    "consensus_slot_edge",
    "draft_slot_value",
    "market_round",
    "model_round",
    "round_value",
    "market_percentile",
    "success_percentile",
    "market_expected_ppg",
    "probability_beat_expected_rank",
    "probability_underperform_expected_rank",
    "value_score",
    "risk_score",
    "opportunity_score",
    "value_category",
    "risk_category",
    "recommendation",
    "rationale",
    "prediction_interval_low_80",
    "prediction_interval_high_80",
    "team_prior_offense_rank",
    "sos_ease_rank",
    "sos_ease_percentile",
]

_ASSESSMENT_COLUMNS = set(
    RISK_REPORT_COLUMNS[RISK_REPORT_COLUMNS.index("breakout_probability") :]
)


def _numeric_column(frame: pd.DataFrame, column: str, *, positive: bool = False) -> pd.Series:
    if column not in frame:
        raise ValueError(f"Data is missing required column: {column}")
    raw = frame[column]
    numeric = pd.to_numeric(raw, errors="coerce")
    invalid = raw.notna() & (numeric.isna() | ~np.isfinite(numeric))
    if positive:
        invalid |= numeric.notna() & numeric.le(0)
    if invalid.any():
        qualifier = "positive, finite " if positive else "finite "
        raise ValueError(f"{column} must contain only blank or {qualifier}numbers.")
    return numeric.astype(float)


def assign_ranking_tiers(
    board: pd.DataFrame,
    *,
    rank_column: str = "consensus_rank",
    min_tier_size: int = 3,
    max_tier_size: int = 12,
    cliff_multiplier: float = 2.5,
    min_rank_gap: float = 2.0,
) -> pd.DataFrame:
    """Return a sorted aggregate board with useful, explainable draft tiers.

    A tier ends at a material consensus-rank cliff once ``min_tier_size`` has
    been reached.  The cliff threshold is the larger of ``min_rank_gap`` and
    ``cliff_multiplier`` times the board's median positive adjacent gap.  A
    tier also ends at ``max_tier_size`` so a smooth board still produces
    scan-friendly groups.  Tied ranks are never split.

    The defaults make the fallback tier size one round in a 12-team league;
    callers can pass their league size as ``max_tier_size``.
    """

    if min_tier_size < 1:
        raise ValueError("min_tier_size must be at least 1.")
    if max_tier_size < min_tier_size:
        raise ValueError("max_tier_size must be at least min_tier_size.")
    if not np.isfinite(cliff_multiplier) or cliff_multiplier <= 0:
        raise ValueError("cliff_multiplier must be a positive finite number.")
    if not np.isfinite(min_rank_gap) or min_rank_gap <= 0:
        raise ValueError("min_rank_gap must be a positive finite number.")

    result = board.copy()
    ranks = _numeric_column(result, rank_column, positive=True)
    if ranks.isna().any():
        raise ValueError(f"{rank_column} cannot be blank when assigning tiers.")

    if result.empty:
        for column in TIER_COLUMNS:
            result[column] = pd.Series(dtype="object" if column == "tier_label" else "float64")
        return result

    result[rank_column] = ranks
    result["_tier_player_sort"] = (
        result["player"].map(clean_player_name) if "player" in result else ""
    )
    sort_columns = [rank_column]
    if "aggregate_rank" in result:
        result["_tier_aggregate_sort"] = pd.to_numeric(
            result["aggregate_rank"], errors="coerce"
        ).fillna(np.inf)
        sort_columns.append("_tier_aggregate_sort")
    sort_columns.append("_tier_player_sort")
    if "position" in result:
        result["_tier_position_sort"] = result["position"].astype("string").fillna("")
        sort_columns.append("_tier_position_sort")
    result = result.sort_values(sort_columns, kind="mergesort").reset_index(drop=True)

    adjacent_gaps = result[rank_column].shift(-1) - result[rank_column]
    positive_gaps = adjacent_gaps[adjacent_gaps.gt(0)]
    typical_gap = float(positive_gaps.median()) if not positive_gaps.empty else 0.0
    cliff_threshold = max(float(min_rank_gap), typical_gap * float(cliff_multiplier))

    tiers: list[int] = []
    current_tier = 1
    current_size = 0
    for index, gap in enumerate(adjacent_gaps):
        tiers.append(current_tier)
        current_size += 1
        if index == len(result) - 1:
            continue
        separates_ties = pd.notna(gap) and float(gap) > 0
        material_cliff = (
            current_size >= min_tier_size
            and separates_ties
            and float(gap) >= cliff_threshold
        )
        size_limit = current_size >= max_tier_size and separates_ties
        if material_cliff or size_limit:
            current_tier += 1
            current_size = 0

    result["tier"] = pd.Series(tiers, dtype="int64")
    result["tier_label"] = "Tier " + result["tier"].astype(str)
    tier_groups = result.groupby("tier", sort=False)[rank_column]
    result["tier_rank"] = result.groupby("tier", sort=False).cumcount() + 1
    result["tier_size"] = result.groupby("tier", sort=False)["tier"].transform("size")
    result["tier_start_rank"] = tier_groups.transform("min")
    result["tier_end_rank"] = tier_groups.transform("max")

    internal = [column for column in result if column.startswith("_tier_")]
    return result.drop(columns=internal)


def add_position_tiers(
    board: pd.DataFrame,
    *,
    rank_column: str = "consensus_rank",
    min_tier_size: int = 3,
    max_tier_size: int = 12,
    cliff_multiplier: float = 2.5,
    min_rank_gap: float = 2.0,
) -> pd.DataFrame:
    """Add rank and independent tier assignments within each fantasy position."""

    if "position" not in board:
        raise ValueError("Data is missing required column: position")
    result = board.copy()
    for column in POSITION_TIER_COLUMNS:
        result[column] = pd.NA
    position_values = _position_key(result["position"])
    mappings: list[pd.DataFrame] = []
    for position in ("QB", "RB", "WR", "TE"):
        row_ids = result.index[position_values.eq(position)]
        if len(row_ids) == 0:
            continue
        subset = result.loc[row_ids].drop(columns=TIER_COLUMNS + POSITION_TIER_COLUMNS, errors="ignore").copy()
        subset["_position_row_id"] = row_ids
        tiered = assign_ranking_tiers(
            subset,
            rank_column=rank_column,
            min_tier_size=min_tier_size,
            max_tier_size=max_tier_size,
            cliff_multiplier=cliff_multiplier,
            min_rank_gap=min_rank_gap,
        )
        tiered["position_rank"] = np.arange(1, len(tiered) + 1)
        tiered["position_tier"] = tiered["tier"]
        tiered["position_tier_label"] = position + " Tier " + tiered["tier"].astype(str)
        tiered["position_tier_rank"] = tiered["tier_rank"]
        tiered["position_tier_size"] = tiered["tier_size"]
        mappings.append(tiered[["_position_row_id"] + POSITION_TIER_COLUMNS])
    if mappings:
        mapping = pd.concat(mappings, ignore_index=True).set_index("_position_row_id")
        for column in POSITION_TIER_COLUMNS:
            result.loc[mapping.index, column] = mapping[column]
    for column in ("position_rank", "position_tier", "position_tier_rank", "position_tier_size"):
        result[column] = pd.to_numeric(result[column], errors="coerce").astype("Int64")
    return result


def _position_key(values: pd.Series) -> pd.Series:
    positions = values.astype("string").str.upper().str.strip()
    return positions.str.extract(r"(QB|RB|WR|TE|DST|D/ST|DEF|PK|K)", expand=False).replace(
        {"D/ST": "DST", "DEF": "DST", "PK": "K"}
    ).fillna("")


def _add_identity(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "player" not in result:
        raise ValueError("Data is missing required column: player")
    result["_player_key"] = result["player"].map(clean_player_name)
    if result["_player_key"].eq("").any():
        raise ValueError("player cannot be blank.")
    positions = result["position"] if "position" in result else pd.Series("", index=result.index)
    result["_position_key"] = _position_key(positions)
    return result


def _assign_match_keys(board: pd.DataFrame, predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    combined = pd.concat(
        [
            board[["_player_key", "_position_key"]],
            predictions[["_player_key", "_position_key"]],
        ],
        ignore_index=True,
    )
    position_counts = (
        combined.loc[combined["_position_key"].ne("")]
        .groupby("_player_key")["_position_key"]
        .nunique()
    )
    ambiguous_names = set(position_counts[position_counts.gt(1)].index)

    def keys(frame: pd.DataFrame) -> pd.Series:
        disambiguator = frame["_position_key"].where(frame["_player_key"].isin(ambiguous_names), "")
        return frame["_player_key"] + "\x1f" + disambiguator

    board = board.copy()
    predictions = predictions.copy()
    board["_match_key"] = keys(board)
    predictions["_match_key"] = keys(predictions)
    for label, frame in (("board", board), ("predictions", predictions)):
        if frame["_match_key"].duplicated().any():
            raise ValueError(f"{label} must contain one row per player and position.")
    return board, predictions


def _percentile(values: pd.Series, *, lower_is_better: bool) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    result = pd.Series(np.nan, index=values.index, dtype=float)
    valid = numeric.notna() & np.isfinite(numeric)
    count = int(valid.sum())
    if count == 0:
        return result
    if count == 1:
        result.loc[valid] = 50.0
        return result
    order = numeric.loc[valid].rank(method="average", ascending=lower_is_better)
    result.loc[valid] = 100.0 * (count - order) / (count - 1)
    return result


def _optional_boolean(values: pd.Series) -> pd.Series:
    mapped = values.map(
        lambda value: (
            value
            if isinstance(value, (bool, np.bool_))
            else {"1": True, "true": True, "yes": True, "0": False, "false": False, "no": False}.get(
                str(value).strip().lower(), pd.NA
            )
        )
        if pd.notna(value)
        else pd.NA
    )
    return mapped.astype("boolean")


def _score_level(value: object) -> str:
    if pd.isna(value):
        return "Unrated"
    if float(value) >= 50:
        return "High"
    if float(value) >= 25:
        return "Medium"
    return "Low"


def _normal_cdf(value: float) -> float:
    if not np.isfinite(value):
        return np.nan
    return 0.5 * (1.0 + erf(float(value) / sqrt(2.0)))


def build_value_assessment(
    board: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    rank_column: str = "consensus_rank",
    league_teams: int = 12,
) -> pd.DataFrame:
    """Compare all-player performance projections with position and draft cost.

    A player is a value candidate when the position-specific performance model
    ranks him above the market at the cost where he is expected to be drafted.
    ``probability_beat_expected_rank`` is an uncertainty-aware likelihood
    proxy: the player's projected PPG margin over the PPG level implied by the
    same market position is scaled by chronological out-of-fold error.  A
    market/model match therefore centers on 50%, including position rank 1.
    The score is useful for ordering targets, but it is not a calibrated
    betting probability or a historical ADP success rate.
    """

    if league_teams < 2:
        raise ValueError("league_teams must be at least 2.")
    required_predictions = {"player", "position", "predicted_ppg"}
    missing = required_predictions - set(predictions.columns)
    if missing:
        raise ValueError(
            "Value predictions are missing: " + ", ".join(sorted(missing))
        )

    clean_board = board.copy()
    if "tier" not in clean_board or "tier_label" not in clean_board:
        clean_board = assign_ranking_tiers(clean_board, rank_column=rank_column)
    if not set(POSITION_TIER_COLUMNS).issubset(clean_board):
        clean_board = add_position_tiers(clean_board, rank_column=rank_column)
    board_ranks = _numeric_column(clean_board, rank_column, positive=True)
    if board_ranks.isna().any():
        raise ValueError(f"{rank_column} cannot be blank on the aggregate board.")
    clean_board[rank_column] = board_ranks

    model = predictions.copy()
    model["predicted_ppg"] = pd.to_numeric(
        model["predicted_ppg"], errors="coerce"
    )
    if model["predicted_ppg"].isna().any():
        raise ValueError("predicted_ppg must contain finite numbers.")
    model["position"] = _position_key(model["position"])
    predicted_rank_column = next(
        (
            column
            for column in ("predicted_position_rank", "position_predicted_rank")
            if column in model
        ),
        None,
    )
    if predicted_rank_column is None:
        model["predicted_position_rank"] = model.groupby("position")[
            "predicted_ppg"
        ].rank(method="first", ascending=False)
    else:
        model["predicted_position_rank"] = pd.to_numeric(
            model[predicted_rank_column], errors="coerce"
        )

    board_with_keys = _add_identity(clean_board)
    model_with_keys = _add_identity(model)
    board_with_keys, model_with_keys = _assign_match_keys(
        board_with_keys, model_with_keys
    )
    model_columns = [
        "_match_key",
        "player",
        "position",
        "predicted_ppg",
        "predicted_position_rank",
    ]
    model_columns.extend(
        column
        for column in (
            "prior_ppg",
            "predicted_ppg_change",
            "success_percentile",
            "improvement_percentile",
            "prediction_error_std",
            "prediction_interval_low_80",
            "prediction_interval_high_80",
            "context_team",
            "team_prior_offense_rank",
            "team_prior_offense_percentile",
            "sos_ease_rank",
            "sos_ease_percentile",
            "sos_opponent_ppr_allowed_per_game",
            "had_prior_starter_finish",
            "has_prior_season",
        )
        if column in model_with_keys and column not in model_columns
    )
    payload = model_with_keys[model_columns].rename(
        columns={"player": "_model_player", "position": "_model_position"}
    )
    merged = board_with_keys.merge(
        payload, on="_match_key", how="outer", validate="one_to_one"
    )
    merged["player"] = merged.get(
        "player", pd.Series(pd.NA, index=merged.index)
    ).combine_first(merged["_model_player"])
    merged["position"] = merged.get(
        "position", pd.Series(pd.NA, index=merged.index)
    ).combine_first(merged["_model_position"])
    for column in ("team", "aggregate_rank", "tier", "position_tier"):
        if column not in merged:
            merged[column] = pd.NA

    canonical_position = _position_key(merged["position"])
    adp = pd.to_numeric(
        merged.get("adp", pd.Series(np.nan, index=merged.index)), errors="coerce"
    )
    merged["adp_position_rank"] = adp.groupby(
        canonical_position, dropna=False
    ).rank(method="min", ascending=True)
    adp_position_rank = pd.to_numeric(
        merged["adp_position_rank"], errors="coerce"
    ).astype(float)
    consensus_position_rank = pd.to_numeric(
        merged["position_rank"], errors="coerce"
    ).astype(float)
    merged["expected_position_rank"] = adp_position_rank.where(
        adp_position_rank.notna(), consensus_position_rank
    )
    merged["market_percentile"] = merged.groupby(
        canonical_position, dropna=False
    )["expected_position_rank"].transform(
        lambda values: _percentile(values, lower_is_better=True)
    )
    if "success_percentile" not in merged:
        merged["success_percentile"] = merged.groupby(
            canonical_position, dropna=False
        )["predicted_ppg"].transform(
            lambda values: _percentile(values, lower_is_better=False)
        )
    merged["consensus_position_rank_value"] = pd.to_numeric(
        merged["position_rank"], errors="coerce"
    ) - pd.to_numeric(merged["predicted_position_rank"], errors="coerce")
    merged["adp_position_rank_value"] = pd.to_numeric(
        merged["adp_position_rank"], errors="coerce"
    ) - pd.to_numeric(merged["predicted_position_rank"], errors="coerce")
    merged["position_rank_value"] = pd.to_numeric(
        merged["expected_position_rank"], errors="coerce"
    ) - pd.to_numeric(merged["predicted_position_rank"], errors="coerce")

    merged["model_implied_overall_rank"] = np.nan
    merged["model_implied_adp"] = np.nan
    for position in ("QB", "RB", "WR", "TE"):
        position_mask = canonical_position.eq(position)
        board_slots = merged[
            position_mask
            & pd.to_numeric(merged["position_rank"], errors="coerce").notna()
            & pd.to_numeric(merged["aggregate_rank"], errors="coerce").notna()
        ].copy()
        if board_slots.empty:
            continue
        slot_rows = board_slots.sort_values("position_rank").drop_duplicates(
            "position_rank"
        )
        slot_rows["_slot"] = pd.to_numeric(
            slot_rows["position_rank"], errors="coerce"
        )
        slot_map = slot_rows.set_index("_slot")["aggregate_rank"].to_dict()
        model_rank = pd.to_numeric(
            merged.loc[position_mask, "predicted_position_rank"], errors="coerce"
        )
        merged.loc[position_mask, "model_implied_overall_rank"] = model_rank.map(
            slot_map
        )
        adp_rows = merged[
            position_mask
            & pd.to_numeric(
                merged.get("adp", pd.Series(np.nan, index=merged.index)),
                errors="coerce",
            ).notna()
            & pd.to_numeric(merged["adp_position_rank"], errors="coerce").notna()
        ].copy()
        if not adp_rows.empty:
            adp_rows = adp_rows.sort_values(
                ["adp", "player"], kind="mergesort"
            ).reset_index(drop=True)
            adp_rows["_slot"] = np.arange(1, len(adp_rows) + 1, dtype=float)
            adp_map = (
                adp_rows.set_index("_slot")["adp"].to_dict()
            )
            merged.loc[position_mask, "model_implied_adp"] = model_rank.map(
                adp_map
            )
    merged["consensus_slot_edge"] = pd.to_numeric(
        merged["aggregate_rank"], errors="coerce"
    ) - pd.to_numeric(merged["model_implied_overall_rank"], errors="coerce")
    consensus_cost = pd.to_numeric(merged["aggregate_rank"], errors="coerce")
    merged["expected_draft_slot"] = adp.where(adp.notna(), consensus_cost)
    model_adp = pd.to_numeric(merged["model_implied_adp"], errors="coerce")
    model_consensus_slot = pd.to_numeric(
        merged["model_implied_overall_rank"], errors="coerce"
    )
    merged["model_implied_draft_slot"] = model_consensus_slot.where(
        adp.isna(), model_adp
    )
    merged["draft_slot_value"] = pd.to_numeric(
        merged["expected_draft_slot"], errors="coerce"
    ) - pd.to_numeric(merged["model_implied_draft_slot"], errors="coerce")
    merged["market_round"] = np.ceil(
        pd.to_numeric(merged["expected_draft_slot"], errors="coerce")
        / float(league_teams)
    )
    merged["model_round"] = np.ceil(
        pd.to_numeric(merged["model_implied_draft_slot"], errors="coerce")
        / float(league_teams)
    )
    merged["round_value"] = merged["market_round"] - merged["model_round"]

    merged["probability_beat_expected_rank"] = np.nan
    merged["market_expected_ppg"] = np.nan
    for position in ("QB", "RB", "WR", "TE"):
        position_mask = canonical_position.eq(position)
        group = merged[position_mask & merged["predicted_ppg"].notna()].copy()
        if group.empty:
            continue
        ordered_ppg = (
            pd.to_numeric(group["predicted_ppg"], errors="coerce")
            .sort_values(ascending=False)
            .to_numpy()
        )
        for row_index, row in group.iterrows():
            market_rank = pd.to_numeric(
                pd.Series([row.get("expected_position_rank")]), errors="coerce"
            ).iloc[0]
            if pd.isna(market_rank):
                continue
            market_rank = int(max(1, round(float(market_rank))))
            if market_rank > len(ordered_ppg):
                continue
            boundary = float(ordered_ppg[market_rank - 1])
            merged.loc[row_index, "market_expected_ppg"] = boundary
            error_std = pd.to_numeric(
                pd.Series([row.get("prediction_error_std")]), errors="coerce"
            ).iloc[0]
            margin = float(row["predicted_ppg"]) - boundary
            if pd.isna(error_std) or float(error_std) <= 0:
                probability = 0.5 if margin == 0 else float(margin > 0)
            else:
                z_score = margin / (sqrt(2.0) * float(error_std))
                probability = _normal_cdf(z_score)
            merged.loc[row_index, "probability_beat_expected_rank"] = probability

    merged["probability_underperform_expected_rank"] = 1.0 - merged[
        "probability_beat_expected_rank"
    ]
    merged["value_score"] = 100.0 * merged[
        "probability_beat_expected_rank"
    ]
    merged["opportunity_score"] = (
        200.0 * (merged["probability_beat_expected_rank"] - 0.5)
    ).clip(lower=0.0, upper=100.0)
    merged["risk_score"] = (
        200.0 * (0.5 - merged["probability_beat_expected_rank"])
    ).clip(lower=0.0, upper=100.0)
    merged["breakout_probability"] = merged[
        "probability_beat_expected_rank"
    ]
    merged["breakout_percentile"] = merged["value_score"]
    merged["value_gap"] = merged["success_percentile"] - merged[
        "market_percentile"
    ]
    merged["breakout_eligible"] = merged["predicted_ppg"].notna()
    prior_starter = pd.to_numeric(
        merged.get(
            "had_prior_starter_finish", pd.Series(0, index=merged.index)
        ),
        errors="coerce",
    ).fillna(0)
    merged["is_established"] = prior_starter.gt(0)
    merged["player_status"] = np.where(
        merged["is_established"],
        "Established player - value eligible",
        "Developing/rookie player - value eligible",
    )

    categories: list[str] = []
    recommendations: list[str] = []
    rationales: list[str] = []
    for row in merged.to_dict("records"):
        probability = row.get("probability_beat_expected_rank")
        aggregate_rank = row.get("aggregate_rank")
        predicted_rank = row.get("predicted_position_rank")
        market_rank = row.get("expected_position_rank")
        slot_value = row.get("draft_slot_value")
        rank_edge = row.get("position_rank_value")
        if pd.isna(probability):
            if pd.isna(aggregate_rank):
                category = "Unranked monitor"
                recommendation = "Keep on the watch list until market cost is available."
            else:
                category = "No model score"
                recommendation = "Use the aggregate board and seek player-specific context."
        elif pd.isna(aggregate_rank):
            category = "Unranked value watch"
            recommendation = "Flag as a final-round or waiver target."
        elif (
            pd.notna(rank_edge)
            and float(rank_edge) >= 1
            and float(probability) >= 0.60
            and pd.notna(slot_value)
            and float(slot_value) >= league_teams
        ):
            category = "Round-plus value"
            recommendation = "Target before consensus cost when roster construction allows."
        elif pd.notna(rank_edge) and float(rank_edge) >= 1 and float(probability) >= 0.55:
            category = "Value target"
            recommendation = "Target at consensus cost or modestly ahead of it."
        elif (
            (pd.notna(rank_edge) and abs(float(rank_edge)) < 1.0)
            or 0.45 <= float(probability) <= 0.55
        ):
            category = "Market aligned"
            recommendation = "Draft near consensus cost and use team need as the tiebreaker."
        elif float(probability) >= 0.30:
            category = "Slight reach"
            recommendation = "Prefer a small discount unless news improves the projection."
        else:
            category = "Overdraft risk"
            recommendation = "Wait past consensus cost or select a stronger value profile."
        if pd.notna(probability) and pd.notna(market_rank) and pd.notna(predicted_rank):
            rationale = (
                f"Expected {row.get('position')} rank {float(market_rank):.0f}; model rank "
                f"{float(predicted_rank):.0f}; model-based likelihood of beating the PPG level "
                f"implied by that market position "
                f"{float(probability):.0%}."
            )
            if pd.notna(slot_value):
                rationale += f" Draft-cost edge: {float(slot_value):+.0f} picks."
            if pd.notna(row.get("market_round")):
                rationale += f" Expected market round: {float(row['market_round']):.0f}."
        else:
            rationale = "A complete market/model comparison is not available."
        categories.append(category)
        recommendations.append(recommendation)
        rationales.append(rationale)

    merged["value_category"] = categories
    merged["risk_category"] = categories
    merged["risk_level"] = merged["risk_score"].map(_score_level)
    merged["opportunity_level"] = merged["opportunity_score"].map(_score_level)
    merged["recommendation"] = recommendations
    merged["rationale"] = rationales
    merged = merged.sort_values(
        ["aggregate_rank", "value_score", "player"],
        ascending=[True, False, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    internal = [column for column in merged if column.startswith("_")]
    merged = merged.drop(columns=internal)
    for column in VALUE_REPORT_COLUMNS:
        if column not in merged:
            merged[column] = pd.NA
    remaining = [column for column in merged if column not in VALUE_REPORT_COLUMNS]
    return merged[VALUE_REPORT_COLUMNS + remaining]


def build_risk_assessment(
    board: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    rank_column: str = "consensus_rank",
    probability_column: str = "breakout_probability",
    starter_cutoffs: Mapping[str, int] = DEFAULT_STARTER_CUTOFFS,
    value_gap_threshold: float = 25.0,
    high_percentile: float = 66.67,
    low_percentile: float = 33.33,
) -> pd.DataFrame:
    """Combine an aggregate board and breakout scores into report-ready rows.

    Rows are joined on normalized player name and position.  Market and model
    percentiles are calculated independently inside QB, RB, WR, and TE pools so
    that every gap, risk score, and opportunity score is position-relative.
    All ranked players
    are retained, and model-scored players missing from the board are appended
    as unranked watches.  ``prior_position_rank`` and ``has_prior_season`` are
    optional prediction columns, but including them is strongly recommended:
    they prevent an established starter's necessarily low first-breakout score
    from being mislabeled as downside risk.
    """

    if not 0 < value_gap_threshold <= 100:
        raise ValueError("value_gap_threshold must be between 0 and 100.")
    if not 0 <= low_percentile < high_percentile <= 100:
        raise ValueError("percentile thresholds must satisfy 0 <= low < high <= 100.")

    clean_board = board.drop(columns=[column for column in _ASSESSMENT_COLUMNS if column in board], errors="ignore")
    if "tier" not in clean_board or "tier_label" not in clean_board:
        clean_board = assign_ranking_tiers(clean_board, rank_column=rank_column)
    if not set(POSITION_TIER_COLUMNS).issubset(clean_board):
        clean_board = add_position_tiers(clean_board, rank_column=rank_column)
    board_ranks = _numeric_column(clean_board, rank_column, positive=True)
    if board_ranks.isna().any():
        raise ValueError(f"{rank_column} cannot be blank on the aggregate board.")
    clean_board[rank_column] = board_ranks

    if probability_column not in predictions:
        raise ValueError(f"Data is missing required column: {probability_column}")
    probabilities = _numeric_column(predictions, probability_column)
    invalid_probability = probabilities.notna() & ~probabilities.between(0, 1)
    if invalid_probability.any():
        raise ValueError(f"{probability_column} must be between 0 and 1.")

    board_with_keys = _add_identity(clean_board)
    prediction_with_keys = _add_identity(predictions)
    board_with_keys, prediction_with_keys = _assign_match_keys(
        board_with_keys, prediction_with_keys
    )

    prediction_payload = pd.DataFrame(
        {
            "_match_key": prediction_with_keys["_match_key"],
            "_prediction_player": prediction_with_keys["player"],
            "_prediction_position": prediction_with_keys.get("position", pd.Series(pd.NA, index=predictions.index)),
            "_prediction_probability": probabilities,
        }
    )
    for context_column in (
        "prior_position_rank",
        "has_prior_season",
        "had_prior_starter_finish",
        "breakout_eligible",
        "breakout_signal",
        "breakout_threshold",
        "model_identity_rows",
    ):
        if context_column in prediction_with_keys:
            prediction_payload[f"_prediction_{context_column}"] = prediction_with_keys[context_column]

    merged = board_with_keys.merge(
        prediction_payload,
        on="_match_key",
        how="outer",
        sort=False,
        validate="one_to_one",
    )
    merged["player"] = merged.get("player", pd.Series(pd.NA, index=merged.index)).combine_first(
        merged["_prediction_player"]
    )
    merged["position"] = merged.get("position", pd.Series(pd.NA, index=merged.index)).combine_first(
        merged["_prediction_position"]
    )
    for optional in ("team", "aggregate_rank", "tier", "tier_label"):
        if optional not in merged:
            merged[optional] = pd.NA

    merged["breakout_probability"] = merged["_prediction_probability"].astype(float)
    percentile_position = _position_key(merged["position"])
    merged["market_percentile"] = merged.groupby(percentile_position, dropna=False)[rank_column].transform(
        lambda values: _percentile(values, lower_is_better=True)
    )
    merged["breakout_percentile"] = merged.groupby(percentile_position, dropna=False)[
        "breakout_probability"
    ].transform(lambda values: _percentile(values, lower_is_better=False))
    merged["value_gap"] = merged["breakout_percentile"] - merged["market_percentile"]
    merged["risk_score"] = (
        merged["market_percentile"] * (100.0 - merged["breakout_percentile"]) / 100.0
    )
    merged["opportunity_score"] = (
        merged["breakout_percentile"] * (100.0 - merged["market_percentile"]) / 100.0
    )

    prior_rank = pd.to_numeric(
        merged.get("_prediction_prior_position_rank", pd.Series(np.nan, index=merged.index)),
        errors="coerce",
    )
    has_prior = _optional_boolean(
        merged.get("_prediction_has_prior_season", pd.Series(pd.NA, index=merged.index))
    )
    canonical_position = _position_key(merged["position"])
    cutoff = canonical_position.map(dict(starter_cutoffs)).astype(float)
    established = prior_rank.notna() & cutoff.notna() & prior_rank.le(cutoff)
    had_prior_starter = _optional_boolean(
        merged.get(
            "_prediction_had_prior_starter_finish",
            pd.Series(pd.NA, index=merged.index),
        )
    )
    breakout_eligible = _optional_boolean(
        merged.get(
            "_prediction_breakout_eligible", pd.Series(pd.NA, index=merged.index)
        )
    )
    established |= had_prior_starter.eq(True).fillna(False)
    established |= breakout_eligible.eq(False).fillna(False)
    merged["prior_position_rank"] = prior_rank
    merged["has_prior_season"] = has_prior
    merged["had_prior_starter_finish"] = had_prior_starter
    merged["breakout_eligible"] = breakout_eligible
    merged["breakout_signal"] = _optional_boolean(
        merged.get(
            "_prediction_breakout_signal", pd.Series(pd.NA, index=merged.index)
        )
    )
    merged["breakout_threshold"] = pd.to_numeric(
        merged.get(
            "_prediction_breakout_threshold", pd.Series(np.nan, index=merged.index)
        ),
        errors="coerce",
    )
    merged["model_identity_rows"] = pd.to_numeric(
        merged.get("_prediction_model_identity_rows", pd.Series(np.nan, index=merged.index)),
        errors="coerce",
    )
    merged["is_established"] = established.astype("boolean")
    merged["player_status"] = np.select(
        [
            established,
            has_prior.eq(False).fillna(False),
            has_prior.eq(True).fillna(False) | (prior_rank.notna() & ~established),
        ],
        ["Established starter", "Rookie/no prior season", "Returning breakout candidate"],
        default="Prior status unavailable",
    )
    merged.loc[established, ["risk_score", "opportunity_score"]] = np.nan

    categories: list[str] = []
    risk_levels: list[str] = []
    opportunity_levels: list[str] = []
    recommendations: list[str] = []
    rationales: list[str] = []

    for row in merged.to_dict("records"):
        rank = row.get(rank_column)
        probability = row.get("breakout_probability")
        market = row.get("market_percentile")
        breakout = row.get("breakout_percentile")
        gap = row.get("value_gap")
        status = str(row.get("player_status"))
        model_identity_rows = row.get("model_identity_rows")
        is_established = bool(row.get("is_established")) if pd.notna(row.get("is_established")) else False

        if is_established:
            category = "Established - breakout model secondary"
            recommendation = "Evaluate at aggregate cost; do not treat this breakout score as downside risk."
            prior = row.get("prior_position_rank")
            player_cutoff = dict(starter_cutoffs).get(
                str(row.get("position", "")).upper()
            )
            if pd.notna(prior) and player_cutoff is not None:
                rationale = (
                    f"Prior position rank {float(prior):.0f} is inside the {row.get('position')} starter "
                    f"cutoff ({player_cutoff}); this model predicts a first starter-tier finish, not failure "
                    f"by an established player."
                )
            else:
                rationale = (
                    "The historical record includes an earlier starter-tier finish; this model predicts "
                    "a first starter-tier finish, not failure by an established player."
                )
        elif pd.isna(probability):
            category = "No model score"
            recommendation = "Use the aggregate ranking and seek player-specific context."
            rationale = f"Aggregate rank {float(rank):.1f} has no matched breakout prediction."
        elif pd.isna(rank):
            if float(breakout) >= high_percentile:
                category = "Unranked breakout watch"
                recommendation = "Add to the late-round and waiver watch list."
            else:
                category = "Unranked monitor"
                recommendation = "Monitor role, health, and camp usage before drafting."
            rationale = (
                f"No aggregate rank is available; breakout probability {float(probability):.1%} "
                f"is at the {float(breakout):.0f}th position-relative model percentile."
            )
        elif float(market) >= high_percentile and float(breakout) >= high_percentile:
            category = "Premium upside"
            recommendation = "Prioritize at or near aggregate cost."
            rationale = _comparison_rationale(rank, probability, breakout, market, gap, "Both signals are strong.")
        elif float(gap) >= value_gap_threshold:
            category = "Breakout value"
            recommendation = "Target at or slightly ahead of aggregate cost."
            rationale = _comparison_rationale(
                rank, probability, breakout, market, gap, "The model signal leads the market, creating an upside value."
            )
        elif float(gap) <= -value_gap_threshold:
            if status == "Prior status unavailable":
                category = "Model disagreement - context needed"
                recommendation = "Check prior starter status before treating the disagreement as risk."
                rationale = _comparison_rationale(
                    rank,
                    probability,
                    breakout,
                    market,
                    gap,
                    "The market leads the model, but prior starter status is unavailable; this is not yet a downside forecast.",
                )
            else:
                category = "Model caution"
                recommendation = "Require a discount and verify role, health, and depth-chart context."
                rationale = _comparison_rationale(
                    rank,
                    probability,
                    breakout,
                    market,
                    gap,
                    "For this breakout-eligible profile, the market leads the model by a material amount.",
                )
        elif float(market) <= low_percentile and float(breakout) <= low_percentile:
            category = "Depth only"
            recommendation = "Use only as a late-round depth option."
            rationale = _comparison_rationale(rank, probability, breakout, market, gap, "Both signals are weak.")
        else:
            category = "Market aligned"
            recommendation = "Draft near aggregate cost and use roster construction as the tiebreaker."
            rationale = _comparison_rationale(
                rank, probability, breakout, market, gap, "The model and market are broadly aligned."
            )

        if pd.notna(model_identity_rows) and float(model_identity_rows) > 1:
            rationale += (
                f" {int(float(model_identity_rows))} model identities shared this player name and position; "
                "the highest-probability row was retained for review."
            )

        if is_established:
            risk_level = "Not applicable"
            opportunity_level = "Not applicable"
        elif category == "Model disagreement - context needed":
            risk_level = "Context needed"
            opportunity_level = _score_level(row.get("opportunity_score"))
        else:
            risk_level = _score_level(row.get("risk_score"))
            opportunity_level = (
                _score_level(float(breakout))
                if pd.isna(rank) and pd.notna(breakout)
                else _score_level(row.get("opportunity_score"))
            )

        categories.append(category)
        risk_levels.append(risk_level)
        opportunity_levels.append(opportunity_level)
        recommendations.append(recommendation)
        rationales.append(rationale)

    merged["risk_category"] = categories
    merged["risk_level"] = risk_levels
    merged["opportunity_level"] = opportunity_levels
    merged["recommendation"] = recommendations
    merged["rationale"] = rationales

    merged["_unranked_sort"] = merged[rank_column].isna()
    merged["_rank_sort"] = pd.to_numeric(merged[rank_column], errors="coerce").fillna(np.inf)
    merged["_probability_sort"] = -merged["breakout_probability"].fillna(-1)
    merged = merged.sort_values(
        ["_unranked_sort", "_rank_sort", "_probability_sort", "player"], kind="mergesort"
    ).reset_index(drop=True)

    internal = [column for column in merged if column.startswith("_")]
    merged = merged.drop(columns=internal)
    for column in RISK_REPORT_COLUMNS:
        if column not in merged:
            merged[column] = pd.NA
    remaining = [column for column in merged if column not in RISK_REPORT_COLUMNS]
    return merged[RISK_REPORT_COLUMNS + remaining]


def _comparison_rationale(
    rank: object,
    probability: object,
    breakout_percentile: object,
    market_percentile: object,
    value_gap: object,
    conclusion: str,
) -> str:
    return (
        f"Aggregate rank {float(rank):.1f}; breakout probability {float(probability):.1%}; "
        f"position-relative model percentile {float(breakout_percentile):.0f} vs market percentile "
        f"{float(market_percentile):.0f} ({float(value_gap):+.0f} points). {conclusion}"
    )


__all__ = [
    "DEFAULT_STARTER_CUTOFFS",
    "POSITION_TIER_COLUMNS",
    "RISK_REPORT_COLUMNS",
    "VALUE_REPORT_COLUMNS",
    "TIER_COLUMNS",
    "add_position_tiers",
    "assign_ranking_tiers",
    "build_risk_assessment",
    "build_value_assessment",
]
