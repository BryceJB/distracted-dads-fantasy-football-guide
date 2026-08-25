from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

import numpy as np
import pandas as pd
from rapidfuzz.fuzz import ratio


COLUMN_ALIASES = {
    # Tuples make precedence deterministic when a source supplies more than one
    # recognizable column (for example, both ``rank`` and ``ecr``).
    "player": ("player", "player_name", "player name", "name"),
    "team": ("team", "nfl_team", "tm"),
    "position": ("position", "player_position", "pos"),
    "rank": ("rank", "overall_rank", "overall", "rk", "ecr"),
    "tier": ("tier", "tiers"),
}


TEAM_ALIASES = {
    "ARZ": "ARI",
    "BLT": "BAL",
    "CLV": "CLE",
    "GNB": "GB",
    "HST": "HOU",
    "JAC": "JAX",
    "KAN": "KC",
    "LA": "LAR",
    "LVR": "LV",
    "NEP": "NE",
    "NOR": "NO",
    "OAK": "LV",
    "SD": "LAC",
    "SDG": "LAC",
    "SFO": "SF",
    "STL": "LAR",
    "TAM": "TB",
    "WFT": "WAS",
    "WSH": "WAS",
    "WSN": "WAS",
}

# Small, reviewable full-name aliases.  These are never inferred fuzzily.
PLAYER_NAME_ALIASES = {
    "kenneth gainwell": "kenny gainwell",
}


AGGREGATE_COLUMNS = [
    "aggregate_rank",
    "player_key",
    "player",
    "team",
    "position",
    "consensus_rank",
    "mean_rank",
    "median_rank",
    "rank_std",
    "best_rank",
    "worst_rank",
    "sources",
]

ADP_COLUMNS = ["adp", "adp_std", "adp_sources"]


def clean_player_name(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    # Initials and apostrophized given names vary across feeds (DJ vs D.J.,
    # Devon vs De'Von). Removing those marks before tokenization keeps the
    # normalized identity stable without introducing fuzzy auto-merges.
    text = text.replace("'", "").replace(".", "")
    text = re.sub(r"\b(jr|sr|ii|iii|iv)\.?\b", "", text, flags=re.I)
    normalized = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return PLAYER_NAME_ALIASES.get(normalized, normalized)


def _find_column(columns: Iterable[object], canonical: str) -> object | None:
    lookup = {str(col).strip().lower(): col for col in columns}
    for alias in COLUMN_ALIASES[canonical]:
        if alias in lookup:
            return lookup[alias]
    return None


def _canonicalize_teams(values: pd.Series) -> pd.Series:
    teams = values.astype("string").str.upper().str.strip()
    teams = teams.replace(TEAM_ALIASES)
    return teams.mask(teams.eq(""))


def _canonicalize_positions(values: pd.Series) -> pd.Series:
    positions = values.astype("string").str.upper().str.strip()
    positions = positions.str.extract(
        r"(?:^|[^A-Z])(D/ST|DST|DEF|QB|RB|WR|TE|PK|K)(?=$|[^A-Z])",
        expand=False,
    )
    return positions.replace({"D/ST": "DST", "DEF": "DST", "PK": "K"}).astype("string")


def _empty_aggregate() -> pd.DataFrame:
    return pd.DataFrame(columns=AGGREGATE_COLUMNS)


def normalize_rankings(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Convert a source ranking table to the app's canonical schema."""
    player_col = _find_column(frame.columns, "player")
    rank_col = _find_column(frame.columns, "rank")
    if player_col is None or rank_col is None:
        raise ValueError("Ranking data needs recognizable player and rank columns.")

    result = pd.DataFrame(
        {
            "player": frame[player_col].astype(str).str.strip(),
            "rank": pd.to_numeric(frame[rank_col], errors="coerce"),
        }
    )
    for canonical in ("team", "position", "tier"):
        column = _find_column(frame.columns, canonical)
        result[canonical] = frame[column] if column is not None else pd.NA

    result["player_key"] = result["player"].map(clean_player_name)
    result["team"] = _canonicalize_teams(result["team"])
    result["position"] = _canonicalize_positions(result["position"])
    result["source"] = source.strip() or "Unknown"
    valid_rank = result["rank"].notna() & np.isfinite(result["rank"]) & result["rank"].gt(0)
    result = result[valid_rank & result["player_key"].ne("")]
    result = result.drop_duplicates(["source", "player_key", "position"], keep="first")
    return result[["player_key", "player", "team", "position", "rank", "tier", "source"]]


def suggest_name_matches(frame: pd.DataFrame, threshold: int = 88) -> pd.DataFrame:
    """Flag likely aliases without silently merging distinct NFL players."""
    players = frame[["player_key", "player", "team", "position"]].drop_duplicates(
        ["player_key", "position"]
    )
    rows = players.to_dict("records")
    suggestions: list[dict[str, object]] = []
    for index, left in enumerate(rows):
        for right in rows[index + 1 :]:
            if left["player_key"] == right["player_key"]:
                continue
            same_context = (
                pd.notna(left["position"])
                and left["position"] == right["position"]
                and (pd.isna(left["team"]) or pd.isna(right["team"]) or left["team"] == right["team"])
            )
            score = ratio(str(left["player_key"]), str(right["player_key"]))
            if same_context and score >= threshold:
                suggestions.append({"player_a": left["player"], "player_b": right["player"], "score": score})
    return pd.DataFrame(suggestions)


def aggregate_rankings(
    frames: list[pd.DataFrame], source_weights: dict[str, float] | None = None
) -> pd.DataFrame:
    if not frames:
        return _empty_aggregate()
    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        return _empty_aggregate()

    source_weights = {} if source_weights is None else source_weights
    combined["weight"] = pd.to_numeric(
        combined["source"].map(lambda name: source_weights.get(name, 1.0)), errors="coerce"
    )
    valid_weight = (
        combined["weight"].notna()
        & np.isfinite(combined["weight"])
        & combined["weight"].gt(0)
    )
    combined = combined[valid_weight].copy()
    if combined.empty:
        return _empty_aggregate()

    combined["rank"] = pd.to_numeric(combined["rank"], errors="coerce")
    valid_rank = combined["rank"].notna() & np.isfinite(combined["rank"]) & combined["rank"].gt(0)
    combined = combined[valid_rank].copy()
    if combined.empty:
        return _empty_aggregate()

    combined["team"] = _canonicalize_teams(combined["team"])
    combined["position"] = _canonicalize_positions(combined["position"])

    # Exact normalized names remain the primary identity. Position disambiguates
    # the rare case where two feeds contain different players with the same name.
    # A missing position can still join a name when all known rows agree on one.
    known_positions = (
        combined.dropna(subset=["position"])
        .groupby("player_key", sort=False)["position"]
        .agg(lambda values: tuple(pd.unique(values)))
        .to_dict()
    )

    def identity_position(row: pd.Series) -> str:
        if pd.notna(row["position"]):
            return str(row["position"])
        candidates = known_positions.get(row["player_key"], ())
        return str(candidates[0]) if len(candidates) == 1 else ""

    combined["_identity_position"] = combined.apply(identity_position, axis=1)
    combined["_identity_key"] = (
        combined["player_key"].astype(str) + "\x1f" + combined["_identity_position"]
    )
    combined = combined.drop_duplicates(["source", "_identity_key"], keep="first")
    combined["weighted_rank"] = combined["rank"] * combined["weight"]

    def summarize(group: pd.DataFrame) -> pd.Series:
        total_weight = group["weight"].sum()
        consensus = group["weighted_rank"].sum() / total_weight
        return pd.Series(
            {
                "player_key": group["player_key"].iloc[0],
                "player": group["player"].mode().iloc[0],
                "team": group["team"].dropna().mode().iloc[0] if group["team"].notna().any() else pd.NA,
                "position": group["position"].dropna().mode().iloc[0]
                if group["position"].notna().any()
                else pd.NA,
                "consensus_rank": consensus,
                "mean_rank": group["rank"].mean(),
                "median_rank": group["rank"].median(),
                "rank_std": group["rank"].std(ddof=0),
                "best_rank": group["rank"].min(),
                "worst_rank": group["rank"].max(),
                "sources": group["source"].nunique(),
            }
        )

    result = (
        combined.groupby("_identity_key", sort=False)
        .apply(summarize, include_groups=False)
        .reset_index(drop=True)
    )
    result = result.sort_values(["consensus_rank", "rank_std"], na_position="last").reset_index(drop=True)
    result.insert(0, "aggregate_rank", np.arange(1, len(result) + 1))
    return result[AGGREGATE_COLUMNS]


def attach_adp_consensus(
    board: pd.DataFrame,
    adp_frames: list[pd.DataFrame],
    source_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Attach a distinct ADP consensus without changing the ranking aggregate.

    ``aggregate_rankings`` intentionally treats rankings and ADP as comparable
    market signals.  Draft-value analysis also needs to preserve actual draft
    cost, so callers can pass only their normalized ADP frames here.  Players
    absent from the ADP feeds remain on the board with null ADP fields.
    """

    result = board.copy()
    result = result.drop(columns=ADP_COLUMNS, errors="ignore")
    if not adp_frames:
        for column in ADP_COLUMNS:
            result[column] = pd.NA
        return result

    adp_board = aggregate_rankings(adp_frames, source_weights)
    if adp_board.empty:
        for column in ADP_COLUMNS:
            result[column] = pd.NA
        return result

    payload = adp_board[
        ["player_key", "position", "consensus_rank", "rank_std", "sources"]
    ].rename(
        columns={
            "consensus_rank": "adp",
            "rank_std": "adp_std",
            "sources": "adp_sources",
        }
    )
    return result.merge(
        payload,
        on=["player_key", "position"],
        how="left",
        validate="one_to_one",
    )


__all__ = [
    "ADP_COLUMNS",
    "AGGREGATE_COLUMNS",
    "PLAYER_NAME_ALIASES",
    "TEAM_ALIASES",
    "aggregate_rankings",
    "attach_adp_consensus",
    "clean_player_name",
    "normalize_rankings",
    "suggest_name_matches",
]
