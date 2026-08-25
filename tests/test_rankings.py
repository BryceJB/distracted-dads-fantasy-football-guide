import numpy as np
import pandas as pd

from fantasy_draft.rankings import (
    aggregate_rankings,
    attach_adp_consensus,
    clean_player_name,
    normalize_rankings,
)


def test_clean_player_name_handles_suffix_and_punctuation():
    assert clean_player_name("Marvin Harrison Jr.") == "marvin harrison"


def test_clean_player_name_applies_only_audited_full_name_aliases():
    assert clean_player_name("Kenneth Gainwell") == "kenny gainwell"


def test_normalize_and_aggregate():
    first = normalize_rankings(pd.DataFrame({"Player": ["A One"], "Rank": [1], "Pos": ["WR1"]}), "A")
    second = normalize_rankings(pd.DataFrame({"name": ["A One"], "overall": [3], "position": ["WR"]}), "B")
    result = aggregate_rankings([first, second])
    assert result.loc[0, "consensus_rank"] == 2
    assert result.loc[0, "sources"] == 2


def test_attach_adp_consensus_keeps_draft_cost_separate_from_rankings():
    rankings = normalize_rankings(
        pd.DataFrame(
            {
                "player": ["Player A", "Player B"],
                "rank": [1, 2],
                "position": ["WR", "WR"],
            }
        ),
        "Expert rankings",
    )
    adp = normalize_rankings(
        pd.DataFrame(
            {
                "player": ["Player A", "Player B"],
                "rank": [9, 20],
                "position": ["WR", "WR"],
            }
        ),
        "Draft ADP",
    )

    result = attach_adp_consensus(aggregate_rankings([rankings, adp]), [adp])

    assert result.set_index("player").loc["Player A", "adp"] == 9
    assert result.set_index("player").loc["Player B", "adp_sources"] == 1


def test_column_alias_precedence_is_deterministic():
    frame = pd.DataFrame(
        {
            "player": ["Preferred Player"],
            "name": ["Wrong Player"],
            "rank": [4],
            "ecr": [99],
        }
    )

    result = normalize_rankings(frame, "A")

    assert result.loc[0, "player"] == "Preferred Player"
    assert result.loc[0, "rank"] == 4


def test_normalize_rejects_nonpositive_and_nonfinite_ranks():
    frame = pd.DataFrame(
        {
            "player": ["Valid", "Zero", "Negative", "Missing", "Infinity", "Bad"],
            "rank": [1, 0, -1, np.nan, np.inf, "not-a-rank"],
        }
    )

    result = normalize_rankings(frame, "A")

    assert result["player"].tolist() == ["Valid"]


def test_normalize_canonicalizes_common_team_and_position_codes():
    frame = pd.DataFrame(
        {
            "player": ["Jaguar", "Commander", "Ram", "Raider", "Defense", "Kicker"],
            "rank": [1, 2, 3, 4, 5, 6],
            "team": ["JAC", "WSH", "LA", "OAK", "SF", "NE"],
            "position": ["WR1", "RB", "QB", "TE", "DEF", "PK"],
        }
    )

    result = normalize_rankings(frame, "A")

    assert result["team"].tolist() == ["JAX", "WAS", "LAR", "LV", "SF", "NE"]
    assert result["position"].tolist() == ["WR", "RB", "QB", "TE", "DST", "K"]


def test_duplicate_player_rows_from_one_source_count_once():
    first = normalize_rankings(
        pd.DataFrame(
            {
                "player": ["A One", "A One"],
                "rank": [1, 100],
                "position": ["WR", "WR"],
            }
        ),
        "A",
    )
    second = normalize_rankings(
        pd.DataFrame({"player": ["A One"], "rank": [3], "position": ["WR"]}), "B"
    )
    repeated_source = normalize_rankings(
        pd.DataFrame({"player": ["A One"], "rank": [50], "position": ["WR"]}), "A"
    )

    result = aggregate_rankings([first, repeated_source, second])

    assert len(first) == 1
    assert result.loc[0, "consensus_rank"] == 2
    assert result.loc[0, "sources"] == 2


def test_same_normalized_name_at_different_positions_does_not_merge():
    first = normalize_rankings(
        pd.DataFrame(
            {
                "player": ["Alex Smith", "Alex Smith"],
                "rank": [10, 20],
                "position": ["WR", "RB"],
            }
        ),
        "A",
    )
    second = normalize_rankings(
        pd.DataFrame(
            {
                "player": ["Alex Smith", "Alex Smith"],
                "rank": [12, 22],
                "position": ["WR", "RB"],
            }
        ),
        "B",
    )

    result = aggregate_rankings([first, second]).set_index("position")

    assert len(result) == 2
    assert result.loc["WR", "consensus_rank"] == 11
    assert result.loc["RB", "consensus_rank"] == 21
    assert result["sources"].tolist() == [2, 2]


def test_missing_position_joins_when_known_positions_agree():
    first = normalize_rankings(
        pd.DataFrame({"player": ["A One"], "rank": [1], "position": ["WR"]}), "A"
    )
    second = normalize_rankings(pd.DataFrame({"player": ["A One"], "rank": [3]}), "B")

    result = aggregate_rankings([first, second])

    assert len(result) == 1
    assert result.loc[0, "position"] == "WR"
    assert result.loc[0, "consensus_rank"] == 2


def test_zero_weight_excludes_source_from_all_aggregates():
    first = normalize_rankings(pd.DataFrame({"player": ["A One"], "rank": [1]}), "A")
    second = normalize_rankings(pd.DataFrame({"player": ["A One"], "rank": [101]}), "B")

    result = aggregate_rankings([first, second], {"A": 1, "B": 0})

    assert result.loc[0, "consensus_rank"] == 1
    assert result.loc[0, "mean_rank"] == 1
    assert result.loc[0, "sources"] == 1


def test_all_zero_weights_return_empty_backward_compatible_output():
    frame = normalize_rankings(pd.DataFrame({"player": ["A One"], "rank": [1]}), "A")

    result = aggregate_rankings([frame], {"A": 0})

    assert result.empty
    assert list(result.columns) == [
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
