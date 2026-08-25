from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import requests

from fantasy_draft.sources import (
    FANTASYPROS_ADP,
    FANTASYPROS_RANKINGS,
    FFC_ADP,
    GNG_RANKINGS,
    MFL_ADP,
    SLEEPER_RANKINGS,
    SOURCE_REGISTRY,
    SourceClient,
    SourceFetchError,
    fetch_fantasypros_adp,
    fetch_fantasypros_rankings,
    fetch_ffc_adp,
    fetch_gng_rankings,
    fetch_mfl_adp,
    fetch_sleeper_rankings,
    get_source_specs,
    tables_from_url,
)


class FakeResponse:
    def __init__(
        self,
        body: bytes | str | dict[str, Any],
        *,
        url: str,
        status: int = 200,
        content_type: str = "application/json",
        headers: dict[str, str] | None = None,
    ) -> None:
        if isinstance(body, dict):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode()
        self.body = body
        self.url = url
        self.status_code = status
        self.headers = {"Content-Type": content_type, **(headers or {})}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self  # type: ignore[assignment]
            raise error

    def iter_content(self, chunk_size: int = 65536):
        for start in range(0, len(self.body), chunk_size):
            yield self.body[start : start + chunk_size]


class FakeSession:
    def __init__(self, *responses: FakeResponse | Exception) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((url, kwargs))
        if not self.responses:
            raise AssertionError("Unexpected network call")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def ffc_payload() -> dict[str, Any]:
    return {
        "status": "Success",
        "players": [
            {
                "player_id": 101,
                "name": "Example Runner",
                "position": "RB",
                "team": "BUF",
                "adp": 12.4,
                "times_drafted": 300,
                "high": 3,
                "low": 24,
                "stdev": 4.2,
            },
            {"player_id": 202, "name": "Example Kicker", "position": "PK", "team": "BUF", "adp": 180},
        ],
    }


def test_registry_has_unique_attributed_sources():
    specs = get_source_specs()
    assert {spec.source_id for spec in specs} == set(SOURCE_REGISTRY)
    assert len(specs) == len({spec.source_id for spec in specs})
    assert all(spec.attribution_url.startswith("https://") for spec in specs)
    assert all(spec.attribution_text for spec in specs)
    assert "attribution and a link" in GNG_RANKINGS.attribution_text
    assert "CC BY" not in GNG_RANKINGS.attribution_text
    assert FANTASYPROS_RANKINGS.requires_api_key
    assert not FFC_ADP.requires_api_key


def test_ffc_adapter_maps_adp_and_filters_non_skill_positions(tmp_path: Path):
    url = "https://fantasyfootballcalculator.com/api/v1/adp/ppr?teams=12&year=2026&position=all"
    session = FakeSession(FakeResponse(ffc_payload(), url=url))
    client = SourceClient(tmp_path, session=session)  # type: ignore[arg-type]

    result = fetch_ffc_adp("ppr", 12, 2026, client=client)

    assert result.spec is FFC_ADP
    assert result.frame["player"].tolist() == ["Example Runner"]
    assert result.frame.loc[0, "rank"] == 12.4
    assert result.frame.loc[0, "source_player_id"] == 101
    assert result.frame.loc[0, "source_rank_std"] == 4.2
    assert result.frame.loc[0, "metric_type"] == "adp"
    assert result.frame.loc[0, "scoring"] == "ppr"
    assert "teams=12" in session.calls[0][0]


def test_ffc_accepts_provider_json_mislabeled_as_html(tmp_path: Path):
    url = "https://fantasyfootballcalculator.com/api/v1/adp/ppr?teams=12&year=2026&position=all"
    session = FakeSession(FakeResponse(ffc_payload(), url=url, content_type="text/html"))
    client = SourceClient(tmp_path, session=session)  # type: ignore[arg-type]

    result = fetch_ffc_adp("ppr", 12, 2026, client=client)

    assert result.frame.loc[0, "player"] == "Example Runner"


def test_disk_cache_uses_ttl_then_falls_back_to_stale_data(tmp_path: Path):
    clock = [datetime(2026, 8, 25, 12, tzinfo=timezone.utc)]
    url = "https://fantasyfootballcalculator.com/api/v1/adp/ppr?teams=12&year=2026&position=all"
    first_session = FakeSession(FakeResponse(ffc_payload(), url=url))
    first_client = SourceClient(tmp_path, session=first_session, now=lambda: clock[0])  # type: ignore[arg-type]
    initial = fetch_ffc_adp(year=2026, client=first_client)

    cached_session = FakeSession(requests.ConnectionError("offline"))
    cached_client = SourceClient(tmp_path, session=cached_session, now=lambda: clock[0])  # type: ignore[arg-type]
    cached = fetch_ffc_adp(year=2026, client=cached_client)
    assert cached.from_cache and not cached.stale
    assert not cached_session.calls

    clock[0] += timedelta(hours=25)
    stale = fetch_ffc_adp(year=2026, client=cached_client)
    assert stale.from_cache and stale.stale
    assert stale.fetched_at == initial.fetched_at
    assert len(cached_session.calls) == 1


def test_client_rejects_wrong_content_type_and_large_response(tmp_path: Path):
    wrong_type = FakeSession(
        FakeResponse("<html></html>", url=GNG_RANKINGS.base_url, content_type="text/html")
    )
    client = SourceClient(tmp_path / "wrong", session=wrong_type)  # type: ignore[arg-type]
    with pytest.raises(SourceFetchError, match="content type"):
        fetch_gng_rankings(client=client)

    too_large = FakeSession(
        FakeResponse(
            {"players": []},
            url=GNG_RANKINGS.base_url,
            headers={"Content-Length": "1000"},
        )
    )
    client = SourceClient(tmp_path / "large", session=too_large, max_response_bytes=100)  # type: ignore[arg-type]
    with pytest.raises(SourceFetchError, match="larger"):
        fetch_gng_rankings(client=client)


def test_gng_adapter_preserves_useful_fields_and_provenance(tmp_path: Path):
    payload = {
        "source": "The GNG, Pigskin rankings",
        "profile": "half_ppr",
        "board": "overall",
        "generated_at": "2026-08-19T11:37:39Z",
        "board_version": "example-v1",
        "players": [
            {
                "rank": 1,
                "position_rank": 1,
                "player": "Example Receiver",
                "position": "WR",
                "team": "DET",
                "tier": "elite",
                "score": 99.0,
                "projected_ppg": 21.5,
                "rank_delta": 2,
                "verdict": "Example explanation.",
            }
        ],
    }
    url = "https://www.thegng.us/api/rankings.json?profile=half_ppr&pos=overall&limit=150"
    session = FakeSession(FakeResponse(payload, url=url))
    client = SourceClient(tmp_path, session=session)  # type: ignore[arg-type]

    result = fetch_gng_rankings("half-ppr", client=client)

    row = result.frame.iloc[0]
    assert row["player"] == "Example Receiver"
    assert row["score"] == 99.0
    assert row["projected_ppg"] == 21.5
    assert row["board_version"] == "example-v1"
    assert row["scoring"] == "half_ppr"
    assert result.source_url == url


def test_fantasypros_adapter_uses_header_and_never_caches_key(tmp_path: Path):
    payload = {
        "count": 517,
        "public_api_limited": True,
        "tier": "free",
        "players": [
            {
                "player_id": 77,
                "player_name": "Example Tight End",
                "player_team_id": "ARI",
                "player_position_id": "TE",
                "rank_ecr": 28,
                "rank_min": 20,
                "rank_max": 40,
                "rank_std": 4.5,
                "tier": 3,
            }
        ]
    }
    url = (
        "https://api.fantasypros.com/public/v2/json/nfl/2026/consensus-rankings"
        "?position=ALL&type=DRAFT&scoring=HALF"
    )
    session = FakeSession(FakeResponse(payload, url=url))
    client = SourceClient(tmp_path, session=session)  # type: ignore[arg-type]

    result = fetch_fantasypros_rankings("super-secret", 2026, client=client)

    assert result.frame.loc[0, "player"] == "Example Tight End"
    assert result.frame.loc[0, "rank"] == 28
    assert bool(result.frame.loc[0, "provider_limited"])
    assert result.frame.loc[0, "provider_tier"] == "free"
    assert result.frame.loc[0, "provider_total_players"] == 517
    assert session.calls[0][1]["headers"]["x-api-key"] == "super-secret"
    assert "super-secret" not in session.calls[0][0]
    cache_text = "".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("*.json"))
    assert "super-secret" not in cache_text


def test_fantasypros_adapter_coalesces_overlapping_schema_versions(tmp_path: Path):
    payload = {
        "players": [
            {
                "player_id": 88,
                "player_name": "Versioned Player",
                "player_team_id": None,
                "team_id": "NYJ",
                "player_position_id": None,
                "position_id": "WR",
                "rank_ecr": 44,
            }
        ]
    }
    url = (
        "https://api.fantasypros.com/public/v2/json/nfl/2026/consensus-rankings"
        "?position=ALL&type=DRAFT&scoring=HALF"
    )
    client = SourceClient(tmp_path, session=FakeSession(FakeResponse(payload, url=url)))  # type: ignore[arg-type]

    row = fetch_fantasypros_rankings("key", 2026, client=client).frame.iloc[0]

    assert row["team"] == "NYJ"
    assert row["position"] == "WR"


def test_fantasypros_adp_is_a_distinct_aggregate_source(tmp_path: Path):
    payload = {
        "players": [
            {
                "player_id": 99,
                "player_name": "Market Player",
                "player_team_id": "KC",
                "player_position_id": "WR",
                "rank_ecr": 18,
            }
        ]
    }
    url = (
        "https://api.fantasypros.com/public/v2/json/nfl/2026/consensus-rankings"
        "?position=ALL&type=ADP&scoring=PPR"
    )
    client = SourceClient(tmp_path, session=FakeSession(FakeResponse(payload, url=url)))  # type: ignore[arg-type]

    result = fetch_fantasypros_adp("key", 2026, "PPR", client=client)

    assert result.spec is FANTASYPROS_ADP
    assert result.frame.loc[0, "source"] == FANTASYPROS_ADP.label
    assert result.frame.loc[0, "metric_type"] == "adp"


def test_mfl_adp_joins_public_player_directory(tmp_path: Path):
    adp_payload = {
        "adp": {
            "player": [
                {
                    "id": "1234",
                    "averagePick": "14.25",
                    "rank": "12",
                    "minPick": "4",
                    "maxPick": "29",
                    "draftsSelectedIn": "77",
                }
            ]
        }
    }
    players_payload = {
        "players": {
            "player": [
                {"id": "1234", "name": "Runner, Example", "team": "BUF", "position": "RB"}
            ]
        }
    }
    url = "https://api.myfantasyleague.com/2026/export"
    session = FakeSession(
        FakeResponse(adp_payload, url=url),
        FakeResponse(players_payload, url=url),
    )
    client = SourceClient(tmp_path, session=session)  # type: ignore[arg-type]

    result = fetch_mfl_adp("ppr", 12, 2026, client=client)

    assert result.spec is MFL_ADP
    assert result.frame.loc[0, "player"] == "Example Runner"
    assert result.frame.loc[0, "rank"] == pytest.approx(14.25)
    assert result.frame.loc[0, "position"] == "RB"
    assert result.frame.loc[0, "best_rank"] == "4"
    assert len(session.calls) == 2


def test_sleeper_rank_uses_filtered_documented_player_calls(tmp_path: Path):
    responses = []
    for index, position in enumerate(("QB", "RB", "WR", "TE"), start=1):
        payload = {
            str(index): {
                "full_name": f"Example {position}",
                "team": "ARI",
                "position": position,
                "search_rank": index,
                "active": True,
            }
        }
        responses.append(FakeResponse(payload, url=f"{SLEEPER_RANKINGS.base_url}?position={position}&active=true"))
    session = FakeSession(*responses)
    client = SourceClient(tmp_path, session=session)  # type: ignore[arg-type]

    result = fetch_sleeper_rankings(client=client)

    assert result.spec is SLEEPER_RANKINGS
    assert result.frame["position"].tolist() == ["QB", "RB", "WR", "TE"]
    assert result.frame["rank"].tolist() == [1, 2, 3, 4]
    assert result.frame["metric_type"].eq("platform_rank").all()
    assert len(session.calls) == 4
    assert all("position=" in call[0] for call in session.calls)


def test_tables_from_url_deduplicates_and_blocks_unsafe_urls(tmp_path: Path):
    html = """
    <html><body>
      <table><tr><th>Player</th><th>Rank</th></tr><tr><td>A One</td><td>1</td></tr></table>
      <table><tr><th>Player</th><th>Rank</th></tr><tr><td>A One</td><td>1</td></tr></table>
    </body></html>
    """
    url = "https://example.com/rankings"
    session = FakeSession(FakeResponse(html, url=url, content_type="text/html; charset=utf-8"))
    client = SourceClient(tmp_path, session=session)  # type: ignore[arg-type]
    tables = tables_from_url(url, client=client)
    assert len(tables) == 1
    assert tables[0].loc[0, "Player"] == "A One"

    with pytest.raises(SourceFetchError, match="HTTPS"):
        tables_from_url("http://example.com/rankings", client=client)
    with pytest.raises(SourceFetchError, match="Private"):
        tables_from_url("https://127.0.0.1/rankings", client=client)


def test_redirect_cannot_escape_source_host_or_reach_private_ip(tmp_path: Path):
    redirect = FakeResponse(
        b"",
        url=GNG_RANKINGS.base_url,
        status=302,
        headers={"Location": "https://127.0.0.1/private"},
    )
    session = FakeSession(redirect)
    client = SourceClient(tmp_path, session=session)  # type: ignore[arg-type]
    with pytest.raises(SourceFetchError, match="Private"):
        fetch_gng_rankings(client=client)
    assert len(session.calls) == 1


def test_default_client_configures_retries(tmp_path: Path):
    client = SourceClient(tmp_path)
    retries = client.session.get_adapter("https://").max_retries
    assert retries.total == 3
    assert 429 in retries.status_forcelist
    assert retries.respect_retry_after_header
