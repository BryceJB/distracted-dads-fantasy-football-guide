from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence
from urllib.parse import urljoin, urlsplit, urlunsplit

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


USER_AGENT = "DistractedDadsFantasyFootballGuide/1.0 (personal research tool; contact: local-user)"
DEFAULT_TIMEOUT = (3.05, 20.0)
DEFAULT_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
REDIRECT_STATUSES = {301, 302, 303, 307, 308}


class SourceError(RuntimeError):
    """Base exception for source configuration, transport, and schema errors."""


class SourceFetchError(SourceError):
    """Raised when a remote source cannot be downloaded safely."""


class SourceDataError(SourceError):
    """Raised when a source response does not match its documented schema."""


@dataclass(frozen=True)
class SourceSpec:
    """Stable metadata and fetch policy for one external source."""

    source_id: str
    label: str
    kind: Literal["rankings", "adp", "html"]
    base_url: str
    attribution_url: str
    attribution_text: str
    ttl: timedelta
    allowed_hosts: tuple[str, ...]
    requires_api_key: bool = False
    json_content_types: tuple[str, ...] = ("application/json", "text/json")

    @property
    def id(self) -> str:
        """Short alias that is convenient in UI code."""
        return self.source_id


@dataclass
class SourceResult:
    """Canonical data plus freshness and provenance for a completed fetch."""

    spec: SourceSpec
    frame: pd.DataFrame
    fetched_at: datetime
    source_url: str
    from_cache: bool = False
    stale: bool = False

    @property
    def data(self) -> pd.DataFrame:
        """Compatibility alias for callers that prefer ``result.data``."""
        return self.frame


FFC_ADP = SourceSpec(
    source_id="ffc_adp",
    label="Fantasy Football Calculator ADP",
    kind="adp",
    base_url="https://fantasyfootballcalculator.com/api/v1/adp",
    attribution_url="https://fantasyfootballcalculator.com/adp",
    attribution_text="ADP data provided by Fantasy Football Calculator.",
    ttl=timedelta(hours=24),
    allowed_hosts=("fantasyfootballcalculator.com",),
    # This documented JSON endpoint currently labels its JSON payload as HTML.
    json_content_types=("application/json", "text/json", "text/html"),
)

GNG_RANKINGS = SourceSpec(
    source_id="gng_rankings",
    label="The GNG Pigskin Rankings",
    kind="rankings",
    base_url="https://www.thegng.us/api/rankings.json",
    attribution_url="https://www.thegng.us/ranks",
    attribution_text="Rankings by The GNG Pigskin; free to use with attribution and a link.",
    ttl=timedelta(hours=24),
    allowed_hosts=("www.thegng.us", "thegng.us"),
)

FANTASYPROS_RANKINGS = SourceSpec(
    source_id="fantasypros_rankings",
    label="FantasyPros Expert Consensus Rankings",
    kind="rankings",
    base_url="https://api.fantasypros.com/public/v2/json/nfl",
    attribution_url="https://www.fantasypros.com/nfl/rankings/consensus-cheatsheets.php",
    attribution_text="Expert Consensus Rankings provided by FantasyPros.",
    ttl=timedelta(hours=6),
    allowed_hosts=("api.fantasypros.com",),
    requires_api_key=True,
)

FANTASYPROS_ADP = SourceSpec(
    source_id="fantasypros_adp",
    label="FantasyPros Average Draft Position",
    kind="adp",
    base_url="https://api.fantasypros.com/public/v2/json/nfl",
    attribution_url="https://www.fantasypros.com/nfl/adp/overall.php",
    attribution_text="Average draft position provided by FantasyPros.",
    ttl=timedelta(hours=6),
    allowed_hosts=("api.fantasypros.com",),
    requires_api_key=True,
)

MFL_ADP = SourceSpec(
    source_id="mfl_adp",
    label="MyFantasyLeague ADP",
    kind="adp",
    base_url="https://api.myfantasyleague.com",
    attribution_url="https://www.myfantasyleague.com/",
    attribution_text="Public draft ADP provided by MyFantasyLeague.",
    ttl=timedelta(hours=24),
    allowed_hosts=("api.myfantasyleague.com",),
)

SLEEPER_RANKINGS = SourceSpec(
    source_id="sleeper_rankings",
    label="Sleeper Player Rank (experimental)",
    kind="rankings",
    base_url="https://api.sleeper.app/v1/players/nfl",
    attribution_url="https://docs.sleeper.com/",
    attribution_text="Player search-rank data provided by Sleeper's documented public API.",
    ttl=timedelta(hours=24),
    allowed_hosts=("api.sleeper.app",),
)

SOURCE_REGISTRY: dict[str, SourceSpec] = {
    spec.source_id: spec
    for spec in (
        FFC_ADP,
        GNG_RANKINGS,
        FANTASYPROS_RANKINGS,
        FANTASYPROS_ADP,
        MFL_ADP,
        SLEEPER_RANKINGS,
    )
}


@dataclass(frozen=True)
class _CachedJson:
    payload: Any
    fetched_at: datetime
    source_url: str


@dataclass(frozen=True)
class _JsonResponse:
    payload: Any
    fetched_at: datetime
    source_url: str
    from_cache: bool
    stale: bool


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _redacted_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _validate_https_url(url: str, allowed_hosts: Sequence[str] | None = None) -> None:
    """Reject obvious SSRF targets and enforce a source host allowlist when supplied."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise SourceFetchError("The source URL has an invalid host or port.") from exc

    if parts.scheme.lower() != "https":
        raise SourceFetchError("Only HTTPS source URLs are allowed.")
    if not parts.hostname or parts.username or parts.password:
        raise SourceFetchError("The source URL must have a public host and no embedded credentials.")
    if port not in (None, 443):
        raise SourceFetchError("Only the standard HTTPS port is allowed for source URLs.")

    host = parts.hostname.rstrip(".").lower()
    blocked_names = {"localhost", "localhost.localdomain"}
    if host in blocked_names or host.endswith((".localhost", ".local", ".internal")) or "." not in host:
        raise SourceFetchError("Local and internal hosts are not allowed as sources.")

    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        address = None
    if address is not None and not address.is_global:
        raise SourceFetchError("Private, loopback, and reserved IP addresses are not allowed as sources.")

    if allowed_hosts:
        normalized = {item.rstrip(".").lower() for item in allowed_hosts}
        if host not in normalized:
            raise SourceFetchError(f"Host {host!r} is not allowed for this source.")


def _content_type_matches(actual: str, expected: Sequence[str]) -> bool:
    media_type = actual.split(";", 1)[0].strip().lower()
    expected_types = {item.lower() for item in expected}
    if media_type in expected_types:
        return True
    return media_type.endswith("+json") and "application/json" in expected_types


def _build_session() -> requests.Session:
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=8)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    session.mount("https://", adapter)
    return session


class SourceClient:
    """Safe GET-only HTTP client with a small persistent JSON cache."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        session: requests.Session | None = None,
        timeout: tuple[float, float] = DEFAULT_TIMEOUT,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        now: Callable[[], datetime] = _utc_now,
    ) -> None:
        project_root = Path(__file__).resolve().parents[1]
        configured_cache = os.environ.get("FANTASY_DRAFT_CACHE_DIR")
        self.cache_dir = Path(cache_dir or configured_cache or project_root / "data" / "cache" / "http")
        self.session = session or _build_session()
        self.timeout = timeout
        self.max_response_bytes = int(max_response_bytes)
        self._now = now
        if self.max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive.")

    def fetch_json(
        self,
        spec: SourceSpec,
        url: str,
        *,
        params: Mapping[str, object] | None = None,
        headers: Mapping[str, str] | None = None,
        force_refresh: bool = False,
        stale_if_error: bool = True,
    ) -> _JsonResponse:
        prepared_url = requests.Request("GET", url, params=params).prepare().url or url
        _validate_https_url(prepared_url, spec.allowed_hosts)
        cache_path = self._cache_path(spec.source_id, prepared_url)
        cached = self._read_cache(cache_path)
        now = _ensure_aware(self._now())

        if cached and not force_refresh and now - cached.fetched_at <= spec.ttl:
            return _JsonResponse(cached.payload, cached.fetched_at, cached.source_url, True, False)

        try:
            content, final_url = self.fetch_bytes(
                prepared_url,
                allowed_hosts=spec.allowed_hosts,
                expected_content_types=spec.json_content_types,
                headers=headers,
            )
            try:
                payload = json.loads(content.decode("utf-8-sig"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SourceDataError(f"{spec.label} returned invalid JSON.") from exc
            fetched_at = now
            self._write_cache(cache_path, payload, fetched_at, final_url)
            return _JsonResponse(payload, fetched_at, final_url, False, False)
        except (SourceError, requests.RequestException) as exc:
            if cached is not None and stale_if_error:
                return _JsonResponse(cached.payload, cached.fetched_at, cached.source_url, True, True)
            if isinstance(exc, SourceError):
                raise
            raise SourceFetchError(f"Could not fetch {_redacted_url(prepared_url)}: {exc}") from exc

    def fetch_bytes(
        self,
        url: str,
        *,
        allowed_hosts: Sequence[str] | None = None,
        expected_content_types: Sequence[str] = ("application/octet-stream",),
        headers: Mapping[str, str] | None = None,
        max_redirects: int = 3,
    ) -> tuple[bytes, str]:
        current_url = url
        request_headers = dict(headers or {})

        for redirect_count in range(max_redirects + 1):
            _validate_https_url(current_url, allowed_hosts)
            try:
                response = self.session.get(
                    current_url,
                    headers=request_headers,
                    timeout=self.timeout,
                    stream=True,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                raise SourceFetchError(f"Could not fetch {_redacted_url(current_url)}: {exc}") from exc

            try:
                try:
                    if response.status_code in REDIRECT_STATUSES:
                        location = response.headers.get("Location")
                        if not location:
                            raise SourceFetchError("The source returned a redirect without a destination.")
                        if redirect_count >= max_redirects:
                            raise SourceFetchError("The source returned too many redirects.")
                        current_url = urljoin(current_url, location)
                        continue

                    response.raise_for_status()
                except requests.RequestException as exc:
                    raise SourceFetchError(
                        f"Source request failed with HTTP {response.status_code} at {_redacted_url(current_url)}."
                    ) from exc

                content_type = response.headers.get("Content-Type", "")
                if not _content_type_matches(content_type, expected_content_types):
                    shown_type = content_type.split(";", 1)[0] or "missing"
                    raise SourceFetchError(f"Source returned unexpected content type {shown_type!r}.")

                length_header = response.headers.get("Content-Length")
                if length_header:
                    try:
                        declared_length = int(length_header)
                    except ValueError:
                        declared_length = 0
                    if declared_length > self.max_response_bytes:
                        raise SourceFetchError("Source response is larger than the configured safety limit.")

                chunks: list[bytes] = []
                received = 0
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue
                    received += len(chunk)
                    if received > self.max_response_bytes:
                        raise SourceFetchError("Source response exceeded the configured safety limit.")
                    chunks.append(chunk)
                final_url = getattr(response, "url", None) or current_url
                _validate_https_url(final_url, allowed_hosts)
                return b"".join(chunks), final_url
            finally:
                close = getattr(response, "close", None)
                if callable(close):
                    close()

        raise SourceFetchError("The source returned too many redirects.")

    def _cache_path(self, source_id: str, prepared_url: str) -> Path:
        digest = hashlib.sha256(f"{source_id}\n{prepared_url}".encode("utf-8")).hexdigest()[:24]
        safe_source = "".join(character if character.isalnum() or character in "-_" else "_" for character in source_id)
        return self.cache_dir / f"{safe_source}-{digest}.json"

    @staticmethod
    def _read_cache(path: Path) -> _CachedJson | None:
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
            fetched_at = datetime.fromisoformat(str(envelope["fetched_at"]).replace("Z", "+00:00"))
            return _CachedJson(
                payload=envelope["payload"],
                fetched_at=_ensure_aware(fetched_at),
                source_url=str(envelope["source_url"]),
            )
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def _write_cache(self, path: Path, payload: Any, fetched_at: datetime, source_url: str) -> None:
        envelope = {
            "fetched_at": _ensure_aware(fetched_at).isoformat().replace("+00:00", "Z"),
            "source_url": source_url,
            "payload": payload,
        }
        try:
            encoded = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise SourceDataError("Source JSON could not be cached safely.") from exc

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
            ) as temporary:
                temporary.write(encoded)
                temporary_name = temporary.name
            os.replace(temporary_name, path)
        finally:
            if temporary_name:
                try:
                    Path(temporary_name).unlink(missing_ok=True)
                except OSError:
                    pass


def get_source_specs() -> tuple[SourceSpec, ...]:
    """Return registered sources in stable display order."""
    return tuple(SOURCE_REGISTRY.values())


def _records(payload: Any, spec: SourceSpec) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("players"), list):
        raise SourceDataError(f"{spec.label} response is missing a players list.")
    records = payload["players"]
    if not records:
        raise SourceDataError(f"{spec.label} returned no players for those settings.")
    if not all(isinstance(record, dict) for record in records):
        raise SourceDataError(f"{spec.label} returned malformed player records.")
    return records


def _coalesce_aliases(
    frame: pd.DataFrame,
    aliases: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """Create canonical columns while tolerating overlapping API schema versions."""
    frame = frame.copy()
    for canonical, candidates in aliases.items():
        available = [candidate for candidate in candidates if candidate in frame]
        if not available:
            continue
        combined = frame[available[0]]
        for candidate in available[1:]:
            combined = combined.combine_first(frame[candidate])
        frame[canonical] = combined
    return frame


def _finish_ranking_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    required = {"player", "rank", "position"}
    missing = required - set(frame.columns)
    if missing:
        raise SourceDataError(f"Ranking response is missing: {', '.join(sorted(missing))}.")

    frame = frame.copy()
    frame["player"] = frame["player"].astype("string").str.strip()
    frame["rank"] = pd.to_numeric(frame["rank"], errors="coerce")
    frame["position"] = frame["position"].astype("string").str.upper().str.strip()
    if "team" not in frame:
        frame["team"] = pd.NA
    frame["team"] = frame["team"].astype("string").str.upper().str.strip()
    if "tier" not in frame:
        frame["tier"] = pd.NA
    frame["source"] = source
    frame = frame[
        frame["player"].notna()
        & frame["player"].ne("")
        & frame["rank"].notna()
        & frame["rank"].gt(0)
        & frame["rank"].lt(float("inf"))
        & frame["position"].isin(["QB", "RB", "WR", "TE"])
    ]
    if frame.empty:
        raise SourceDataError(f"{source} returned no valid QB/RB/WR/TE rankings.")
    return frame.sort_values("rank").drop_duplicates(["player", "position"], keep="first").reset_index(drop=True)


def fetch_ffc_adp(
    scoring: str = "ppr",
    teams: int = 12,
    year: int | None = None,
    position: str = "all",
    *,
    client: SourceClient | None = None,
    force_refresh: bool = False,
) -> SourceResult:
    """Fetch Fantasy Football Calculator market ADP in canonical ranking form."""
    scoring = scoring.lower().strip()
    allowed_scoring = {"standard", "ppr", "half-ppr", "2qb", "dynasty", "rookie"}
    if scoring not in allowed_scoring:
        raise ValueError(f"scoring must be one of: {', '.join(sorted(allowed_scoring))}.")
    if teams not in {8, 10, 12, 14}:
        raise ValueError("teams must be 8, 10, 12, or 14.")
    year = year or _utc_now().year
    if not 2007 <= int(year) <= _utc_now().year + 1:
        raise ValueError("year is outside Fantasy Football Calculator's supported range.")
    position = position.lower().strip()
    if position not in {"all", "qb", "rb", "wr", "te", "def", "pk"}:
        raise ValueError("position must be all, qb, rb, wr, te, def, or pk.")

    source_client = client or SourceClient()
    url = f"{FFC_ADP.base_url}/{scoring}"
    fetched = source_client.fetch_json(
        FFC_ADP,
        url,
        params={"teams": teams, "year": int(year), "position": position},
        force_refresh=force_refresh,
    )
    records = _records(fetched.payload, FFC_ADP)
    raw = pd.DataFrame.from_records(records)
    rename = {
        "name": "player",
        "adp": "rank",
        "player_id": "source_player_id",
        "stdev": "source_rank_std",
    }
    frame = _finish_ranking_frame(raw.rename(columns=rename), FFC_ADP.label)
    frame["metric_type"] = "adp"
    frame["scoring"] = scoring
    frame["season"] = int(year)
    frame["league_teams"] = teams
    frame["source_url"] = fetched.source_url
    frame["fetched_at"] = fetched.fetched_at
    return SourceResult(FFC_ADP, frame, fetched.fetched_at, fetched.source_url, fetched.from_cache, fetched.stale)


def fetch_gng_rankings(
    profile: str = "ppr",
    position: str = "overall",
    limit: int = 150,
    *,
    client: SourceClient | None = None,
    force_refresh: bool = False,
) -> SourceResult:
    """Fetch The GNG Pigskin rankings, made free to use with attribution and a link."""
    profile = profile.lower().strip().replace("-", "_")
    if profile not in {"standard", "ppr", "half_ppr"}:
        raise ValueError("profile must be standard, ppr, or half_ppr.")
    normalized_position = position.lower().strip()
    if normalized_position not in {"overall", "qb", "rb", "wr", "te"}:
        raise ValueError("position must be overall, qb, rb, wr, or te.")
    if not 1 <= int(limit) <= 150:
        raise ValueError("limit must be between 1 and 150.")

    source_client = client or SourceClient()
    query_position = "overall" if normalized_position == "overall" else normalized_position.upper()
    fetched = source_client.fetch_json(
        GNG_RANKINGS,
        GNG_RANKINGS.base_url,
        params={"profile": profile, "pos": query_position, "limit": int(limit)},
        force_refresh=force_refresh,
    )
    records = _records(fetched.payload, GNG_RANKINGS)
    frame = _finish_ranking_frame(pd.DataFrame.from_records(records), GNG_RANKINGS.label)
    frame["metric_type"] = "expert_rank"
    frame["scoring"] = profile
    if isinstance(fetched.payload, dict):
        frame["board_version"] = fetched.payload.get("board_version")
        frame["generated_at"] = fetched.payload.get("generated_at")
    frame["source_url"] = fetched.source_url
    frame["fetched_at"] = fetched.fetched_at
    return SourceResult(GNG_RANKINGS, frame, fetched.fetched_at, fetched.source_url, fetched.from_cache, fetched.stale)


def fetch_fantasypros_rankings(
    api_key: str,
    season: int | None = None,
    scoring: str = "HALF",
    position: str = "ALL",
    ranking_type: str = "DRAFT",
    *,
    client: SourceClient | None = None,
    force_refresh: bool = False,
) -> SourceResult:
    """Fetch official FantasyPros ECR without placing the API key in a URL or cache."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("A FantasyPros API key is required.")
    season = season or _utc_now().year
    if not 2012 <= int(season) <= _utc_now().year + 1:
        raise ValueError("season is outside the FantasyPros API's supported range.")
    scoring = scoring.upper().strip()
    if scoring not in {"STD", "PPR", "HALF"}:
        raise ValueError("scoring must be STD, PPR, or HALF.")
    position = position.upper().strip()
    if position not in {"ALL", "QB", "RB", "WR", "TE", "K", "DST", "FLX"}:
        raise ValueError("position is not supported for NFL consensus rankings.")
    ranking_type = ranking_type.upper().strip()
    if ranking_type not in {"DRAFT", "PRESEASON", "ADP", "DYNASTY", "ROOKIES", "BEST"}:
        raise ValueError("ranking_type is not supported by this adapter.")

    source_client = client or SourceClient()
    url = f"{FANTASYPROS_RANKINGS.base_url}/{int(season)}/consensus-rankings"
    fetched = source_client.fetch_json(
        FANTASYPROS_RANKINGS,
        url,
        params={"position": position, "type": ranking_type, "scoring": scoring},
        headers={"x-api-key": api_key.strip(), "Accept": "application/json"},
        force_refresh=force_refresh,
    )
    records = _records(fetched.payload, FANTASYPROS_RANKINGS)
    raw = pd.DataFrame.from_records(records)
    raw = _coalesce_aliases(
        raw,
        {
            "player": ("player", "player_name"),
            "team": ("team", "player_team_id", "team_id"),
            "position": ("position", "player_position_id", "position_id"),
            "rank": ("rank", "rank_ecr", "rank_adp", "adp"),
            "source_player_id": ("source_player_id", "player_id"),
            "best_rank": ("best_rank", "rank_min"),
            "worst_rank": ("worst_rank", "rank_max"),
            "source_rank_std": ("source_rank_std", "rank_std"),
        },
    )
    frame = _finish_ranking_frame(raw, FANTASYPROS_RANKINGS.label)
    frame["metric_type"] = "adp" if ranking_type == "ADP" else "expert_rank"
    frame["scoring"] = scoring.lower()
    frame["season"] = int(season)
    if isinstance(fetched.payload, dict):
        frame["provider_limited"] = bool(fetched.payload.get("public_api_limited", False))
        frame["provider_tier"] = fetched.payload.get("tier")
        frame["provider_total_players"] = pd.to_numeric(
            fetched.payload.get("count"), errors="coerce"
        )
    frame["source_url"] = fetched.source_url
    frame["fetched_at"] = fetched.fetched_at
    return SourceResult(
        FANTASYPROS_RANKINGS,
        frame,
        fetched.fetched_at,
        fetched.source_url,
        fetched.from_cache,
        fetched.stale,
    )


def fetch_fantasypros_adp(
    api_key: str,
    season: int | None = None,
    scoring: str = "HALF",
    position: str = "ALL",
    *,
    client: SourceClient | None = None,
    force_refresh: bool = False,
) -> SourceResult:
    """Fetch FantasyPros ADP through the same official, authenticated API."""

    result = fetch_fantasypros_rankings(
        api_key,
        season,
        scoring,
        position,
        "ADP",
        client=client,
        force_refresh=force_refresh,
    )
    frame = result.frame.copy()
    frame["source"] = FANTASYPROS_ADP.label
    frame["metric_type"] = "adp"
    return SourceResult(
        FANTASYPROS_ADP,
        frame,
        result.fetched_at,
        result.source_url,
        result.from_cache,
        result.stale,
    )


def _mfl_player_name(value: object) -> str:
    text = str(value).strip()
    if "," not in text:
        return text
    last, first = text.split(",", 1)
    return f"{first.strip()} {last.strip()}".strip()


def fetch_mfl_adp(
    scoring: str = "ppr",
    teams: int = 12,
    season: int | None = None,
    limit: int = 250,
    *,
    client: SourceClient | None = None,
    force_refresh: bool = False,
) -> SourceResult:
    """Fetch public MyFantasyLeague draft ADP and join its player directory."""

    scoring = scoring.lower().strip()
    if scoring not in {"ppr", "half-ppr", "standard"}:
        raise ValueError("scoring must be ppr, half-ppr, or standard.")
    if teams not in {8, 10, 12, 14}:
        raise ValueError("teams must be 8, 10, 12, or 14.")
    season = season or _utc_now().year
    if not 2012 <= int(season) <= _utc_now().year + 1:
        raise ValueError("season is outside MyFantasyLeague's supported range.")
    if not 1 <= int(limit) <= 500:
        raise ValueError("limit must be between 1 and 500.")

    source_client = client or SourceClient()
    url = f"{MFL_ADP.base_url}/{int(season)}/export"
    adp = source_client.fetch_json(
        MFL_ADP,
        url,
        params={
            "TYPE": "adp",
            "JSON": 1,
            "COUNT": int(limit),
            "POS": "QB|RB|WR|TE",
            "IS_PPR": 0 if scoring == "standard" else 1,
            "FRANCHISES": int(teams),
        },
        force_refresh=force_refresh,
    )
    players = source_client.fetch_json(
        MFL_ADP,
        url,
        params={"TYPE": "players", "JSON": 1, "DETAILS": 1},
        force_refresh=force_refresh,
    )
    try:
        adp_records = adp.payload["adp"]["player"]
        player_records = players.payload["players"]["player"]
    except (KeyError, TypeError) as exc:
        raise SourceDataError("MyFantasyLeague response is missing ADP or player records.") from exc
    if not isinstance(adp_records, list) or not isinstance(player_records, list):
        raise SourceDataError("MyFantasyLeague returned malformed ADP or player records.")

    adp_frame = pd.DataFrame.from_records(adp_records)
    player_frame = pd.DataFrame.from_records(player_records)
    required_adp = {"id", "averagePick"}
    required_players = {"id", "name", "position"}
    if not required_adp.issubset(adp_frame) or not required_players.issubset(player_frame):
        raise SourceDataError("MyFantasyLeague response is missing required ranking fields.")
    directory_columns = [column for column in ("id", "name", "team", "position") if column in player_frame]
    raw = adp_frame.merge(player_frame[directory_columns], on="id", how="left", validate="many_to_one")
    if "rank" in raw:
        raw["provider_rank"] = raw["rank"]
    raw["rank"] = raw["averagePick"]
    raw = raw.rename(
        columns={
            "name": "player",
            "id": "source_player_id",
            "minPick": "best_rank",
            "maxPick": "worst_rank",
            "draftsSelectedIn": "drafts_selected",
        }
    )
    raw["player"] = raw["player"].map(_mfl_player_name)
    frame = _finish_ranking_frame(raw, MFL_ADP.label).head(int(limit)).copy()
    frame["metric_type"] = "adp"
    frame["scoring"] = scoring
    frame["season"] = int(season)
    frame["league_teams"] = int(teams)
    frame["source_url"] = adp.source_url
    frame["fetched_at"] = adp.fetched_at
    return SourceResult(
        MFL_ADP,
        frame,
        max(adp.fetched_at, players.fetched_at),
        adp.source_url,
        adp.from_cache and players.from_cache,
        adp.stale or players.stale,
    )


def fetch_sleeper_rankings(
    limit: int = 250,
    *,
    client: SourceClient | None = None,
    force_refresh: bool = False,
) -> SourceResult:
    """Fetch Sleeper's public player ``search_rank`` as an experimental board.

    Sleeper documents the player endpoint and asks clients to cache it. Position
    filters keep each response small; the combined result is cached for 24 hours.
    ``search_rank`` behaves like an overall platform player order but is not a
    formally documented ADP metric, so the UI labels this source experimental.
    """

    if not 1 <= int(limit) <= 500:
        raise ValueError("limit must be between 1 and 500.")
    source_client = client or SourceClient()
    fetched_responses: list[_JsonResponse] = []
    records: list[dict[str, Any]] = []
    for position in ("QB", "RB", "WR", "TE"):
        fetched = source_client.fetch_json(
            SLEEPER_RANKINGS,
            SLEEPER_RANKINGS.base_url,
            params={"position": position, "active": "true"},
            force_refresh=force_refresh,
        )
        fetched_responses.append(fetched)
        if not isinstance(fetched.payload, dict):
            raise SourceDataError("Sleeper returned a malformed player directory.")
        for player_id, payload in fetched.payload.items():
            if not isinstance(payload, dict):
                continue
            record = dict(payload)
            record["source_player_id"] = str(player_id)
            records.append(record)

    raw = pd.DataFrame.from_records(records)
    if raw.empty or "search_rank" not in raw or "position" not in raw:
        raise SourceDataError("Sleeper response is missing player ranking fields.")
    if "full_name" not in raw:
        raw["full_name"] = pd.NA
    first = raw.get("first_name", pd.Series("", index=raw.index)).astype("string").fillna("")
    last = raw.get("last_name", pd.Series("", index=raw.index)).astype("string").fillna("")
    fallback_name = (first + " " + last).str.strip()
    raw["player"] = raw["full_name"].astype("string").fillna(fallback_name)
    raw["rank"] = pd.to_numeric(raw["search_rank"], errors="coerce")
    if "team" in raw:
        has_team = raw["team"].astype("string").notna() & raw["team"].astype("string").str.strip().ne("")
        raw = raw[has_team]
    raw = raw.sort_values(["rank", "player"], na_position="last").head(int(limit))
    frame = _finish_ranking_frame(raw, SLEEPER_RANKINGS.label)
    newest = max(item.fetched_at for item in fetched_responses)
    frame["metric_type"] = "platform_rank"
    frame["scoring"] = "platform_default"
    frame["source_url"] = SLEEPER_RANKINGS.attribution_url
    frame["fetched_at"] = newest
    return SourceResult(
        SLEEPER_RANKINGS,
        frame,
        newest,
        SLEEPER_RANKINGS.attribution_url,
        all(item.from_cache for item in fetched_responses),
        any(item.stale for item in fetched_responses),
    )


def tables_from_url(
    url: str,
    timeout: int = 20,
    *,
    client: SourceClient | None = None,
    max_tables: int = 25,
) -> list[pd.DataFrame]:
    """Fetch unique tables from a permitted public HTTPS page.

    The compatibility entry point now rejects obvious local-network targets, validates every
    redirect, bounds response size, and ignores duplicate tables. Callers remain responsible for
    confirming that a page's terms and robots policy permit automated access.
    """
    if timeout <= 0:
        raise ValueError("timeout must be positive.")
    if max_tables <= 0:
        raise ValueError("max_tables must be positive.")
    parts = urlsplit(url)
    host = parts.hostname
    _validate_https_url(url)
    source_client = client or SourceClient(timeout=(min(3.05, float(timeout)), float(timeout)))
    content, _ = source_client.fetch_bytes(
        url,
        allowed_hosts=(host,) if host else None,
        expected_content_types=("text/html", "application/xhtml+xml"),
    )
    try:
        parsed = pd.read_html(BytesIO(content))
    except (ValueError, ImportError) as exc:
        raise SourceDataError("The page did not contain readable HTML tables.") from exc

    unique: list[pd.DataFrame] = []
    seen: set[str] = set()
    for frame in parsed:
        fingerprint = hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(frame)
        if len(unique) >= max_tables:
            break
    return unique
