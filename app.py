from __future__ import annotations

import hashlib
import os
from io import StringIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from fantasy_draft.assessments import (
    add_position_tiers,
    assign_ranking_tiers,
    build_risk_assessment,
    build_value_assessment,
)
from fantasy_draft.data_pipeline import DEFAULT_CACHE_DIR, build_breakout_dataset
from fantasy_draft.modeling import train_breakout_model
from fantasy_draft.pdf_reports import (
    build_risk_assessment_pdf,
    build_tiered_rankings_pdf,
    build_value_assessment_pdf,
)
from fantasy_draft.rankings import (
    aggregate_rankings,
    attach_adp_consensus,
    normalize_rankings,
    suggest_name_matches,
)
from fantasy_draft.success_modeling import train_success_model
from fantasy_draft.sources import (
    SourceResult,
    fetch_fantasypros_adp,
    fetch_fantasypros_rankings,
    fetch_ffc_adp,
    fetch_gng_rankings,
    fetch_mfl_adp,
    fetch_sleeper_rankings,
    tables_from_url,
)


ROOT = Path(__file__).parent
CURRENT_SEASON = 2026
MODEL_START_SEASON = 2012
MODEL_SNAPSHOT = Path(DEFAULT_CACHE_DIR) / f"breakout_{MODEL_START_SEASON}_{CURRENT_SEASON}.parquet"


def _fantasypros_key() -> str:
    environment_key = os.environ.get("FANTASYPROS_API_KEY", "")
    try:
        return str(st.secrets.get("FANTASYPROS_API_KEY", environment_key))
    except (FileNotFoundError, KeyError):
        return environment_key


def _load_model_snapshot() -> pd.DataFrame | None:
    if not MODEL_SNAPSHOT.exists():
        return None
    try:
        return pd.read_parquet(MODEL_SNAPSHOT)
    except Exception:
        return None


def _frame_fingerprint(frame: pd.DataFrame | None) -> str:
    """Return a content fingerprint so Streamlit never reuses a stale model."""

    if frame is None:
        return "missing"
    hashed = pd.util.hash_pandas_object(frame, index=True, categorize=True)
    digest = hashlib.sha256()
    digest.update("\x1f".join(map(str, frame.columns)).encode("utf-8"))
    digest.update(hashed.to_numpy().tobytes())
    return digest.hexdigest()


def _build_model_snapshot(refresh: bool = False) -> pd.DataFrame:
    data = build_breakout_dataset(
        start_season=MODEL_START_SEASON,
        last_completed_season=CURRENT_SEASON - 1,
        predict_season=CURRENT_SEASON,
        cache_dir=DEFAULT_CACHE_DIR,
        refresh=refresh,
    )
    MODEL_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(MODEL_SNAPSHOT, index=False)
    return data


@st.cache_data(show_spinner=False)
def _tiered_pdf_bytes(
    board: pd.DataFrame,
    season: int,
    scoring: str,
    league_teams: int,
    source_names: tuple[str, ...],
) -> bytes:
    return build_tiered_rankings_pdf(
        board,
        season=season,
        scoring=scoring,
        league_teams=league_teams,
        source_names=source_names,
    )


@st.cache_data(show_spinner=False)
def _value_pdf_bytes(
    assessment: pd.DataFrame,
    season: int,
    scoring: str,
    league_teams: int,
    source_names: tuple[str, ...],
    importance: pd.DataFrame,
    validation: pd.DataFrame,
    drivers: pd.DataFrame,
    case_study: pd.DataFrame,
    value_backtest_summary: pd.DataFrame,
    value_backtest_buckets: pd.DataFrame,
    value_backtest_rounds: pd.DataFrame,
) -> bytes:
    return build_value_assessment_pdf(
        assessment,
        season=season,
        scoring=scoring,
        league_teams=league_teams,
        source_names=source_names,
        importance=importance,
        validation=validation,
        drivers=drivers,
        case_study=case_study,
        value_backtest_summary=value_backtest_summary,
        value_backtest_buckets=value_backtest_buckets,
        value_backtest_rounds=value_backtest_rounds,
    )


@st.cache_data(show_spinner=False)
def _legacy_risk_pdf_bytes(
    assessment: pd.DataFrame,
    season: int,
    scoring: str,
    source_names: tuple[str, ...],
    importance: pd.DataFrame,
    validation: pd.DataFrame,
) -> bytes:
    return build_risk_assessment_pdf(
        assessment,
        season=season,
        scoring=scoring,
        source_names=source_names,
        importance=importance,
        validation=validation,
    )


st.set_page_config(
    page_title="Distracted Dad's Fantasy Football Guide",
    page_icon="🏈",
    layout="wide",
)
st.title("🏈 Distracted Dad's Fantasy Football Guide")
st.caption(
    "Consensus rankings, advanced player context, and explainable draft value for busy draft rooms."
)

rank_tab, model_tab, methodology_tab = st.tabs(["Consensus board", "Player value lab", "Methodology"])

risk_board = pd.DataFrame()
risk_source_names: tuple[str, ...] = ()
risk_board_config: tuple[str, int, int] | None = None

with rank_tab:
    st.subheader("Build an aggregate ranking")
    st.markdown("#### Live draft sources")
    setup_a, setup_b, setup_c = st.columns(3)
    with setup_a:
        scoring_label = st.selectbox("Scoring", ["PPR", "Half PPR", "Standard"])
    with setup_b:
        league_teams = st.selectbox("League size", [8, 10, 12, 14], index=2)
    with setup_c:
        ranking_season = st.number_input("Ranking season", 2020, 2100, CURRENT_SEASON)

    source_labels = {
        "Fantasy Football Calculator ADP": "ffc_adp",
        "GNG Pigskin model rankings": "gng_rankings",
        "FantasyPros expert consensus (API key)": "fantasypros_rankings",
        "FantasyPros ADP (API key)": "fantasypros_adp",
        "MyFantasyLeague ADP": "mfl_adp",
        "Sleeper player rank (experimental)": "sleeper_rankings",
    }
    selected_source_labels = st.multiselect(
        "Sources",
        list(source_labels),
        default=[
            label
            for label, source_id in source_labels.items()
            if source_id != "mfl_adp"
        ],
    )
    selected_sources = {source_labels[label] for label in selected_source_labels}
    if "mfl_adp" in selected_sources:
        st.warning(
            "MyFantasyLeague is disabled by default because its current terms restrict caching and "
            "publication. Enable it only for authorized local use after reviewing those terms."
        )
    fantasypros_api_key = _fantasypros_key()
    if {"fantasypros_rankings", "fantasypros_adp"} & selected_sources and not fantasypros_api_key:
        fantasypros_api_key = st.text_input(
            "FantasyPros API key",
            type="password",
            help="Kept only in this browser session. You can instead configure .streamlit/secrets.toml.",
        )
    refresh_live = st.checkbox("Force a fresh provider download", value=False)
    if st.button("Load selected live sources", type="primary"):
        scoring_slug = {"PPR": "ppr", "Half PPR": "half-ppr", "Standard": "standard"}[
            scoring_label
        ]
        results: list[SourceResult] = []
        failures: list[str] = []
        with st.spinner("Refreshing draft sources…"):
            if "ffc_adp" in selected_sources:
                try:
                    results.append(
                        fetch_ffc_adp(
                            scoring_slug,
                            int(league_teams),
                            int(ranking_season),
                            force_refresh=refresh_live,
                        )
                    )
                except Exception as exc:
                    failures.append(f"Fantasy Football Calculator: {exc}")
            if "gng_rankings" in selected_sources:
                try:
                    results.append(
                        fetch_gng_rankings(
                            scoring_slug,
                            force_refresh=refresh_live,
                        )
                    )
                except Exception as exc:
                    failures.append(f"GNG Pigskin: {exc}")
            fantasypros_scoring = {"PPR": "PPR", "Half PPR": "HALF", "Standard": "STD"}[
                scoring_label
            ]
            if "fantasypros_rankings" in selected_sources:
                if not fantasypros_api_key:
                    failures.append("FantasyPros ECR: add an API key to enable this source.")
                else:
                    try:
                        results.append(
                            fetch_fantasypros_rankings(
                                fantasypros_api_key,
                                int(ranking_season),
                                fantasypros_scoring,
                                force_refresh=refresh_live,
                            )
                        )
                    except Exception as exc:
                        failures.append(f"FantasyPros ECR: {exc}")
            if "fantasypros_adp" in selected_sources:
                if not fantasypros_api_key:
                    failures.append("FantasyPros ADP: add an API key to enable this source.")
                else:
                    try:
                        results.append(
                            fetch_fantasypros_adp(
                                fantasypros_api_key,
                                int(ranking_season),
                                fantasypros_scoring,
                                force_refresh=refresh_live,
                            )
                        )
                    except Exception as exc:
                        failures.append(f"FantasyPros ADP: {exc}")
            if "mfl_adp" in selected_sources:
                try:
                    results.append(
                        fetch_mfl_adp(
                            scoring_slug,
                            int(league_teams),
                            int(ranking_season),
                            force_refresh=refresh_live,
                        )
                    )
                except Exception as exc:
                    failures.append(f"MyFantasyLeague: {exc}")
            if "sleeper_rankings" in selected_sources:
                try:
                    results.append(fetch_sleeper_rankings(force_refresh=refresh_live))
                except Exception as exc:
                    failures.append(f"Sleeper: {exc}")
        st.session_state["live_ranking_results"] = results
        st.session_state["live_ranking_failures"] = failures
        st.session_state["live_ranking_config"] = (
            scoring_label,
            int(league_teams),
            int(ranking_season),
        )

    current_live_config = (scoring_label, int(league_teams), int(ranking_season))
    loaded_live_config = st.session_state.get("live_ranking_config")
    stored_results: list[SourceResult] = st.session_state.get("live_ranking_results", [])
    live_results = [result for result in stored_results if result.spec.source_id in selected_sources]
    if stored_results and loaded_live_config != current_live_config:
        st.warning("Scoring, league size, or season changed. Reload live sources before using the board or PDFs.")
        live_results = []
    for failure in st.session_state.get("live_ranking_failures", []):
        st.warning(failure)
    if live_results:
        with st.expander("Live source freshness and attribution", expanded=True):
            for result in live_results:
                cache_label = "cached"
                if result.stale:
                    cache_label = "stale cache (provider unavailable)"
                elif not result.from_cache:
                    cache_label = "fresh download"
                fetched = result.fetched_at.astimezone().strftime("%b %d, %Y %I:%M %p")
                st.markdown(
                    f"- [{result.spec.label}]({result.spec.attribution_url}) — "
                    f"{len(result.frame)} players, {cache_label}, fetched {fetched}"
                )
        limited_fantasypros = [
            result
            for result in live_results
            if result.spec.source_id in {"fantasypros_rankings", "fantasypros_adp"}
            and "provider_limited" in result.frame
            and result.frame["provider_limited"].fillna(False).astype(bool).any()
        ]
        if limited_fantasypros:
            st.info(
                "FantasyPros reports that this key is on its limited public API tier, so each FantasyPros "
                "feed currently contributes only the top 10 players. The aggregate's source-count column "
                "makes that limited coverage visible."
            )

    st.divider()
    st.markdown("#### File and permitted-page imports")
    uploads = st.file_uploader("Upload ranking CSVs", type="csv", accept_multiple_files=True)
    with st.expander("ESPN rankings - manual import only"):
        st.caption(
            "ESPN does not provide an authorized public rankings API and its terms prohibit automated "
            "extraction. Paste or upload an overall ranking you obtained manually. Do not combine separate "
            "position lists whose ranks each restart at 1."
        )
        espn_upload = st.file_uploader("Upload manually prepared ESPN ranking CSV", type="csv", key="espn-csv")
        espn_paste = st.text_area(
            "Or paste ESPN CSV data",
            placeholder="rank,player,team,position\n1,Player Name,ATL,RB",
            key="espn-paste",
        )
    url = st.text_input(
        "Or import tables from a permitted public HTTPS URL",
        help="Only use pages whose terms and robots policy allow automated access.",
    )
    ranking_frames: list[tuple[str, pd.DataFrame]] = []
    ranking_frames.extend((result.spec.label, result.frame) for result in live_results)
    for upload in uploads:
        ranking_frames.append((Path(upload.name).stem, pd.read_csv(upload)))
    if espn_upload is not None:
        ranking_frames.append(("ESPN rankings (manual import)", pd.read_csv(espn_upload)))
    if espn_paste.strip():
        try:
            ranking_frames.append(("ESPN rankings (manual import)", pd.read_csv(StringIO(espn_paste))))
        except Exception as exc:
            st.warning(f"Could not parse the pasted ESPN CSV: {exc}")
    if url and st.button("Fetch URL tables"):
        try:
            st.session_state["url_rankings"] = [
                (f"URL table {index}", table)
                for index, table in enumerate(tables_from_url(url), start=1)
            ]
        except Exception as exc:
            st.error(f"Could not import that page: {exc}")
    ranking_frames.extend(st.session_state.get("url_rankings", []))
    if not ranking_frames:
        ranking_frames = [
            (path.stem, pd.read_csv(path)) for path in sorted((ROOT / "data" / "rankings").glob("*.csv"))
        ]
        st.info("Showing demo rankings. Upload files to replace them.")

    normalized = []
    for source, frame in ranking_frames:
        try:
            normalized.append(normalize_rankings(frame, source))
        except ValueError as exc:
            st.warning(f"Skipped {source}: {exc}")

    if normalized:
        st.caption("Adjust trust/recency weights; 1.0 treats every source equally.")
        columns = st.columns(min(4, len(normalized)))
        weights = {}
        for index, frame in enumerate(normalized):
            source = str(frame["source"].iloc[0])
            with columns[index % len(columns)]:
                default_weight = 0.75 if "Sleeper" in source else 1.0
                weights[source] = st.number_input(
                    source,
                    0.0,
                    5.0,
                    default_weight,
                    0.1,
                    key=f"weight-{source}",
                )
        board = aggregate_rankings(normalized, weights)
        explicit_adp_labels = {
            result.spec.label for result in live_results if result.spec.kind == "adp"
        }
        normalized_adp = [
            frame
            for frame in normalized
            if str(frame["source"].iloc[0]) in explicit_adp_labels
            or "adp" in str(frame["source"].iloc[0]).lower()
            or "average draft position" in str(frame["source"].iloc[0]).lower()
        ]
        board = attach_adp_consensus(board, normalized_adp, weights)
        tier_a, tier_b = st.columns(2)
        with tier_a:
            tier_gap = st.slider(
                "Tier cliff sensitivity",
                0.5,
                6.0,
                2.0,
                0.5,
                help="A new tier begins when the adjacent weighted rank gap clears this floor.",
            )
        with tier_b:
            maximum_tier_size = st.number_input(
                "Maximum tier size",
                min_value=4,
                max_value=24,
                value=int(league_teams),
                help="The league-size default keeps smooth tiers to roughly one draft round.",
            )
        tiered_board = assign_ranking_tiers(
            board,
            max_tier_size=int(maximum_tier_size),
            min_rank_gap=float(tier_gap),
        )
        tiered_board = add_position_tiers(
            tiered_board,
            max_tier_size=int(maximum_tier_size),
            min_rank_gap=float(tier_gap),
        )
        positions = st.multiselect("Positions", ["QB", "RB", "WR", "TE"], default=["QB", "RB", "WR", "TE"])
        unique_source_count = len({str(frame["source"].iloc[0]) for frame in normalized})
        minimum_sources = st.slider("Minimum sources", 1, unique_source_count, 1)
        view = tiered_board[
            tiered_board["position"].isin(positions) & (tiered_board["sources"] >= minimum_sources)
        ]
        risk_board = tiered_board.copy()
        risk_source_names = tuple(dict.fromkeys(str(frame["source"].iloc[0]) for frame in normalized))
        risk_board_config = current_live_config
        st.session_state["tiered_board"] = risk_board
        st.session_state["tiered_board_sources"] = risk_source_names
        st.session_state["tiered_board_config"] = risk_board_config
        st.caption(
            "Overall and position-specific tier boundaries follow material gaps in the weighted consensus "
            "and never split tied ranks. "
            "Sleeper is experimental and defaults to a lower 0.75 weight."
        )
        st.dataframe(
            view.style.format(
                {
                    "consensus_rank": "{:.1f}",
                    "mean_rank": "{:.1f}",
                    "rank_std": "{:.1f}",
                    "tier_start_rank": "{:.1f}",
                    "tier_end_rank": "{:.1f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        download_csv, download_pdf = st.columns(2)
        with download_csv:
            st.download_button(
                "Download consensus CSV",
                view.to_csv(index=False),
                "consensus_rankings.csv",
                "text/csv",
                width="stretch",
            )
        with download_pdf:
            if view.empty:
                st.button("Download tiered rankings PDF", disabled=True, width="stretch")
            else:
                try:
                    tier_pdf = _tiered_pdf_bytes(
                        view,
                        int(ranking_season),
                        scoring_label,
                        int(league_teams),
                        risk_source_names,
                    )
                    st.download_button(
                        "Download tiered rankings PDF",
                        tier_pdf,
                        f"tiered_rankings_{int(ranking_season)}_{scoring_label.lower().replace(' ', '_')}.pdf",
                        "application/pdf",
                        width="stretch",
                    )
                except Exception as exc:
                    st.error(f"Could not build the tiered PDF: {exc}")
        aliases = suggest_name_matches(pd.concat(normalized, ignore_index=True))
        if not aliases.empty:
            with st.expander("Possible player-name aliases to review"):
                st.dataframe(aliases, hide_index=True)

with model_tab:
    st.subheader("Find players likely to beat their draft cost")
    model_source = st.radio(
        "Training data",
        ["nflverse + NFL Next Gen Stats", "Upload a prepared CSV", "Synthetic demo"],
        horizontal=True,
    )
    model_data: pd.DataFrame | None = None
    if model_source == "nflverse + NFL Next Gen Stats":
        st.caption(
            "Base player stats: 2012–2025 · NFL Next Gen Stats: 2016–2025 · "
            "prior-team rankings and position SOS: 2012–2026 · prediction candidates: 2026"
        )
        existing_snapshot = _load_model_snapshot()
        refresh_model_data = st.checkbox("Re-download every source file", value=False)
        button_label = "Refresh real dataset" if existing_snapshot is not None else "Build real dataset"
        if st.button(button_label):
            try:
                with st.spinner("Joining player, Next Gen, team, and schedule data…"):
                    existing_snapshot = _build_model_snapshot(refresh_model_data)
                st.success(f"Built {len(existing_snapshot):,} leakage-safe player-season rows.")
            except Exception as exc:
                st.error(f"Could not build the real dataset: {exc}")
        model_data = existing_snapshot
        if model_data is None:
            st.info("Build the real dataset once; source files will then be reused from the local cache.")
        else:
            ngs_columns = [column for column in model_data if column.startswith("ngs_")]
            historical = model_data[model_data["season"] < CURRENT_SEASON]
            context_columns = [
                column
                for column in model_data
                if column.startswith("team_prior_") or column.startswith("sos_")
            ]
            metric_a, metric_b, metric_c, metric_d, metric_e = st.columns(5)
            metric_a.metric("Player-seasons", f"{len(model_data):,}")
            metric_b.metric("Historical seasons", historical["season"].nunique())
            metric_c.metric("NGS features", len(ngs_columns))
            metric_d.metric("Team/SOS features", len(context_columns))
            metric_e.metric(
                "2026 candidates",
                f"{(model_data['season'] == CURRENT_SEASON).sum():,}",
            )
            st.caption(
                "Sources: [nflverse](https://github.com/nflverse/nflverse-data) · "
                "[NFL Next Gen Stats](https://nextgenstats.nfl.com/) · "
                "team summaries and the target-season opponent list are graded only with prior-season data. "
                "Missing coverage remains missing and is tracked with explicit flags."
            )
    elif model_source == "Upload a prepared CSV":
        model_upload = st.file_uploader("Upload player-season training CSV", type="csv", key="model-upload")
        if model_upload:
            model_data = pd.read_csv(model_upload)
        else:
            st.info(
                "Upload a CSV with player, season, position, preseason-safe features, and "
                "fantasy_points_ppr_per_game_next. A breakout label is optional for the secondary model."
            )
    else:
        model_data = pd.read_csv(ROOT / "data" / "demo_player_seasons.csv")
        if "fantasy_points_ppr_per_game_next" not in model_data:
            demo_prior = pd.to_numeric(model_data.get("prior_ppg"), errors="coerce")
            demo_breakout = pd.to_numeric(model_data.get("breakout"), errors="coerce")
            model_data["fantasy_points_ppr_per_game_next"] = (
                demo_prior + demo_breakout.mul(4.0) - (1.0 - demo_breakout)
            ).where(demo_breakout.notna())
        st.info("The synthetic data checks the workflow only; its predictions are not football analysis.")

    st.divider()
    with st.expander("Legacy first-starter 2025 development backtest", expanded=False):
        st.caption(
            "This secondary model asks who reaches a first observed starter tier. Train on target seasons "
            "2013–2024, score the labeled 2025 season once, and inspect "
            "ranking and probability quality. If the 2025 results guide model changes, treat 2025 as "
            "a development backtest rather than a still-independent final test."
        )
        holdout_context = (
            model_source,
            0 if model_data is None else len(model_data),
            () if model_data is None else tuple(model_data.columns),
        )
        if st.button(
            "Run 2025 holdout backtest",
            disabled=model_data is None,
            key="run-2025-holdout",
        ):
            try:
                assert model_data is not None
                # Lazy import keeps the rest of the app usable while the optional
                # backtesting module is being installed or developed.
                from fantasy_draft.backtesting import backtest_breakout_model

                with st.spinner("Training through 2024 and scoring the 2025 holdout…"):
                    holdout_result = backtest_breakout_model(model_data, test_season=2025)
                st.session_state["holdout_backtest_result"] = holdout_result
                st.session_state["holdout_backtest_context"] = holdout_context
            except Exception as exc:
                st.session_state.pop("holdout_backtest_result", None)
                st.session_state.pop("holdout_backtest_context", None)
                st.error(f"Could not run the 2025 holdout backtest: {exc}")

        holdout_result = st.session_state.get("holdout_backtest_result")
        saved_holdout_context = st.session_state.get("holdout_backtest_context")
        if holdout_result is not None and saved_holdout_context == holdout_context:
            try:
                overall = holdout_result.overall
                if overall.empty:
                    st.warning("The backtest returned no overall metrics.")
                else:
                    summary = overall.iloc[0]

                    def display_metric(column: str, pattern: str) -> str:
                        value = summary.get(column)
                        return pattern.format(value) if pd.notna(value) else "—"

                    overall_columns = st.columns(6)
                    overall_columns[0].metric("Players", display_metric("players", "{:,.0f}"))
                    overall_columns[1].metric("Breakouts", display_metric("positives", "{:,.0f}"))
                    overall_columns[2].metric("Base rate", display_metric("base_rate", "{:.1%}"))
                    overall_columns[3].metric("ROC AUC", display_metric("roc_auc", "{:.3f}"))
                    overall_columns[4].metric(
                        "Average precision", display_metric("average_precision", "{:.3f}")
                    )
                    overall_columns[5].metric("AP lift", display_metric("ap_lift", "{:.2f}×"))
                    st.caption(
                        f"Brier score {display_metric('brier_score', '{:.4f}')} · "
                        f"Log loss {display_metric('log_loss', '{:.4f}')}"
                    )

                st.markdown("##### By position")
                position_formats = {
                    column: pattern
                    for column, pattern in {
                        "base_rate": "{:.1%}",
                        "roc_auc": "{:.3f}",
                        "average_precision": "{:.3f}",
                        "ap_lift": "{:.2f}×",
                        "brier_score": "{:.4f}",
                        "log_loss": "{:.4f}",
                    }.items()
                    if column in holdout_result.by_position
                }
                st.dataframe(
                    holdout_result.by_position.style.format(position_formats, na_rep="—"),
                    width="stretch",
                    hide_index=True,
                )

                st.markdown("##### Shortlist performance")
                top_k_formats = {
                    column: pattern
                    for column, pattern in {
                        "precision": "{:.1%}",
                        "recall": "{:.1%}",
                        "min_probability": "{:.1%}",
                        "probability_floor": "{:.1%}",
                    }.items()
                    if column in holdout_result.top_k
                }
                st.dataframe(
                    holdout_result.top_k.style.format(top_k_formats, na_rep="—"),
                    width="stretch",
                    hide_index=True,
                )

                ranked_predictions = holdout_result.predictions.copy()
                if "prediction_rank" in ranked_predictions:
                    ranked_predictions = ranked_predictions.sort_values(
                        "prediction_rank", kind="mergesort"
                    )
                elif "breakout_probability" in ranked_predictions:
                    ranked_predictions = ranked_predictions.sort_values(
                        "breakout_probability", ascending=False, kind="mergesort"
                    )
                preview_columns = [
                    column
                    for column in (
                        "prediction_rank",
                        "player",
                        "position",
                        "breakout_probability",
                        "actual_breakout",
                    )
                    if column in ranked_predictions
                ]
                with st.expander("Top ranked 2025 predictions"):
                    prediction_formats = (
                        {"breakout_probability": "{:.1%}"}
                        if "breakout_probability" in ranked_predictions
                        else {}
                    )
                    st.dataframe(
                        ranked_predictions[preview_columns].head(50).style.format(
                            prediction_formats, na_rep="—"
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                st.download_button(
                    "Download ranked 2025 holdout predictions",
                    ranked_predictions.to_csv(index=False),
                    "breakout_holdout_2025_predictions.csv",
                    "text/csv",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"Could not display the 2025 holdout results: {exc}")

    default_season = (
        int(pd.to_numeric(model_data["season"], errors="coerce").max())
        if model_data is not None and not model_data.empty
        else CURRENT_SEASON
    )
    st.divider()
    st.markdown("### All-player performance and draft-value model")
    st.caption(
        "Separate QB/RB/WR/TE regressors project next-season PPR points per game for every player. "
        "A value candidate is someone the model expects to finish above his aggregate position rank or "
        "implied draft slot; prior starter status does not disqualify anyone."
    )
    value_prediction_season = st.number_input(
        "Value-model season",
        2000,
        2100,
        default_season,
        key="value-prediction-season",
    )
    value_context = (
        model_source,
        int(value_prediction_season),
        _frame_fingerprint(model_data),
    )
    if st.button(
        "Train performance and value model",
        type="primary",
        disabled=model_data is None,
        key="train-value-model",
    ):
        try:
            assert model_data is not None
            with st.spinner(
                "Training position models, walk-forward checks, and player explanations…"
            ):
                value_result = train_success_model(
                    model_data, int(value_prediction_season)
                )
            st.session_state["value_model_result"] = value_result
            st.session_state["value_model_context"] = value_context
        except Exception as exc:
            st.session_state.pop("value_model_result", None)
            st.session_state.pop("value_model_context", None)
            st.error(f"Could not train the value model: {exc}")

    value_result = st.session_state.get("value_model_result")
    saved_value_context = st.session_state.get("value_model_context")
    if value_result is not None and saved_value_context == value_context:
        st.markdown("#### Walk-forward accuracy by position")
        validation_summary = (
            value_result.validation.groupby("position", as_index=False)[
                ["mae", "rmse", "r2", "spearman"]
            ].mean()
            if not value_result.validation.empty
            else pd.DataFrame()
        )
        if not validation_summary.empty:
            st.dataframe(
                validation_summary.style.format(
                    {"mae": "{:.2f}", "rmse": "{:.2f}", "r2": "{:.3f}", "spearman": "{:.3f}"}
                ),
                width="stretch",
                hide_index=True,
            )

        historical_value_path = (
            ROOT / "output" / "analysis" / "value_backtest_2025_summary.csv"
        )
        historical_round_path = (
            ROOT / "output" / "analysis" / "value_backtest_2025_by_round.csv"
        )
        if historical_value_path.is_file():
            historical_value = pd.read_csv(historical_value_path).iloc[0]
            st.markdown("#### 2025 retrospective ADP value check")
            backtest_metrics = st.columns(4)
            backtest_metrics[0].metric(
                "Market players", f"{int(historical_value['market_players']):,}"
            )
            backtest_metrics[1].metric(
                "Model coverage", f"{float(historical_value['model_coverage']):.1%}"
            )
            backtest_metrics[2].metric(
                "All-player hit rate", f"{float(historical_value['actual_hit_rate']):.1%}"
            )
            backtest_metrics[3].metric(
                "Positive-edge precision",
                f"{float(historical_value['model_value_precision']):.1%}",
            )
            st.caption(
                "Development replay only: trained through 2024 and compared with archived 2025 FFC ADP. "
                "A hit is a final position rank better than preseason ADP position rank. The small precision "
                "lift is not a calibrated probability and keeps the market as an important prior."
            )
            if historical_round_path.is_file():
                with st.expander("2025 results by draft round"):
                    historical_rounds = pd.read_csv(historical_round_path)
                    st.dataframe(
                        historical_rounds[
                            [
                                "market_round",
                                "market_players",
                                "scored_players",
                                "actual_hit_rate",
                                "model_value_targets",
                                "model_value_hits",
                                "model_value_precision",
                            ]
                        ].style.format(
                            {
                                "actual_hit_rate": "{:.1%}",
                                "model_value_precision": "{:.1%}",
                            },
                            na_rep="-",
                        ),
                        width="stretch",
                        hide_index=True,
                    )

        factor_position = st.selectbox(
            "Explain factors for",
            ["QB", "RB", "WR", "TE"],
            index=2,
            key="value-factor-position",
        )
        position_importance = value_result.importance[
            value_result.importance["position"].eq(factor_position)
        ].head(15)
        left, right = st.columns([1, 1.35])
        with left:
            if not position_importance.empty:
                st.plotly_chart(
                    px.bar(
                        position_importance,
                        x="importance",
                        y="feature",
                        error_x="std",
                        orientation="h",
                        title=f"{factor_position} held-out PPG importance",
                        labels={"importance": "MAE increase when shuffled"},
                    ).update_layout(yaxis={"categoryorder": "total ascending"}),
                    width="stretch",
                )
                st.caption(
                    "Permutation importance is measured on the latest held-out season. Correlated inputs "
                    "share credit; importance is predictive, not causal."
                )
        with right:
            prediction_columns = [
                column
                for column in (
                    "player",
                    "position",
                    "predicted_ppg",
                    "prior_ppg",
                    "predicted_ppg_change",
                    "predicted_position_rank",
                    "prediction_interval_low_80",
                    "prediction_interval_high_80",
                    "team_prior_offense_rank",
                    "sos_ease_rank",
                    "sos_ease_percentile",
                )
                if column in value_result.predictions
            ]
            st.dataframe(
                value_result.predictions[prediction_columns].style.format(
                    {
                        "predicted_ppg": "{:.2f}",
                        "prior_ppg": "{:.2f}",
                        "predicted_ppg_change": "{:+.2f}",
                        "prediction_interval_low_80": "{:.2f}",
                        "prediction_interval_high_80": "{:.2f}",
                        "sos_ease_percentile": "{:.0f}",
                    },
                    na_rep="-",
                ),
                width="stretch",
                hide_index=True,
                height=440,
            )

        player_names = value_result.predictions["player"].dropna().astype(str).tolist()
        if player_names:
            default_player_index = next(
                (
                    index
                    for index, player in enumerate(player_names)
                    if player == "Jaxon Smith-Njigba"
                ),
                0,
            )
            explained_player = st.selectbox(
                "Player explanation",
                player_names,
                index=default_player_index,
                key="value-player-explanation",
            )
            player_prediction = value_result.predictions[
                value_result.predictions["player"].eq(explained_player)
            ].iloc[0]
            player_drivers = value_result.player_drivers[
                value_result.player_drivers["player"].eq(explained_player)
            ].sort_values("importance_rank")
            player_metrics = st.columns(5)
            player_metrics[0].metric(
                "Projected PPR/game", f"{float(player_prediction['predicted_ppg']):.2f}"
            )
            player_metrics[1].metric(
                "Prior PPR/game",
                f"{float(player_prediction['prior_ppg']):.2f}"
                if pd.notna(player_prediction.get("prior_ppg"))
                else "-",
            )
            player_metrics[2].metric(
                "Model position rank", f"{int(player_prediction['predicted_position_rank'])}"
            )
            player_metrics[3].metric(
                "Prior team offense rank",
                f"{int(player_prediction['team_prior_offense_rank'])}"
                if pd.notna(player_prediction.get("team_prior_offense_rank"))
                else "-",
            )
            player_metrics[4].metric(
                "Schedule ease rank",
                f"{int(player_prediction['sos_ease_rank'])}"
                if pd.notna(player_prediction.get("sos_ease_rank"))
                else "-",
            )
            st.dataframe(
                player_drivers[
                    [
                        "importance_rank",
                        "feature",
                        "feature_value",
                        "reference_value",
                        "predicted_ppg_effect",
                        "direction",
                    ]
                ].style.format({"predicted_ppg_effect": "{:+.2f}"}, na_rep="-"),
                width="stretch",
                hide_index=True,
            )
            st.caption(
                "Each player effect replaces one value with the historical position median/mode. "
                "It describes the fitted model, not what would causally happen if that statistic changed."
            )

        st.markdown("#### Consensus cost versus modeled value")
        board_for_value = st.session_state.get("tiered_board", pd.DataFrame())
        board_sources = tuple(st.session_state.get("tiered_board_sources", ()))
        board_config = st.session_state.get("tiered_board_config")
        if board_for_value.empty or board_config is None:
            st.info("Build an aggregate board first to calculate all-round value.")
        elif int(board_config[2]) != int(value_prediction_season):
            st.warning("The aggregate board season and value-model season must match.")
        elif board_config[0] != "PPR":
            st.warning("The current trajectory model predicts PPR points per game; use a PPR board.")
        else:
            try:
                value_assessment = build_value_assessment(
                    board_for_value,
                    value_result.predictions,
                    league_teams=int(board_config[1]),
                )
                ranked_value = value_assessment[
                    value_assessment["aggregate_rank"].notna()
                ].copy()
                value_metrics = st.columns(4)
                value_metrics[0].metric("Ranked players", f"{len(ranked_value):,}")
                value_metrics[1].metric(
                    "Value targets",
                    f"{ranked_value['value_category'].isin(['Round-plus value', 'Value target']).sum():,}",
                )
                value_metrics[2].metric(
                    "Market aligned",
                    f"{ranked_value['value_category'].eq('Market aligned').sum():,}",
                )
                value_metrics[3].metric(
                    "Overdraft risks",
                    f"{ranked_value['value_category'].eq('Overdraft risk').sum():,}",
                )
                value_view_columns = [
                    "aggregate_rank",
                    "adp",
                    "market_round",
                    "position_rank",
                    "adp_position_rank",
                    "expected_position_rank",
                    "player",
                    "position",
                    "predicted_ppg",
                    "predicted_position_rank",
                    "position_rank_value",
                    "draft_slot_value",
                    "probability_beat_expected_rank",
                    "value_score",
                    "team_prior_offense_rank",
                    "sos_ease_rank",
                    "value_category",
                    "recommendation",
                ]
                available_rounds = sorted(
                    int(value)
                    for value in ranked_value["market_round"].dropna().unique()
                )
                if available_rounds:
                    selected_rounds = st.multiselect(
                        "Draft rounds",
                        available_rounds,
                        default=available_rounds,
                        key="value-market-rounds",
                        help="Filter the value board by expected ADP/consensus draft round.",
                    )
                    displayed_value = ranked_value[
                        ranked_value["market_round"].isin(selected_rounds)
                    ]
                else:
                    displayed_value = ranked_value
                st.dataframe(
                    displayed_value[
                        [column for column in value_view_columns if column in ranked_value]
                    ].style.format(
                        {
                            "adp": "{:.1f}",
                            "market_round": "{:.0f}",
                            "predicted_ppg": "{:.2f}",
                            "position_rank_value": "{:+.0f}",
                            "draft_slot_value": "{:+.0f}",
                            "probability_beat_expected_rank": "{:.0%}",
                            "value_score": "{:.0f}",
                        },
                        na_rep="-",
                    ),
                    width="stretch",
                    hide_index=True,
                    height=520,
                )
                st.caption(
                    "The outperformance likelihood is centered at 50% when model and market agree and scaled "
                    "by historical walk-forward error; it has not been calibrated against historical ADP. "
                    "Positive draft-cost edge means the model values the player earlier than current ADP "
                    "(or weighted consensus when no ADP feed is available)."
                )
                case_path = ROOT / "output" / "analysis" / "jsn_2025_summary.csv"
                case_study = (
                    pd.read_csv(case_path) if case_path.is_file() else pd.DataFrame()
                )
                backtest_players_path = (
                    ROOT / "output" / "analysis" / "value_backtest_2025_players.csv"
                )
                if not case_study.empty and backtest_players_path.is_file():
                    backtest_players = pd.read_csv(backtest_players_path)
                    jsn_market = backtest_players[
                        backtest_players["market_player"]
                        .astype(str)
                        .str.contains("Jaxon Smith-Njigba", case=False, na=False)
                    ]
                    if not jsn_market.empty:
                        for column in (
                            "market_adp",
                            "market_position_rank",
                            "model_position_edge",
                            "actual_position_edge",
                            "hit",
                        ):
                            case_study.loc[case_study.index[0], column] = (
                                jsn_market.iloc[0].get(column)
                            )
                backtest_summary_path = (
                    ROOT / "output" / "analysis" / "value_backtest_2025_summary.csv"
                )
                backtest_buckets_path = (
                    ROOT
                    / "output"
                    / "analysis"
                    / "value_backtest_2025_value_buckets.csv"
                )
                backtest_rounds_path = (
                    ROOT / "output" / "analysis" / "value_backtest_2025_by_round.csv"
                )
                value_backtest_summary = (
                    pd.read_csv(backtest_summary_path)
                    if backtest_summary_path.is_file()
                    else pd.DataFrame()
                )
                value_backtest_buckets = (
                    pd.read_csv(backtest_buckets_path)
                    if backtest_buckets_path.is_file()
                    else pd.DataFrame()
                )
                value_backtest_rounds = (
                    pd.read_csv(backtest_rounds_path)
                    if backtest_rounds_path.is_file()
                    else pd.DataFrame()
                )
                value_pdf = _value_pdf_bytes(
                    value_assessment,
                    int(value_prediction_season),
                    board_config[0],
                    int(board_config[1]),
                    board_sources,
                    value_result.importance,
                    value_result.validation,
                    value_result.player_drivers,
                    case_study,
                    value_backtest_summary,
                    value_backtest_buckets,
                    value_backtest_rounds,
                )
                st.download_button(
                    "Download all-round value assessment PDF",
                    value_pdf,
                    f"all_round_value_assessment_{int(value_prediction_season)}.pdf",
                    "application/pdf",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"Could not build the value assessment: {exc}")

    st.divider()
    st.markdown("### Secondary first-starter model")
    st.caption(
        "Retained for comparison only. This older target finds a player's first observed starter-tier "
        "season; it is not the definition used for all-round draft value."
    )
    prediction_season = st.number_input("Season to predict", 2000, 2100, default_season)
    if st.button("Train first-starter model", disabled=model_data is None):
        try:
            assert model_data is not None
            result = train_breakout_model(model_data, int(prediction_season))
            st.session_state["model_result"] = result
            st.session_state["model_result_context"] = (model_source, int(prediction_season))
        except Exception as exc:
            st.error(str(exc))

    result = st.session_state.get("model_result")
    result_context = st.session_state.get("model_result_context")
    if result is not None and result_context == (model_source, int(prediction_season)):
        if not result.validation.empty:
            st.write("Walk-forward validation")
            st.dataframe(
                result.validation.style.format(
                    {
                        "roc_auc": "{:.3f}",
                        "average_precision": "{:.3f}",
                        "base_rate": "{:.3f}",
                        "ap_lift": "{:.2f}×",
                        "brier_score": "{:.4f}",
                        "log_loss": "{:.4f}",
                    }
                ),
                hide_index=True,
            )
            with st.expander("Probability calibration and position signal thresholds"):
                if not result.calibration.empty:
                    st.caption("Calibration is fitted only from chronological out-of-fold predictions.")
                    st.dataframe(result.calibration, hide_index=True, width="stretch")
                if not result.thresholds.empty:
                    st.caption("Thresholds maximize precision-weighted F0.5 on pre-prediction-season folds.")
                    st.dataframe(
                        result.thresholds.style.format({"threshold": "{:.1%}"}),
                        hide_index=True,
                        width="stretch",
                    )
        else:
            st.warning("Not enough distinct historical seasons for walk-forward metrics.")
        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                px.bar(
                    result.importance.head(12),
                    x="importance",
                    y="feature",
                    orientation="h",
                    title="Held-out-season permutation importance",
                ).update_layout(yaxis={"categoryorder": "total ascending"}),
                width="stretch",
            )
        with right:
            st.dataframe(
                result.predictions.style.format({"breakout_probability": "{:.1%}"}),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "Download predictions",
                result.predictions.to_csv(index=False),
                "breakout_predictions.csv",
                "text/csv",
                width="stretch",
            )

        st.divider()
        st.markdown("#### Aggregate cost vs breakout opportunity")
        board_for_risk = st.session_state.get("tiered_board", pd.DataFrame())
        board_sources = tuple(st.session_state.get("tiered_board_sources", ()))
        board_config = st.session_state.get("tiered_board_config")
        if board_for_risk.empty or board_config is None:
            st.info("Build an aggregate board first to unlock the combined risk report.")
        elif int(board_config[2]) != int(prediction_season):
            st.warning("The aggregate ranking season and model prediction season must match.")
        elif board_config[0] != "PPR":
            st.warning(
                "The production breakout target uses PPR fantasy points. Switch the aggregate board to PPR "
                "before generating the combined risk report."
            )
        else:
            try:
                full_assessment = build_risk_assessment(board_for_risk, result.predictions)
                ranked_assessment = full_assessment[full_assessment["aggregate_rank"].notna()].copy()
                unranked_watch = (
                    full_assessment[full_assessment["aggregate_rank"].isna()]
                    .sort_values("breakout_probability", ascending=False, na_position="last")
                    .head(25)
                )
                report_assessment = pd.concat(
                    [ranked_assessment, unranked_watch], ignore_index=True, sort=False
                )
                matched = int(ranked_assessment["breakout_probability"].notna().sum())
                established = int(
                    ranked_assessment.get(
                        "is_established", pd.Series(False, index=ranked_assessment.index)
                    )
                    .fillna(False)
                    .astype(bool)
                    .sum()
                )
                unmatched = int(
                    (
                        ranked_assessment["breakout_probability"].isna()
                        & ~ranked_assessment.get(
                            "is_established", pd.Series(False, index=ranked_assessment.index)
                        )
                        .fillna(False)
                        .astype(bool)
                    ).sum()
                )
                risk_a, risk_b, risk_c, risk_d = st.columns(4)
                risk_a.metric("Ranked players", f"{len(ranked_assessment):,}")
                risk_b.metric("Eligible scores", f"{matched:,}")
                risk_c.metric("Established / unmatched", f"{established:,} / {unmatched:,}")
                risk_d.metric("Unranked watches", f"{len(unranked_watch):,}")
                st.caption(
                    "Risk here means draft-cost disagreement for breakout-eligible players, not injury or "
                    "general bust probability. All market/model percentiles, gaps, and scores are calculated "
                    "within position. Established starters are explicitly marked as model-secondary."
                )
                risk_positions = st.multiselect(
                    "Risk positions",
                    ["QB", "RB", "WR", "TE"],
                    default=["QB", "RB", "WR", "TE"],
                )
                categories = list(dict.fromkeys(report_assessment["risk_category"].dropna().astype(str)))
                selected_categories = st.multiselect(
                    "Risk categories",
                    categories,
                    default=categories,
                )
                risk_view = report_assessment[
                    report_assessment["risk_category"].astype(str).isin(selected_categories)
                    & report_assessment["position"].astype(str).isin(risk_positions)
                ]
                risk_columns = [
                    "aggregate_rank",
                    "position_rank",
                    "player",
                    "team",
                    "position",
                    "tier",
                    "position_tier",
                    "breakout_probability",
                    "value_gap",
                    "risk_score",
                    "opportunity_score",
                    "risk_category",
                    "recommendation",
                ]
                st.dataframe(
                    risk_view[[column for column in risk_columns if column in risk_view]].style.format(
                        {
                            "breakout_probability": "{:.1%}",
                            "value_gap": "{:+.0f}",
                            "risk_score": "{:.0f}",
                            "opportunity_score": "{:.0f}",
                        },
                        na_rep="-",
                    ),
                    width="stretch",
                    hide_index=True,
                )
                st.session_state["risk_assessment"] = report_assessment
                risk_pdf = _legacy_risk_pdf_bytes(
                    report_assessment,
                    int(prediction_season),
                    board_config[0],
                    board_sources,
                    result.importance,
                    result.validation,
                )
                st.download_button(
                    "Download breakout risk assessment PDF",
                    risk_pdf,
                    f"breakout_risk_assessment_{int(prediction_season)}.pdf",
                    "application/pdf",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"Could not build the risk assessment: {exc}")

with methodology_tab:
    st.markdown(
        """
        **Consensus ranking.** Player names are normalized, but fuzzy matches are only suggested for review.
        The board reports weighted consensus, dispersion, best/worst rank, source coverage, and independent
        overall plus QB/RB/WR/TE ranks and tiers. High dispersion is useful: it tells you where expert opinion
        is least settled.

        **Value definition.** The primary model projects next-season PPR points per game separately for QB,
        RB, WR, and TE. A player is a value candidate when that projection is likely to beat his aggregate
        position rank and implied draft slot. Established stars, rebound candidates, and late-round depth
        players can all qualify; this is deliberately not limited to a first starter-caliber season.

        **Secondary first-starter target.** The older binary model remains available for comparison. It marks
        a player's first observed finish since 2012 inside QB/TE top 12 or RB/WR top 24. It is not used as the
        primary all-round draft-value definition.

        **Leakage controls and uncertainty.** The model accepts an explicit allowlist of prior-season stats,
        Next Gen Stats, team performance, preseason metadata, and target-season schedule structure. Opponents
        are graded only with prior-season results. Target-season outcomes and raw team identity are rejected.
        Every validation fold trains only on earlier seasons. The chance to beat market rank is an approximate
        ordering aid scaled by walk-forward error, not a calibrated betting probability.

        **NFL Next Gen Stats.** The real pipeline joins season summaries for passing, rushing, and receiving.
        NGS begins in 2016 and applies qualifying-volume thresholds, so missing metrics remain missing and
        separate coverage flags tell the model whether a player qualified.

        **Team and schedule context.** Prior-team offensive efficiency, volume, and rank are joined from
        nflverse team summaries. Position strength of schedule uses the upcoming opponent list and each
        opponent's prior-season PPR points allowed to that position. Historical team joins stay on the prior
        team unless a dated preseason roster snapshot is available.

        **Interpretation.** Held-out permutation importance and player baseline effects describe predictive
        usefulness in this dataset, not causality. Projections and value scores are decision support—not
        guarantees—and should be paired with injuries, transactions, vacated targets, coaching, depth chart,
        camp usage, and changing market cost.
        """
    )
