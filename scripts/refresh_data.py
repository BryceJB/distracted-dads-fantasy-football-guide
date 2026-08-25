"""Refresh Distracted Dad's Fantasy Football Guide source cache."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fantasy_draft.data_pipeline import DEFAULT_CACHE_DIR, build_breakout_dataset
from fantasy_draft.sources import (
    fetch_fantasypros_adp,
    fetch_fantasypros_rankings,
    fetch_ffc_adp,
    fetch_gng_rankings,
    fetch_mfl_adp,
    fetch_sleeper_rankings,
)


def _fantasypros_key() -> str:
    environment_key = os.environ.get("FANTASYPROS_API_KEY", "").strip()
    if environment_key:
        return environment_key
    secrets_path = PROJECT_ROOT / ".streamlit" / "secrets.toml"
    try:
        values = tomllib.loads(secrets_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return ""
    return str(values.get("FANTASYPROS_API_KEY", "")).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--start-season", type=int, default=2012)
    parser.add_argument("--scoring", choices=["ppr", "half-ppr", "standard"], default="ppr")
    parser.add_argument("--teams", type=int, choices=[8, 10, 12, 14], default=12)
    parser.add_argument("--force", action="store_true", help="Ignore cached provider files.")
    parser.add_argument("--skip-rankings", action="store_true")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument(
        "--include-mfl",
        action="store_true",
        help="Enable MyFantasyLeague only for authorized local use after reviewing its terms.",
    )
    args = parser.parse_args()

    if not args.skip_rankings:
        results = []
        loaders = [
            ("Fantasy Football Calculator", lambda: fetch_ffc_adp(args.scoring, args.teams, args.season, force_refresh=args.force)),
            ("GNG", lambda: fetch_gng_rankings(args.scoring, force_refresh=args.force)),
            ("Sleeper", lambda: fetch_sleeper_rankings(force_refresh=args.force)),
        ]
        if args.include_mfl:
            loaders.append(
                (
                    "MyFantasyLeague",
                    lambda: fetch_mfl_adp(
                        args.scoring,
                        args.teams,
                        args.season,
                        force_refresh=args.force,
                    ),
                )
            )
        for label, loader in loaders:
            try:
                results.append(loader())
            except Exception as exc:
                print(f"{label} refresh failed: {exc}")
        fantasypros_key = _fantasypros_key()
        if fantasypros_key:
            fantasypros_scoring = {"ppr": "PPR", "half-ppr": "HALF", "standard": "STD"}[args.scoring]
            fantasypros_loaders = [
                ("FantasyPros ECR", fetch_fantasypros_rankings),
                ("FantasyPros ADP", fetch_fantasypros_adp),
            ]
            for label, loader in fantasypros_loaders:
                try:
                    results.append(
                        loader(
                            fantasypros_key,
                            args.season,
                            fantasypros_scoring,
                            force_refresh=args.force,
                        )
                    )
                except Exception as exc:
                    print(f"{label} refresh failed: {exc}")
        else:
            print("FantasyPros skipped: no API key in .streamlit/secrets.toml or FANTASYPROS_API_KEY.")
        if results:
            cached = ", ".join(f"{result.spec.label} ({len(result.frame)})" for result in results)
            print(f"Rankings cached: {cached}")
        else:
            print("No ranking source refreshed successfully.")

    if not args.skip_model:
        data = build_breakout_dataset(
            start_season=args.start_season,
            last_completed_season=args.season - 1,
            predict_season=args.season,
            cache_dir=DEFAULT_CACHE_DIR,
            refresh=args.force,
        )
        destination = (
            Path(DEFAULT_CACHE_DIR)
            / f"breakout_{args.start_season}_{args.season}.parquet"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        data.to_parquet(destination, index=False)
        ngs_features = sum(column.startswith("ngs_") for column in data.columns)
        context_features = sum(
            column.startswith(("team_prior_", "sos_")) for column in data.columns
        )
        candidates = int(data["season"].eq(args.season).sum())
        print(
            f"Model snapshot saved: {destination} ({len(data):,} rows, "
            f"{ngs_features} NGS features, {context_features} team/SOS features, "
            f"{candidates:,} candidates)"
        )


if __name__ == "__main__":
    main()
