# Data sources, terms, and attribution

Distracted Dad's Fantasy Football Guide is a local research tool. It caches provider data in `data/cache/` to reduce repeat requests, but downloaded responses, raw datasets, player-level predictions, and provider-derived reports are excluded from the Git repository.

Terms and documentation links below were reviewed on **August 25, 2026**. Provider rules can change; review the current terms before enabling a source, publishing analysis, or using the project commercially.

## Publication boundary

- The repository contains adapters and synthetic demo files, not downloaded provider payloads.
- `.streamlit/secrets.toml`, `data/cache/`, `output/`, `tmp/`, uploads, and imports are ignored.
- Public screenshots should show limited derived interface views, visible attribution, and no complete proprietary ranking table.
- A bring-your-own-key adapter does not grant redistribution rights to the returned data.
- The project is not affiliated with or endorsed by the NFL, NFL Next Gen Stats, ESPN, FantasyPros, MyFantasyLeague, Sleeper, Fantasy Football Calculator, GNG, or nflverse.

## Draft-board sources

### Fantasy Football Calculator

- **Signal:** crowd average draft position from mock drafts.
- **Formats:** standard, half-PPR, PPR, 2QB, dynasty, and rookie.
- **Refresh:** daily.
- **Authentication:** none.
- **Attribution:** [Fantasy Football Calculator](https://fantasyfootballcalculator.com/).
- **API guidance:** its [ADP REST API documentation](https://help.fantasyfootballcalculator.com/article/42-adp-rest-api) permits personal and commercial API use and requests attribution.
- **Historical value replay:** `scripts/backtest_value_2025.py` uses the provider's 2025 PPR, 12-team ADP snapshot as the market baseline for a retrospective development diagnostic.
- **Metadata boundary:** the backtest keeps only player name, fantasy position, and historical ADP. FFC team and bye fields are explicitly discarded because a historical endpoint may expose current metadata rather than an as-of-season value.
- **Identity boundary:** market rows join to model predictions and nflverse outcomes by normalized player name plus position, with a short explicit alias map. There is no team-based or fuzzy join.
- **Interpretation boundary:** the current result covers one market season. Its value score and reported precision are uncalibrated development diagnostics, not probabilities, betting signals, or proof of model success.
- **Repository treatment:** adapter code is tracked; cached responses and outputs are not.

### GNG Pigskin rankings

- **Signal:** independent formula/model-driven rankings.
- **Formats:** standard, half-PPR, and PPR.
- **Refresh:** daily.
- **Authentication:** none.
- **Attribution:** [The GNG rankings](https://www.thegng.us/ranks).
- **License:** the published boards are offered under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Modification notice:** the app normalizes player identity and columns, applies user-selected weighting, and combines GNG with other signals. The resulting consensus is modified analysis, not an original GNG board.
- **Repository treatment:** adapter code is tracked; downloaded rankings and derived reports are not.

### FantasyPros ECR and ADP — optional

- **Signal:** expert consensus rankings and average draft position.
- **Authentication:** official API key in `.streamlit/secrets.toml` or `FANTASYPROS_API_KEY`.
- **Setup:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and replace the placeholder.
- **Attribution:** [FantasyPros](https://www.fantasypros.com/).
- **Terms:** review the [FantasyPros API Terms of Use](https://api.fantasypros.com/public/v2/terms-of-use). Published terms distinguish personal/non-commercial API access, require key confidentiality and attribution, and restrict redistribution, sublicensing, and competitive use without an appropriate agreement.
- **Free-tier behavior:** a public API key may return only the top ten players. The app detects the provider's limited flag, displays a notice, and preserves source coverage so limited rows do not look like a full board.
- **Repository treatment:** only the bring-your-own-key adapter is tracked. Never publish the key, cached API responses, or aggregate outputs containing FantasyPros ranks without the rights to do so.

### MyFantasyLeague ADP — disabled by default

- **Signal:** public draft average pick from MyFantasyLeague leagues.
- **Authentication:** none for the endpoint used by the adapter.
- **Attribution:** [MyFantasyLeague](https://www.myfantasyleague.com/).
- **Terms caution:** current [MyFantasyLeague terms](https://home.myfantasyleague.com/terms.html) restrict caching, reproduction, publication, scraping, and data extraction of site material without permission. Older developer material is more permissive, creating ambiguity.
- **Application behavior:** the adapter remains available for authorized local use but is not selected by default. CLI refresh requires `--include-mfl`; PDF export requires `INCLUDE_MFL_SOURCE=1`.
- **Repository treatment:** no MFL responses or derived outputs are tracked. Obtain written or API-specific permission before public or commercial use.

### Sleeper player rank — experimental

- **Signal:** Sleeper's `search_rank` field from its documented player endpoint.
- **Refresh:** daily, matching Sleeper's request that clients cache the player directory rather than repeatedly download it.
- **Authentication:** none.
- **Attribution/documentation:** [Sleeper API](https://docs.sleeper.com/).
- **Terms:** Sleeper documents free non-commercial API use; commercial use requires contacting Sleeper.
- **Caveat:** `search_rank` is not documented as formal ADP. The app labels it experimental and gives it a lower default weight of 0.75.
- **Repository treatment:** adapter code is tracked; the large player cache is not.

### ESPN rankings — manual import only

- **Signal:** an ESPN ranking export or personal table the user is permitted to use.
- **Import:** upload CSV or paste `player, rank, position, team` data.
- **Automation:** intentionally disabled. The app does not scrape or automate ESPN ranking pages.
- **Repository treatment:** user imports remain local and ignored. Do not publish a complete ESPN ranking table without permission.

ADP, expert consensus, platform ordering, and independent model ranks are different signals. The application preserves source identity, coverage, and disagreement rather than treating them as interchangeable measurements.

## Performance-model sources

### nflverse player data

- **Source:** maintained releases from [`nflverse/nflverse-data`](https://github.com/nflverse/nflverse-data).
- **Use:** regular-season and weekly player summaries, regular-season team summaries, canonical player metadata keyed by GSIS player ID, and the maintained NFL schedule.
- **License:** generally [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/); review the repository's current license and source-specific notes.
- **Modification notice:** the pipeline filters offensive positions, joins metadata, shifts prior-season fields into target seasons, engineers player/team rates, calculates position fantasy points allowed, scores the upcoming opponent list with prior-season defenses, builds candidate cohorts, and trains statistical models. Generated features and predictions are modified analysis.
- **Attribution caution:** nflverse aggregates football data whose underlying rights may remain with the NFL or other owners. The repository excludes raw and derived player-level data by default.

### NFL Next Gen Stats

Passing, rushing, and receiving season summaries are loaded from nflverse releases and originate from NFL Next Gen Stats. Example metrics include:

- passing time to throw, air yards, aggressiveness, expected completion percentage, and CPOE;
- rushing time to line of scrimmage, efficiency, stacked-box rate, expected rushing yards, and RYOE;
- receiving cushion, separation, air-yards share, expected YAC, and YAC over expectation.

NGS uses qualification thresholds. Missing values remain missing and coverage flags indicate whether a player qualified. Only season `Y-1` NGS data may predict season `Y`.

NFL and NFL Next Gen Stats names and marks belong to their respective owners. This independent project is not sponsored by, endorsed by, or affiliated with the NFL.

### nflverse team statistics and schedule

- **Team summaries:** `stats_team_reg_Y.parquet` supplies completed-season offensive volume and efficiency.
- **Weekly position splits:** `stats_player_week_Y.parquet` supplies opponent and position PPR points used to estimate prior-season defensive allowance.
- **Schedule:** nflverse's maintained `games.csv` supplies the target-season regular-season opponent list.
- **Timing rule:** target season `Y` can use the known `Y` matchups, but no `Y` result, score, player statistic, team statistic, betting line, or realized opponent performance. Every opponent is graded only with `Y-1` data.
- **Historical team rule:** rows join prior-team context unless a dated preseason roster snapshot is available. The recorded outcome team is never used as a historical feature.
- **Attribution/documentation:** [nflverse team stats](https://nflreadr.nflverse.com/reference/load_team_stats.html) and [nflverse schedules](https://nflreadr.nflverse.com/reference/load_schedules.html).

## Position-relative outputs

The aggregate board produces overall and independent QB/RB/WR/TE ranks and tiers. The primary model projects PPR points per game independently by position. The combined report compares projected position rank with market position rank and model-implied draft slot for every player, then estimates an uncertainty-aware chance to beat market expectation. The separate 2025 FFC retrospective compares actual position finish with historical market position rank; ties count as misses, and the resulting value score is uncalibrated. Generated reports and backtest tables are local artifacts and inherit any publication restrictions attached to their input sources.

## Software dependencies

Direct Python dependencies use permissive open-source licenses. A concise inventory appears in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Those software licenses are separate from provider-data terms and from the license ultimately chosen for this project's own source code.
