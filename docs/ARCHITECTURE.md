# Architecture

Distracted Dad's Fantasy Football Guide is a local-first Python application with two analytical pipelines that meet in an all-player, position-aware draft-value assessment:

- a **market pipeline** that aggregates rankings and ADP;
- a **performance pipeline** that projects next-season PPR points per game from advanced player, team, and schedule context.

The earlier first-starter classifier remains as a secondary research view. It is not the primary definition of value.

## Design principles

1. **Know when every field becomes available.** Target season `Y` may use completed player/team data through `Y-1` and the known `Y` schedule, but opponents are graded only with `Y-1` performance.
2. **Validate forward through time.** Preprocessing, fitting, residual estimation, and explanations use chronological splits.
3. **Compare model and market separately.** The model predicts football performance; the aggregate board supplies draft price. Value exists only after those independent views are joined.
4. **Compare within position.** QB, RB, WR, and TE have separate models, ranks, tiers, error distributions, and value boundaries.
5. **Allow value in every round.** Prior starter status does not disqualify a player. "Breakout" means beating expected position rank or draft slot.
6. **Keep explanations honest.** Permutation importance and player baseline effects are predictive associations, not causal conclusions.
7. **Make generated data disposable.** Provider caches, nflverse snapshots, model tables, and PDFs are ignored and reproducible.

## Runtime flow

```mermaid
flowchart TB
    subgraph Market
        A[Ranking APIs, ADP, and uploads] --> B[Canonical ranking rows]
        B --> C[Weighted aggregate and uncertainty]
        C --> D[Overall and position tiers]
    end

    subgraph Performance
        E[nflverse player summaries] --> I[Target-season rows]
        F[NFL Next Gen Stats] --> I
        G[Prior team summaries] --> I
        H[Target schedule plus prior defense splits] --> I
        I --> J[Explicit preseason-safe allowlist]
        J --> K[Chronological QB/RB/WR/TE regressors]
        K --> L[Projected PPG, rank, intervals, and drivers]
    end

    D --> M[All-player market-value assessment]
    L --> M
    D --> N[Tiered rankings PDF]
    M --> O[All-round value PDF]
```

## Market pipeline

### Provider boundary - `fantasy_draft/sources.py`

Each adapter returns a canonical frame plus attribution, fetch time, and cache status. The app supports Fantasy Football Calculator, GNG, optional FantasyPros API feeds, disabled-by-default MyFantasyLeague, experimental Sleeper rank, CSV/paste uploads, and manual ESPN import.

The historical FFC value replay has a deliberately narrower provider boundary: it retains only player name, fantasy position, and historical ADP. FFC team and bye fields are discarded before matching or analysis because historical endpoints may show current metadata. Identity joins use normalized player name plus position, with explicit audited aliases rather than fuzzy matching.

### Aggregation - `fantasy_draft/rankings.py`

All source rows normalize to:

```text
player, team, position, rank, source
```

Source weights produce weighted consensus, while coverage, best/worst rank, and standard deviation preserve disagreement. Player names are normalized deterministically; fuzzy matches are suggestions, never silent merges.

### Tiers - `fantasy_draft/assessments.py`

`assign_ranking_tiers` finds material adjacent-rank cliffs with size guardrails. `add_position_tiers` repeats that operation independently inside QB, RB, WR, and TE.

## Performance data pipeline

### Target-season convention - `fantasy_draft/data_pipeline.py`

A row whose `season` is `Y` means:

- `prior_*`, `ngs_*`, and `team_prior_*` describe `Y-1`;
- `sos_*` uses the `Y` opponent list graded with `Y-1` position fantasy points allowed;
- `fantasy_points_ppr_per_game_next`, `fantasy_points_next`, and outcome ranks describe `Y` when known;
- future outcomes stay null.

Historical candidates come from prior-season participants plus documented rookies. A prior participant who records no target-season statistics remains in the data with a zero outcome, preventing survivorship bias.

### Team and schedule context - `fantasy_draft/team_context.py`

Prior offense features include plays/game, pass rate, passing and rushing yards/game, touchdowns/game, pass EPA/dropback, rush EPA/carry, total EPA/play, offense rank, and offense percentile.

Position SOS is built in four steps:

1. aggregate weekly player PPR points by opponent defense and QB/RB/WR/TE in `Y-1`;
2. convert each defense-position total to points allowed per game;
3. expand the regular-season `Y` schedule to one team-opponent row per game;
4. average each scheduled opponent's `Y-1` allowance and rank schedule ease inside position.

Historical player rows join context on `prior_team`. The recorded `team_next` is not used because it can reveal a transaction or roster result unavailable at the historical cutoff. Current predictions may use the currently known target team.

Schedule result, score, weather, quarterback starter, betting, and realized target-season fields are excluded.

## Primary modeling pipeline - `fantasy_draft/success_modeling.py`

### Target and estimator

Four `HistGradientBoostingRegressor` pipelines predict next-season PPR points per game, one per position. Numeric fields use median imputation plus missingness indicators; categorical fields use most-frequent imputation and one-hot encoding.

The safe schema comes from the positive allowlist in `fantasy_draft/modeling.py`. It includes documented player, Next Gen, team, schedule, and coverage fields. Raw identities, target outcomes, and arbitrary future columns are rejected.

### Chronological evaluation

For prediction season `Y`:

1. rows after `Y` are removed before feature discovery;
2. each validation fold trains strictly before its test season;
3. MAE, RMSE, R2, and Spearman rank agreement are saved by position and season;
4. out-of-fold residuals provide position error scales and empirical 80% intervals;
5. final position models train on every labeled row before `Y`;
6. held-out permutation importance uses the latest validation season;
7. player effects compare each value with the historical position median/mode.

### Value assessment - `fantasy_draft/assessments.py`

`build_value_assessment` joins projections to the aggregate board by normalized player and position. It produces:

- projected versus market position rank;
- model-implied overall rank;
- position-rank and draft-slot value;
- approximate probability of beating market expectation;
- value score and categories such as round-winning value, value target, market aligned, slight reach, and overdraft risk.

For a player with market position rank `r`, the probability calculation compares his projected PPG with the model PPG boundary immediately above `r`, scaled by chronological position error. It is an approximate ordering tool, not a calibrated probability model.

## Retrospective value backtesting - `fantasy_draft/value_backtesting.py`

The market-value replay is isolated from model fitting and provider retrieval:

1. `train_success_model` fits only on target seasons before the requested market season;
2. the provider adapter supplies a historical FFC ADP frame to the deterministic backtest core;
3. `normalize_ffc_adp` keeps player, position, and ADP while dropping provider team and bye metadata;
4. predictions and outcomes join independently to the market on normalized player name plus position;
5. outcomes are revealed only after the prediction table exists;
6. a strict hit requires actual position rank to beat market position rank, with ties counted as misses;
7. the signed, uncalibrated `value_score` ranks the model's position edge relative to market position rank.

The current 2025 development replay contains 206 FFC market rows with 98.5% model and outcome coverage. Across 203 covered players, 41.4% strictly beat market position rank. Positive model edges reached 43.2% precision, while the top 25 value scores reached 48.0%. These are small uplifts from one retrospective market season, not a success claim, calibrated probability, or untouched validation result.

`scripts/backtest_value_2025.py` owns network/cache access and writes player, summary, round, value-bucket, and model-validation CSVs to the ignored `output/analysis/` directory. Keeping dataframes at the module boundary makes the evaluation core deterministic and testable.

## Secondary first-starter pipeline

`fantasy_draft/modeling.py` and `fantasy_draft/backtesting.py` retain the original calibrated classifier. Its positive label is a first observed QB/TE top-12 or RB/WR top-24 total-PPR finish since 2012. It excludes prior starters and must not be used as an all-player downside or value score.

## Presentation and exports

- `app.py` coordinates data refresh, performance training, player explanations, market comparison, legacy analysis, and downloads.
- `fantasy_draft/pdf_reports.py` renders tiered rankings, the legacy first-starter report, and the all-round value report.
- `scripts/export_value_report.py` rebuilds the current value PDF.
- `scripts/jsn_case_study.py` reproduces the Smith-Njigba 2025 projection/miss analysis.
- `scripts/backtest_value_2025.py` reproduces the one-season 2025 FFC ADP value retrospective.

## Testing strategy

Tests cover source schemas, caching, ranking aggregation, tier stability, target timing, no-stat negatives, Next Gen joins, prior-team assignment, schedule leakage, schedule-ease direction, safe feature discovery, chronological regression, uncertainty outputs, all-player value categories, historical market normalization and joins, first-starter backtesting, and PDF generation.

Run everything with:

```powershell
.venv\Scripts\python -m pytest -q
```

## Extension priorities

- Store dated preseason roster and depth-chart snapshots.
- Add vacated targets, teammate target competition, coordinator, quarterback, and offensive-line changes only when their as-of dates are explicit.
- Add two-year trend features and validate them walk-forward.
- Add league-specific replacement value and starting-lineup constraints.
- Evaluate every change on later seasons and reserve the next untouched season for external confirmation.
