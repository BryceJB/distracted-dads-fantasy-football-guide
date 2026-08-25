# Distracted Dad's Fantasy Football Guide

Draft preparation for people who love fantasy football but do not have all day to reconcile rankings, advanced metrics, and breakout hype.

This local-first Streamlit app combines multiple draft-ranking sources into one position-aware board, projects next-season performance with conventional stats, NFL Next Gen Stats, prior-team rankings, and strength of schedule, then identifies players likely to beat their expected position rank and draft slot.

## The concept

Fantasy advice usually arrives in disconnected pieces: expert rankings, ADP, advanced stats, breakout lists, and personal opinions. This project makes those inputs comparable and keeps the reasoning visible.

It has four connected layers:

1. **Consensus board** — normalize rankings from permitted APIs, public feeds, uploads, and manual ESPN imports; then calculate weighted consensus, uncertainty, position ranks, and tiers.
2. **Performance model** — train separate chronological QB/RB/WR/TE regressors to project next-season PPR points per game for every player, including established veterans.
3. **All-round value assessment** — compare projected position rank with consensus position rank and implied overall draft slot. A "breakout" means outperforming cost, not necessarily a first starter-caliber season.
4. **Draft deliverables** — export ranked CSVs plus tiered-ranking and all-player value PDFs for use on draft day.

```mermaid
flowchart LR
    A[Ranking APIs and uploads] --> B[Normalize names, teams, positions, ranks]
    B --> C[Weighted consensus and uncertainty]
    C --> D[Overall and position tiers]
    E[nflverse player seasons] --> F[Leakage-safe target-season dataset]
    G[NFL Next Gen Stats] --> F
    M[Prior team stats and target schedule] --> F
    F --> H[Chronological position performance models]
    H --> I[Projected PPG, rank, uncertainty, and drivers]
    D --> J[All-player draft-value assessment]
    I --> J
    D --> K[Tiered rankings PDF]
    J --> L[All-round value PDF]
```

## What is working

- Six built-in ranking signals: Fantasy Football Calculator ADP, GNG rankings, FantasyPros ECR and ADP, MyFantasyLeague ADP, and Sleeper's experimental player rank.
- CSV uploads, pasted rankings, and a manual ESPN import lane that avoids prohibited automated extraction.
- Weighted aggregate ranks with dispersion, coverage, overall tiers, and independent QB/RB/WR/TE tiers.
- A reproducible 2012–2026 nflverse dataset with prior-season features, 41 Next Gen Stats fields, 16 prior-team/SOS fields, and coverage flags.
- Separate regularized HistGradientBoosting performance models for QB, RB, WR, and TE, evaluated only on later seasons.
- Position-level walk-forward MAE, RMSE, R2, Spearman ranking agreement, empirical prediction intervals, held-out permutation importance, and player-specific baseline effects.
- An all-player value board that estimates who can beat market position rank and implied draft slot in every round.
- The older first-starter breakout classifier remains available as a secondary research view.
- CSV and PDF exports for draft preparation.

## All-player performance model

For target season `Y`, each position model uses only player and team performance from `Y-1`. The known `Y` opponent list is allowed, but every opponent is graded only with `Y-1` position fantasy points allowed. The model predicts PPR points per game, converts that projection to a position rank, and compares it with aggregate market rank.

Mean chronological validation through the 2024 fold:

| Position | MAE (PPR/game) | RMSE | R2 | Spearman rank correlation |
|---|---:|---:|---:|---:|
| QB | 4.33 | 5.66 | 0.462 | 0.634 |
| RB | 2.70 | 3.69 | 0.547 | 0.656 |
| WR | 2.45 | 3.28 | 0.612 | 0.716 |
| TE | 1.82 | 2.46 | 0.572 | 0.679 |

The market-outperformance probability is an uncertainty-aware ranking aid based on historical walk-forward error. It is not a calibrated betting probability.

### Jaxon Smith-Njigba case study

The new model can score established players, which the first-starter classifier could not do. In the 2025 Fantasy Football Calculator market snapshot, Jaxon Smith-Njigba had **ADP 33 / WR16**. Replayed with 2024 inputs, the model ranked him **WR14** and projected **14.19 PPR/game**; he finished **WR2** at **21.17 PPR/game**. The model did see strong positive evidence in his 14.88 prior PPR/game, 1,130 receiving yards, 28.8% air-yard share, WR9 total finish, and a favorable WR schedule (7th-easiest by this method). It still missed the magnitude of the jump.

The observed mechanism was role concentration: his targets rose from 137 to 163, target share from 24.1% to 35.8%, and air-yard share from 28.8% to 48.7%, even while Seattle's team passing volume fell. That is a useful limitation, not something to hide: dated depth charts, vacated targets, transactions, and coordinator context are the next important preseason features.

## 2025 FFC ADP value retrospective

The all-player value backtest trained the performance models only on seasons before 2025, joined their 2025 position ranks to a 12-team PPR Fantasy Football Calculator ADP snapshot, and then revealed 2025 outcomes. A strict hit means the player's actual position finish was better than his FFC market position rank; ties are misses.

| Diagnostic | Result |
|---|---:|
| FFC market rows | 206 |
| Model and outcome coverage | 98.5% each (203 / 206) |
| All-player strict outperformance hit rate (covered rows) | 41.4% (84 / 203) |
| Positive model-edge precision | 43.2% (35 / 81) |
| Top-25 value-score precision | 48.0% (12 / 25) |

This is a **retrospective, one-season development diagnostic**, not a success claim or untouched validation. Positive model edges improved on the all-player hit rate by only 1.8 percentage points, while the top 25 improved by 6.6 points on a small sample. The value score is an uncalibrated ranking heuristic, not a probability or betting signal. FFC team and bye metadata are not used because a historical page may expose current metadata.

## Secondary first-starter development backtest

The retained classifier trained on target seasons **2013–2024** and ranked **624 eligible 2025 candidates**. It found 17 first observed starter-tier finishes with ROC AUC **0.951**, average precision **0.286** against a **0.027** base rate (10.49x lift), and recovered 8 in its top 25, 12 in its top 50, and 16 in its top 100.

> **Evaluation note:** 2025 informed target and cohort corrections, so this is a development backtest, not a still-untouched independent holdout. A future season is required for external confirmation.

## Quick start

Requirements: Python 3.12+ and Windows, macOS, or Linux.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
streamlit run app.py
```

The committed demo files let the interface open without private credentials or downloaded caches. Add a FantasyPros key only if you want those optional feeds:

```toml
FANTASYPROS_API_KEY = "your-key-here"
```

`.streamlit/secrets.toml` is ignored by Git. Never commit the real key.

## Build the real data snapshot

Downloaded provider files and nflverse datasets are deliberately excluded from the repository. Rebuild them locally with:

```powershell
.venv\Scripts\python scripts\refresh_data.py --season 2026
```

This populates `data/cache/` and creates the production model snapshot. Source details, attribution, caching behavior, and import restrictions are documented in [SOURCES.md](SOURCES.md).

## Reproduce the secondary first-starter backtest

```powershell
.venv\Scripts\python scripts\backtest_2025.py
```

The command exports overall, position, top-K, walk-forward, and player-level tables for the legacy classifier to `output/backtests/`. Generated predictions and provider-derived reports are local artifacts and are not committed.

To reproduce the separate all-player 2025 FFC ADP value retrospective:

```powershell
.venv\Scripts\python scripts\backtest_value_2025.py
```

It writes player, summary, round, value-bucket, and model-validation tables to `output/analysis/`. The outputs are local development artifacts and are not committed.

## Model design

- **Primary target:** next-season PPR points per game for every QB, RB, WR, and TE.
- **Value definition:** projected position rank versus aggregate position rank and the overall draft slot implied by that position rank. Any player can be a value.
- **Features:** an explicit preseason-safe allowlist covering age/experience, draft context, `prior_*` conventional volume/efficiency, `ngs_*` passing/rushing/receiving metrics, prior-team offense, and position-specific schedule ease.
- **Team timing:** offense features use `Y-1`; target-season `Y` opponents are graded only with `Y-1` results. Historical context joins on the prior team to avoid leaking a target-season transaction.
- **Estimator:** four regularized HistGradientBoosting regressors, one per position.
- **Uncertainty:** empirical 80% intervals and market-outperformance estimates use chronological out-of-fold residuals.
- **Interpretability:** position-level permutation importance is measured on a held-out season; player effects compare one value with the historical position median/mode. Neither is causal.
- **Secondary target:** the older calibrated classifier still estimates a first observed QB/TE top-12 or RB/WR top-24 finish for research comparison.

## Repository map

| Path | Purpose |
|---|---|
| `app.py` | Streamlit interface and session workflow |
| `fantasy_draft/sources.py` | Permitted provider adapters, validation, attribution, and HTTP caching |
| `fantasy_draft/rankings.py` | Player normalization, source aggregation, and name-match review |
| `fantasy_draft/data_pipeline.py` | nflverse and Next Gen Stats loading, target-season joins, feature engineering, and labels |
| `fantasy_draft/team_context.py` | Prior-team offense and leakage-safe position strength-of-schedule features |
| `fantasy_draft/modeling.py` | Safe feature selection, chronological training, calibration, thresholds, and importance |
| `fantasy_draft/success_modeling.py` | Position performance regressors, validation, uncertainty, and player explanations |
| `fantasy_draft/backtesting.py` | Leakage-safe season holdouts and overall/position/top-K metrics |
| `fantasy_draft/value_backtesting.py` | Retrospective market/model/outcome joins and uncalibrated value diagnostics |
| `fantasy_draft/assessments.py` | Overall/position tiers plus market-versus-performance value categories |
| `fantasy_draft/pdf_reports.py` | Draft-board, legacy risk, and all-player value PDF rendering |
| `scripts/refresh_data.py` | Rebuild rankings caches and the real model snapshot |
| `scripts/backtest_2025.py` | Reproduce and export the 2025 development backtest |
| `scripts/backtest_value_2025.py` | Reproduce the one-season 2025 FFC ADP value retrospective |
| `scripts/export_reports.py` | Regenerate the tiered board and legacy first-starter risk PDF |
| `scripts/export_value_report.py` | Rebuild the all-round draft-value PDF |
| `scripts/jsn_case_study.py` | Reproduce the 2025 Smith-Njigba projection/miss analysis |
| `tests/` | Unit and integration coverage for sources, leakage controls, modeling, reports, and backtesting |
| `docs/ARCHITECTURE.md` | Detailed component and data-flow explanation |
| `docs/MODEL_CARD.md` | Intended use, evaluation, limitations, and responsible interpretation |
| `LINKEDIN_POST.md` | Showcase post draft, visual plan, alt text, and publishing checklist |

## Test suite

```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest -q
```

The suite covers chronological splits, future-field traps, legacy first-breakout labels, next-season performance projection, prior-team and schedule timing, all-player value categories and retrospective joins, no-stat negatives, position thresholds, source adapters, and PDF generation.

## Responsible use and limitations

- This is decision support, not a guarantee, betting system, injury model, or causal explanation engine.
- Historical preseason rosters are approximated from prior-year participants plus rookies because exact point-in-time roster snapshots are not part of the source bundle.
- The 2025 FFC ADP comparison covers one historical market and is a retrospective development diagnostic; its small uplift may not repeat in another season, scoring format, league size, or ranking source.
- For the secondary classifier, careers beginning before 2012 are left-censored, so “first breakout” means first observed within the available history.
- Next Gen Stats begins in 2016 and has qualification thresholds. Missing values remain missing and separate coverage flags preserve that information.
- Historical team context joins on the prior team because exact dated preseason rosters are not yet complete. Current transactions, injuries, coaching changes, depth charts, vacated targets, and news still require human review.
- Respect each provider's terms. Use official APIs or manual imports where automated extraction is not authorized.

## Project status

The application, reproducible backtests, team/SOS pipeline, all-player value report, and test suite are working locally. Logical next steps are dated roster/depth-chart snapshots, vacated-target and coordinator features, league-specific scoring targets, automated refresh jobs, and evaluation on the next genuinely untouched season.
