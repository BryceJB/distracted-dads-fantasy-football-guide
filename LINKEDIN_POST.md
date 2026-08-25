# Distracted Dad's Fantasy Football Guide - LinkedIn Showcase Draft

## Ready-to-post copy

I love fantasy football. I do not love spending an entire weekend reconciling six ranking sources, ADP, advanced stats, and breakout lists.

So I built **Distracted Dad's Fantasy Football Guide**: a local-first Python and Streamlit app for finding draft value at every position and in every round.

The workflow:

- Normalizes six ranking and ADP signals into overall and position-specific consensus tiers.
- Trains separate chronological QB, RB, WR, and TE models to project next-season PPR points per game.
- Adds NFL Next Gen Stats, prior-team offense, and position-specific strength of schedule.
- Compares projected position rank with market rank and draft cost.
- Exports tiered rankings and a position-based value/risk PDF for draft day.

The most important design change was redefining “breakout.” It does not have to be a player's first starter-caliber season. Draft value can be a second-year leap, a veteran rebound, an established star who falls too far, or a late-round role the market is underpricing.

Jaxon Smith-Njigba was a useful reality check. In a retrospective replay using only 2024 inputs, his market price was ADP 33 / WR16. The model ranked him WR14 and projected 14.19 PPR points per game. He finished 2025 as WR2 at 21.17.

The model saw the strong foundation, but missed the magnitude of his role expansion. His target share jumped from 24.1% to 35.8%, and his air-yard share from 28.8% to 48.7%. That exposed the next feature gap: dated depth charts, vacated targets, transactions, and coordinator context.

I also replayed the model against 2025 Fantasy Football Calculator ADP. Across 203 covered players, 41.4% beat their market position rank. Positive model edges reached 43.2% precision; the top 25 reached 48.0%. That is a modest retrospective result, not a victory lap—the scoring is still uncalibrated and the next untouched season is the real test.

Built with Python, Streamlit, pandas, scikit-learn, Plotly, ReportLab, nflverse, and NFL Next Gen Stats.

The repository is currently private, but I am happy to share a technical walkthrough of the methodology, model card, tests, and limitations.

I would love feedback from people working in sports analytics, ML evaluation, or fantasy-football tooling.

#Python #MachineLearning #SportsAnalytics #Streamlit #FantasyFootball

---

## Problem framing for a longer article or project page

Fantasy draft research has two connected problems:

1. **Market information is fragmented.** ADP, expert consensus, independent models, and platform rankings measure different things and use inconsistent names, positions, formats, and coverage.
2. **A performance projection is not a draft decision.** A player becomes a value only when his expected output is compared with his expected position rank and draft slot.

Distracted Dad's Fantasy Football Guide treats rankings as separate market signals rather than interchangeable truth. It preserves source coverage and disagreement, builds overall and position-specific tiers, projects next-season PPR points per game independently by position, and then compares the model's football view with the market's draft price.

The primary value definition applies to every player: projected position rank versus aggregate market position rank and the overall draft slot implied by that position rank. Prior starter status does not disqualify anyone. In this project, “breakout” is shorthand for outperforming cost, not necessarily reaching a starter tier for the first time.

---

## Technical approach

### Ranking pipeline

- Ranking adapters for Fantasy Football Calculator ADP, GNG rankings, FantasyPros ECR, FantasyPros ADP, MyFantasyLeague ADP, and Sleeper's experimental player-rank signal.
- Manual CSV/paste import for ESPN or another user-authorized source.
- Player-name, team, position, and rank normalization with alias suggestions rather than silent fuzzy merges.
- Configurable source weighting, consensus rank, dispersion, best/worst rank, and source-count coverage.
- Independent overall and QB/RB/WR/TE ranks and tiers.
- PDF exports for the tiered board and all-round draft-value assessment.

### Performance-model pipeline

- One chronological target-season row per player, including prior-season participants and documented rookies; historical players with no target-season statistics remain zero-outcome observations rather than silently disappearing.
- Prior-year conventional player volume, production, rates, and efficiency.
- Prior-year passing, rushing, and receiving NFL Next Gen Stats, with missingness and coverage retained explicitly.
- Prior-team offensive volume, efficiency, rank, and percentile.
- Target-season opponent list graded only with prior-season position fantasy points allowed; target-season results, scores, and realized opponent performance are excluded.
- Age, experience, size, draft capital, rookie status, and coverage flags.
- An explicit preseason-safe feature allowlist that rejects outcomes, arbitrary future columns, and historical target-team identity.
- Four regularized `HistGradientBoostingRegressor` pipelines, one each for QB, RB, WR, and TE.
- Walk-forward MAE, RMSE, R2, and Spearman rank agreement, with empirical prediction intervals from chronological out-of-fold residuals.
- Held-out permutation importance and player-specific baseline effects. Both are predictive explanations, not causal findings.

### All-round value assessment

The performance model and market board stay separate until the final assessment:

1. Project next-season PPR points per game within each position.
2. Convert those projections into QB/RB/WR/TE ranks.
3. Compare each projected position rank with the aggregate market position rank.
4. Map the projected position rank back to the market board to estimate an implied overall draft slot.
5. Use historical chronological error to estimate an approximate chance of beating market rank.
6. Assign draft-value categories such as round-winning value, value target, market aligned, slight reach, and overdraft risk.

The outperformance estimate is deliberately labeled approximate. It is not a calibrated probability, betting line, guarantee, injury forecast, or causal statement.

### 2025 FFC ADP retrospective value backtest

`fantasy_draft/value_backtesting.py` trains the position models only on earlier seasons, joins 2025 predictions to a 12-team PPR Fantasy Football Calculator ADP snapshot, and reveals outcomes only after predictions exist. The join uses audited normalized player name plus fantasy position. FFC team and bye metadata is discarded because historical endpoints may show current information.

The reproducible entry point is `scripts/backtest_value_2025.py`.

| Diagnostic | Result |
|---|---:|
| FFC market rows | 206 |
| Model and outcome coverage | 98.5% each (203 / 206) |
| All-player strict outperformance hit rate (covered rows) | 41.4% (84 / 203) |
| Positive model-edge precision | 43.2% (35 / 81) |
| Top-25 value-score precision | 48.0% (12 / 25) |

A strict hit requires actual position rank to beat market position rank; ties count as misses. Positive model edges improved on the all-player rate by only 1.8 percentage points. The top 25 improved by 6.6 points but is a small shortlist from one season. This is a retrospective development diagnostic, not untouched validation, calibrated probability, or a success claim.

### Chronological performance evaluation

Mean validation results through the 2024 fold:

| Position | MAE (PPR/game) | RMSE | R2 | Spearman rank correlation |
|---|---:|---:|---:|---:|
| QB | 4.33 | 5.66 | 0.462 | 0.634 |
| RB | 2.70 | 3.69 | 0.547 | 0.656 |
| WR | 2.45 | 3.28 | 0.612 | 0.716 |
| TE | 1.82 | 2.46 | 0.572 | 0.679 |

Every fold trains only on earlier target seasons. These results describe historical predictive error and rank agreement; they do not prove future-season performance.

### Jaxon Smith-Njigba 2025 retrospective

Fantasy Football Calculator priced Smith-Njigba at ADP 33 and WR16. Using 2024 inputs, the current pipeline ranked him WR14 and projected 14.19 PPR points per game for 2025. He finished WR2 at 21.17 PPR/game. The model saw several positive signals but did not anticipate the full increase in role concentration:

- targets: 137 to 163;
- receiving yards: 1,130 to 1,793;
- target share: 24.1% to 35.8%;
- air-yard share: 28.8% to 48.7%.

Team passing volume fell rather than expanded, so the miss was not simply a team-volume story. The case supports adding dated depth-chart exits, vacated targets, transactions, coordinator changes, and teammate competition when those inputs can be reconstructed without hindsight leakage.

This is a retrospective replay built with the current pipeline. It should not be described as a forecast published before the 2025 season, and the feature explanations should not be presented as proof of why the jump occurred.

### Secondary legacy classifier

The repository retains the earlier first-starter classifier as a secondary research view. Its label is a player's first observed QB/TE top-12 or RB/WR top-24 total-PPR finish since 2012, and it excludes players with an earlier observed starter-tier finish. It must not be used as the primary all-player value, downside, or bust score.

Its updated 2025 development backtest contains 624 eligible players and 17 positives: ROC AUC 0.951, average precision 0.286 against a 0.027 base rate, 10.49x lift, Brier score 0.0224, 8 of 17 positives in the top 25, 12 in the top 50, and 16 in the top 100.

Because analysis of 2025 informed target and cohort corrections, those legacy metrics are a development backtest, not an untouched external holdout. Historical candidate pools also approximate preseason availability from prior-year players plus rookies rather than exact archived preseason rosters.

---

## Tech stack

- **Application:** Python, Streamlit
- **Data:** pandas, NumPy, PyArrow/Parquet
- **Modeling:** scikit-learn HistGradientBoosting regression, chronological walk-forward evaluation, empirical residual uncertainty
- **Visualization:** Plotly and Streamlit dataframes
- **Reports:** ReportLab PDF generation
- **Collection and parsing:** requests, Beautiful Soup, lxml
- **Entity resolution:** deterministic normalization plus RapidFuzz alias suggestions
- **Testing:** pytest
- **Football data:** nflverse player and team summaries, weekly player splits, maintained schedules, and NFL Next Gen Stats passing, rushing, and receiving summaries
- **Draft signals:** Fantasy Football Calculator, GNG, FantasyPros, MyFantasyLeague, Sleeper, plus user-authorized manual imports

---

## Suggested LinkedIn carousel

Use a 4:5 document format, ideally 1080 x 1350 px per panel. Keep the headline and one key idea above the fold; avoid placing full data tables on a single slide.

### Panel 1 - Hero

**Headline:** I built a fantasy draft research lab

**Visual:** Clean crop of the app's consensus board with the title, source count, and overall/position tiers visible.

**Small caption:** Six ranking signals + position performance models + draft-day value PDFs.

**Alt text:** Distracted Dad's Fantasy Football Guide dashboard showing an aggregate fantasy-football ranking table with overall ranks, position ranks, tiers, and source coverage.

### Panel 2 - The problem

**Headline:** A projection only matters relative to price

**Visual:** Market ranks and ADP on one side, projected position performance on the other, joining into a player value row.

**Callouts:** Different formats; uneven coverage; ADP is not the same as expert rank; performance is not the same as value.

**Alt text:** Diagram showing separate fantasy ranking sources and a performance projection combining into one market-versus-model value comparison.

### Panel 3 - The aggregate board

**Headline:** Preserve disagreement instead of hiding it

**Visual:** Consensus board with consensus rank, dispersion, best/worst rank, and source count highlighted; include the position filter.

**Alt text:** Aggregate ranking table highlighting consensus rank, rank spread, best and worst source ranks, and the number of contributing sources.

### Panel 4 - Leakage-resistant performance modeling

**Headline:** Only use information available before the season

**Visual:** Timeline showing prior player and team statistics plus Next Gen Stats, then the known target schedule graded with prior defenses, then target-season projected PPR/game. Add badges for feature allowlist, four position models, and walk-forward validation.

**Alt text:** Timeline showing prior-season player, team, and Next Gen Stats plus a leakage-safe schedule rating flowing into four position-specific next-season performance models.

### Panel 5 - Value in every round

**Headline:** “Breakout” means beating the price

**Visual:** Three example player cards: an early-round star who slipped, a mid-round role-growth candidate, and a late-round depth value. Show market position rank, model position rank, and implied draft-slot gap.

**Small caption:** Prior starter status does not disqualify a player from being a value.

**Alt text:** Three fantasy players from different draft rounds whose model position ranks are better than their market ranks and implied draft slots.

### Panel 6 - The JSN reality check

**Headline:** A useful model should make its misses visible

**Visual:** FFC ADP 33 / WR16, model WR14, and actual WR2, alongside 14.19 projected versus 21.17 actual PPR/game and the large target-share increase.

**Footnote:** Retrospective replay with the current pipeline, not a forecast published before 2025. Feature effects are predictive, not causal.

**Alt text:** Jaxon Smith-Njigba retrospective showing FFC ADP 33 and WR16, model rank WR14, actual rank WR2, and the model's 14.19 versus actual 21.17 PPR points per game.

### Panel 7 - Draft-day output

**Headline:** Turn research into a usable draft sheet

**Visual:** Side-by-side crops of the position-tier PDF and all-round value PDF. Highlight market position rank, model position rank, implied draft-slot value, approximate chance to beat market expectation, and value category.

**Alt text:** Two landscape PDF reports showing position-based fantasy rankings and a market-versus-model assessment for finding value throughout a draft.

### Panel 8 - What comes next

**Headline:** The miss tells me what to build next

**Visual:** Four-item roadmap: dated depth charts and transactions; vacated targets and teammate competition; league-specific scoring; untouched future-season evaluation.

**Alt text:** Roadmap for Distracted Dad's Fantasy Football Guide listing role-change features, custom scoring, and future out-of-sample testing.

---

## Screenshot capture notes

- Use PPR consistently in every visible ranking and report.
- Prefer one clear position filter or representative overall view; do not overwhelm a panel with hundreds of rows.
- Capture the app at a readable browser zoom and crop away browser chrome unless the local app context adds value.
- Do not show `.streamlit/secrets.toml`, API keys, terminal environment variables, local usernames, or private filesystem paths.
- Do not imply that Sleeper `search_rank` is formal ADP; label it experimental if visible.
- If FantasyPros is visibly limited to ten free-tier players, retain the coverage notice or crop the provider rather than implying full-board coverage.
- Do not reproduce a complete proprietary ranking table. Show the derived interface and retain source attribution.
- Label JSN visuals “retrospective current-pipeline replay.”
- If showing the FFC value-backtest metrics, place the 41.4% all-player reference rate, sample sizes, and “one-season development replay” label beside the 43.2% and 48.0% precision figures.
- Do not imply historical FFC team or bye metadata informed the model or identity match; those fields are discarded.
- If legacy-classifier metrics appear, place “secondary 2025 development backtest” directly on the visual so the caveat cannot become detached.
- Label the market-outperformance likelihood “approximate” or “uncalibrated”; never present it as betting odds.

---

## Final pre-post checklist

- [ ] Re-run `scripts/jsn_case_study.py` and confirm the JSN numbers match the generated analysis files.
- [ ] Re-run `scripts/backtest_value_2025.py` and confirm the 206-row, 98.5%-coverage, 41.4%, 43.2%, and 48.0% values match the generated analysis files.
- [ ] Re-run `scripts/export_value_report.py` and inspect the all-round draft-value PDF.
- [ ] Confirm the primary target is described as next-season PPR points per game and the primary value decision as outperforming expected position rank and draft slot.
- [ ] State that established players remain eligible and that value can exist in every round.
- [ ] Describe the market-outperformance likelihood as approximate and uncalibrated, not as a betting probability or guarantee.
- [ ] Label the JSN example as a retrospective current-pipeline replay, not a forecast published before 2025.
- [ ] If publishing the 2025 FFC retrospective, state that it covers one development season, show the 41.4% reference rate and sample sizes, and describe the observed uplift as small rather than successful.
- [ ] State that historical FFC team and bye metadata was not used.
- [ ] Do not claim that importance or player effects prove why an outcome happened.
- [ ] If showing the legacy classifier, call it secondary, use the current metrics, retain the “development backtest” label, and say “first observed since 2012.”
- [ ] Do not describe any 2025 analysis as untouched confirmation of future-season performance.
- [ ] State that historical candidate pools use prior-year participants plus rookies rather than exact archived preseason rosters when discussing the legacy classifier.
- [ ] Verify all visible rankings use the same PPR setting and season.
- [ ] Refresh permitted ranking feeds or disclose the snapshot date.
- [ ] Check source attribution and redistribution terms; keep ESPN as a manual user-authorized import.
- [ ] Remove API keys, secrets, local usernames, private paths, and unrelated browser tabs from every screenshot.
- [ ] Check that no screenshot overstates FantasyPros free-tier coverage or Sleeper's experimental ranking signal.
- [ ] Add the supplied alt text, or a shorter equivalent, to every uploaded image.
- [ ] Export carousel panels at 1080 x 1350 px and verify text remains readable on a phone.
- [ ] Open every PDF and screenshot after export to check clipping, tiny text, and stale metrics.
- [x] Add the final feedback CTA and avoid linking to the private repository.
- [ ] Verify the linked repository has a clear README, setup instructions, attribution, and no committed credentials.
- [ ] Keep claims focused on chronological prediction error, rank agreement, transparent value comparison, and reproducibility - not guaranteed fantasy wins.
