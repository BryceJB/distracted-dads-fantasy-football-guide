# Model Card: All-Player Draft Value

## Model and intended use

Distracted Dad's Fantasy Football Guide uses separate QB, RB, WR, and TE regression models to estimate next-season PPR points per game. The primary decision is not whether a player reaches a starter tier for the first time. It is whether the player's projected position rank is likely to beat his aggregate market position rank and implied overall draft slot.

The model supports fantasy draft preparation across every round. Established stars, rebound candidates, rookies, and late-round depth players can all appear as values. It should be combined with current injury, transaction, role, depth-chart, coaching, and market information.

## Target and value calculation

For target season `Y`:

1. Each position model predicts `fantasy_points_ppr_per_game_next`.
2. Predictions are ranked inside position.
3. The projected position rank is compared with the aggregate board's position rank.
4. The projected position rank is mapped back to the aggregate board to estimate an implied overall draft slot.
5. Positive position-rank and draft-slot gaps indicate value.
6. An approximate chance to beat market rank scales the projected PPG margin by chronological out-of-fold error.

The outperformance estimate is a ranking aid, not a calibrated betting probability. It assumes model errors are sufficiently comparable inside position and does not model correlated player outcomes.

## Data and timing

One row represents one target player-season. Inputs include:

- conventional player volume, production, rate, and efficiency from `Y-1`;
- NFL Next Gen Stats passing, rushing, and receiving summaries from `Y-1`;
- age, experience, height, weight, and draft capital;
- prior-team offensive volume, efficiency, rank, and percentile from `Y-1`;
- the known opponent list for `Y`, with every opponent graded by position-specific PPR points allowed in `Y-1` only;
- explicit coverage flags for missing prior, Next Gen, team, and schedule data.

Target-season outcomes, scores, realized team statistics, raw team identity, betting lines, quarterback starters, and arbitrary uploaded columns are not model features. Historical team context joins on the prior team; using the recorded target-season team would leak transactions or roster outcomes that were not necessarily known at the historical cutoff.

## Estimator

- Four `HistGradientBoostingRegressor` models, one for each fantasy position.
- Learning rate 0.05, 150 iterations, at most seven leaves, minimum five samples per leaf, and L2 regularization 2.0.
- Numeric median imputation with missingness indicators.
- Categorical most-frequent imputation and one-hot encoding.
- Deterministic random seed 42.

Every validation fold trains only on earlier target seasons. Final prediction models train on all labeled seasons before the requested prediction year.

## Evaluation

Mean chronological validation through the 2024 fold:

| Position | MAE (PPR/game) | RMSE | R2 | Spearman |
|---|---:|---:|---:|---:|
| QB | 4.33 | 5.66 | 0.462 | 0.634 |
| RB | 2.70 | 3.69 | 0.547 | 0.656 |
| WR | 2.45 | 3.28 | 0.612 | 0.716 |
| TE | 1.82 | 2.46 | 0.572 | 0.679 |

The production report also carries empirical 80% prediction intervals from chronological residuals. These intervals reflect historical model error but are not guaranteed coverage for a changing league environment.

### 2025 FFC ADP retrospective value diagnostic

`fantasy_draft/value_backtesting.py` provides a separate market-level replay. For 2025, the performance models train only on earlier seasons. Their 2025 position ranks are then joined by audited normalized player name plus position to a 12-team PPR Fantasy Football Calculator ADP snapshot. Outcomes are revealed only after predictions exist.

A strict market-outperformance hit requires `actual_position_rank < market_position_rank`; ties do not count. The uncalibrated value score is the signed model position-rank edge divided by market position rank. It orders development diagnostics but is not a probability.

| Diagnostic | Result |
|---|---:|
| FFC market rows | 206 |
| Model coverage | 98.5% (203 / 206) |
| Outcome coverage | 98.5% (203 / 206) |
| All-player strict outperformance hit rate (covered rows) | 41.4% (84 / 203) |
| Positive model-edge precision | 43.2% (35 / 81) |
| Top-25 value-score precision | 48.0% (12 / 25) |

The positive-edge group exceeded the all-player hit rate by only 1.8 percentage points. The top 25 exceeded it by 6.6 points but contains only 25 players. This is a retrospective, one-season development result with small observed uplift, not an untouched holdout, calibrated probability, or evidence that the model is successful. It needs repeated historical markets and a future pre-registered season before stronger claims are justified.

Fantasy Football Calculator team and bye fields are discarded before identity matching and analysis because historical endpoints may display current metadata. Only normalized player, fantasy position, and historical ADP are used from that market source.

## Explanations

Two complementary methods are exposed:

- **Held-out permutation importance:** the increase in next-season PPG MAE after one feature is shuffled in the latest validation season for that position.
- **Player baseline effect:** the prediction change when one player value is replaced by the historical position median or mode, with all other values held fixed.

Both are predictive model explanations, not causal effects. Correlated statistics share or obscure credit. A player baseline effect does not mean changing that statistic would cause the reported fantasy-point change.

## Jaxon Smith-Njigba 2025 case study

The performance model can score Smith-Njigba in 2025 because prior starter status does not exclude him. Fantasy Football Calculator priced him at ADP 33 and WR16; using 2024 inputs, the model ranked him WR14 and projected 14.19 PPR points per game. He finished WR2 at 21.17 PPR/game. Positive preseason signals included 14.88 prior PPR/game, 1,130 receiving yards, a 28.8% air-yard share, strong draft capital, and the seventh-easiest WR schedule by the implemented prior-year-points-allowed method.

The model missed the magnitude of the jump. Observed target share rose from 24.1% to 35.8% and air-yard share from 28.8% to 48.7%, while team passing volume fell. The result is consistent with role concentration, not team-volume expansion. Dated depth-chart exits, vacated targets, transactions, and coordinator changes are therefore high-priority future features.

This is a retrospective replay built with the current pipeline, not proof of a forecast published before the season.

## Secondary first-starter classifier

The project retains the earlier classifier as a secondary research view. Its label is a player's first observed QB/TE top-12 or RB/WR top-24 total-PPR finish since 2012. It excludes players with an earlier starter-tier finish and must not be interpreted as an all-player success, bust, or value score.

With the new team and schedule inputs, its 2025 development backtest contained 624 eligible players and 17 positives: ROC AUC 0.951, average precision 0.286 versus a 0.027 base rate, 10.49x lift, Brier score 0.0224, and 16 of 17 positives inside the top 100. Because 2025 informed earlier target and cohort corrections, this is not an untouched external holdout.

## Limitations

- Historical preseason roster assignment is approximated from the prior team; exact dated rosters are incomplete.
- Rookies and players without prior production have less individualized evidence.
- Next Gen Stats begins in 2016 and uses qualifying-volume thresholds.
- Position fantasy points allowed is noisy and schedule strength can change quickly with injuries and personnel turnover.
- The current team composite does not yet include dated coordinator, quarterback, offensive-line, or depth-chart changes.
- The model predicts PPR points per game, not games played, injury risk, replacement value, or league-specific lineup value.
- Current rankings and ADP are required to turn a performance projection into a value call.
- The only historical market-value replay currently documented is one 2025 FFC snapshot. Its positive-edge precision was only slightly above the all-player hit rate and may not generalize.
- Historical FFC team and bye metadata is not trusted or used; joins rely on audited normalized player name plus position.
- All evaluation is observational and historical; it cannot establish why a football outcome occurred.

## Responsible use

- Treat scores as shortlist and price-discipline tools.
- Review the prediction interval, market dispersion, and player-specific drivers.
- Check current health, role, transactions, and news before drafting.
- Re-run the aggregate board as market prices move.
- Review false positives, misses, and each position separately.
- Treat the 2025 FFC ADP result as development evidence only; do not advertise the 43.2% or 48.0% precision figures without the 41.4% all-player reference rate, sample sizes, and one-season caveat.
- Do not present model explanations as causal findings or guaranteed outcomes.
