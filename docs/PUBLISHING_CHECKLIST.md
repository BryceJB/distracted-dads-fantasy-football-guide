# Public-release checklist

The initial GitHub repository is intentionally private. Complete this checklist before changing visibility or attaching the repository to a public LinkedIn post.

## Code and licensing

- [ ] Choose the project code license deliberately (for example MIT or Apache-2.0) and add its complete `LICENSE` text.
- [ ] Confirm `THIRD_PARTY_NOTICES.md` still matches direct dependencies.
- [ ] Run the full test suite on the exact commit being published.
- [ ] Re-run `scripts/backtest_value_2025.py` on the exact data snapshot used for any published 2025 FFC metrics.
- [ ] Confirm GitHub Actions passes on `main`.

## Credentials and private data

- [ ] Confirm `.streamlit/secrets.toml` is ignored and absent from Git history.
- [ ] Review `git status --ignored` and the complete staged diff.
- [ ] Search tracked files for tokens, private keys, email addresses, and local absolute paths.
- [ ] Enable GitHub secret scanning and push protection where available.

## Provider/data rights

- [ ] Keep `data/cache/`, `output/`, `tmp/`, uploads, and imports untracked.
- [ ] Do not publish cached FantasyPros, MyFantasyLeague, Sleeper, or other provider payloads.
- [ ] Do not publish complete proprietary ranking tables or provider-derived PDFs without permission.
- [ ] Keep MyFantasyLeague disabled by default unless current permission is resolved.
- [ ] Preserve visible Fantasy Football Calculator, GNG, FantasyPros, Sleeper, nflverse, and NFL Next Gen Stats attribution where their data informs a public artifact.
- [ ] Confirm the historical FFC value replay uses only player, position, and ADP; do not describe provider team or bye metadata as historical inputs because those fields are discarded.
- [ ] Recheck every provider's current terms immediately before public release or commercial use.

## Claims and screenshots

- [ ] Describe the primary model as four position-specific next-season PPR-points-per-game regressors, not as a first-starter classifier.
- [ ] Define primary value as projected position rank versus aggregate market position rank and implied overall draft slot; make clear that established players remain eligible and value can exist in every round.
- [ ] Call the market-outperformance likelihood approximate and uncalibrated; do not present it as betting odds, injury risk, or a guarantee.
- [ ] Label the Jaxon Smith-Njigba example a retrospective replay with the current pipeline, not a forecast published before the 2025 season.
- [ ] If citing the 2025 FFC retrospective, include its scope and reference rate: 206 market rows, 98.5% model/outcome coverage, and a 41.4% all-player strict outperformance hit rate across covered rows.
- [ ] Present 43.2% positive-edge precision as only a 1.8-point uplift over 41.4%, and 48.0% top-25 precision as a 25-player result only 6.6 points above that reference rate.
- [ ] Call the FFC result retrospective, one-season, development-only, and uncalibrated; do not call the modest uplift proof of model success or generalization.
- [ ] If showing JSN's market comparison, use FFC ADP 33 / WR16, model WR14, and actual WR2, and keep the retrospective label attached.
- [ ] Do not describe permutation importance or player baseline effects as causal explanations of player success.
- [ ] If publishing the legacy classifier, label it **secondary**, call the corrected 2025 result a **development backtest**, and say “first observed since 2012.”
- [ ] Keep the approximate historical-cohort limitation visible anywhere the legacy classifier appears.
- [ ] Remove browser chrome, API keys, terminal paths, local usernames, and unrelated tabs from screenshots.
- [ ] Use fictional demo rankings or a small authorized derived view rather than a complete provider board.
- [ ] Add useful alt text to every image or carousel panel.

## Repository presentation

- [ ] Replace the placeholder GitHub link in `LINKEDIN_POST.md`.
- [ ] Add one safe application screenshot or purpose-built social graphic to `docs/assets/`.
- [ ] Add repository topics such as `fantasy-football`, `sports-analytics`, `machine-learning`, `streamlit`, and `python`.
- [ ] Decide whether to publish a hosted demo; a public source repository alone does not expose the local Streamlit app.
