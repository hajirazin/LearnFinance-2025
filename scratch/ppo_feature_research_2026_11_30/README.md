# PPO Discovery feature study

The study compares two learning objectives on an audited 362-stock
research cohort. It starts with features appropriate to each objective
and expands the candidate set beyond the Alpha Allocation V1/V2
research inputs. All performance comparisons use 90 matched weekly
holding periods from January 6, 2025 through September 28, 2026.
These market dates have appeared in prior research.

## What each stage learns

- **Temporal encoder.** The model sees 250 daily sessions ending at the
  last completed session on or before the preceding Friday. Its stock
  target is the log return between the next two weekly rebalance opens.
  Weekly cross-sectional Spearman rank IC is primary. Equal-weight
  top-15 gross return and forecast MAE show the economic and magnitude
  implications. The daily close-to-close return is an input channel.
- **PPO portfolio policy.** The policy sees the frozen temporal embedding,
  causal price and risk features, the Monday 09:00 New York news window,
  and its own pre-trade holdings. It chooses the stocks, weights, and cash
  before the first exchange session opens. Each variant carries forward
  its own after-cost, drifted holdings. Use stock simple returns
  `r_i = next_open / entry_open - 1` and portfolio test outcome
  `log(1 + sum(w_i * r_i) - cost / NAV)`.
  The policy trains with the repository's concentration penalty and
  IBKR Singapore Tiered cost model on a USD 10,000 base. The economic
  comparison uses realized net log returns before the training penalty.
  Actual fill-to-fill returns are appropriate for a later prospective
  comparison.
- **Weight sizing.** Apply learned PPO, equal, inverse-volatility and HRP
  sizing to the same selections and cash targets from each canonical
  policy seed. Each sizing comparator maintains its own after-cost book.
  This comparison holds the selection and cash decisions fixed and
  measures what weighting itself adds. Full policy ablations allow the
  decisions to change.

Fit scalers and the HMM on the training fold. Use 260 weeks in 2018–2022
for fitting and 104 weeks in 2023–2024 for temporal checkpoint selection.
Purge transitions crossing fold boundaries. Within each test week,
average the seed-specific differences before the block bootstrap. Use
eight-week moving blocks for the primary 95% intervals and four- and
13-week blocks for sensitivity. Adjust the primary tests within each
comparison family using Holm. The [protocol](PROTOCOL.md) records the
initial hypotheses and targeted follow-ups.

## Temporal ranking results

The first pass considered four current channels and six additions across
liquidity, momentum and risk. A separate redundancy check screened
the overnight gap before fitting. The larger follow-up tested the
individual current channels. Higher IC is better.

| Input set | Mean rank IC | Mean gross top-15 weekly return | Log-return MAE |
|---|---:|---:|---:|
| Current four channels, first pass | 0.0145 | 0.56% | 4.65 pp |
| Close returns alone, first pass | 0.0309 | 1.10% | 4.50 pp |
| Broad ten-channel set, first pass | 0.0151 | 0.75% | 4.74 pp |
| Current four channels, three-seed follow-up | 0.0223 | 0.76% | 4.25 pp |
| Close returns alone, three-seed follow-up | 0.0280 | 1.11% | 4.37 pp |
| Close returns and intraday range, three-seed follow-up | 0.0290 | 0.99% | 4.03 pp |

Close-only led the first pass. In the follow-up, close plus intraday
range led on IC and MAE while close-only led on top-15 gross return.
The paired close-only minus four-channel IC difference was +0.0057
with a 95% interval of −0.0111 to +0.0255 in the follow-up. No
comparison cleared Holm at 5% in either ranking pass. Retain
close-only as the simplest challenger and close plus intraday range
as the next candidate. The separate expansion groups also have
uncertain incremental effects. [First ranking pass](ranking_results.json) ·
[Three-seed follow-up](ranking_core_results.json)

The overnight gap equals close-to-close log return minus intraday
open-to-close log return, within 0.000000060 of floating-point
error. It adds no raw information when both channels are present.
Twenty-day volatility and downside volatility were strongly related
(Spearman 0.868) and can still convey different tail behavior.
Use the grouped refits to evaluate these overlapping inputs.
The standardized Ridge coefficients on five- and 20-session
averages describe conditional associations in the linear model.
The matched refits measure their contribution to the neural ranker. [Channel
correlations and Ridge coefficients](ranking_results.json)

## Allocation results

The broad policy has 21 stock-level inputs and 11 global inputs in
addition to the frozen temporal embedding. It adds risk and covariance
proxies, liquidity, breadth, raw VIX features and news diagnostics
to the canonical feature families. The main pass removes one group
at a time and compares the resulting policies on the same weeks.

| Policy | First pass net CAGR | Larger-budget net CAGR | Larger-budget Sharpe | Larger-budget max drawdown |
|---|---:|---:|---:|---:|
| Canonical input families | −3.09% | 2.65% | 0.22 | 10.20% |
| All candidate inputs | 6.67% | 3.16% | 0.39 | 9.43% |
| Broad minus all news | 7.92% | 15.97% | 1.14 | 7.98% |
| Broad minus signed news tone | 26.13% | 13.70% | 0.85 | 16.79% |

CAGR, Sharpe and drawdown shown are the averages of individual seed
metrics. The broad inputs beat the canonical families by +18.45 bp
per week in the first pass (Holm p=0.0072). At the larger budget the
advantage was +0.98 bp (95% interval −13.53 to +16.19 bp).
Removing all news at the larger budget improved mean net return by
+21.83 bp per week (95% interval +3.46 to +43.57 bp before
multiplicity adjustment, Holm p=0.062). One of three seeds favored
the full policy. Removing signed tone improved the larger-budget point
estimate for each seed, but the pooled +18.60 bp interval ran from
−6.20 to +42.83 bp. This targeted rerun uses the same market dates as
the first pass. Keep both news omissions as challengers. The
risk-group result also warrants follow-up because its first-pass
direction changed in the price-only sensitivity. [News-inclusive
allocation](allocation_market_results.json) · [Larger-budget
allocation](allocation_budget_results.json) · [Price-only
sensitivity](allocation_results.json) · [Signed-tone sensitivity](verification.json)

The matched sizing test found +0.63 bp per week for learned sizing
over equal stock weights (95% interval −0.81 to +2.02 bp) at the
larger budget. Inverse volatility and HRP also had intervals spanning
zero. Equal weighting is the sizing baseline for deciding whether a
policy is earning its complexity through allocation.

The news-presence flag is exactly recoverable from a positive article
count. Source count varied across multiple sources in only 67 of
43,871 training stock-weeks that had news. Article count and recency
had pooled Spearman 0.939, which fell to 0.482 among stock-weeks with
news, so treat them as related inputs with distinct information.
Sentiment rank and raw sentiment had pooled Spearman 0.912.
Directional agreement across removals was weak and the raw score
preserves magnitude across weeks. The study supports removing exact
duplicate information from a candidate feature inventory and treating
near-duplicates as ablation candidates. [Conditional news overlap](verification.json)

## Normalization checks

All continuous study inputs, including price channels, latent
embeddings, asset features and global features, use training-only
0.5th/99.5th percentile clipping and z-scoring. Validation and test
apply the saved training transformation. Cash and stock weights use
bounded allocation shares. Boolean masks remain boolean. Inactive
feature channels are zeroed after normalization. The largest deviation
from the expected training mean or standard deviation across the
reported runs was below 0.00000002. This study normalization includes
continuous signals such as SPY return that the canonical production
state currently passes on their native scale. [Normalization audit](verification.json)

## Graphs and feature choices

| Graph | What it measures |
|---|---|
| [Temporal correlations](figures/temporal_correlation.png) | Pairwise Spearman correlations on sampled training stock-days. |
| [Temporal inputs vs future returns](figures/temporal_target_correlation.png) | Supplementary univariate weekly rank IC on the 90 evaluation weeks. The five- and 20-session averages are tested separately. |
| [Temporal Ridge coefficients](figures/temporal_ridge_coefficients.png) | Fitted change in expected weekly open-to-open log return per standard deviation of the trailing five- or 20-session feature average. Ridge uses L2 regularization with alpha 100. |
| [Stock-level allocation correlations](figures/allocation_asset_correlation.png) | Overlap among the 20 observed stock-level features. Current weights depend on the policy. |
| [Market-level allocation correlations](figures/allocation_global_correlation.png) | Overlap among the 10 observed weekly global features. Cash evolves with each policy. |
| [Matched refit results](figures/paired_refit_results.png) | Changes in held-out rank IC or weekly net log return. Dots are means and lines are eight-week moving-block intervals before multiplicity adjustment. |

The close-return Ridge coefficient is −1.42 percentage points for the
five-session mean and +1.24 for the 20-session mean. These averages
overlap and the regression includes correlated return transforms.
Compare feature sets by retraining on the same dates. PPO weights also
depend on the portfolio and surrounding stocks, so the allocation
graph uses paired retrained-policy outcomes as the contribution measure.

| Objective | Research shortlist | Why |
|---|---|---|
| Temporal ranking | 250 daily close-to-close log returns. A second arm adds daily log high/low range. The benchmark uses close returns, range, open-to-close returns, and volume change. | Close-only led gross top-15 return. The range arm led on rank IC and mean absolute error. Paired intervals support keeping both as candidates. |
| Allocation | Broad price/risk state without news, with the no-signed-tone arm as a sensitivity. Both use the same frozen temporal embedding for a controlled comparison. | The all-news omission led on net return at the larger budget. The direction varied by seed and the Holm-adjusted result was inconclusive. Equal stock weights on identical names and cash are the sizing reference. |

The **all-news omission** keeps these inputs:

- **Stock inputs.** Momentum over 5 days, 20 days and 12–1 months,
  20- and 63-day volatility, 20-day downside volatility, 63-day drawdown,
  relative volume, log dollar volume, 20-day illiquidity, 126-day
  beta and correlation to the universe, and current stock weight.
- **Global inputs.** Fraction with positive 20-day momentum, median
  20-day volatility and momentum, HMM calm and stress probabilities,
  20-day SPY return, log VIX, five-day VIX change, and current cash.
- **No-signed-tone variant.** Add article count, recency, sentiment
  dispersion and confidence, source count, presence, and the fraction
  with news. This matches the tested variant. Article presence is an
  exact transform of count and can be omitted when building a leaner
  challenger. Compare that change with the measured variant.

Regenerate the PNGs with Matplotlib in the research environment and
the saved market/news inputs.

```bash
PYTHONPATH=brain_api .venv/bin/python scratch/ppo_feature_research_2026_11_30/plot_study.py
```

## Evidence and reproducibility

The price archive joins the existing 2016–2025 adjusted OHLCV research
archive with 2026 prices after checking the overlap for level adjustment
consistency. Two of the 364 previously audited symbols failed that
check. The roster is fixed retrospectively and carries survivorship and
historical data-quality limitations. Adjusted opens proxy for fills
and the share price used by the broker cost model. Dollar turnover
derived from adjusted prices is an approximate liquidity feature.
The archived PPO news checks cover 164,348 exact symbol-windows across
the folds. Only cutoff-eligible stored revisions enter the study.
Benchmark and regime inputs use Yahoo Finance adjusted SPY and VIX
daily history. SPY is a same-clock gross reference with different
cash exposure. [News coverage](news_coverage.json)

The two allocation budgets use reduced-depth, frozen-encoder PPO with
the repository's action distributions, optimizer, accounting and
reward. The temporal ranker uses the repository's patch layout and a
one-layer, 32-wide encoder. Historical test reuse, these compute
choices, and the static roster limit the inference to retrospective
research. Production models, promotion pointers, and trading jobs were
outside the study.

Run from the repository root with the research Python environment. The
two archived news files use the DuckDB v2 file format. The standalone
news reader can take DuckDB 2.x from a temporary dependency directory,
such as `$TMPDIR/learnfinance-duckdb-reader`. The market command
downloads the public SPY and VIX archive if the saved local file is
unavailable.

```bash
export PYTHONPATH=brain_api
study=scratch/ppo_feature_research_2026_11_30
.venv/bin/python "$study/market.py"
uv pip install --target "$TMPDIR/learnfinance-duckdb-reader" --python .venv/bin/python 'duckdb>=2,<3'
PYTHONPATH="$TMPDIR/learnfinance-duckdb-reader:brain_api" .venv/bin/python "$study/news.py"
.venv/bin/python "$study/ranking.py"
.venv/bin/python "$study/ranking.py" --core-ablation --epochs 5 --samples-per-week 32 --seeds 42 123 2026
.venv/bin/python "$study/allocation.py"
.venv/bin/python "$study/allocation.py" --market
.venv/bin/python "$study/allocation.py" --market --budget-check --steps 1560 --seeds 42 123 2026
.venv/bin/python "$study/allocation.py" --market --tone-check --steps 1560 --seeds 42 123 2026
.venv/bin/python "$study/verify_results.py"
```

The scripts store normalization parameters, seed metrics, paired weekly
scores, and bootstrap results alongside this report. News and encoder
caches and the benchmark input stay local.
