# PPO feature research

Use a fixed price archive and two model objectives. Train on completed
2018–2022 holding periods, use 2023–2024 for temporal checkpoint selection,
and compare paired results on the previously researched 2025–2026 market
period. Purge holding periods crossing the fold boundaries. The primary
eight-week moving-block comparison has four- and 13-week sensitivities.
Apply Holm adjustment within each family. Average seeds within each week
before computing the interval. This is retrospective feature development.

## Temporal ranking

At the last completed session on or before the preceding Friday, use 250
sessions of per-asset inputs to predict log return from the next rebalance
session's open to the following rebalance session's open. Score weekly
cross-sectional Spearman IC, MAE, and gross equal-weight top-15 return. Use
the existing PPO temporal encoder geometry with a reduced width and depth
for the pilot. Train each arm with the same seeds, budget, eligible assets,
and channel projection width with masked channels. Compare the four
current price channels, close only, full price set, each expansion group
added to current, and each corresponding group removed from full. Inspect
standardized Ridge coefficients on 5- and 20-session channel averages as a
diagnostic. Compare transformed channel Spearman correlations and their
training-year stability. Overnight gap is a candidate for algebraic
redundancy checking before fitting any arm.

## Portfolio allocation

Use the same pretraining checkpoint and historical evidence for every
policy arm. Pilot retrains use existing PPO optimization, action, reward
and drift calculations with a fixed frozen encoder and a reduced compute
budget. Compare a price-state control with prespecified momentum,
volatility/downside/drawdown, liquidity, and market breadth groups. Remove
individual groups from the broad policy to measure their incremental
value. Include a removal of the holdings inputs to distinguish the state
signal from the cost charged by the environment. This pilot uses available
price data. News, true point-in-time sectors, spreads, and benchmark
regime inputs require separate verified evidence.

Use realized open-to-open adjusted returns marked at the same weekly
trade clock. Simulate each book closed loop with its own holdings and
cash and the repository's IBKR Singapore Tiered model on USD 10,000.
Primary outcome is paired weekly net log return. Report CAGR, Sharpe,
drawdown, turnover, cost, count and cash. Use a fixed baseline policy's
exact names and cash for equal-weight, inverse-volatility and HRP replays
to isolate sizing. Realized returns reward actions taken before the
outcome. An ex-post optimizer using realized returns would only measure
a hindsight upper bound.

## Normalization

Winsorize continuous model inputs at the 0.5th and 99.5th training
percentiles, then center and scale using training statistics. Transform
validation and test with the stored parameters. Fit rank inputs as
scalers on the realized causal rank distributions where applicable.
Represent cash and stock weights as bounded allocation shares, with
stock weights monotonically rescaled and masks kept boolean. Masked
feature channels use zero in normalized space. Exclude padded or missing
rows from fitting and preserve missing outcomes separately.

## Additional covered evidence

After the archive coverage check, extend the allocation experiment with
the repository's canonical Alpaca/Benzinga Monday news inputs and causal
SPY/VIX regime filter. Use the price-only pass as an additional sensitivity
comparison. In the expanded pass, compare the existing PPO input families
with a broader set and remove one group at a time. Test news as a group,
sentiment and attention separately, and raw sentiment versus rank. Extra
news candidates are dispersion, confidence, distinct sources, and news
presence. Extra market candidates are market-wide risk and momentum
summaries, log VIX and five-session VIX change. This archived replay uses
cutoff-eligible stored news revisions.

Use the original 2018–2022 train split and the same held-out market weeks.
Fit the HMM on SPY/VIX through the final training cutoff. Use the original
PPO inputs as a reference within the same reduced-budget architecture.
This comparison tests feature sets under a fixed research budget.

The follow-up temporal pass tests each of intraday range, intraday return,
and volume change both by adding it to close-only and by removing it from
the four-channel control. Use five epochs, 32 training assets sampled per
week per epoch, three fixed seeds, and the same validation/test weeks.
Interpret this targeted follow-up as exploratory because it uses the
same test weeks as the initial channel-family comparison.

Check training-budget sensitivity with three fixed seeds and 1,560
rollout decisions per seed for canonical inputs, full, and full minus
news. Use the same set-encoder depth, frozen temporal representations,
normalization, and comparison dates. Consider an apparent effect robust
only if its direction is stable across seeds, block lengths, and budgets.

The first complete allocation pass identified the no-tone arm as the
largest positive point estimate among the omissions. Repeat this arm
at the larger budget with the same three seeds as the full policy.
Report this targeted comparison as exploratory since it was prompted
by the earlier result on these same weeks.
