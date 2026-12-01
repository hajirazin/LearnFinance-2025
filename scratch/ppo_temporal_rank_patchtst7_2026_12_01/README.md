# PPO temporal ranker versus seven normalized PatchTST inputs

Scratch comparison only. Production PPO pretraining is unchanged.

## What the production ranker already does

The temporal encoder sees four channels: close-to-close log return, log high/low range, open-to-close log return, and log volume change. It is trained with Smooth L1 on the next-week open-to-open log return. Each epoch is scored by cross-sectional Spearman rank IC, and the checkpoint with the best validation rank IC is kept. Smooth L1 breaks ties only.

It does not use the seven weekly PatchTST inputs, it does not normalize those seven, and its loss is not a ranking loss.

## What this run changes

The challenger keeps the same patch encoder: 250 sessions, patches of five, two transformer layers, mean pool, one score per name. The changes are the inputs and the loss.

- Inputs are `momentum_20d`, `momentum_12_1`, `volatility_20d`, `relative_volume_20d`, `news_sentiment`, `close`, and `volume`.
- Every one of those seven channels is normalized inside its own 250-session window, including close, volume, and news.
- The loss is ListNet on within-week average-tie ranks, so return magnitude is not the training target.
- The checkpoint is still the best validation rank IC.

The association study z-scores the latest value of each of the seven inside the week, then reports mean weekly Spearman, a standardized coefficient, and a Type II ANOVA against the rank of the next-week open-to-open log return. A feature is kept only when its Holm-adjusted p-value is under 5%. If none qualify, the single feature with the largest absolute mean weekly Spearman is trained as a fallback.

## Sample

36 names from the adjusted archive that also have news coverage. Eighty training weeks in 2018–2022, 24 validation weeks in 2023–2024, and 24 test weeks from 2025-01-06 through 2026-09-21. One seed. A name is used in a week only when both the four PPO channels and all seven normalized inputs are finite.

## Result

None of the seven features clears the Holm bar. News sentiment is the clearest null. Volume has the largest mean weekly Spearman, about 0.041, so the fallback arm uses volume alone. That is not an ANOVA selection.

On validation rank IC, the current four-channel encoder is ahead (0.056 versus 0.030 for all seven and 0.037 for volume). On the 24 test weeks every rank-IC difference versus the current encoder has an eight-week block interval that includes zero. The seven-feature model does not rank better.

Numbers are in `results.json` and week-by-week test scores are in `test_weeks.csv`.

## Which of the 28 inputs survive

The broader screen uses the 2018–2022 training weeks only: 260 weeks, 362 names, and 93,366 complete rows. Each input is z-scored inside the week. A survivor needs a Holm-adjusted Type II p-value under 5%.

Six survive: one-day close-to-close return, five-day momentum, 20-day downside volatility, 12-minus-1 momentum, log dollar volume, and 126-day beta to the other names. The rank correlations are small, from about −0.034 to +0.017. News, close, volume, 20-day momentum, and 20-day volatility do not survive. Drawdown and the log relative-volume measure are the next two and stop just past the 5% line.

Overnight gap is not in the 28 because it equals close-to-close return minus the open-to-close return. Weight, cash, and market-wide inputs are not in it either, because they do not vary across names inside a week. The table is `feature_survival.csv`.

## Survivor model

The six survivors were then passed through the temporal encoder. Each channel is normalized inside its 250-session window, the loss is ListNet, and the checkpoint is validation rank IC. The current four-channel encoder is trained on the same 36 names and the same 80, 24, and 24 weeks.

Three seeds, 42, 123, and 2026, are averaged within each test week. Mean validation rank IC is 0.034 for the current encoder and 0.028 for the six-feature ranker. Mean test rank IC is −0.007 and −0.056. Every survivor seed is below every current seed on the test rank IC. The gap averages −0.050, with an interval from −0.110 to +0.017. The seed-42 top-5 advantage does not repeat. Scores are in `survivor_model.json`.
