# 2026 Monday books

Scratch comparison. Production models and brokers were not touched.

Train on weeks that start in 2022, 2023, and 2024. Choose the checkpoint by 2025 rank IC. Start the books at 10,000 on Monday 5 January 2026. Each later Monday marks the shares at the open, keeps a name while its rank stays at 35 or better, fills the book back to 25, and rebalances with the new amount. The recorded value is that week's Friday close. The last Friday in the price archive is 25 September 2026. Returns are gross: no commissions.

PatchTST and the LSTM see the seven weekly PatchTST channels. The PPO line is the temporal encoder's four price channels, and its book turns those scores into long-only weights. It is not the full reinforcement-learning policy.

The three scores share one top-25 sticky book. [Equal weight](nav_equal.png) and [HRP](nav_hrp.png) are the two weightings. SPY is buy-and-hold from the January 5 open. Rank IC is in [rank_ic.png](rank_ic.png). Weekly returns are in `weekly_returns.csv`.
