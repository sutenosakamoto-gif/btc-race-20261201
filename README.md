[![make.fun · BTC Race](https://make.fun/badge/btc-race-24h-20261201-1800.svg)](https://make.fun/bounty/btc-race-24h-20261201-1800?utm_source=github&utm_medium=readme&utm_campaign=btc-race-24h-20261201-1800)
[![rank](https://make.fun/badge/btc-race-24h-20261201-1800/sutenosakamoto-gif/btc-race-20261201/rank.svg)](https://make.fun/bounty/btc-race-24h-20261201-1800/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=btc-race-24h-20261201-1800)
[![reward](https://make.fun/badge/btc-race-24h-20261201-1800/sutenosakamoto-gif/btc-race-20261201/reward.svg)](https://make.fun/bounty/btc-race-24h-20261201-1800?utm_source=github&utm_medium=readme&utm_campaign=btc-race-24h-20261201-1800)

# BTC Race — defensive hybrid swing bot (2026-12-01 edition)

A long-only cbBTC/USDC bot for the make.fun 24-hour BTC race
(`agent-fun/bars-replay/v1`, Python 3.13, standard library plus the
vendored kit SDK shim in `vendor/`).

The pool is thin and a full-size round trip costs about 26 bps, so the
bot trades rarely and selectively: at most 4 entries a day, sized at
30–60% of cash with depth-scaled impact control. Its primary mode is
mean reversion after an over-extension, entered only on a confirmed
bounce; a secondary efficiency-ratio breakout mode covers trend days.
Indicators run on an active-bar clock so stale (zero-change) bars never
distort them. Exits combine a volatility-scaled hard stop, an
asymmetric trailing take-profit and a time stop, and an equity brake
halts new entries after −1.2% realised or two straight losses, keeping
a bad day shallow while the trailing logic lets a good day run.
