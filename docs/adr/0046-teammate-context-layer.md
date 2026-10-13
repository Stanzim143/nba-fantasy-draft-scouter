# ADR 0046: Teammate context as separate complement and competitor effects (`baseline_context`)

**Status:** accepted, 2026-10-13
**Code:** `src/features/context.py` (`TeamContext`, `ContextFeatures`), `src/models/context_baseline.py` (`BaselineContextProjector`, via the
`usage_features` hook), `src/backtest/context_report.py`, `src/models/registry.py`. Tests: `tests/features/test_context.py`,
`tests/models/test_model_context.py`.
**Follows:** ADR 0045 (usage proxy that treated every teammate as a competitor), ADR 0010/0011/0035.

## Context

ADR 0045 could not represent a complement: a returning point guard (the Sengun / VanVleet case) raises a big man's efficiency and
shots even though the guard's own usage takes touches, and an arrival-only, one-number feature pushed Sengun's rates the wrong way. It
also ignored returners, because a player coming back from injury is not a transaction. The request was position-aware features,
better-than-box-score data where possible, and complements and competitors tested as separate effects.

## Decisions

**D1. Expected roster, not transactions.** The roster for season `s` is the newest `roster_snapshots` day of `s` when the target season
has one (the live board does), else last season's team adjusted by dated transactions before 1 October (ADR 0011 leakage rule), plus
players who sat out all of last season but were on the team the year before (returners). Each teammate counts with
`presence = max(availability s-1, availability s-2)`.

**D2. Two supplies, separately.** Per teammate, from the last season with >= 10 games before `s`: **supply** `A` = assists per game played
(the complement) and **competition** `U` = `fga + 0.44 fta + tov` per game played. Features are `expected(s) - experienced(s-1)`, where
experienced weights each teammate by how often he was on the floor with the player in the game logs (joint presence, a game-level
with/without): `dA`, `dU`, and `dC` (best creator on the roster, "does the team now have a ball-handler"). Position-aware: `dA`, `dU`, `dC`
crossed with a big-man flag (position group C), `dU` with the player's own usage share. Assist-to-score pairs and lineup on/off are not
available in any free point-in-time source; joint presence from box scores is the closest available.

**D3. Fit.** As ADR 0045: per target rate (`fga, fta, fg3a, ast, tov, fg_pct, fg3_pct`; the percentages are where a complement should
show) one WLS of `log(actual / base prediction)` on the features, applied as `exp(clip(X b, +-0.20))`, zero below 60 rows (minutes weights, attempts
weights for percentages). Registered as `baseline_context`.

**D4. Result, real walk-forward 2016-17 to 2025-26** (paired bootstrap, positive = better): Spearman of total FP -0.0001 [-0.0005, +0.0002], top-50 hit
-0.006 [-0.016, +0.000], MAE of total FP +0.11 [-0.35, +0.59]; verdict **no significant change** on all three. **Not recommended; registered and
tested, not in the board stack.**

**D5. The separate-effects test** (`python -m src.backtest.context_report`; baseline's out-of-sample log miss on the features, 2,933
player-seasons with >= 20 games and >= 15 mpg, season fixed effects, robust errors):

| feature | coef | t |
|---|---|---|
| `dA` (passer supply, all) | -0.021 | -0.9 |
| `dA` x big | +0.073 | +1.2 |
| `dU` (competing usage) | +0.015 | +1.9 |
| `dU` x own share | -0.220 | -5.7 |
| `dU` x big | -0.027 | -1.8 |
| `dC` / `dC` x big | -0.015 / +0.092 | -0.4 / +1.1 |

The complement has the predicted sign for big men (more passing supply, outperform the baseline) but is not distinguishable from zero.
The one clear effect is a **competitor effect on high-usage players** (a high-share player who gains competing volume undershoots the
baseline). Cohorts: bigs in the top quintile of passer-supply gain are not under-projected (bias -0.40 FPPG, n = 72); the bottom
quintile is (+1.65, n = 93). That one significant coefficient was found by looking at all seven, so it is a lead, not a result; it did not
produce lift when fitted walk-forward with the others.

## Consequences

Live 2026-27 check (roster snapshot of 2026-10-13): 582 of 740 projections move, by 0.15 FPPG on average; Sengun -0.43 (44.67 -> 44.24),
so the layer does not reproduce the "VanVleet lifts Sengun" argument, and VanVleet himself (no 2025-26 games) gets no context feature.
Whether the complement is real but below what box scores can resolve, or absent, is not settled; resolving it needs lineup-level or
tracking data. A manual per-player override stays the lever for a specific case. A future attempt should pre-register a lean model on the
one competitor feature (`dU` x share) rather than the seven used here.

## Addendum 2026-10-13: the lean competitor model (`baseline_context_lean`)

Pre-registered before the run: only `dU` x own share, the same seven target rates, the same fit and clip as D3. Real walk-forward 2016-17 to
2025-26 against `baseline` (paired bootstrap, positive = better): Spearman of total FP +0.0001 [-0.0001, +0.0002] (7 of 10 seasons), top-50 hit
+0.000 [-0.008, +0.008], MAE of total FP -0.12 [-0.44, +0.20]; **no significant change**. The in-sample t = -5.7 on that feature (D5) does not
turn into out-of-sample lift: the signal is real in the pooled miss but too small per player to move rank order or error. **Not recommended;
registered (`baseline_context_lean`), not in the board stack.** This closes the box-score route for teammate context (ADR 0010, 0011, 0035,
0045, 0046); only lineup-level or tracking data is left to try.
