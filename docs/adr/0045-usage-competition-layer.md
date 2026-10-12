# ADR 0045: Usage competition from arriving and departing teammates as a per-minute rate layer (`baseline_usage`)

**Status:** accepted, 2026-10-13
**Code:** `src/features/usage.py`, `src/models/usage_baseline.py` (`UsageHooks`, `BaselineUsageProjector`), the `usage_features` hook in
`src/models/baseline.py`, `src/models/registry.py`. Tests: `tests/features/test_usage.py`, `tests/models/test_model_usage.py`.
**Follows:** ADR 0010, 0011, 0035 (team-context layers that only move *minutes*; no lift or small lift).

## Context

The question was whether the model accounts for on-ball role and for a high-usage player joining a team (a Deni Avdija losing shots
to a Damian Lillard or Ja Morant). Before this ADR it did not: every earlier team-context layer adjusted minutes only, and per-minute
rates came from the player's own history. There is no free point-in-time on-ball or tracking source, so the proxy is box-score
usage volume.

## Decisions

**D1. Feature: competing usage volume.** A stint's volume is `fga + 0.44 fta + tov` per team game of the previous season. For a player
with resolved team `T` (latest dated `in` transaction, else last season's primary team `T0`): `base_delta` (others' volume on `T` minus
on `T0`, zero for a stayer), `in_vol` and `out_vol` (volume of dated arrivals / departures, excluding the player) and `in_vol` and
`out_vol` times the player's own volume share. Same leakage rule as ADR 0011 (transactions dated before 1 October of the season's start
year); everything else is last season's box score.

**D2. Fit and application.** For each of `fga, fta, ast, tov`, one WLS (weighted by minutes, rows with >= 200 minutes) of
`log(actual per-minute rate / base prediction)` on those columns; applied as `rate *= exp(clip(X b, +-0.25))` in `FittedBaseline._core`
through a new optional `usage_features` hook, intercept not applied, zero fallback below 60 rows or without transactions (bit-identical to
`baseline`, tested). Minutes, availability and the percentages are untouched. Registered as `baseline_usage`.

**D3. Result, real walk-forward ablation 2016-17 to 2025-26** (paired bootstrap, positive = better): Spearman of total FP +0.0002
[-0.0001, +0.0005], top-50 hit +0.002 [-0.010, +0.012], MAE of total FP +0.31 [-0.10, +0.71] (0.07% smaller error); verdict **no significant
change** on all three. The fitted coefficients have the believable signs (arrivals' volume lowers a player's shot, free-throw, assist
and turnover rates; departures' volume raises them), but the effect is small. Checked on the cases the layer exists for (players with
>= 20 games and >= 15 mpg, 3,205 player-seasons): in the top decile of net arriving volume the MAE of FPPG is 4.360 against 4.300 for
`baseline` (worse), in the bottom decile (departures) 4.159 against 4.222 (better), for players who changed team 4.410 against 4.394.
**Not recommended; registered and tested, not in the board stack.** This extends the negative results of ADR 0010 and 0011: team
context from transactions plus last season's box score does not predict rank order beyond what a player's own history and the
preseason layer already carry.

**D4. Live-data limit.** `team_transactions` (Wikipedia) currently has no 2026-27 rows (latest dated 2026-04-11), so the layer would be
a no-op for the 2026-10-17 draft even if it had helped; arrivals and departures of summer 2026 would have to come from a re-ingest or
from `roster_snapshots` diffs. Not built, because the backtest gives no reason to.

## Consequences

The draft board's projections do not model a usage hit from arriving teammates beyond what the player's own history and preseason
minutes and production imply (ADR 0012). A manual per-player override is the practical lever for such cases. A future attempt would need a
better source than box-score volume (on-ball time, tracking data or lineup-level usage) to be worth testing.
