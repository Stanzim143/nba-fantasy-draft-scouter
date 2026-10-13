# ADP order by rank band (spec and pre-registration)

Follow-up to the [ADP-gap study](adp-gap-study.md), which left one lead: inside blend ranks 51-100 pure ADP order beat the
ADR 0032 blend (post hoc, so not a result), while beyond rank 100 the model beat ADP when it liked a player ADP had lower. This
document specifies the feature, fixes the test **before any result is looked at** (written 2026-10-14), and records the outcome
under "Results" once it exists. Decision record: [ADR 0047](../adr/0047-adp-order-bands.md).

## Spec

**Problem.** In the middle and late rounds the board orders players by the ADR 0032 blend. The ADP-gap study found ADP right in
60% of disagreements in ranks 51-100 (10/10 seasons) but only 46% beyond rank 100, so a single ordering rule for every round is
probably wrong in at least one place. A drafter choosing between two players the blend calls equal should lean on the market
where the market has earned it, and nowhere else. Nobody has tested the question rank band by rank band.

**Goals.**
1. Know, per rank band from 51 to the end of ADP coverage, whether ADP order beats the blend order, on a fixed rule written first.
2. Put the answer on the board: an additive `adp_order_rank` that applies ADP order **only in the bands that passed**, and equals
   `blend_rank`-style ordering elsewhere. No band that failed is applied.
3. Make the evidence reproducible in one command and gate the board on it, so a refit can never silently apply an unproven band.

**Non-goals.**
- Ranks 1-50 (already tested as correction B in the ADP-gap study: null; the blend already anchors on ADP there). Reported for
  reference only, no decision.
- Players ADP does not list (roughly 400 of the 700 projected): there is nothing to re-order them by; they keep the model total.
  "All active players" therefore means every ADP-listed player; the per-band coverage table says how far that reaches.
- Moving players across band edges, new model features, or touching `rank`, `vorp`, `blend_*` or any projection.
- A live feed of ADP; the file already ingested (ADR 0005) is the input.

**User stories.**
- As the drafter, I want one extra column that says where ADP would put each player in the rounds where ADP has proven better, so
  I can break ties on the clock without guessing which rounds to trust it in.
- As the drafter, I want the board to say which bands are applied and why, so a number I cannot explain never decides a pick.
- As the maintainer, I want the fit to refuse to apply any band that fails the pre-registered rule, so a refit cannot add one.

**Requirements.**

P0 (acceptance criteria are tests):
- `apply_adp_order` permutes the blend totals of the ADP-listed players of a band among exactly the slots they occupy; the multiset
  of totals is unchanged; unlisted players, other bands and players outside every band are untouched; ties are deterministic.
- With no adopted band the output equals the blend exactly (identity), and `adp_order_*` columns are absent from the board.
- The study reproduces from the cached walk-forward frame with one command, prints the per-band table, the decision per band, and
  the dose-response curve.
- `adp_order.json` records for every band the adoption verdict and its evidence; the board loader applies only `adopted` bands and
  refuses a file fitted for another model (as `adp_blend.json`).
- Board columns `adp_order_total_fp`, `adp_order_vorp`, `adp_order_rank`, `adp_order_tier`; glossary entry, `categories.md` entry,
  tooltip; app display next to `blend_rank`.

P1: per-band coverage and the lift table in the app's Glossary text; a draft-day line in the app caption when bands are applied.
P2: re-test on the 2026-27 season (the board CSVs archive the columns, so that season is a free fresh check).

**Success metrics.** Leading: study runs end to end, every band has a verdict, tests and `./dev ci` pass, independent verifier PASS.
Lagging (after 2026-27): in-band Spearman lift of the applied bands is positive on the fresh season.

**Open questions (resolved by default, so the draft is not blocked).** Band widths of 50 (matches the study's tiers and a 13-team
round structure of 13 picks, so a band is about four rounds); `w = 1` (pure ADP order) as the only adoptable weight (a fitted
weight was rejected: with 8 scored seasons it adds a tuning step the data cannot support); the board model stays untouched.

**Timeline.** Draft 2026-10-16 18:00 UTC. The result gates what ships; a null result ships the study and an empty
`adp_order.json`, which is a valid outcome.

## Pre-registration

**Data.** The cached walk-forward frame of the board default `baseline_hurdle_adp_depth_rookie_offseason_debut`
(`<data dir>/cache/adp-gap/`, 2016-17 to 2025-26), ESPN ADP, scored seasons 2018-19 to 2025-26 (the earlier two cannot fit the
ADR 0032 blend: fewer than 150 listed rows). The blend is refit per season on earlier seasons only, exactly as in the ADP-gap
study (`corrected_totals`, arm `blend`).

**Rule under test (`w = 1`).** Rank all projected players of a season by blend total (descending, ties by `player_id`). For a
band `[lo, hi]`, take the ADP-listed players whose blend rank is in the band; hand their blend totals back in ADP order (best
ADP gets the largest of those totals). Nobody else moves. Bands: 51-100, 101-150, 151-200, 201-250, 251+ (to the end of ADP
coverage). A band is **testable** if the median scored season has at least 15 ADP-listed players in it; an untestable band is
reported with its coverage and never applied.

**Design note (why the original metric is replaced).** The follow-up in `PLANNING.md` named top-100 hit as the primary metric.
A permutation inside ranks 51-100 leaves the set of top-100 players unchanged, so top-100 hit cannot move; it is reported to
close that item, as degenerate by construction, and carries no weight. The right question is whether the *order* inside the band
improves, so the primary metric below is order-sensitive.

**Primary metric, per band.** Within-band Spearman: per season, the Spearman correlation between the arm's assigned total and the
actual season total FP (a projected player who did not play counts 0, the backtest's own convention) over the band's ADP-listed
players. The player set and the multiset of totals are identical for the two arms, so only the order differs. The season-mean
difference (ADP order minus blend order) is the lift; paired bootstrap resampling seasons (2,000 draws, seed 0, as
`bootstrap_groups(resample="groups")`).

**Decision rule.** A band is **adopted** only if all hold:
1. the 95% interval of the lift is above 0 and the point lift is at least +0.01;
2. ADP order wins at least 75% of the scored seasons (6 of 8);
3. the one-sided bootstrap p (lift <= 0), Holm-adjusted across the testable bands, is below 0.05;
4. the mean lift is positive in both chronological halves of the scored seasons (stability);
5. guards, whole-universe: Spearman of total FP and NDCG@`hi` (`hi` = the band's upper edge, capped at the universe size) have a
   paired-bootstrap verdict other than `hurts`.

**Exploratory, no decision weight.** The dose-response curve (`w` in 0, 0.25, 0.5, 0.75, 1; within-band position blend
`(1-w) blend order + w ADP order`) per band; the reference band 1-50; the top-100/150/200/250 hit rates; the lift by direction.
Fresh-data limits: the 51-100 lead was found on these same seasons, so a pass there is weaker evidence than a pass elsewhere;
historical ESPN ADP is a whole-season average (ADR 0007, ADP-gap caveats), which flatters ADP, so a marginal pass is read with
that bias in mind and the +0.01 floor in criterion 1 is deliberately not zero.

**Hypotheses stated in advance.** H1: 51-100 passes (the lead). H2: no band beyond 100 passes (ADP was right 46%, 2/10 seasons,
and 36% where ADP ranks a player below the model). A result that contradicts either is reported as such, not explained away.

## Results

(filled in after the run)
