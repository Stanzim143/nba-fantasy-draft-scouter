# ADR 0047: ADP order by rank band (`adp_order_*`), adopted per band only on pre-registered evidence

**Status:** accepted, 2026-10-14 (the pre-registration was committed before any result; the one amendment is disclosed below)
**Code:** `src/value/adp_order.py`, `src/backtest/adp_order_study.py`, `src/value/board.py` (`--adp-order`), `src/app/state.py` (`rank_caption`). Tests: `tests/value/test_adp_order.py`, `tests/backtest/test_adp_order_study.py`, `tests/app/test_adp_order_app.py`.
**Study and spec:** [`docs/research/adp-order-study.md`](../research/adp-order-study.md). **Follows:** ADR 0032 (blend), ADP-gap study.

## Context

The ADP-gap study found ADP right in 60% of disagreements in ranks 51-100 and only 46% beyond 100, a post-hoc lead. A single
ordering rule for all rounds is probably wrong somewhere, but "use ADP order" for every rank would repeat the mistake in reverse.

## Decision

Re-order ADP-listed players by ADP **inside a rank band** (51-100, 101-150, 151-200, 201-250, 251+), handing each band's own blend
totals back in ADP order, so nothing crosses a band edge and no total changes. A band is applied on the board only if it passes the
rule fixed in the study document before the run (criteria 1-5 there). The decision is stored per band in `adp_order.json` next to
`adp_blend.json`; the board applies adopted bands only, and with none adopted it adds no column. `rank`, `vorp`, `blend_*` and the
projections are untouched.

## Outcome

Real walk-forward, 8 scored seasons (full tables in the study document). Under the five pre-registered criteria three bands passed: 51-100
(in-band Spearman lift +0.115 [+0.062, +0.165], 7/8, Holm p 0.003), 101-150 (+0.352, 7/8) and 151-200 (+0.309, 7/8); 201-250 and 251+ failed
(251+ lost, 2/8). That contradicted the pre-registered hypothesis that nothing beyond 100 would pass.

**Amendment 1 (added after the run, can only remove a band).** Historical ESPN ADP is an all-season average (ADR 0007) and flatters ADP; 2025-26,
filled from FantasyPros, is the one season with a dated pre-season ADP. A band must have a lift of at least 0 there. 51-100 has +0.203;
101-150 and 151-200 have -0.106 and -0.330 and are **not applied**. One season is weak evidence either way, which is why this is a veto and
not a test: it keeps an unverifiable gain out of a board two days before a draft. Both outcomes are in `adp_order.json` (`passes_original`,
`adopted`).

**Result:** the board applies ADP order inside blend ranks 51-100 only. Whole-universe effect is small (Spearman about +0.0005, NDCG@100 +0.001,
top-100 hit unchanged by construction); it is a tie-breaker among near-equal players. ADP's order is right on 61% of the pairs where it and the
blend disagree in that band.

## Consequences

* The "top-100 hit" primary metric of the `PLANNING.md` follow-up was degenerate for a within-band permutation (the top-100 set cannot change);
  the study uses an order-sensitive metric instead and says so.
* `adp_order.json` is evidence-gated: `python -m src.value.adp_order fit <frame>` re-runs the rule, and a refit can only apply a band that passes it
  (including amendment 1). It is bound to the blend's model like `adp_blend.json`.
* **Open:** 101-200. Re-test on the 2026-27 season with the archived board (`adp`, `blend_total_fp`) and the live pre-draft ADP; apply a band only
  if its lift there is positive. Players ADP does not list (about 400 of the projected) cannot be re-ordered and keep the model total.
* No change to `rank`, `vorp`, `blend_*`, the projections or the board default model.
