# ADR 0047: ADP order by rank band (`adp_order_*`), adopted per band only on pre-registered evidence

**Status:** proposed, 2026-10-14 (the pre-registration is committed before any result; outcome recorded below once the run exists)
**Code (planned):** `src/value/adp_order.py`, `src/backtest/adp_order_study.py`, `src/value/board.py` (`--adp-order`).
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

(recorded after the run)
