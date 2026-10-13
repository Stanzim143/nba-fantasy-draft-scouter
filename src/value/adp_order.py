"""ADP order by rank band for the draft board (ADR 0047, study: docs/research/adp-order-study.md).

The ADP-gap study found ADP right in 60% of disagreements in blend ranks 51-100 but only 46% beyond rank 100. This module
turns that into a per-band, evidence-gated re-ordering of the ADR 0032 blend:

    rank every projected player by blend total; for a band [lo, hi] take the ADP-listed players whose blend rank falls in it
    and hand *their own* blend totals back in ADP order (best ADP gets the largest of those totals).

Nothing crosses a band edge, no total is created or lost, players ADP does not list keep their total, and a band that has not
passed the pre-registered rule is never applied. ``adp_order.json`` (next to ``adp_blend.json``) stores every band with its
verdict and evidence; the board applies the adopted ones only and adds ``adp_order_total_fp / _vorp / _rank / _tier``. With no
adopted band the board has none of these columns and every other column is unchanged.

CLI: ``python -m src.value.adp_order fit <cached walk-forward frame>`` runs the study's decision rule and writes the file.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ORDER_FILE = "adp_order.json"
ORDER_COLUMNS = ("adp_order_total_fp", "adp_order_vorp", "adp_order_rank", "adp_order_tier")
# (lo, hi) in blend rank, 1-based inclusive; hi None = to the end of the ADP coverage. Fixed in the pre-registration.
BANDS: tuple[tuple[int, int | None], ...] = ((51, 100), (101, 150), (151, 200), (201, 250), (251, None))


def band_label(lo: int, hi: int | None) -> str:
    return f"{lo}-{hi}" if hi is not None else f"{lo}+"


def blend_ranks(total: Sequence[float], ids: Sequence) -> np.ndarray:
    """1-based rank by total, descending; ties by ``ids`` ascending (the board's tie rule)."""
    total = np.asarray(total, float)
    order = np.lexsort((np.asarray(ids), -np.nan_to_num(total, nan=-np.inf)))
    rank = np.empty(len(total), dtype=int)
    rank[order] = np.arange(1, len(total) + 1)
    return rank


def reorder_totals(total: Sequence[float], adp: Sequence[float], ids: Sequence,
                   bands: Sequence[tuple[int, int | None]], w: float = 1.0) -> np.ndarray:
    """``total`` with each band's ADP-listed players' totals handed back in ADP order (``w = 1``).

    ``total``, ``adp`` (NaN = not listed) and ``ids`` are aligned per player. Bands are defined by the ranks of the *input*
    totals, so they cannot interact. ``w`` in [0, 1] blends the within-band position (``(1-w)`` blend order, ``w`` ADP order)
    and is for the study's dose-response only; the board uses 1. The multiset of totals is preserved exactly.
    """
    if not 0.0 <= w <= 1.0:
        raise ValueError("w must be in [0, 1]")
    total = np.asarray(total, float)
    adp = np.asarray(adp, float)
    ids = np.asarray(ids)
    if not (len(total) == len(adp) == len(ids)):
        raise ValueError("total, adp and ids must have the same length")
    spans = sorted((lo, float("inf") if hi is None else hi) for lo, hi in bands)
    if any(a[1] >= b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("bands must not overlap")
    out = total.copy()
    rank = blend_ranks(total, ids)
    listed = np.isfinite(adp) & np.isfinite(total)
    for lo, hi in bands:
        sel = np.flatnonzero(listed & (rank >= lo) & ((rank <= hi) if hi is not None else True))
        if len(sel) < 2:
            continue
        by_blend = sel[np.lexsort((ids[sel], -total[sel]))]                  # band members, best blend total first
        slots = total[by_blend]                                               # the band's totals, descending
        if w == 1.0:
            by_adp = sel[np.lexsort((ids[sel], adp[sel]))]
            out[by_adp] = slots
        else:
            blend_pos = {int(i): k for k, i in enumerate(by_blend)}
            by_adp = sel[np.lexsort((ids[sel], adp[sel]))]
            adp_pos = {int(i): k for k, i in enumerate(by_adp)}
            score = np.array([(1 - w) * blend_pos[int(i)] + w * adp_pos[int(i)] for i in sel])
            tie = np.array([blend_pos[int(i)] for i in sel])
            new = sel[np.lexsort((tie, score))]
            out[new] = slots
    return out


@dataclass
class BandVerdict:
    lo: int
    hi: int | None
    adopted: bool
    reason: str = ""                       # why adopted or not, one line, shown in the app
    n_seasons: int = 0
    median_listed: float = 0.0             # ADP-listed players in the band per scored season (coverage)
    lift: float | None = None              # in-band Spearman, ADP order minus blend order
    ci_lo: float | None = None
    ci_hi: float | None = None
    wins: str = ""
    p_holm: float | None = None
    clean_lift: float | None = None        # lift in the seasons whose ADP is not an all-season aggregate (amendment 1)
    pair_win: float | None = None          # when ADP order and blend order disagree on a pair, share ADP order has right
    passes_original: bool = False          # the five criteria fixed before the run, without amendment 1

    @property
    def label(self) -> str:
        return band_label(self.lo, self.hi)


@dataclass
class AdpOrder:
    bands: list[BandVerdict]
    model: str                             # projector the blend (and so the bands' totals) belongs to
    seasons: list[str]                     # scored seasons the verdicts rest on
    fitted_utc: str = ""
    note: str = ""
    extra: dict = field(default_factory=dict)

    def adopted(self) -> list[tuple[int, int | None]]:
        return [(b.lo, b.hi) for b in self.bands if b.adopted]

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "AdpOrder":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["bands"] = [BandVerdict(**b) for b in d["bands"]]
        return cls(**d)


def order_totals(proj: pd.DataFrame, adp: pd.DataFrame, blend, order: AdpOrder) -> pd.Series:
    """The blend totals of ``proj`` re-ordered inside the adopted bands (the blend itself when none is adopted)."""
    from src.value.adp_blend import blend_totals

    proj = proj.reset_index(drop=True)
    total = blend_totals(proj, adp, blend)
    a = adp.drop_duplicates("player_id").set_index("player_id")["adp"].astype(float)
    adp_v = a.reindex(proj["player_id"]).to_numpy()
    new = reorder_totals(total.to_numpy(), adp_v, proj["player_id"].to_numpy(), order.adopted())
    return pd.Series(new, index=total.index, name="adp_order_total_fp")


def add_adp_order_columns(board: pd.DataFrame, proj: pd.DataFrame, adp: pd.DataFrame, blend, order: AdpOrder,
                          **kw) -> pd.DataFrame:
    """``board`` plus ``adp_order_total_fp / _vorp / _rank / _tier``; unchanged when ``order`` adopts no band.

    Same machinery as the blend (``adp_blend.add_total_columns``), run on the band-re-ordered totals.
    """
    if not order.adopted():
        return board
    from src.value.adp_blend import add_total_columns

    proj = proj.reset_index(drop=True)
    return add_total_columns(board, proj, order_totals(proj, adp, blend, order), "adp_order", **kw)


def load_adp_order(spec: str | Path | None, data_dir: Path | None, model: str | None = None) -> AdpOrder | None:
    """The order file named by ``spec`` ('off'/None -> none; 'auto' -> the data dir's file when it adopts a band; else a path).

    Same rules as ``board.load_blend``: a missing or unreadable 'auto' file is no order; a file fitted for another model is
    skipped from 'auto' (its bands were decided on that model's blend) and only warned about when named explicitly.
    """
    from src.contracts import data_dir as default_dir

    if spec is None or str(spec) == "off":
        return None
    if str(spec) == "auto":
        path = (data_dir or default_dir()) / "processed" / ORDER_FILE
        if not path.exists():
            return None
        try:
            order = AdpOrder.load(path)
        except (ValueError, TypeError, KeyError, OSError):
            return None
    else:
        order = AdpOrder.load(Path(spec))
    if model is not None and order.model != model:
        import logging

        applied = str(spec) != "auto"
        logging.getLogger(__name__).warning(
            "ADP order was decided for model '%s', not '%s'; %s (refit: python -m src.value.adp_order fit <frame>)",
            order.model, model, "applying it anyway (explicit path)" if applied else "NOT applying it")
        return order if applied else None
    return order


def describe(order: AdpOrder | None) -> str:
    """One line for the app caption: which bands are applied (or that none passed)."""
    if order is None:
        return ""
    ad = [b.label for b in order.bands if b.adopted]
    return ("ADP order applied inside blend ranks " + ", ".join(ad)) if ad else "no ADP-order band passed its test"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.value.adp_order", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="run the pre-registered decision on a cached walk-forward frame and write adp_order.json")
    f.add_argument("frame", type=Path, help="parquet from `python -m src.backtest.adp_gap collect`")
    f.add_argument("--model", default="baseline_hurdle_adp_depth_rookie_offseason_debut")
    f.add_argument("--data-dir", type=Path, default=None)
    f.add_argument("--out", type=Path, default=None, help=f"default: <data dir>/processed/{ORDER_FILE}")
    f.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    from src.backtest.adp_order_study import decide, load_frame
    from src.contracts import data_dir

    verdicts, seasons = decide(load_frame(args.frame), n_boot=args.n_boot)
    order = AdpOrder(verdicts, args.model, seasons, datetime.now(timezone.utc).isoformat(timespec="seconds"))
    path = order.save(args.out or ((args.data_dir or data_dir()) / "processed" / ORDER_FILE))
    for b in verdicts:
        print(f"band {b.label:>8}: {'ADOPTED' if b.adopted else 'not applied'} - {b.reason}")
    print(f"{describe(order)}; wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
