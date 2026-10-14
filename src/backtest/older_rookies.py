"""Older rookies: does the offseason layer mis-price first-year players aged above the watchlist cutoff? (ADR 0012 addendum)

    python -m src.backtest.older_rookies --seasons 2016-17:2025-26 --out reports

The breakout watchlist and its calibration were built for players aged 23 or under. A rookie older than that
(a college senior, a stash arriving from abroad) was hidden by the age screen and, if shown, would get a probability
extrapolated from younger players. This module checks that extrapolation, walk-forward, on the same projections the
draft board would have shown. **Pre-registered**: the definitions, hypotheses and decision rule below were fixed in the
commit that added this file, before any run.

Population: rookies (the base flagged ``is_rookie``) older than ``BreakoutConfig.young_age`` at season start who played
at least ``min_gp`` games. Reference group: rookies at or under that age, same seasons.

Hypotheses (two-sided, 95% percentile bootstrap over players, pooled over seasons)
-----------------------------------------------------------------------------------
H1 bias      mean(actual FPPG - layer FPPG) of older rookies differs from zero. Also reported for the base projection
             and for the young rookies. "Significant" means the CI excludes zero.
H2 layer     the layer's MAE beats the base's MAE on older rookies (paired gain, CI above zero).
H3 detection AUC of the breakout score (layer minus base) for ``breakout`` among older rookies exceeds 0.5 (CI above).
H4 calibrated  the mean breakout probability the watchlist would show an older rookie (the young-only logistic fit)
             matches the observed breakout rate; reported as predicted vs observed with a CI on the observed rate.

Decision rule
-------------
* n < 30 older rookies who played: **inconclusive**, change nothing in the model, keep the flag on the watchlist.
* H1 significant: the model is biased for older rookies; a correction may then be fitted, as a separate pre-registered
  task. Not fitted here.
* H1 not significant and H4 inside the CI: the extrapolation is acceptable; the watchlist change stands as is.
* H4 outside the CI: the displayed probability for older rookies is mis-stated; scale it or hide it (separate task).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.backtest.breakouts import (DEFAULT_CONFIG, BreakoutConfig, _load_adp, auc, bootstrap_mean_ci, build_frame,
                                    verdict, with_flags)
from src.backtest.mdutil import df_to_markdown
from src.contracts import HISTORY_TABLES, season_start
from src.value.league import load_league

MIN_OLDER_ROOKIES = 30


def older_rookie_masks(f: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(older rookies who played, young rookies who played), both requiring a layered projection."""
    ok = f["played"] & f["is_rookie"] & f["layer_fppg"].notna()
    return ok & ~f["young"], ok & f["young"]


def bias_table(f: pd.DataFrame, *, n_boot: int = 2000) -> pd.DataFrame:
    """Mean (actual - projection) for base and layer, per group, with a bootstrap CI over players."""
    old, young = older_rookie_masks(f)
    rows = []
    for name, m in (("older rookies (> young_age)", old), ("young rookies", young)):
        d = f[m]
        if len(d) == 0:
            continue
        row = {"group": name, "n": len(d)}
        for label, col in (("base", "base_fppg"), ("layer", "layer_fppg")):
            mean, lo, hi = bootstrap_mean_ci((d["actual_fppg"] - d[col]).to_numpy(), n_boot=n_boot)
            row.update({f"{label}_bias": mean, f"{label}_lo": lo, f"{label}_hi": hi,
                        f"{label}_verdict": "biased" if (lo > 0 or hi < 0) else "no significant bias"})
        gain = ((d["actual_fppg"] - d["base_fppg"]).abs() - (d["actual_fppg"] - d["layer_fppg"]).abs()).to_numpy()
        m_, lo, hi = bootstrap_mean_ci(gain, n_boot=n_boot)
        row.update({"mae_gain": m_, "gain_lo": lo, "gain_hi": hi, "gain_verdict": verdict(lo, hi)})
        rows.append(row)
    return pd.DataFrame(rows)


def detection_and_calibration(f: pd.DataFrame, model: str, cfg: BreakoutConfig = DEFAULT_CONFIG, *,
                              n_boot: int = 2000, seed: int = 0) -> dict:
    """H3 and H4 for the older rookies. The calibration is the watchlist's own young-only fit."""
    from src.value.breakouts import fit_calibration

    old, _ = older_rookie_masks(f)
    d = f[old]
    out: dict = {"n": len(d), "n_breakouts": int(d["breakout"].sum())}
    if len(d) == 0:
        return out
    a = auc(d["score"], d["breakout"])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(d), len(d))
        x = auc(d["score"].to_numpy()[i], d["breakout"].to_numpy()[i])
        if np.isfinite(x):
            boots.append(x)
    out.update({"auc": a, "auc_lo": float(np.quantile(boots, 0.025)) if boots else float("nan"),
                "auc_hi": float(np.quantile(boots, 0.975)) if boots else float("nan")})
    calib = fit_calibration(f, model, cfg)
    pred = calib.probability(d["score"].to_numpy(float), d["is_rookie"].to_numpy(bool), "breakout")
    obs, lo, hi = bootstrap_mean_ci(d["breakout"].astype(float).to_numpy(), n_boot=n_boot, seed=seed)
    out.update({"predicted_rate": float(pred.mean()), "observed_rate": obs, "obs_lo": lo, "obs_hi": hi,
                "calibrated": bool(lo <= pred.mean() <= hi)})
    return out


def list_older_rookies(f: pd.DataFrame) -> pd.DataFrame:
    old, _ = older_rookie_masks(f)
    d = f[old].sort_values(["season", "score"], ascending=[True, False])
    cols = ["season", "player_name", "age", "base_fppg", "layer_fppg", "score", "actual_gp", "actual_fppg", "breakout"]
    return d[cols]


def render_report(f: pd.DataFrame, model: str, *, command: str, n_boot: int = 2000) -> str:
    bias = bias_table(f, n_boot=n_boot)
    dc = detection_and_calibration(f, model, n_boot=n_boot)
    seasons = sorted(f["season"].unique(), key=season_start)
    lines = [f"# Older rookies: {model} vs baseline", "",
             f"Seasons {seasons[0]} to {seasons[-1]}, walk-forward. Reproduce: `{command}`", "",
             f"Older rookies who played: **{dc['n']}** ({dc.get('n_breakouts', 0)} breakouts).", "",
             "## H1/H2: bias and layer gain (actual - projection, FPPG; positive = projection too low)", "",
             df_to_markdown(bias.round(3)) if len(bias) else "_no rows_", ""]
    if dc["n"] == 0:
        lines.append("_no older rookies in the sample_")
    else:
        lines += ["## H3/H4: detection and calibration", "",
                  f"* AUC of the breakout score: {dc['auc']:.3f} (95% CI {dc['auc_lo']:.3f} to {dc['auc_hi']:.3f}).",
                  f"* Watchlist breakout probability (young-only fit): predicted {dc['predicted_rate']:.1%}, observed "
                  f"{dc['observed_rate']:.1%} (CI {dc['obs_lo']:.1%} to {dc['obs_hi']:.1%}); "
                  f"{'inside' if dc['calibrated'] else 'OUTSIDE'} the interval.", ""]
    lines += [f"**Sample verdict**: {'inconclusive, n < ' + str(MIN_OLDER_ROOKIES) if dc['n'] < MIN_OLDER_ROOKIES else 'n >= ' + str(MIN_OLDER_ROOKIES) + ', apply the decision rule'}.", "",
              "## The players", "", df_to_markdown(list_older_rookies(f).round(2)), ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.backtest.older_rookies", description=__doc__.split("\n\n")[0])
    ap.add_argument("--seasons", default="2016-17:2025-26")
    ap.add_argument("--model", default="baseline_offseason")
    ap.add_argument("--adp-file", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)

    from src.backtest.harness import expand_seasons
    from src.models.registry import get_projector
    from src.store import load_tables

    tables = dict(load_tables(HISTORY_TABLES))
    f = build_frame(tables, expand_seasons(args.seasons), get_projector("baseline"), get_projector(args.model),
                    load_league()["scoring"], _load_adp(args.adp_file, None), log=print)
    f = with_flags(f, DEFAULT_CONFIG)
    out = args.out / "older_rookies"
    out.mkdir(parents=True, exist_ok=True)
    cmd = "python -m src.backtest.older_rookies " + " ".join(sys.argv[1:] if argv is None else argv)
    (out / "older_rookies.md").write_text(render_report(f, args.model, command=cmd, n_boot=args.n_boot), encoding="utf-8")
    print(f"report: {out / 'older_rookies.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
