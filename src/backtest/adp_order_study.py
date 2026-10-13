"""ADP order by rank band (docs/research/adp-order-study.md, ADR 0047): the pre-registered test and its decision rule.

For each rank band of the walk-forward ADR 0032 blend, ADP-listed players' blend totals are handed back in ADP order
(``src.value.adp_order.reorder_totals``) and compared with the blend order on the players of that band. Everything the
decision uses was fixed in the study document before the first run:

    primary    within-band Spearman (arm total vs actual season total FP, non-players 0), ADP order minus blend order,
               season-mean lift, paired bootstrap over seasons
    adopt iff  95% CI above 0 and lift >= +0.01; ADP order wins >= 75% of seasons; Holm-adjusted one-sided p < 0.05 across the
               testable bands; lift > 0 in both chronological halves; whole-universe Spearman and NDCG@hi not `hurts`;
               and (amendment 1, added after the first run, can only remove a band) lift >= 0 in the seasons whose ADP
               is not an all-season ESPN aggregate (``CLEAN_ADP_SEASONS``)

    python -m src.backtest.adp_order_study report <cached frame>      # from `python -m src.backtest.adp_gap collect`
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.contracts import season_start
from src.value.adp_order import BANDS, BandVerdict, band_label, blend_ranks, reorder_totals

MIN_LIFT = 0.01            # criterion 1: practical floor (historical ADP flatters ADP, so not zero)
MIN_WIN_SHARE = 0.75       # criterion 2
ALPHA = 0.05               # criterion 3 (Holm)
MIN_LISTED = 15            # a band is testable if the median scored season has this many ADP-listed players in it
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
REFERENCE_BAND = (1, 50)   # already tested in the ADP-gap study (null); reported, never decided
GUARD_NDCG_CAP = 300       # NDCG@hi for the open-ended last band
KS = (12, 24, 50, 100, 150, 200, 250, 300)
# Amendment 1. ESPN's historical ADP is an average over every draft of the season, late drafts and redrafts included, which
# flatters ADP (docs/research/espn-api-findings.md, ADR 0007); 2025-26 is the one season filled from FantasyPros
# (`adp_source = fantasypros_fill`), a dated pre-season aggregate. A lift that vanishes there is not trusted.
CLEAN_ADP_SEASONS = ("2025-26",)


def load_frame(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


# --------------------------------------------------------------------------- walk-forward blend and the arms

def walk_forward_blend(frame: pd.DataFrame, *, min_rows: int = 150) -> pd.DataFrame:
    """Projected rows of every season that can be fit, with ``blend`` = the ADR 0032 blend fit on earlier seasons only."""
    from src.value.adp_blend import blend_totals, fit_adp_blend

    seasons = sorted(frame["season"].unique(), key=season_start)
    out = []
    for s in seasons:
        prior = [p for p in seasons if season_start(p) < season_start(s)]
        n = int(frame[frame["season"].isin(prior)]["adp"].notna().sum())
        if n < min_rows:
            continue
        blend = fit_adp_blend({p: frame[frame["season"] == p] for p in prior}, model="study")
        f = frame[(frame["season"] == s) & frame["projected"]].copy().reset_index(drop=True)
        b = f["proj_total_fp"].to_numpy(float).copy()
        listed = f["adp"].notna().to_numpy()
        if listed.any():
            b[listed] = blend_totals(f.loc[listed], f.loc[listed, ["player_id", "adp"]], blend).to_numpy()
        f["blend"] = b
        out.append(f)
    if not out:
        raise ValueError("no season has enough earlier ADP-listed rows to fit the blend")
    return pd.concat(out, ignore_index=True)


def arm_series(wf: pd.DataFrame, bands: Sequence[tuple[int, int | None]], w: float = 1.0) -> pd.Series:
    """The blend totals of ``wf`` re-ordered inside ``bands``, season by season (aligned with ``wf``)."""
    out = pd.Series(np.nan, index=wf.index)
    for _, idx in wf.groupby("season").groups.items():
        g = wf.loc[idx]
        out.loc[idx] = reorder_totals(g["blend"].to_numpy(float), g["adp"].to_numpy(float),
                                      g["player_id"].to_numpy(), list(bands), w)
    return out


def add_order_arms(wf: pd.DataFrame, bands: Sequence[tuple[int, int | None]] = BANDS, w: float = 1.0) -> pd.DataFrame:
    """``wf`` plus ``order_<band>`` (that band alone re-ordered) and ``order_all`` (every band) arm columns."""
    wf = wf.copy()
    for band in bands:
        wf[f"order_{band_label(*band)}"] = arm_series(wf, [band], w)
    wf["order_all"] = arm_series(wf, list(bands), w)
    return wf


# --------------------------------------------------------------------------- the primary metric

def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def band_members(g: pd.DataFrame, lo: int, hi: int | None) -> np.ndarray:
    """Boolean mask of the season's ADP-listed players whose blend rank is in ``[lo, hi]`` (the moved set)."""
    r = blend_ranks(g["blend"].to_numpy(float), g["player_id"].to_numpy())
    m = g["adp"].notna().to_numpy() & (r >= lo)
    return m & (r <= hi) if hi is not None else m


def band_spearman_table(wf: pd.DataFrame, band: tuple[int, int | None], arm_cols: dict[str, str]) -> pd.DataFrame:
    """Per season: n listed in the band and each arm's within-band Spearman against the actual season total."""
    rows = []
    for s, g in wf.groupby("season"):
        g = g.reset_index(drop=True)
        m = band_members(g, *band)
        act = g["actual_total_fp"].fillna(0.0).to_numpy(float)[m]
        row = {"season": s, "n": int(m.sum())}
        for name, col in arm_cols.items():
            row[name] = _spearman(g[col].to_numpy(float)[m], act)
        rows.append(row)
    t = pd.DataFrame(rows)
    t["_k"] = t["season"].map(season_start)
    return t.sort_values("_k").drop(columns="_k").reset_index(drop=True)


def _nanmean(x) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else float("nan")


def pair_win_rate(arm: np.ndarray, blend: np.ndarray, actual: np.ndarray) -> float:
    """Over player pairs the two orders rank differently (and whose actual totals differ), the share the ``arm`` order has right."""
    n = len(arm)
    if n < 3:
        return float("nan")
    da, db, dy = (np.sign(x[:, None] - x[None, :]) for x in (arm, blend, actual))
    iu = np.triu_indices(n, 1)
    da, db, dy = da[iu], db[iu], dy[iu]
    m = (da != db) & (dy != 0)
    return float((da[m] == dy[m]).mean()) if m.any() else float("nan")


def boot_lift(diffs: np.ndarray, *, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Mean of per-season paired differences with a season-resampling bootstrap interval and one-sided p (lift <= 0)."""
    d = np.asarray(diffs, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return dict(lift=float("nan"), lo=float("nan"), hi=float("nan"), p=float("nan"), wins=0, n=0)
    rng = np.random.default_rng(seed)
    reps = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    a = (1 - level) / 2
    return dict(lift=float(d.mean()), lo=float(np.quantile(reps, a)), hi=float(np.quantile(reps, 1 - a)),
                p=float((np.sum(reps <= 0) + 1) / (n_boot + 1)), wins=int((d > 0).sum()), n=len(d))


def holm(p: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in input order."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


# --------------------------------------------------------------------------- guards on the whole universe

def guard_verdicts(wf: pd.DataFrame, full: pd.DataFrame, band: tuple[int, int | None], *, n_boot: int = 1000) -> dict:
    """Paired-bootstrap verdicts (repo ablation machinery) of whole-universe Spearman and NDCG@hi: band arm vs blend."""
    from src.backtest.ablation import paired_lift
    from src.backtest.adp_gap import as_results

    col = f"order_{band_label(*band)}"
    arms = wf.rename(columns={"blend": "arm_blend", col: "arm_band"})
    res = as_results(arms, full, ks=KS, arm_names=("blend", "band"))
    hi = band[1] if band[1] is not None else GUARD_NDCG_CAP
    out = {}
    for name in ("spearman_total_fp", f"ndcg_{hi}"):
        pl = paired_lift(res["blend"], res["band"], name, n_boot=n_boot, seed=0)
        out[name] = pl
    return out


# --------------------------------------------------------------------------- the decision

def decide(frame: pd.DataFrame, *, n_boot: int = 2000, bands: Sequence[tuple[int, int | None]] = BANDS
           ) -> tuple[list[BandVerdict], list[str]]:
    """The pre-registered decision per band. Returns the verdicts and the scored seasons."""
    wf = add_order_arms(walk_forward_blend(frame), bands)
    seasons = sorted(wf["season"].unique(), key=season_start)
    full = frame[frame["season"].isin(seasons)]
    info: dict[tuple, dict] = {}
    for band in bands:
        t = band_spearman_table(wf, band, {"blend": "blend", "adp": f"order_{band_label(*band)}"})
        diffs = (t["adp"] - t["blend"]).to_numpy()
        half = len(t) // 2
        clean = t[t["season"].isin(CLEAN_ADP_SEASONS)]
        pw = []
        for _, g in wf.groupby("season"):
            g = g.reset_index(drop=True)
            m = band_members(g, *band)
            pw.append(pair_win_rate(g[f"order_{band_label(*band)}"].to_numpy(float)[m], g["blend"].to_numpy(float)[m],
                                    g["actual_total_fp"].fillna(0.0).to_numpy(float)[m]))
        info[band] = dict(table=t, boot=boot_lift(diffs, n_boot=n_boot), median_n=float(t["n"].median()),
                          clean=float((clean["adp"] - clean["blend"]).mean()) if len(clean) else float("nan"),
                          pair_win=_nanmean(pw),
                          halves=(_nanmean(diffs[:half]), _nanmean(diffs[half:])))
    testable = [b for b in bands if info[b]["median_n"] >= MIN_LISTED]
    adj = dict(zip(testable, holm([info[b]["boot"]["p"] for b in testable]))) if testable else {}
    verdicts = []
    for band in bands:
        i, bt = info[band], info[band]["boot"]
        v = BandVerdict(band[0], band[1], False, n_seasons=bt["n"], median_listed=i["median_n"],
                        lift=bt["lift"], ci_lo=bt["lo"], ci_hi=bt["hi"], wins=f"{bt['wins']}/{bt['n']}",
                        p_holm=adj.get(band), clean_lift=i["clean"], pair_win=i["pair_win"])
        if band not in testable:
            v.reason = f"not testable: median {i['median_n']:.0f} ADP-listed players per season (< {MIN_LISTED})"
            verdicts.append(v)
            continue
        fails = []
        if not (bt["lo"] > 0 and bt["lift"] >= MIN_LIFT):
            fails.append(f"lift {bt['lift']:+.3f} [{bt['lo']:+.3f}, {bt['hi']:+.3f}] misses 'CI above 0 and >= {MIN_LIFT:+.2f}'")
        if bt["wins"] < math.ceil(MIN_WIN_SHARE * bt["n"]):
            fails.append(f"wins {bt['wins']}/{bt['n']} < {math.ceil(MIN_WIN_SHARE * bt['n'])}")
        if not adj[band] < ALPHA:
            fails.append(f"Holm p {adj[band]:.3f} >= {ALPHA}")
        h1, h2 = i["halves"]
        if not (h1 > 0 and h2 > 0):
            fails.append(f"halves {h1:+.3f} / {h2:+.3f} not both positive")
        if not fails:                                  # guards run only for a band that passed the rest
            for name, pl in guard_verdicts(wf, full, band).items():
                if pl.verdict == "hurts":
                    fails.append(f"guard {name} hurts ({pl.estimate:+.4f} [{pl.lo:+.4f}, {pl.hi:+.4f}])")
        v.passes_original = not fails
        if not fails and not i["clean"] >= 0:         # amendment 1: only seasons with a clean ADP can veto, never add
            fails.append(f"amendment 1: lift {i['clean']:+.3f} in {'/'.join(CLEAN_ADP_SEASONS)}, whose ADP is not an "
                         "all-season ESPN aggregate; the other seasons' lift may be ADP's late-draft information")
        v.adopted = not fails
        v.reason = ("passes all criteria: lift %+.3f [%+.3f, %+.3f], wins %d/%d, Holm p %.3f, clean-ADP season %+.3f"
                    % (bt["lift"], bt["lo"], bt["hi"], bt["wins"], bt["n"], adj[band], i["clean"])) if not fails             else "; ".join(fails)
        verdicts.append(v)
    return verdicts, seasons


# --------------------------------------------------------------------------- the report

def report(frame: pd.DataFrame, *, n_boot: int = 2000) -> str:
    """Every table of the study as markdown (the decision first, then coverage, dose-response and context)."""
    from src.backtest.adp_gap import as_results, lift_table
    from src.backtest.mdutil import df_to_markdown

    out = []
    verdicts, seasons = decide(frame, n_boot=n_boot)
    out.append(f"Scored seasons ({len(seasons)}): {seasons[0]} to {seasons[-1]}\n")
    out.append("## Decision per band (pre-registered rule)\n")
    out.append(df_to_markdown(pd.DataFrame([{
        "band": v.label, "listed/season": round(v.median_listed, 1),
        "lift": None if v.lift is None else round(v.lift, 4),
        "95% CI": "" if v.ci_lo is None else f"[{v.ci_lo:+.4f}, {v.ci_hi:+.4f}]", "wins": v.wins,
        "Holm p": None if v.p_holm is None else round(v.p_holm, 4),
        "clean-ADP season": None if v.clean_lift is None else round(v.clean_lift, 3),
        "ADP right on disagreed pairs": None if v.pair_win is None else round(v.pair_win, 3),
        "original rule": "pass" if v.passes_original else "fail", "adopted": "YES" if v.adopted else "no",
        "reason": v.reason} for v in verdicts]), index=False))

    wf = add_order_arms(walk_forward_blend(frame))
    full = frame[frame["season"].isin(seasons)]
    rows = []
    for band in (REFERENCE_BAND, *BANDS):
        arm_cols = {"blend": "blend"}
        for w in W_GRID:
            wf[f"_w{w}"] = arm_series(wf, [band], w)
            arm_cols[f"w={w}"] = f"_w{w}"
        t = band_spearman_table(wf, band, arm_cols)
        row = {"band": band_label(*band) + (" (reference)" if band == REFERENCE_BAND else ""),
               "n/season": round(t["n"].median(), 1)}
        for w in W_GRID:
            row[f"w={w}"] = round(float((t[f"w={w}"] - t["blend"]).mean()), 4)
        rows.append(row)
    out.append("\n## Dose-response, exploratory: mean in-band Spearman lift over the blend by within-band ADP weight w\n")
    out.append(df_to_markdown(pd.DataFrame(rows), index=False))

    arms = wf.rename(columns={"blend": "arm_blend", "order_all": "arm_order_all"})
    for band in BANDS:
        arms[f"arm_order_{band_label(*band)}"] = wf[f"order_{band_label(*band)}"]
    names = ["blend", "order_all", *[f"order_{band_label(*b)}" for b in BANDS]]
    res = as_results(arms, full, ks=KS, arm_names=tuple(names))
    metrics = ["top100_hit", "top150_hit", "top200_hit", "top250_hit", "spearman_total_fp", "ndcg_100", "ndcg_200"]
    t = lift_table(res, "blend", names[1:], metrics, n_boot=min(n_boot, 1000))
    out.append("\n## Whole-universe lift over the blend (paired bootstrap; top-K hits at a band's own edge cannot move)\n")
    out.append(df_to_markdown(t.round(4), index=False))
    means = pd.DataFrame({a: r.season_metrics[metrics].mean() for a, r in res.items()})
    out.append("\n## Season means per arm\n")
    out.append(df_to_markdown(means.round(4).reset_index().rename(columns={"index": "metric"}), index=False))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.backtest.adp_order_study", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="the full study from a cached walk-forward frame (seconds)")
    r.add_argument("frame", type=Path)
    r.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    print(report(load_frame(args.frame), n_boot=args.n_boot))
    return 0


if __name__ == "__main__":
    sys.exit(main())
