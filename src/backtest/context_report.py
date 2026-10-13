"""Complement vs competitor study (ADR 0046): does the baseline's miss line up with what teammates supply or use?

    python -m src.backtest.context_report --seasons 2016-17:2025-26 --out reports/context_2026-10-13

Runs ``baseline`` and ``baseline_context`` walk-forward, computes the :mod:`src.features.context` features for every projected
player from ``History.until(tables, season)`` only, and reports (1) a pooled OLS (season fixed effects, HC1 errors) of the
baseline's signed log miss ``log(actual FPPG / projected FPPG)`` on the features: complements and competitors as *separate*
coefficients, out of sample by construction; (2) cohort MAE of FPPG for baseline vs context where the effect should be largest
(bigs who gain a passer, high-usage players who gain a competing scorer, and the opposite tails).
Players: >= 20 games and >= 15 mpg realised. Cohort cut points are quintiles of the feature within each season.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.mdutil import df_to_markdown
from src.backtest.harness import expand_seasons, walk_forward
from src.contracts import History
from src.features.context import FEATURES, TeamContext
from src.models.panel import season_starts
from src.models.registry import get_projector
from src.store import load_tables
from src.value.league import load_league


def _ols_hc1(X: np.ndarray, y: np.ndarray):
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = (X * e[:, None] ** 2).T @ X
    cov = XtX_inv @ meat @ XtX_inv * len(y) / max(len(y) - X.shape[1], 1)
    return b, np.sqrt(np.diag(cov))


def build(tables, seasons) -> pd.DataFrame:
    scoring = load_league()["scoring"]
    try:
        from src.ingest.wiki_transactions import read_team_transactions
        txn = read_team_transactions()
    except (ImportError, FileNotFoundError):
        txn = None
    res = {n: walk_forward(tables, get_projector(n), seasons, scoring=scoring).players for n in ("baseline", "baseline_context")}
    frames = []
    for s in seasons:
        base = res["baseline"].query("season == @s and projected and actual_gp >= 20 and actual_mpg >= 15")
        ctxp = res["baseline_context"].query("season == @s").set_index("player_id")["proj_fppg"]
        h = History.until(tables, s)
        ctx = TeamContext.build(h, txn)
        pids = base["player_id"].to_numpy("int64")
        X = ctx.for_players(pids, np.full(len(pids), int(season_starts(pd.Series([s]))[0])))
        f = pd.DataFrame(X, columns=FEATURES, index=base.index)
        out = base[["season", "player_id", "player_name", "proj_fppg", "actual_fppg"]].join(f)
        out["ctx_fppg"] = out["player_id"].map(ctxp)
        out["big"] = [ctx.group.get(int(p)) == "C" for p in pids]
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def analyse(df: pd.DataFrame) -> str:
    df = df[np.isfinite(df[list(FEATURES)]).all(axis=1) & (df["proj_fppg"] > 0) & (df["actual_fppg"] > 0)].copy()
    df["miss"] = np.log(df["actual_fppg"] / df["proj_fppg"])
    live = df[(df[list(FEATURES)].abs().sum(axis=1) > 0)]
    fe = pd.get_dummies(live["season"], drop_first=True).to_numpy(float)
    X = np.column_stack([np.ones(len(live)), live[list(FEATURES)].to_numpy(float), fe])
    b, se = _ols_hc1(X, live["miss"].to_numpy(float))
    coef = pd.DataFrame({"feature": ["intercept", *FEATURES], "coef": b[:len(FEATURES) + 1], "se": se[:len(FEATURES) + 1]})
    coef["t"] = coef["coef"] / coef["se"]
    lines = [f"# Complement vs competitor (ADR 0046): {len(live)} player-seasons with a computed context\n",
             "## Baseline signed log miss on the features (pooled OLS, season FE, HC1)\n", df_to_markdown(coef.round(4)), ""]

    def cohort(name, mask):
        d = live[mask]
        if len(d) < 15:
            return None
        return dict(cohort=name, n=len(d), bias_base=(d["actual_fppg"] - d["proj_fppg"]).mean(),
                    mae_base=(d["actual_fppg"] - d["proj_fppg"]).abs().mean(),
                    mae_ctx=(d["actual_fppg"] - d["ctx_fppg"]).abs().mean())

    q = lambda col, p: live.groupby("season")[col].transform(lambda x: x.quantile(p))   # noqa: E731
    big = live["big"]
    rows = [cohort("bigs, top-quintile dA (gain passer supply)", big & (live["dA"] >= q("dA", 0.8))),
            cohort("bigs, bottom-quintile dA (lose passer supply)", big & (live["dA"] <= q("dA", 0.2))),
            cohort("non-bigs, top-quintile dU (gain competing usage)", ~big & (live["dU"] >= q("dU", 0.8))),
            cohort("non-bigs, bottom-quintile dU (lose competing usage)", ~big & (live["dU"] <= q("dU", 0.2))),
            cohort("top-quintile dC (gain a lead creator)", live["dC"] >= q("dC", 0.8)),
            cohort("bottom-quintile dC (lose a lead creator)", live["dC"] <= q("dC", 0.2)),
            cohort("all", live["dA"].notna())]
    coh = pd.DataFrame([r for r in rows if r])
    lines += ["## Cohorts: signed bias (actual - projected FPPG) of baseline; MAE of baseline vs context\n", df_to_markdown(coh.round(3))]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seasons", default="2016-17:2025-26")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    seasons = expand_seasons(a.seasons)
    df = build(load_tables(), seasons)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "context_rows.parquet")
    text = analyse(df)
    (out / "context_report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
