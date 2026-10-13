"""``BaselineContextProjector``: BaselineProjector + complement/competitor teammate context on rates (ADR 0046).

Fills the same ``usage_features`` slot as ADR 0045 (same multiplier interface); minutes are untouched. Missing
``team_transactions`` / snapshots degrade to zero features, i.e. plain ``baseline``. The live target season uses the newest
``roster_snapshots`` day of that season for the expected roster (a backtested season has none and uses transactions).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.contracts import History
from src.features.context import FEATURES, LEAN_FEATURES, TARGET_RATES, ContextFeatures
from src.models.baseline import BaselineProjector
from src.models.rates import SPECS, predict_rate


def _live_snapshot(history: History) -> pd.DataFrame | None:
    try:
        from src.ingest.nba_incoming import latest_snapshot, read_roster_snapshots
        snap = latest_snapshot(read_roster_snapshots())
    except (ImportError, FileNotFoundError, OSError, ValueError, KeyError):
        return None
    if snap is None or not len(snap) or "season" not in snap.columns:
        return None
    snap = snap[snap["season"] == history.target_season]
    return snap if len(snap) else None


class ContextHooks:
    feature_cols: tuple = FEATURES

    def _build_usage_features(self, history: History, sub, rows: pd.DataFrame, mpg_est: np.ndarray,
                              rates: dict) -> ContextFeatures:
        try:
            from src.ingest.wiki_transactions import read_team_transactions
            transactions = read_team_transactions()
        except (ImportError, FileNotFoundError):
            transactions = None
        mpg = np.clip(mpg_est, 0.0, self.config.mpg_max)
        pred, actual, weights = {}, {}, {}
        for name in TARGET_RATES:
            spec = SPECS[name]
            pred[name] = predict_rate(rates[name], sub, mpg)[0]
            actual[name] = rows[spec.num].to_numpy(float) / np.maximum(rows[spec.den].to_numpy(float), 1e-9)
            if spec.kind == "pct":
                weights[name] = rows[spec.den].to_numpy(float)
        return ContextFeatures.fit(history, transactions, _live_snapshot(history), sub.pids, sub.target_s, pred, actual,
                                   rows["min"].to_numpy(float), weights, self.feature_cols)


class BaselineContextProjector(ContextHooks, BaselineProjector):
    """Registered as ``"baseline_context"`` in ``src.models.registry``."""

    name = "baseline_context"


class BaselineContextLeanProjector(ContextHooks, BaselineProjector):
    """Only the competitor feature ``dU_x_share`` (ADR 0047); registered as ``"baseline_context_lean"``."""

    name = "baseline_context_lean"
    feature_cols = LEAN_FEATURES
