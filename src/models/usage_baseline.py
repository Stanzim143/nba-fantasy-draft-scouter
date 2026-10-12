"""``BaselineUsageProjector``: BaselineProjector + usage-competition adjustment on per-minute rates (ADR 0045).

Same wiring as the other feature layers (one hook, ``_build_usage_features``); minutes are untouched. Missing
``team_transactions`` degrades to zero features, i.e. plain ``baseline``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.contracts import History
from src.features.usage import USAGE_RATES, UsageFeatures
from src.models.baseline import BaselineProjector
from src.models.rates import SPECS, predict_rate


class UsageHooks:
    """Mixin: fills the usage slot of ``BaselineProjector`` with :class:`UsageFeatures`."""

    def _build_usage_features(self, history: History, sub, rows: pd.DataFrame, mpg_est: np.ndarray,
                              rates: dict) -> UsageFeatures:
        try:
            from src.ingest.wiki_transactions import read_team_transactions
            transactions = read_team_transactions()
        except (ImportError, FileNotFoundError):
            transactions = None
        mpg = np.clip(mpg_est, 0.0, self.config.mpg_max)
        pred, actual = {}, {}
        for name in USAGE_RATES:
            spec = SPECS[name]
            pred[name] = predict_rate(rates[name], sub, mpg)[0]
            actual[name] = rows[spec.num].to_numpy(float) / np.maximum(rows[spec.den].to_numpy(float), 1e-9)
        return UsageFeatures.fit(history, transactions, sub.pids, sub.target_s, pred, actual, rows["min"].to_numpy(float))


class BaselineUsageProjector(UsageHooks, BaselineProjector):
    """Registered as ``"baseline_usage"`` in ``src.models.registry``."""

    name = "baseline_usage"
