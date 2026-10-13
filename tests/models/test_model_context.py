"""BaselineContextProjector: contract, no-data degradation, leakage, registry (ADR 0046)."""
import numpy as np
import pytest
from model_testkit import TARGET, history_for, make_league

from src.backtest.leakage import assert_projector_ignores_future
from src.contracts import Projector
from src.models.context_baseline import BaselineContextLeanProjector, BaselineContextProjector
from src.models.registry import get_projector


@pytest.fixture(scope="module")
def tables():
    return make_league()


def test_is_a_registered_projector():
    assert isinstance(BaselineContextProjector(), Projector)
    assert get_projector("baseline_context").name == "baseline_context"


def test_projects_finite_values_without_transactions_or_snapshots(tables, monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr("src.ingest.wiki_transactions.read_team_transactions", missing)
    monkeypatch.setattr("src.ingest.nba_incoming.read_roster_snapshots", missing)
    out = BaselineContextProjector().project(history_for(tables))
    assert len(out) and np.isfinite(out["proj_fppg"]).all()


def test_assert_projector_ignores_future_passes(tables):
    assert_projector_ignores_future(BaselineContextProjector(), tables, TARGET, seed=3)


def test_lean_variant_uses_one_feature_and_is_registered(tables):
    assert get_projector("baseline_context_lean").name == "baseline_context_lean"
    assert BaselineContextLeanProjector.feature_cols == ("dU_x_share",)
    assert_projector_ignores_future(BaselineContextLeanProjector(), tables, TARGET, seed=3)
