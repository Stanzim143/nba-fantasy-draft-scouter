"""BaselineUsageProjector: contract, no-transactions fallback equals plain baseline, leakage, registry (ADR 0045)."""
import numpy as np
import pytest
from model_testkit import TARGET, history_for, make_league

from src.backtest.leakage import assert_projector_ignores_future
from src.contracts import Projector
from src.models.baseline import BaselineProjector
from src.models.registry import get_projector
from src.models.usage_baseline import BaselineUsageProjector


@pytest.fixture(scope="module")
def tables():
    return make_league()


def test_is_a_registered_projector():
    assert isinstance(BaselineUsageProjector(), Projector)
    assert get_projector("baseline_usage").name == "baseline_usage"


def test_without_transactions_it_equals_plain_baseline(tables, monkeypatch):
    def missing():
        raise FileNotFoundError

    monkeypatch.setattr("src.ingest.wiki_transactions.read_team_transactions", missing)
    h = history_for(tables)
    a = BaselineUsageProjector().project(h).sort_values("player_id").reset_index(drop=True)
    b = BaselineProjector().project(h).sort_values("player_id").reset_index(drop=True)
    assert np.allclose(a["proj_fppg"], b["proj_fppg"], atol=1e-6)


def test_assert_projector_ignores_future_passes(tables):
    assert_projector_ignores_future(BaselineUsageProjector(), tables, TARGET, seed=3)
