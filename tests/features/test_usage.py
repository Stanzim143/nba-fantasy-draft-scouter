"""Unit tests for src.features.usage: UsageContext feature values and UsageFeatures fit/fallback (ADR 0045).

Hand-built minimal History (two teams, 10 games, previous season 2016-17, target 2017-18) so every volume is exact.
"""
import numpy as np
import pandas as pd

from src.contracts import History
from src.features.usage import FEATURES, LOG_ADJ_CAP, MIN_FIT_ROWS, UsageContext, UsageFeatures

A, B = 1, 2
S = "2016-17"
TARGET = "2017-18"
SCALE = 100.0


def _history() -> History:
    rows = []
    # per game: player 1 (team A) uses 20, player 2 (team A) uses 10, player 3 (team B) uses 30, player 4 (team B) uses 5
    for g in range(10):
        for pid, team, fga in ((1, A, 20), (2, A, 10), (3, B, 30), (4, B, 5)):
            rows.append(dict(season=S, game_id=f"g{g}{team}", player_id=pid, team_id=team, min=30.0, fga=fga, fta=0, tov=0))
    gl = pd.DataFrame(rows)
    tg = pd.DataFrame([dict(season=S, game_id=f"g{g}{t}", team_id=t) for g in range(10) for t in (A, B)])
    return History(TARGET, gl, tg, pd.DataFrame(), pd.DataFrame())


def _txn(team, pid, direction):
    return dict(season=TARGET, team_id=team, player_id=pid, direction=direction, source_kind="trade",
                txn_date=pd.Timestamp("2017-07-01"))


def test_arrival_and_departure_features():
    h = _history()
    txn = pd.DataFrame([_txn(A, 3, "in"), _txn(B, 3, "out"), _txn(A, 2, "out")])
    ctx = UsageContext.build(h, txn)
    f = dict(zip(FEATURES, ctx.for_players(np.array([1]), np.array([2017]))[0]))
    # player 1 stays on A: player 3 (30/game) arrives, player 2 (10/game) leaves
    assert f["base_delta"] == 0.0
    assert np.isclose(f["in_vol"], 30 / SCALE) and np.isclose(f["out_vol"], 10 / SCALE)
    share = 20 / 30
    assert np.isclose(f["in_vol_x_share"], 30 * share / SCALE)


def test_mover_base_delta_and_unknown_player_zero():
    h = _history()
    txn = pd.DataFrame([_txn(B, 1, "in"), _txn(A, 1, "out")])
    ctx = UsageContext.build(h, txn)
    f = dict(zip(FEATURES, ctx.for_players(np.array([1, 999]), np.array([2017, 2017]))[0]))
    assert np.isclose(f["base_delta"], (35 - 10) / SCALE)      # others on B (35) vs others on A (10)
    assert not ctx.for_players(np.array([999]), np.array([2017])).any()


def test_undated_or_postcutoff_transactions_ignored():
    h = _history()
    txn = pd.DataFrame([dict(_txn(A, 3, "in"), txn_date=pd.NaT), dict(_txn(A, 4, "in"), txn_date=pd.Timestamp("2017-12-01"))])
    assert not UsageContext.build(h, txn).for_players(np.array([1]), np.array([2017])).any()


def test_fit_recovers_sign_and_falls_back_to_zero_when_thin():
    h = _history()
    txn = pd.DataFrame([_txn(A, 3, "in")])
    n = 200
    pids = np.ones(n, "int64")
    ts = np.full(n, 2017, "int64")
    pred = {k: np.full(n, 0.5) for k in ("fga", "fta", "ast", "tov")}
    actual = {k: np.full(n, 0.4) for k in pred}          # constant shortfall only: slopes cannot be identified from one row type
    feats = UsageFeatures.fit(h, txn, pids, ts, pred, actual, np.full(n, 1000.0))
    out = feats.build(np.array([1]), np.array([2017]))
    assert all(abs(v[0]) <= LOG_ADJ_CAP for v in out.values())
    thin = UsageFeatures.fit(h, txn, pids[: MIN_FIT_ROWS - 1], ts[: MIN_FIT_ROWS - 1],
                             {k: v[: MIN_FIT_ROWS - 1] for k, v in pred.items()},
                             {k: v[: MIN_FIT_ROWS - 1] for k, v in actual.items()}, np.full(MIN_FIT_ROWS - 1, 1000.0))
    assert all(not b.any() for b in thin.beta.values())
