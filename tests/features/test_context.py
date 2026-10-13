"""Unit tests for src.features.context: complement/competitor features, returners, snapshots, fit fallback (ADR 0046).

Previous season 2016-17, target 2017-18. Team A: player 1 (the player), 2 (passer, 8 ast/game, plays 5 of 10 games),
3 (scorer, 0 ast, 20 usage). Player 4 sat out 2016-17 entirely but played team A in 2015-16 (a returner).
"""
import numpy as np
import pandas as pd

from src.contracts import History
from src.features.context import FEATURES, LOG_ADJ_CAP, MIN_FIT_ROWS, SCALE, ContextFeatures, TeamContext

A, B = 1, 2
S, S0, TARGET = "2016-17", "2015-16", "2017-18"


def _rows(season, g, pid, team, ast, fga):
    return dict(season=season, game_id=f"{season}-{g}", game_date=pd.Timestamp("2016-11-01") + pd.Timedelta(days=g),
                player_id=pid, team_id=team, min=30.0, fga=fga, fta=0, tov=0, ast=ast)


def _history() -> History:
    rows = []
    for g in range(10):
        rows += [_rows(S, g, 1, A, 1, 10), _rows(S, g, 3, A, 0, 20), _rows(S, g, 9, B, 0, 5)]
        if g < 5:
            rows.append(_rows(S, g, 2, A, 8, 5))
    for g in range(10):
        rows.append(_rows(S0, g, 4, A, 6, 12))
        rows.append(dict(_rows(S0, g, 1, A, 1, 10)))
    gl = pd.DataFrame(rows)
    tg = pd.DataFrame([dict(season=s, game_id=f"{s}-{g}", team_id=t) for s in (S, S0) for g in range(10) for t in (A, B)])
    pl = pd.DataFrame([dict(player_id=p, position=pos) for p, pos in ((1, "C"), (2, "G"), (3, "F"), (4, "G"), (9, "F"))])
    return History(TARGET, gl, tg, pl, pd.DataFrame())


def test_returner_is_on_the_expected_roster_and_adds_supply():
    ctx = TeamContext.build(_history(), None)
    assert ctx.expected_roster(A, 2017) == {1, 2, 3, 4}
    f = dict(zip(FEATURES, ctx.for_players(np.array([1]), np.array([2017]))[0]))
    # experienced: passer 2 on the floor half the time (0.5 * 8) ; expected: 2 at availability 0.5 (4) + returner 4 at 1.0 (6)
    assert np.isclose(f["dA"], (4 + 6 - 4) / SCALE)
    assert np.isclose(f["dA_x_big"], f["dA"])           # player 1 is a center
    assert f["dC"] > 0                                  # a better creator than he played with


def test_departure_removes_a_teammate_and_unknown_player_is_zero():
    txn = pd.DataFrame([dict(season=TARGET, team_id=A, player_id=2, direction="out", source_kind="trade",
                             txn_date=pd.Timestamp("2017-07-01"))])
    ctx = TeamContext.build(_history(), txn)
    assert ctx.expected_roster(A, 2017) == {1, 3, 4}
    assert not ctx.for_players(np.array([999]), np.array([2017])).any()


def test_snapshot_overrides_the_roster():
    snap = pd.DataFrame([dict(season=TARGET, player_id=p, team_id=t) for p, t in ((1, A), (3, A), (9, A))])
    ctx = TeamContext.build(_history(), None, snap)
    assert ctx.expected_roster(A, 2017) == {1, 3, 9}


def test_fit_is_clipped_and_falls_back_to_zero_when_thin():
    h = _history()
    n = 200
    pids, ts = np.ones(n, "int64"), np.full(n, 2017, "int64")
    names = ("fga", "fta", "fg3a", "ast", "tov", "fg_pct", "fg3_pct")
    pred = {k: np.full(n, 0.5) for k in names}
    actual = {k: np.full(n, 0.4) for k in names}
    out = ContextFeatures.fit(h, None, None, pids, ts, pred, actual, np.full(n, 1000.0)).build(np.array([1]), np.array([2017]))
    assert all(abs(v[0]) <= LOG_ADJ_CAP for v in out.values())
    m = MIN_FIT_ROWS - 1
    thin = ContextFeatures.fit(h, None, None, pids[:m], ts[:m], {k: v[:m] for k, v in pred.items()},
                               {k: v[:m] for k, v in actual.items()}, np.full(m, 1000.0))
    assert all(not b.any() for b in thin.beta.values())
