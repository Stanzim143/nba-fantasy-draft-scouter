"""ADP order by rank band study (ADR 0047): the decision rule on planted signals, so it cannot rot or quietly loosen."""
import numpy as np
import pandas as pd
import pytest

from src.backtest import adp_order_study as S

SEASONS = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]


def _frame(signal=1.0, clean_sign=1.0, n=160, seed=0):
    """Blend totals strictly decreasing in id. In blend ranks 51-100 ADP is a shuffle of the band's positions and the
    actual total follows ADP by ``signal`` (negated in the clean-ADP season when ``clean_sign`` is -1); elsewhere ADP and
    the actual total follow the blend order exactly, so no other band has anything to gain."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in SEASONS:
        i = np.arange(n)
        blend = 10000.0 - 40.0 * i
        adp = (i + 1).astype(float)
        band = (i >= 50) & (i < 100)
        adp[band] = 50.0 + rng.permutation(50) + 1
        sign = clean_sign if s in S.CLEAN_ADP_SEASONS else 1.0
        actual = blend + rng.normal(0, 20, n)
        actual[band] = 8000.0 - sign * signal * 40.0 * (adp[band] - 50) + rng.normal(0, 20, np.sum(band)) if signal else \
            8000.0 + rng.normal(0, 800, np.sum(band))
        rows.append(pd.DataFrame({"season": s, "player_id": i, "player_name": [f"P{k}" for k in i], "projected": True,
                                  "played": True, "proj_total_fp": blend, "proj_gp": 70.0, "actual_total_fp": actual,
                                  "actual_gp": 70.0, "adp": adp, "blend": blend}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture
def patched(monkeypatch):
    """Skip the walk-forward regression: the planted ``blend`` column is the blend."""
    monkeypatch.setattr(S, "walk_forward_blend", lambda frame: frame[frame["projected"]].copy().reset_index(drop=True))


def test_a_planted_band_signal_is_adopted_and_only_that_band(patched):
    f = _frame()
    verdicts, seasons = S.decide(f, n_boot=300)
    by = {v.label: v for v in verdicts}
    assert seasons == SEASONS
    assert by["51-100"].adopted and by["51-100"].passes_original and by["51-100"].lift > 0.5
    assert by["51-100"].wins == "8/8" and by["51-100"].p_holm < 0.05 and by["51-100"].clean_lift > 0
    assert not any(by[k].adopted for k in ("101-150", "151-200", "201-250", "251+"))
    assert by["101-150"].reason                                      # every band says why


def test_no_signal_adopts_nothing(patched):
    verdicts, _ = S.decide(_frame(signal=0.0), n_boot=300)
    assert not any(v.adopted for v in verdicts)


def test_a_lift_that_vanishes_in_the_clean_adp_season_is_vetoed(patched):
    verdicts, _ = S.decide(_frame(clean_sign=-1.0), n_boot=300)
    v = {x.label: x for x in verdicts}["51-100"]
    assert v.passes_original and not v.adopted                       # passes the five original criteria, vetoed by amendment 1
    assert v.clean_lift < 0 and "amendment 1" in v.reason


def test_untestable_bands_are_never_adopted(patched):
    f = _frame(n=120)                                                # nobody beyond rank 120 is listed
    v = {x.label: x for x in S.decide(f, n_boot=100)[0]}
    assert not v["251+"].adopted and v["251+"].reason.startswith("not testable")
    assert not v["201-250"].adopted


def test_holm_is_monotone_and_matches_known_values():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert S.holm([0.5]) == [0.5]
    adj = S.holm([0.001, 0.2, 0.0005])
    assert all(a >= p for a, p in zip(adj, [0.001, 0.2, 0.0005])) and max(adj) <= 1.0


def test_boot_lift_is_deterministic_and_handles_degenerate_input():
    d = np.array([0.1, 0.2, -0.05, 0.15, 0.3])
    a, b = S.boot_lift(d, n_boot=500), S.boot_lift(d, n_boot=500)
    assert a == b and a["wins"] == 4 and a["n"] == 5 and a["lo"] < a["lift"] < a["hi"]
    assert S.boot_lift(np.array([np.nan]))["n"] == 0


def test_pair_win_rate():
    actual = np.array([5.0, 4.0, 3.0, 2.0])
    perfect = np.array([4.0, 5.0, 3.0, 2.0])                        # swaps the top pair against the blend
    blend = np.array([5.0, 4.0, 3.0, 2.0])
    assert S.pair_win_rate(perfect, blend, actual) == 0.0           # the one disagreed pair, arm wrong
    assert S.pair_win_rate(actual, perfect, actual) == 1.0
    assert np.isnan(S.pair_win_rate(actual, actual, actual))        # no disagreement: undefined, not 0


def test_band_spearman_is_scored_on_the_moved_players_only(patched):
    f = _frame()
    wf = S.add_order_arms(S.walk_forward_blend(f))
    t = S.band_spearman_table(wf, (51, 100), {"blend": "blend", "adp": "order_51-100"})
    assert (t["n"] == 50).all() and (t["adp"] > t["blend"]).all()
    assert t["adp"].mean() > 0.95                                     # ADP order is the planted truth inside the band
    other = S.band_spearman_table(wf, (101, 150), {"blend": "blend", "adp": "order_101-150"})
    assert (other["adp"] - other["blend"]).abs().max() < 1e-9        # nothing planted there: ADP order == blend order


def test_arms_preserve_each_seasons_total_multiset(patched):
    wf = S.add_order_arms(S.walk_forward_blend(_frame()))
    for _, g in wf.groupby("season"):
        for col in [c for c in wf.columns if c.startswith("order_")]:
            assert np.allclose(np.sort(g[col]), np.sort(g["blend"]))
