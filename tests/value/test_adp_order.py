"""ADP order by rank band (ADR 0047): the permutation, the evidence-gated file, and the board columns."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from model_testkit import history_for, make_league  # noqa: E402

from src.models.baseline import BaselineProjector  # noqa: E402
from src.value import adp_blend as AB  # noqa: E402
from src.value import adp_order as AO  # noqa: E402
from src.value.board import build_board  # noqa: E402


def _players(n=160, seed=0, listed=120):
    """Blend totals strictly decreasing in player id; the first ``listed`` ids carry a shuffled ADP."""
    rng = np.random.default_rng(seed)
    total = 10000.0 - 40.0 * np.arange(n)
    adp = np.full(n, np.nan)
    adp[:listed] = rng.permutation(np.arange(1, listed + 1)).astype(float)
    return total, adp, np.arange(n)


def _band_of(rank, bands):
    for k, (lo, hi) in enumerate(bands):
        if rank >= lo and (hi is None or rank <= hi):
            return k
    return -1


# --------------------------------------------------------------------------- the permutation

def test_band_players_get_their_own_totals_in_adp_order():
    total, adp, ids = _players()
    out = AO.reorder_totals(total, adp, ids, [(51, 100)])
    band = np.flatnonzero((ids >= 50) & (ids <= 99))               # blend rank = id + 1, all listed
    by_adp = band[np.argsort(adp[band])]
    assert np.allclose(out[by_adp], np.sort(total[band])[::-1])    # best ADP holds the band's largest total
    assert np.allclose(np.sort(out[band]), np.sort(total[band]))   # the same totals, nothing created or lost


def test_only_the_band_moves_and_nobody_crosses_a_band_edge():
    total, adp, ids = _players()
    bands = [(51, 100), (101, 150)]
    out = AO.reorder_totals(total, adp, ids, bands)
    outside = (ids < 50) | (ids >= 150)
    assert np.array_equal(out[outside], total[outside])            # ranks 1-50 and 151+ untouched
    rank_before = AO.blend_ranks(total, ids)
    for i in np.flatnonzero(~outside):                              # each player's new total is one of his own band's totals
        j = int(np.argmin(np.abs(total - out[i])))
        assert _band_of(rank_before[i], bands) == _band_of(rank_before[j], bands)
    assert np.allclose(np.sort(out), np.sort(total))


def test_unlisted_players_inside_a_band_keep_their_total_and_listed_ones_share_the_rest():
    total, adp, ids = _players(listed=160)
    adp[60:70] = np.nan                                             # ten unlisted players in the middle of band 51-100
    out = AO.reorder_totals(total, adp, ids, [(51, 100)])
    assert np.array_equal(out[60:70], total[60:70])
    listed_in_band = np.array([i for i in range(50, 100) if np.isfinite(adp[i])])
    assert np.allclose(np.sort(out[listed_in_band]), np.sort(total[listed_in_band]))
    best = listed_in_band[np.argmin(adp[listed_in_band])]
    assert out[best] == total[listed_in_band].max()


def test_open_ended_last_band_and_a_band_beyond_coverage():
    total, adp, ids = _players(n=300, listed=300)
    out = AO.reorder_totals(total, adp, ids, [(251, None)])
    assert np.array_equal(out[:250], total[:250])
    assert np.allclose(np.sort(out[250:]), np.sort(total[250:]))
    assert not np.array_equal(out[250:], total[250:])
    small, sadp, sids = _players(n=40, listed=40)
    assert np.array_equal(AO.reorder_totals(small, sadp, sids, [(51, 100)]), small)   # nobody that deep: identity


def test_identity_cases_and_determinism():
    total, adp, ids = _players()
    assert np.array_equal(AO.reorder_totals(total, adp, ids, []), total)
    assert np.array_equal(AO.reorder_totals(total, adp, ids, [(51, 100)], w=0.0), total)
    assert np.array_equal(AO.reorder_totals(total, np.full(len(total), np.nan), ids, list(AO.BANDS)), total)
    a = AO.reorder_totals(total, adp, ids, list(AO.BANDS))
    assert np.array_equal(a, AO.reorder_totals(total, adp, ids, list(AO.BANDS)))
    tied = AO.reorder_totals(np.full(60, 100.0), np.full(60, 5.0), np.arange(60), [(1, 60)])
    assert np.array_equal(tied, np.full(60, 100.0))                 # equal totals, equal ADP: nothing to decide, no crash


def test_ties_in_adp_break_by_player_id():
    total = np.array([300.0, 200.0, 100.0])
    out = AO.reorder_totals(total, np.array([7.0, 7.0, 7.0]), np.array([2, 0, 1]), [(1, 3)])
    assert np.array_equal(out, np.array([100.0, 300.0, 200.0]))     # ids 0, 1, 2 get 300, 200, 100: rows hold ids 2, 0, 1


def test_partial_weight_moves_between_blend_and_adp_order():
    total, adp, ids = _players()
    full = AO.reorder_totals(total, adp, ids, [(51, 100)], w=1.0)
    half = AO.reorder_totals(total, adp, ids, [(51, 100)], w=0.5)
    band = np.arange(50, 100)

    def corr(x):
        return np.corrcoef(pd.Series(x[band]).rank(), pd.Series(-adp[band]).rank())[0, 1]

    assert corr(total) < corr(half) < corr(full)
    assert np.allclose(np.sort(half[band]), np.sort(total[band]))


def test_input_validation():
    total, adp, ids = _players()
    with pytest.raises(ValueError, match="w must"):
        AO.reorder_totals(total, adp, ids, [(51, 100)], w=1.5)
    with pytest.raises(ValueError, match="overlap"):
        AO.reorder_totals(total, adp, ids, [(10, 40), (30, 60)])
    with pytest.raises(ValueError, match="same length"):
        AO.reorder_totals(total, adp[:-1], ids, [(51, 100)])


# --------------------------------------------------------------------------- the evidence-gated file

def _order(adopt=((51, 100),), model="m"):
    bands = [AO.BandVerdict(lo, hi, (lo, hi) in adopt, reason="r", lift=0.1) for lo, hi in AO.BANDS]
    return AO.AdpOrder(bands, model, ["2018-19"], "now")


def test_only_adopted_bands_are_applied_and_the_file_round_trips(tmp_path):
    o = _order()
    assert o.adopted() == [(51, 100)]
    assert AO.describe(o) == "ADP order applied inside blend ranks 51-100"
    assert AO.describe(_order(adopt=())) == "no ADP-order band passed its test" and AO.describe(None) == ""
    path = o.save(tmp_path / "x" / AO.ORDER_FILE)
    assert AO.AdpOrder.load(path) == o


def test_load_adp_order_modes(tmp_path):
    assert AO.load_adp_order("off", tmp_path) is None and AO.load_adp_order(None, tmp_path) is None
    assert AO.load_adp_order("auto", tmp_path) is None
    o = _order()
    path = o.save(tmp_path / "processed" / AO.ORDER_FILE)
    assert AO.load_adp_order("auto", tmp_path, "m") == o
    assert AO.load_adp_order("auto", tmp_path, "other") is None        # decided on another model's blend: not applied
    assert AO.load_adp_order(str(path), tmp_path, "other") == o        # explicit path: warned only
    path.write_text("{not json", encoding="utf-8")
    assert AO.load_adp_order("auto", tmp_path) is None                 # a corrupt file never blocks the board
    with pytest.raises(FileNotFoundError):
        AO.load_adp_order(str(tmp_path / "missing.json"), tmp_path)


# --------------------------------------------------------------------------- the board

def _board_inputs():
    tables = make_league(n_teams=14, games_per_team=40, seed=8)
    hist = history_for(tables)
    proj = BaselineProjector().project(hist)
    rng = np.random.default_rng(1)
    listed = proj.nlargest(100, "proj_total_fp")["player_id"].to_numpy()
    adp = pd.DataFrame({"player_id": listed, "adp": rng.permutation(np.arange(1, 101)).astype(float)})
    blend = AB.AdpBlend([200.0, -300.0, 30.0, 0.6, 0.0], float(proj["proj_total_fp"].mean()), "baseline", ["2016-17"], 1)
    return proj, hist, adp, blend


def test_board_columns_are_additive_and_the_totals_are_the_blends_own():
    proj, hist, adp, blend = _board_inputs()
    base = build_board(proj, hist.players, season_games=40, adp=adp, blend=blend)
    order = AO.AdpOrder([AO.BandVerdict(11, 40, True)], "baseline", ["2018-19"])
    out = build_board(proj, hist.players, season_games=40, adp=adp, blend=blend, adp_order=order)
    assert list(out.columns) == list(base.columns) + list(AO.ORDER_COLUMNS)
    pd.testing.assert_frame_equal(out[base.columns].reset_index(drop=True), base.reset_index(drop=True))
    assert np.allclose(np.sort(out["adp_order_total_fp"]), np.sort(out["blend_total_fp"]))
    assert sorted(out["adp_order_rank"]) == list(range(1, len(out) + 1))
    assert out.sort_values("adp_order_rank")["adp_order_vorp"].is_monotonic_decreasing
    assert out.attrs["adp_order_note"] == "ADP order applied inside blend ranks 11-40"
    moved = (out["adp_order_total_fp"] != out["blend_total_fp"]).to_numpy()
    ranks = AO.blend_ranks(out["blend_total_fp"].to_numpy(), out["player_id"].to_numpy())
    assert moved.any() and ((ranks[moved] >= 11) & (ranks[moved] <= 40)).all()


def test_no_adopted_band_or_no_blend_means_no_columns():
    proj, hist, adp, blend = _board_inputs()
    base = build_board(proj, hist.players, season_games=40, adp=adp, blend=blend)
    none = build_board(proj, hist.players, season_games=40, adp=adp, blend=blend, adp_order=_order(adopt=()))
    pd.testing.assert_frame_equal(none, base)
    no_blend = build_board(proj, hist.players, season_games=40, adp=adp, adp_order=_order())
    assert not any(c in no_blend.columns for c in AO.ORDER_COLUMNS)
