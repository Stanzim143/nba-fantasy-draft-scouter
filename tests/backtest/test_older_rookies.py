import numpy as np
import pandas as pd

from src.backtest import older_rookies as orr


def frame(n_old=40, n_young=120, bias=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_old + n_young):
        old = i < n_old
        base = rng.uniform(8, 24)
        score = rng.normal(1, 1.5)
        actual = base + score + bias + rng.normal(0, 3)
        rows.append({"season": "2020-21", "player_id": i, "player_name": f"P{i}", "age": 24.5 if old else 20.5,
                     "is_rookie": True, "young": not old, "played": True, "base_fppg": base, "layer_fppg": base + score,
                     "score": score, "actual_gp": 60, "actual_fppg": actual, "breakout": actual - base >= 4, "useful": actual - base >= 6})
    return pd.DataFrame(rows)


def test_masks_split_rookies_by_age():
    f = frame(5, 7)
    old, young = orr.older_rookie_masks(f)
    assert old.sum() == 5 and young.sum() == 7 and not (old & young).any()


def test_a_biased_projection_is_detected_and_an_unbiased_one_is_not():
    biased = orr.bias_table(frame(bias=6.0), n_boot=300).set_index("group")
    fair = orr.bias_table(frame(bias=0.0, n_old=400, n_young=400), n_boot=300).set_index("group")
    assert biased.loc["older rookies (> young_age)", "layer_verdict"] == "biased"
    assert fair.loc["older rookies (> young_age)", "layer_verdict"] == "no significant bias"


def test_small_samples_are_reported_inconclusive():
    text = orr.render_report(frame(n_old=10), "baseline_offseason", command="x", n_boot=100)
    assert "inconclusive" in text
    assert "apply the decision rule" in orr.render_report(frame(n_old=40), "baseline_offseason", command="x", n_boot=100)
