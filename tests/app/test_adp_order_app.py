"""The app side of the ADP order (ADR 0047): the column shows only when the board has it, and the caption names the bands."""
import pandas as pd

from src.app import glossary
from src.app.state import RANK_CAPTION, display_columns, rank_caption
from src.value.adp_order import ORDER_COLUMNS


def _board(with_order: bool) -> pd.DataFrame:
    cols = {"rank": [1], "name": ["A"], "position": ["PG"], "tier": [1], "proj_fppg": [30.0], "proj_gp": [70.0],
            "proj_total_fp": [2100.0], "vorp": [900.0], "fppg_p10": [20.0], "fppg_p50": [30.0], "fppg_p90": [40.0],
            "adp": [3.0], "adp_gap": [2.0], "blend_rank": [2]}
    if with_order:
        cols["adp_order_rank"] = [1]
    b = pd.DataFrame(cols)
    if with_order:
        b.attrs["adp_order_note"] = "ADP order applied inside blend ranks 51-100"
    return b


def test_the_column_sits_beside_blend_rank_only_when_present():
    with_col = display_columns(_board(True))
    assert with_col.index("adp_order_rank") == with_col.index("blend_rank") + 1
    assert "adp_order_rank" not in display_columns(_board(False))


def test_the_caption_names_the_applied_bands_and_is_unchanged_without_them():
    assert rank_caption(_board(False)) == RANK_CAPTION
    cap = rank_caption(_board(True))
    assert cap.startswith(RANK_CAPTION) and "ranks 51-100" in cap and "tie-breaker" in cap
    no_note = _board(True)
    no_note.attrs.clear()
    assert rank_caption(no_note) == RANK_CAPTION


def test_every_new_column_is_in_the_glossary():
    for c in ORDER_COLUMNS:
        assert glossary.entry(c) is not None and glossary.tooltip(c), c
