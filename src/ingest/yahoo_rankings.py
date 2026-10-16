"""Parse a manually-downloaded Yahoo Fantasy Basketball "Draft Analysis" workbook (.xlsx) into the
shared external-rankings shape -- see ``docs/adr/0028-external-rankings-compare.md``.

Unlike ``espn_adp.py``, this is not a live HTTP pull: the user exports the workbook from Yahoo's own
UI by hand and drops it somewhere on disk, and this module just reads that file. The workbook's
"Players" sheet is not a clean table starting at row 0 -- it carries a few banner/caption rows above
the real header (title, scoring-format note, capture-date note, a blank row), so :func:`parse_yahoo_xlsx`
locates the header row defensively by scanning for the literal cell value ``"Yahoo Display Order"``
rather than assuming a fixed number of rows to skip.

Pipeline:

    parse_yahoo_xlsx(path)                        -> DataFrame (the "parsed" shape resolve_players wants)
    load_yahoo_rankings(path, players)            -> ResolveResult (parsed, then resolved onto player_id)

``read_source_notes`` is a small best-effort helper for the workbook's "Source & Notes" sheet, kept
separate since it's informational only (shown by the app/CLI as context), not part of the resolved
contract shape.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.contracts import data_dir
from src.ingest.external_rankings import ResolveResult, resolve_players
from src.store import read_table

#: The literal first-cell value of the real header row in the "Players" sheet. Everything above this
#: row is banner/caption text; everything below it (until the sheet ends) is data.
HEADER_ANCHOR = "Yahoo Display Order"

PLAYERS_SHEET = "Players"
SOURCE_NOTES_SHEET = "Source & Notes"

#: Env var / default location the CLI looks for the workbook when --path is not given.
DEFAULT_PATH_ENV = "YAHOO_RANKINGS_PATH"


class YahooRankingsError(RuntimeError):
    """The workbook is missing a sheet or the expected header row -- stop rather than guess."""


def _find_header_row(raw: pd.DataFrame) -> int:
    """Scan column 0 of a header=None-read sheet for :data:`HEADER_ANCHOR`."""
    first_col = raw.iloc[:, 0]
    for i, val in enumerate(first_col):
        if isinstance(val, str) and val.strip() == HEADER_ANCHOR:
            return i
    raise YahooRankingsError(
        f"could not find header row (first cell == {HEADER_ANCHOR!r}) in the {PLAYERS_SHEET!r} sheet"
    )


def _clean_cell(val):
    """openpyxl/pandas gives us NaN for a blank cell; normalize that (and empty strings) to None."""
    if val is None:
        return None
    if isinstance(val, float) and pd.isna(val):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    return val


def _number(val: Any, kind: type, column: str, what: str):
    try:
        return kind(val)
    except (ValueError, TypeError) as exc:
        raise YahooRankingsError(f"{what}: non-numeric {column} {val!r}") from exc


def parse_yahoo_xlsx(path: Path) -> pd.DataFrame:
    """Parse the "Players" sheet of a Yahoo draft-analysis workbook into the ``resolve_players``
    "parsed" shape: ``source_id, source_name_raw, name_parsed, team, positions, status_tag, ext_rank,
    adp, ecr_vs_adp``. Row order follows Yahoo's own Rank/display order. Raises
    :class:`YahooRankingsError` if the sheet or its header row cannot be found.
    """
    try:
        sheets = pd.read_excel(path, sheet_name=None, header=None, engine="openpyxl")
    except (ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise YahooRankingsError(f"could not open {path}: {type(exc).__name__}: {exc}") from exc

    if PLAYERS_SHEET not in sheets:
        raise YahooRankingsError(
            f"{path}: no {PLAYERS_SHEET!r} sheet found (sheets present: {sorted(sheets)})"
        )
    raw = sheets[PLAYERS_SHEET]

    header_row = _find_header_row(raw)
    columns = [str(c).strip() for c in raw.iloc[header_row].tolist()]
    data = raw.iloc[header_row + 1:].copy()
    data.columns = columns
    # Drop fully-blank trailing rows (e.g. sheet padding beyond the last real player).
    data = data.dropna(how="all")

    required_cols = {"Yahoo Display Order", "Player", "Team", "Eligible Positions", "Status",
                     "Rank", "Preseason ADP", "All Drafts ADP"}
    missing = required_cols - set(data.columns)
    if missing:
        raise YahooRankingsError(f"{path}: header row missing expected column(s) {sorted(missing)}")

    out_rows = []
    seen_ids: set[str] = set()
    for row in data.itertuples(index=False):
        d = dict(zip(data.columns, row))
        display_order = _clean_cell(d.get("Yahoo Display Order"))
        if display_order is None:
            continue  # blank/padding row that survived dropna(how="all") via other stray cells
        player = _clean_cell(d.get("Player"))
        status = _clean_cell(d.get("Status"))
        all_drafts_adp = _clean_cell(d.get("All Drafts ADP"))
        preseason_adp = _clean_cell(d.get("Preseason ADP"))
        adp = all_drafts_adp if all_drafts_adp is not None else preseason_adp
        what = f"{path.name}: row with Yahoo Display Order {display_order!r} ({player!r})"
        source_id = str(_number(display_order, int, "Yahoo Display Order", what))
        if source_id in seen_ids:
            raise YahooRankingsError(f"{what}: duplicate Yahoo Display Order {source_id}")
        seen_ids.add(source_id)
        rank = _clean_cell(d.get("Rank"))
        if rank is None:
            raise YahooRankingsError(f"{what}: blank Rank")
        out_rows.append({
            "source_id": source_id,
            "source_name_raw": player,
            "name_parsed": player,
            "team": _clean_cell(d.get("Team")),
            "positions": _clean_cell(d.get("Eligible Positions")),
            "status_tag": status,
            "ext_rank": _number(rank, int, "Rank", what),
            "adp": _number(adp, float, "ADP", what) if adp is not None else None,
            "ecr_vs_adp": None,
        })

    cols = ["source_id", "source_name_raw", "name_parsed", "team", "positions", "status_tag",
           "ext_rank", "adp", "ecr_vs_adp"]
    return pd.DataFrame(out_rows, columns=cols)


# --------------------------------------------------------------------------- pasted page text

_TEAM_POS_RE = re.compile(r"^([A-Z]{2,4}) - ([A-Z]{1,2}(?:,[A-Z]{1,2})*)$")
_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
_PERCENT_RE = re.compile(r"^\d+(?:\.\d+)?%$")
_STATUS_TAGS = {"Q", "O", "P", "D", "GTD"}


def _parse_text_block(lines: list[str], what: str) -> dict:
    """One ``Photo of <name>`` block: name, ``TEAM - POS,POS``, optional status letter, Rank, ``%Drafted``,
    then the ADP numbers (Preseason, All Drafts, Last 7 Days; blank columns are simply absent)."""
    if len(lines) < 5 or not _TEAM_POS_RE.match(lines[1]):
        raise YahooRankingsError(f"{what}: expected name, 'TEAM - POS' and a rank, got {lines[:4]!r}")
    team, positions = _TEAM_POS_RE.match(lines[1]).groups()
    rest = lines[2:]
    status = rest.pop(0) if rest[0] in _STATUS_TAGS else None
    if not rest or not rest[0].isdigit():
        raise YahooRankingsError(f"{what}: missing numeric Rank after {lines[1]!r}")
    rank = int(rest.pop(0))
    if rest and _PERCENT_RE.match(rest[0]):
        rest.pop(0)
    if not rest or not all(_NUMBER_RE.match(x) for x in rest) or len(rest) > 3:
        raise YahooRankingsError(f"{what}: unreadable ADP numbers {rest!r}")
    adps = [float(x) for x in rest]
    # Same preference as the workbook: All Drafts ADP, else Preseason ADP.
    adp = adps[1] if len(adps) >= 2 else adps[0]
    return {"source_id": str(rank), "source_name_raw": lines[0], "name_parsed": lines[0], "team": team,
            "positions": positions, "status_tag": status, "ext_rank": rank, "adp": adp, "ecr_vs_adp": None}


def parse_yahoo_text(text: str) -> pd.DataFrame:
    """Parse text copied from Yahoo's "Draft Analysis" web page(s) into the same "parsed" shape as
    :func:`parse_yahoo_xlsx`. Several per-position pages may be pasted together; a player on more than
    one page is kept once (rows must agree on Rank and ADP, else it raises). The page shows only the
    top of each list, so the result is partial. ``source_id`` is the Yahoo Rank (no display order here).
    """
    lines = [ln.strip() for ln in text.splitlines()]
    blocks: list[list[str]] = []
    for ln in lines:
        if ln.startswith("Photo of "):
            blocks.append([])
        elif blocks and ln:
            blocks[-1].append(ln)
        # Anything after the last row's numbers (footer text) must not leak into that block.
    rows: dict[str, dict] = {}
    for blk in blocks:
        # The first non-"Photo of" line repeats the name; drop footer text after the numeric run.
        end = next((i for i, x in enumerate(blk) if i >= 2 and not (x.isdigit() or _PERCENT_RE.match(x)
                    or _NUMBER_RE.match(x) or x in _STATUS_TAGS)), len(blk))
        blk = blk[:end]
        row = _parse_text_block(blk, f"pasted Yahoo text: {blk[:1]!r}")
        prev = rows.get(row["source_id"])
        if prev is not None and (prev["source_name_raw"], prev["adp"]) != (row["source_name_raw"], row["adp"]):
            raise YahooRankingsError(f"pasted Yahoo text: conflicting rows for Rank {row['source_id']}: "
                                     f"{prev['source_name_raw']!r} vs {row['source_name_raw']!r}")
        rows.setdefault(row["source_id"], row)
    if not rows:
        raise YahooRankingsError("pasted Yahoo text: no 'Photo of <player>' rows found")
    cols = ["source_id", "source_name_raw", "name_parsed", "team", "positions", "status_tag",
            "ext_rank", "adp", "ecr_vs_adp"]
    return pd.DataFrame(sorted(rows.values(), key=lambda r: r["ext_rank"]), columns=cols)


# --------------------------------------------------------------------------- pasted transaction trends

TREND_COLUMNS = ["name", "team", "positions", "status_tag", "pct_rostered", "pct_started",
                 "drops", "adds", "trades", "total"]


def parse_yahoo_trends_text(text: str) -> pd.DataFrame:
    """Parse text copied from Yahoo's "Transaction Trends" page: per player a name line, a
    ``<name><status letter><Player Note ...>`` line, ``TEAM - POS``, ``% Ros``, ``% Start`` and the
    Drops / Adds / Trades / Total counts. Row order is the page's (most total moves first)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    rows = []
    for i, ln in enumerate(lines):
        m = _TEAM_POS_RE.match(ln)
        if not m or i < 2:
            continue
        name, tagged = lines[i - 2], lines[i - 1]
        if not tagged.startswith(name):
            continue  # a stray "XXX - YY" line that is not a player block
        tail = re.sub(r"(New Player Note|No new player Notes|Player Note)$", "", tagged[len(name):])
        nums = lines[i + 1:i + 7]
        if len(nums) < 6 or not (_PERCENT_RE.match(nums[0]) and _PERCENT_RE.match(nums[1])
                                 and all(x.isdigit() for x in nums[2:])):
            raise YahooRankingsError(f"pasted Yahoo trends: unreadable numbers for {name!r}: {nums!r}")
        if tail and tail not in _STATUS_TAGS:
            raise YahooRankingsError(f"pasted Yahoo trends: unknown status {tail!r} for {name!r}")
        drops, adds, trades, total = (int(x) for x in nums[2:6])
        rows.append({"name": name, "team": m.group(1), "positions": m.group(2), "status_tag": tail or None,
                     "pct_rostered": int(nums[0][:-1]), "pct_started": int(nums[1][:-1]),
                     "drops": drops, "adds": adds, "trades": trades, "total": total})
    if not rows:
        raise YahooRankingsError("pasted Yahoo trends: no player rows found")
    if len({r["name"] for r in rows}) != len(rows):
        raise YahooRankingsError("pasted Yahoo trends: a player appears twice")
    return pd.DataFrame(rows, columns=TREND_COLUMNS)


def load_yahoo_trends(path: Path, players: pd.DataFrame) -> pd.DataFrame:
    """Trend rows from a pasted ``.txt`` resolved onto ``player_id`` (null when unmatched), with the
    trend columns kept. Advisory context only; nothing on the board reads it."""
    trends = parse_yahoo_trends_text(Path(path).read_text(encoding="utf-8"))
    parsed = pd.DataFrame({
        "source_id": [str(i) for i in range(len(trends))], "source_name_raw": trends["name"],
        "name_parsed": trends["name"], "team": trends["team"], "positions": trends["positions"],
        "status_tag": trends["status_tag"], "ext_rank": range(1, len(trends) + 1), "adp": None,
        "ecr_vs_adp": None})
    res = resolve_players(parsed, players, source="yahoo_trends").frame
    out = trends.copy()
    out.insert(0, "player_id", res["player_id"].to_numpy())
    out["matched"] = res["matched"].to_numpy()
    return out


def read_source_notes(path: Path) -> pd.DataFrame:
    """Best-effort read of the workbook's "Source & Notes" sheet as a plain two-column (Item, Details)
    frame, for the app/CLI to show as context/caveats. Returns an empty (but correctly-shaped) frame
    if the sheet is missing or doesn't parse cleanly -- this is informational only, never load-bearing.
    """
    empty = pd.DataFrame(columns=["Item", "Details"])
    try:
        sheets = pd.read_excel(path, sheet_name=None, header=None, engine="openpyxl")
    except (ValueError, KeyError, OSError):
        return empty
    if SOURCE_NOTES_SHEET not in sheets:
        return empty
    raw = sheets[SOURCE_NOTES_SHEET]
    try:
        rows = []
        for row in raw.itertuples(index=False):
            vals = [_clean_cell(v) for v in row]
            if not any(v is not None for v in vals):
                continue
            item = vals[0] if len(vals) > 0 else None
            details = vals[1] if len(vals) > 1 else None
            rows.append({"Item": item, "Details": details})
        return pd.DataFrame(rows, columns=["Item", "Details"]) if rows else empty
    except Exception:
        return empty


def load_yahoo_rankings(path: Path, players: pd.DataFrame) -> ResolveResult:
    """Parse the workbook (or, for a ``.txt`` file, pasted page text) and resolve every row onto the
    canonical NBA ``player_id``."""
    path = Path(path)
    if path.suffix.lower() == ".txt":
        parsed = parse_yahoo_text(path.read_text(encoding="utf-8"))
    else:
        parsed = parse_yahoo_xlsx(path)
    return resolve_players(parsed, players, source="yahoo")


# --------------------------------------------------------------------------- CLI

def default_path() -> Path:
    env = os.environ.get(DEFAULT_PATH_ENV)
    if env:
        return Path(env)
    return data_dir() / "external_rankings" / "yahoo_latest.xlsx"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.ingest.yahoo_rankings",
        description="Parse a Yahoo Fantasy Basketball draft-analysis workbook and match it onto NBA player_id.",
    )
    p.add_argument("--path", type=Path, default=None,
                  help=f"path to the .xlsx workbook (default: ${DEFAULT_PATH_ENV} or "
                       "<data-dir>/external_rankings/yahoo_latest.xlsx)")
    p.add_argument("--data-dir", type=Path, default=None,
                  help="override the data root (default: NBA_DATA_DIR or ~/dev-data/nba-fantasy-2026)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    base = args.data_dir or data_dir()
    path = args.path or default_path()
    try:
        players = read_table("players", base)
        result = load_yahoo_rankings(path, players)
    except (YahooRankingsError, FileNotFoundError, OSError) as exc:
        print(f"yahoo rankings ingest failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    unresolved = int((~result.frame["matched"]).sum())
    print(result.report.summary())
    print(f"{unresolved} row(s) unmatched/ambiguous out of {len(result.frame)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
