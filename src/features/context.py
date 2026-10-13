"""Teammate-context layer: complements and competitors as separate, position-aware effects (ADR 0046).

ADR 0045 treated every added teammate as a competitor for shots, from one box-score usage number. A returning point
guard is the other kind of effect: he *supplies* a big man with shots (more, easier, better efficiency) even though his own
usage takes touches. This layer separates the two, and replaces "who arrived or left" with "who is on the expected roster
and how often will he be on the floor", so a player coming back from injury counts as an arrival.

For a player ``p`` with expected team ``T`` in season ``s`` (a roster snapshot of ``s`` when one exists, else last season's team
adjusted by dated transactions before 1 October, as in ADR 0011), two sums over teammates ``q`` use the last season ``q`` played
>= 10 games before ``s`` (point in time):

* **supply** ``A_q`` = assists per game played (creating shots for others); the complement.
* **competition** ``U_q`` = ``fga + 0.44 fta + tov`` per game played (using possessions); the competitor.

``expected(s) = sum_q presence_q * stat_q`` over the expected roster, ``presence_q`` = ``max(availability s-1, availability s-2)``
(a player out all of last year with a healthy year before is expected back); ``experienced(s-1) = sum_q P(q plays | p plays) *
stat_q`` over ``p``'s own team of the previous season, from the game logs. The features are the changes ``dA = expected -
experienced`` and ``dU``, plus ``dC`` (the best creator on the roster, expected minus experienced: "does the team now have a
ball-handler"), each also crossed with the player's own role (big man; own usage share). A WLS per target rate of
``log(actual / base prediction)`` on those columns is applied as a clipped multiplier, exactly like ADR 0045 (zero without enough
rows, bit-identical to ``baseline`` then). Percentages are targets too: that is where a complement should show.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.contracts import History
from src.models.panel import season_starts
from src.models.shrink import wls
from src.value.positions import position_group

TARGET_RATES = ("fga", "fta", "fg3a", "ast", "tov", "fg_pct", "fg3_pct")
FEATURES = ("dA", "dA_x_big", "dU", "dU_x_share", "dU_x_big", "dC", "dC_x_big")
LEAN_FEATURES = ("dU_x_share",)   # the one competitor feature ADR 0046 D5 flagged; ADR 0047 pre-registers it alone
MIN_FIT_ROWS = 60
MIN_FIT_MINUTES = 200.0
MIN_STAT_GAMES = 10
LOG_ADJ_CAP = 0.20
SCALE = 10.0


def _vol(gl: pd.DataFrame) -> pd.Series:
    return gl["fga"] + 0.44 * gl["fta"] + gl["tov"]


@dataclass
class TeamContext:
    stat: dict            # (pid, s) -> (A per game played, U per game played, gp)
    team_games: dict      # (team, s) -> number of team games
    stint: dict           # (team, s) -> {pid: set(game_id)}
    last_team: dict       # (pid, s) -> team of the player's latest game
    primary_team: dict    # (pid, s) -> team with most games
    in_team: dict         # (pid, s) -> team of the latest dated arrival
    out_team: dict        # (pid, s) -> set(team) the player left (dated)
    arrivals: dict        # (team, s) -> [pid]
    group: dict           # pid -> 'G' | 'F' | 'C' | 'U'
    roster: dict = field(default_factory=dict)       # (team, s) -> set(pid), snapshot override
    roster_of: dict = field(default_factory=dict)    # (pid, s) -> team, snapshot override
    _exp_cache: dict = field(default_factory=dict)

    @classmethod
    def build(cls, history: History, transactions: pd.DataFrame | None, snapshot: pd.DataFrame | None = None) -> "TeamContext":
        gl = history.game_logs
        stat: dict = {}
        tgames: dict = {}
        stint: dict = {}
        last_team: dict = {}
        primary: dict = {}
        if len(gl):
            g = gl.assign(s=season_starts(gl["season"]), vol=_vol(gl))
            tg = history.team_games.assign(s=season_starts(history.team_games["season"]))
            tgames = {k: int(v) for k, v in tg.groupby(["team_id", "s"]).size().items()}
            agg = g.groupby(["player_id", "s"]).agg(gp=("game_id", "nunique"), ast=("ast", "sum"), vol=("vol", "sum")).reset_index()
            for pid, s, gp, ast, vol in zip(agg["player_id"], agg["s"], agg["gp"], agg["ast"], agg["vol"]):
                stat[(int(pid), int(s))] = (ast / gp, vol / gp, int(gp))
            for (team, s), grp in g.groupby(["team_id", "s"]):
                stint[(int(team), int(s))] = {int(p): set(ids) for p, ids in grp.groupby("player_id")["game_id"]}
            top = g.sort_values(["player_id", "s", "game_date", "game_id"], kind="mergesort")
            lt = top.drop_duplicates(["player_id", "s"], keep="last")
            last_team = {k: int(v) for k, v in zip(zip(lt["player_id"], lt["s"]), lt["team_id"])}
            n = g.groupby(["player_id", "s", "team_id"]).size().reset_index(name="n")
            n = n.sort_values(["player_id", "s", "n"], ascending=[True, True, False]).drop_duplicates(["player_id", "s"])
            primary = {k: int(v) for k, v in zip(zip(n["player_id"], n["s"]), n["team_id"])}

        in_team: dict = {}
        out_team: dict = {}
        arrivals: dict = {}
        if transactions is not None and len(transactions):
            t = transactions.copy()
            t["s"] = season_starts(t["season"])
            dated = pd.to_datetime(t["txn_date"])
            t = t[dated.notna() & (dated < pd.to_datetime(t["s"].astype(str) + "-10-01"))]
            t_in = t[t["direction"] == "in"].sort_values(["player_id", "s", "txn_date", "team_id"], kind="mergesort")
            last = t_in.drop_duplicates(["player_id", "s"], keep="last")
            in_team = {k: int(v) for k, v in zip(zip(last["player_id"], last["s"]), last["team_id"])}
            for (team, s), grp in t_in.drop_duplicates(["team_id", "s", "player_id"]).groupby(["team_id", "s"]):
                arrivals[(int(team), int(s))] = [int(p) for p in grp["player_id"]]
            for (pid, s), grp in t[t["direction"] == "out"].groupby(["player_id", "s"]):
                out_team[(int(pid), int(s))] = {int(x) for x in grp["team_id"]}

        pl = history.players.drop_duplicates("player_id")
        group = {int(p): position_group(pos) for p, pos in zip(pl["player_id"], pl["position"])}
        roster: dict = {}
        roster_of: dict = {}
        if snapshot is not None and len(snapshot):
            snap = snapshot.dropna(subset=["team_id"])
            snap_s = int(season_starts(snap["season"].iloc[:1])[0])
            for team, grp in snap.groupby("team_id"):
                roster[(int(team), snap_s)] = {int(p) for p in grp["player_id"]}
            roster_of = {(int(p), snap_s): int(t) for p, t in zip(snap["player_id"], snap["team_id"])}
        return cls(stat, tgames, stint, last_team, primary, in_team, out_team, arrivals, group, roster, roster_of)

    # ------------------------------------------------------------------ teammate stats
    def _stat(self, q: int, s_prev: int):
        """(A, U) from the last season <= ``s_prev`` with enough games, else None."""
        for k in (s_prev, s_prev - 1):
            v = self.stat.get((q, k))
            if v is not None and v[2] >= MIN_STAT_GAMES:
                return v[0], v[1]
        return None

    def _avail(self, q: int, s_prev: int, team: int) -> float:
        best = 0.0
        for k in (s_prev, s_prev - 1):
            v = self.stat.get((q, k))
            if v is None:
                continue
            games = max(self.team_games.get((self.primary_team.get((q, k), team), k), 82), 1)
            best = max(best, min(v[2] / games, 1.0))
        return best

    def expected_roster(self, team: int, s: int) -> set:
        key = (team, s)
        if key in self._exp_cache:
            return self._exp_cache[key]
        if key in self.roster:
            r = set(self.roster[key])
        else:
            r = set()
            for p in self.stint.get((team, s - 1), {}):
                if self.last_team.get((p, s - 1)) == team:
                    r.add(p)
            for p in self.stint.get((team, s - 2), {}):
                if (p, s - 1) not in self.last_team and self.last_team.get((p, s - 2)) == team:
                    r.add(p)          # sat out all of last season: a returner, not a departure
            r = {p for p in r if team not in self.out_team.get((p, s), ())
                 and self.in_team.get((p, s), team) == team}
            r |= {p for p in self.arrivals.get(key, ()) if self.in_team.get((p, s)) == team}
        self._exp_cache[key] = r
        return r

    def own_team(self, p: int, s: int):
        t = self.roster_of.get((p, s))
        if t is not None:
            return t
        t0 = self.primary_team.get((p, s - 1))
        if t0 is None:
            return None
        return self.in_team.get((p, s), t0)

    # ------------------------------------------------------------------ features
    def _experienced(self, p: int, s: int):
        """(sum A, sum U, best A) of the teammates ``p`` actually played with in ``s-1``, weighted by joint presence."""
        t0 = self.primary_team.get((p, s - 1))
        games_p = self.stint.get((t0, s - 1), {}).get(p) if t0 is not None else None
        if not games_p:
            return None
        sa = su = best = 0.0
        for q, games_q in self.stint[(t0, s - 1)].items():
            if q == p:
                continue
            st = self._stat(q, s - 1)
            if st is None:
                continue
            w = len(games_q & games_p) / len(games_p)
            sa += w * st[0]
            su += w * st[1]
            best = max(best, w * st[0])
        return sa, su, best

    def _expected(self, p: int, team: int, s: int):
        sa = su = best = 0.0
        for q in self.expected_roster(team, s):
            if q == p:
                continue
            st = self._stat(q, s - 1)
            if st is None:
                continue
            w = self._avail(q, s - 1, team)
            sa += w * st[0]
            su += w * st[1]
            best = max(best, w * st[0])
        return sa, su, best

    def for_players(self, pids: np.ndarray, target_s: np.ndarray) -> np.ndarray:
        """(n, len(FEATURES)); zeros for a row without a previous season, team or roster (never NaN)."""
        pids = np.asarray(pids, "int64")
        target_s = np.asarray(target_s, "int64")
        out = np.zeros((len(pids), len(FEATURES)))
        for i, (p, s) in enumerate(zip(pids.tolist(), target_s.tolist())):
            team = self.own_team(p, s)
            exp_old = self._experienced(p, s)
            own = self.stat.get((p, s - 1))
            if team is None or exp_old is None or own is None:
                continue
            ea, eu, ec = self._expected(p, team, s)
            dA, dU, dC = (ea - exp_old[0]) / SCALE, (eu - exp_old[1]) / SCALE, (ec - exp_old[2]) / SCALE
            big = 1.0 if self.group.get(p) == "C" else 0.0
            denom = own[1] + exp_old[1]
            share = own[1] / denom if denom > 0 else 0.0
            out[i] = (dA, dA * big, dU, dU * share, dU * big, dC, dC * big)
        return out


@dataclass
class ContextFeatures:
    ctx: TeamContext
    beta: dict
    cols: tuple = FEATURES    # subset of FEATURES actually used (lean variant: LEAN_FEATURES)

    def _x(self, pids: np.ndarray, target_s: np.ndarray) -> np.ndarray:
        return self.ctx.for_players(pids, target_s)[:, [FEATURES.index(c) for c in self.cols]]

    @classmethod
    def fit(cls, history: History, transactions: pd.DataFrame | None, snapshot: pd.DataFrame | None, pids: np.ndarray,
            target_s: np.ndarray, pred: dict, actual: dict, minutes: np.ndarray, weights: dict | None = None,
            cols: tuple = FEATURES) -> "ContextFeatures":
        """``pred``/``actual``: rate name -> base prediction / realised rate on the training rows (per minute or per attempt)."""
        ctx = TeamContext.build(history, transactions, snapshot)
        beta = {name: np.zeros(len(cols)) for name in TARGET_RATES}
        if len(pids) == 0:
            return cls(ctx, beta, cols)
        X = cls(ctx, beta, cols)._x(pids, target_s)
        minutes = np.asarray(minutes, float)
        for name in TARGET_RATES:
            p, a = np.asarray(pred[name], float), np.asarray(actual[name], float)
            y = np.log((a + 1e-3) / (p + 1e-3))
            w = minutes if weights is None or name not in weights else np.asarray(weights[name], float)
            ok = np.isfinite(y) & np.isfinite(w) & (minutes >= MIN_FIT_MINUTES) & np.isfinite(X).all(axis=1) & (w > 0)
            if ok.sum() < MIN_FIT_ROWS:
                continue
            try:
                b = wls(np.column_stack([np.ones(ok.sum()), X[ok]]), y[ok], w[ok])
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.all(np.isfinite(b)):
                beta[name] = b[1:]
        return cls(ctx, beta, cols)

    def build(self, pids: np.ndarray, target_s: np.ndarray) -> dict:
        X = self._x(pids, target_s)
        return {name: np.clip(X @ b, -LOG_ADJ_CAP, LOG_ADJ_CAP) for name, b in self.beta.items()}
