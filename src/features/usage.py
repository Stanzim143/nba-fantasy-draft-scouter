"""Usage-competition layer: does the volume of teammates who arrive or leave move a player's per-minute rates (ADR 0045)?

ADR 0010/0011/0035 only adjust *minutes*. A star arriving (or leaving) changes how many shots, free throws, assists and
turnovers each minute of the players around him carry, whatever the minutes do. This layer is a fitted, multiplicative
adjustment to the usage-driven per-minute rates (:data:`USAGE_RATES`), built from the same dated ``team_transactions`` source and the
same leakage rule as ADR 0011: a transaction counts only if dated before October 1 of the season's start year.

"Usage volume" of a player-stint is ``fga + 0.44 * fta + tov`` per team game of the previous season (the play-ending
possessions a player uses; a box-score proxy, there is no free point-in-time on-ball or tracking source). Per player-season
``(pid, s)`` with resolved team ``T`` (a dated ``in`` transaction, else the previous season's primary team ``T0``), in units of
100 possessions per game:

* ``base_delta`` -- other players' prior-season volume on ``T`` minus on ``T0`` (zero for a player who stayed).
* ``in_vol`` / ``out_vol`` -- volume of players who arrived on / left ``T`` before the season (excluding the player).
* ``in_vol_x_share`` / ``out_vol_x_share`` -- the same times the player's own volume share on ``T0``: a high-usage player
  is exposed differently from a role player.

:class:`UsageFeatures` fits one weighted least-squares per rate of ``log(actual rate / base prediction)`` on those columns
and returns the clipped log adjustment, applied as a multiplier in ``FittedBaseline._core``. No intercept is applied (a
uniform shift is the base model's job); too few rows, or any numerical trouble, give a zero (no-op) adjustment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.contracts import History
from src.models.panel import season_starts
from src.models.shrink import wls

USAGE_RATES = ("fga", "fta", "ast", "tov")
FEATURES = ("base_delta", "in_vol", "out_vol", "in_vol_x_share", "out_vol_x_share")
MIN_FIT_ROWS = 60
MIN_FIT_MINUTES = 200.0
LOG_ADJ_CAP = 0.25
SCALE = 100.0


def _volume(gl: pd.DataFrame) -> pd.Series:
    return gl["fga"] + 0.44 * gl["fta"] + gl["tov"]


@dataclass
class UsageContext:
    stint: dict          # (player_id, s, team_id) -> volume per team game
    team_total: dict     # (team_id, s) -> volume per game, all players
    total: dict          # (player_id, s) -> volume per game over every stint
    primary_team: dict   # (player_id, s) -> team_id
    in_team: dict        # (player_id, s) -> team_id of the latest dated arrival
    arrivals: dict       # (team_id, s) -> [player_id]
    departures: dict     # (team_id, s) -> [player_id]

    @classmethod
    def build(cls, history: History, transactions: pd.DataFrame | None) -> "UsageContext":
        gl = history.game_logs
        stint: dict = {}
        team_total: dict = {}
        total: dict = {}
        primary: dict = {}
        if len(gl):
            g = gl.assign(s=season_starts(gl["season"]), vol=_volume(gl))
            tg = history.team_games.assign(s=season_starts(history.team_games["season"]))
            n_games = tg.groupby(["team_id", "s"]).size()
            agg = g.groupby(["player_id", "s", "team_id"]).agg(vol=("vol", "sum"), n=("game_id", "size")).reset_index()
            games = pd.Series(list(zip(agg["team_id"], agg["s"]))).map(n_games).to_numpy(float)
            games = np.where(np.isfinite(games) & (games > 0), games, np.maximum(agg["n"].to_numpy(float), 1.0))
            agg["rate"] = agg["vol"].to_numpy(float) / games
            stint = {k: v for k, v in zip(zip(agg["player_id"], agg["s"], agg["team_id"]), agg["rate"])}
            team_total = agg.groupby(["team_id", "s"])["rate"].sum().to_dict()
            total = agg.groupby(["player_id", "s"])["rate"].sum().to_dict()
            top = agg.sort_values(["player_id", "s", "n"], ascending=[True, True, False]).drop_duplicates(["player_id", "s"])
            primary = {k: v for k, v in zip(zip(top["player_id"], top["s"]), top["team_id"])}

        in_team: dict = {}
        arrivals: dict = {}
        departures: dict = {}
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
            t_out = t[t["direction"] == "out"].drop_duplicates(["team_id", "s", "player_id"])
            for (team, s), grp in t_out.groupby(["team_id", "s"]):
                departures[(int(team), int(s))] = [int(p) for p in grp["player_id"]]
        return cls(stint, team_total, total, primary, in_team, arrivals, departures)

    def for_players(self, pids: np.ndarray, target_s: np.ndarray) -> np.ndarray:
        """(n, len(FEATURES)); zeros for any row without a previous season or team (never NaN)."""
        pids = np.asarray(pids, "int64")
        target_s = np.asarray(target_s, "int64")
        out = np.zeros((len(pids), len(FEATURES)))
        for i, (pid, s) in enumerate(zip(pids.tolist(), target_s.tolist())):
            t0 = self.primary_team.get((pid, s - 1))
            own = self.total.get((pid, s - 1))
            if t0 is None or own is None:
                continue
            t = self.in_team.get((pid, s), t0)
            tot0, tot = self.team_total.get((t0, s - 1)), self.team_total.get((t, s - 1))
            if tot0 is None or tot is None or tot0 <= 0:
                continue
            others_old = tot0 - self.stint.get((pid, s - 1, t0), 0.0)
            others_new = tot - self.stint.get((pid, s - 1, t), 0.0)
            in_vol = sum(self.total.get((p, s - 1), 0.0) for p in self.arrivals.get((t, s), ()) if p != pid)
            out_vol = sum(self.stint.get((p, s - 1, t), 0.0) for p in self.departures.get((t, s), ()) if p != pid)
            share = own / tot0
            base = 0.0 if t == t0 else others_new - others_old
            out[i] = np.array([base, in_vol, out_vol, in_vol * share, out_vol * share]) / SCALE
        return out


@dataclass
class UsageFeatures:
    ctx: UsageContext
    beta: dict           # rate name -> (len(FEATURES),) coefficients on log(actual / predicted)

    @classmethod
    def fit(cls, history: History, transactions: pd.DataFrame | None, pids: np.ndarray, target_s: np.ndarray,
            pred: dict, actual: dict, minutes: np.ndarray) -> "UsageFeatures":
        """``pred``/``actual``: rate name -> per-minute base prediction / realised rate on the training rows."""
        ctx = UsageContext.build(history, transactions)
        beta = {name: np.zeros(len(FEATURES)) for name in USAGE_RATES}
        feats = cls(ctx, beta)
        if len(pids) == 0:
            return feats
        X = ctx.for_players(pids, target_s)
        minutes = np.asarray(minutes, float)
        for name in USAGE_RATES:
            p, a = np.asarray(pred[name], float), np.asarray(actual[name], float)
            y = np.log((a + 1e-3) / (p + 1e-3))
            ok = np.isfinite(y) & np.isfinite(minutes) & (minutes >= MIN_FIT_MINUTES) & np.isfinite(X).all(axis=1)
            if ok.sum() < MIN_FIT_ROWS:
                continue
            try:
                b = wls(np.column_stack([np.ones(ok.sum()), X[ok]]), y[ok], minutes[ok])
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.all(np.isfinite(b)):
                beta[name] = b[1:]
        return cls(ctx, beta)

    def build(self, pids: np.ndarray, target_s: np.ndarray) -> dict:
        """rate name -> (n,) log multiplier, clipped to +/- ``LOG_ADJ_CAP``."""
        X = self.ctx.for_players(pids, target_s)
        return {name: np.clip(X @ b, -LOG_ADJ_CAP, LOG_ADJ_CAP) for name, b in self.beta.items()}
