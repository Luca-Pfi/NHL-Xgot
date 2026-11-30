"""Goalie GSAx and shooter accuracy/finishing tables from the fitted model.

Usage:
    python -m xgot.leaderboards --season 2025

Goalie:   GSAx = sum(xGOT on shots on net faced) - goals allowed
Shooter:  goals - xG = accuracy added + finishing added, where per attempt
          accuracy  = (on_net - p_on_net) * xgot
          finishing = on_net * (goal - xgot)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from xgot.model import XGotModel

SHOTS = Path("data/shots.parquet")
MODEL = Path("models/xgot_model.json")
REPORTS = Path("reports")


def _shift(p: np.ndarray, delta: float) -> np.ndarray:
    z = np.log(p / (1 - p))
    return 1 / (1 + np.exp(-(z + delta)))


def recenter_delta(p: np.ndarray, target: float) -> float:
    """Logit shift that makes the probabilities `p` sum to `target`.

    The model is pooled over several seasons; scoring and scorekeeping drift a little
    each year, so for a one-season table we re-anchor the league total to reality.
    That makes league-wide GSAx sum to zero, which is what you want for rankings.
    """
    delta = 0.0
    for _ in range(50):  # Newton steps on sum(sigmoid(logit(p) + delta)) = target
        q = _shift(p, delta)
        step = (q.sum() - target) / (q * (1 - q)).sum()
        delta -= step
        if abs(step) < 1e-10:
            break
    return delta


def score(shots: pd.DataFrame, model: XGotModel, recenter_season: bool = True) -> pd.DataFrame:
    pred = model.predict(shots)
    out = shots.copy()
    for k, v in pred.items():
        out[k] = v
    if recenter_season:
        for _, idx in out.groupby("season").groups.items():
            rows = out.loc[idx]
            on = (rows["on_net"] == 1).to_numpy()
            d_on = recenter_delta(rows["p_on_net"].to_numpy(), rows["on_net"].sum())
            d_g = recenter_delta(rows["xgot"].to_numpy()[on], rows["goal"].sum())
            out.loc[idx, "p_on_net"] = _shift(rows["p_on_net"].to_numpy(), d_on)
            out.loc[idx, "xgot"] = _shift(rows["xgot"].to_numpy(), d_g)
        out["xg"] = out["p_on_net"] * out["xgot"]
    out["accuracy_added"] = (out["on_net"] - out["p_on_net"]) * out["xgot"]
    out["finishing_added"] = out["on_net"] * (out["goal"] - out["xgot"])
    return out


def goalie_table(scored: pd.DataFrame, min_shots: int) -> pd.DataFrame:
    on = scored[scored["on_net"] == 1]
    g = on.groupby(["goalie_id", "goalie"]).agg(
        shots_on_net=("goal", "size"), goals_allowed=("goal", "sum"), xgot=("xgot", "sum")
    ).reset_index()
    g["gsax"] = g["xgot"] - g["goals_allowed"]
    g["gsax_per_100"] = 100 * g["gsax"] / g["shots_on_net"]
    g["sv_pct"] = 1 - g["goals_allowed"] / g["shots_on_net"]
    g["expected_sv_pct"] = 1 - g["xgot"] / g["shots_on_net"]
    g = g[g["shots_on_net"] >= min_shots].sort_values("gsax", ascending=False)
    return g.round({"xgot": 1, "gsax": 1, "gsax_per_100": 2, "sv_pct": 3, "expected_sv_pct": 3})


def shooter_table(scored: pd.DataFrame, min_attempts: int) -> pd.DataFrame:
    s = scored.groupby(["shooter_id", "shooter"]).agg(
        attempts=("goal", "size"),
        on_net=("on_net", "sum"),
        goals=("goal", "sum"),
        xg=("xg", "sum"),
        expected_on_net=("p_on_net", "sum"),
        accuracy_added=("accuracy_added", "sum"),
        finishing_added=("finishing_added", "sum"),
    ).reset_index()
    s["goals_minus_xg"] = s["goals"] - s["xg"]
    s = s[s["attempts"] >= min_attempts].sort_values("goals_minus_xg", ascending=False)
    return s.round({"xg": 1, "expected_on_net": 1, "accuracy_added": 1, "finishing_added": 1, "goals_minus_xg": 1})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--season", type=int, default=2025)
    p.add_argument("--min-goalie-shots", type=int, default=500)
    p.add_argument("--min-shooter-attempts", type=int, default=100)
    args = p.parse_args()

    shots = pd.read_parquet(SHOTS)
    shots = shots[shots["season"] == args.season]
    scored = score(shots, XGotModel.load(MODEL))
    tag = f"{args.season}_{(args.season + 1) % 100:02d}"
    REPORTS.mkdir(exist_ok=True)
    goalies = goalie_table(scored, args.min_goalie_shots)
    shooters = shooter_table(scored, args.min_shooter_attempts)
    goalies.to_csv(REPORTS / f"goalies_{tag}.csv", index=False)
    shooters.to_csv(REPORTS / f"shooters_{tag}.csv", index=False)
    print(goalies.head(10).to_string(index=False))
    print(shooters.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
