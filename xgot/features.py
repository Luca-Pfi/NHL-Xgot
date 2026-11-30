"""Turn cached play-by-play into one row per unblocked shot attempt.

Usage:
    python -m xgot.features --seasons 2023 2024 2025

Writes data/shots.parquet.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from xgot.model import NET_X, SHOT_TYPES, geometry

RAW_DIR = Path("data/raw")
OUT = Path("data/shots.parquet")

UNBLOCKED = {"shot-on-goal", "missed-shot", "goal"}
ON_ICE = UNBLOCKED | {"blocked-shot", "faceoff", "hit", "giveaway", "takeaway"}
BLUE_LINE_X = 25.0  # offensive blue line, after normalising so the attacked net is at +89

REBOUND_SECONDS = 3
RUSH_SECONDS = 4
TURNOVER_SECONDS = 4
FACEOFF_SECONDS = 3


def _seconds(mmss: str) -> int:
    m, s = mmss.split(":")
    return int(m) * 60 + int(s)


def _attack_sign(team: int, home_id: int, side: str | None) -> int | None:
    """+1 if `team` attacks the net at x=+89 in this event, -1 if at x=-89."""
    if side not in ("left", "right"):
        return None
    home_attacks_right = side == "left"
    return 1 if (team == home_id) == home_attacks_right else -1


def _event_team(play: dict, roster_team: dict[int, int]) -> int | None:
    det = play.get("details", {})
    pid = det.get("shootingPlayerId") or det.get("scoringPlayerId")
    if pid in roster_team:
        return roster_team[pid]
    return det.get("eventOwnerTeamId")


def _strength(situation: str, shooter_is_home: bool) -> tuple[str, int, int, int]:
    """Return (strength label, own skaters, opp skaters, opp goalie in net)."""
    away_g, away_sk, home_sk, home_g = (int(c) for c in situation)
    own, opp, opp_g = (home_sk, away_sk, away_g) if shooter_is_home else (away_sk, home_sk, home_g)
    if own == opp == 5:
        label = "5v5"
    elif own > opp:
        label = "pp"
    elif own < opp:
        label = "sh"
    else:
        label = "ev_other"  # 4v4, 3v3
    return label, own, opp, opp_g


def parse_game(game: dict) -> list[dict]:
    home_id = game["homeTeam"]["id"]
    away_id = game["awayTeam"]["id"]
    roster_team = {r["playerId"]: r["teamId"] for r in game.get("rosterSpots", [])}
    names = {
        r["playerId"]: f'{r["firstName"]["default"]} {r["lastName"]["default"]}'
        for r in game.get("rosterSpots", [])
    }
    plays = sorted(game.get("plays", []), key=lambda p: p["sortOrder"])
    score = {home_id: 0, away_id: 0}
    prev: dict | None = None
    rows: list[dict] = []

    for play in plays:
        kind = play["typeDescKey"]
        period = play["periodDescriptor"]["number"]
        ptype = play["periodDescriptor"].get("periodType", "REG")
        det = play.get("details", {})
        if kind not in ON_ICE or det.get("xCoord") is None or det.get("yCoord") is None:
            continue
        t = _seconds(play["timeInPeriod"])
        team = _event_team(play, roster_team)

        if kind in UNBLOCKED and ptype != "SO":
            row = _shot_row(play, game, team, home_id, away_id, score, prev, period, t, names)
            if row is not None:
                rows.append(row)

        if kind == "goal" and team in score:
            score[team] += 1
        prev = {"kind": kind, "team": team, "period": period, "t": t,
                "x": det["xCoord"], "y": det["yCoord"]}
    return rows


def _shot_row(play, game, team, home_id, away_id, score, prev, period, t, names) -> dict | None:
    det = play["details"]
    sit = play.get("situationCode")
    if team not in (home_id, away_id) or not sit or len(sit) != 4:
        return None
    shooter_is_home = team == home_id
    strength, own_sk, opp_sk, opp_g = _strength(sit, shooter_is_home)
    goalie = det.get("goalieInNetId")
    if opp_g == 0 or goalie is None:  # empty net
        return None
    if own_sk < 3 or opp_sk < 3:  # penalty shot
        return None

    x, y = float(det["xCoord"]), float(det["yCoord"])
    sign = _attack_sign(team, home_id, play.get("homeTeamDefendingSide"))
    zone = det.get("zoneCode")
    flipped = False
    if sign is None:
        if zone == "O":
            sign = 1 if x >= 0 else -1
        elif zone == "D":
            sign = -1 if x >= 0 else 1
        else:
            return None
    # Scorer sometimes logs the wrong end; an offensive-zone shot can't be in our half.
    if zone == "O" and sign * x < 0:
        sign = -sign
        flipped = True
    xn, yn = sign * x, sign * y
    dist, angle = (float(v[0]) for v in geometry(np.array([xn]), np.array([yn])))

    context, dt, rac = "none", None, 0.0
    prev_kind, prev_same_team, prev_dist = None, None, None
    if prev is not None and prev["period"] == period:
        dt = t - prev["t"]
        px, py = sign * prev["x"], sign * prev["y"]
        same_team = prev["team"] == team
        prev_kind, prev_same_team = prev["kind"], same_team
        prev_dist = math.hypot(xn - px, yn - py)
        if prev["kind"] == "shot-on-goal" and same_team and dt <= REBOUND_SECONDS:
            context = "rebound"
            a_now = math.degrees(math.atan2(yn, NET_X - xn))
            a_prev = math.degrees(math.atan2(py, NET_X - px))
            rac = abs(a_now - a_prev)
        elif prev["kind"] == "faceoff" and dt <= FACEOFF_SECONDS:
            # Any zone. A shot 2 s after a centre-ice draw is a dump-in, not a rush.
            context = "faceoff"
        elif px < BLUE_LINE_X and xn >= BLUE_LINE_X and dt <= RUSH_SECONDS:
            # Live play outside the zone, then a shot from inside it within 4 s.
            context = "rush"
        elif dt <= TURNOVER_SECONDS and (
            (prev["kind"] == "takeaway" and same_team) or (prev["kind"] == "giveaway" and not same_team)
        ):
            context = "turnover"

    opp = away_id if shooter_is_home else home_id
    diff = score[team] - score[opp]
    shot_type = det.get("shotType", "other")
    shooter = det.get("shootingPlayerId") or det.get("scoringPlayerId")
    kind = play["typeDescKey"]
    return {
        "game_id": game["id"],
        "season": int(str(game["season"])[:4]),
        "period": period,
        "time_s": t,
        "team_id": team,
        "shooter_id": shooter,
        "shooter": names.get(shooter, str(shooter)),
        "goalie_id": goalie,
        "goalie": names.get(goalie, str(goalie)),
        "x": xn,
        "y": yn,
        "dist": dist,
        "angle": angle,
        "shot_type": shot_type if shot_type in SHOT_TYPES else "other",
        "context": context,
        "secs_since_prev": dt,
        "prev_kind": prev_kind,
        "prev_same_team": prev_same_team,
        "prev_dist": prev_dist,
        "rebound_angle_change": rac,
        "strength": strength,
        "score_state": "tied" if diff == 0 else ("leading" if diff > 0 else "trailing"),
        "event": kind,
        "miss_reason": det.get("reason"),
        "on_net": int(kind in ("shot-on-goal", "goal")),
        "goal": int(kind == "goal"),
        "zone_flip_fix": flipped,
    }


def build(seasons: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for season in seasons:
        files = sorted((RAW_DIR / str(season)).glob("*.json.gz"))
        for f in files:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                rows.extend(parse_game(json.load(fh)))
        print(f"{season}: {len(files)} games, {len(rows)} shots so far", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025])
    args = p.parse_args()
    df = build(args.seasons)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"wrote {len(df):,} shots to {OUT}")


if __name__ == "__main__":
    main()
