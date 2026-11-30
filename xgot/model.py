"""The scoring side of the model. Numpy only, so the Streamlit app needs nothing heavy.

A fitted model is a JSON file holding, for each stage, the spline knots and the
logistic-regression coefficients on the raw (unstandardised) design matrix:

    logit(p) = intercept + sum_k coef[k] * column_k(shot)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

NET_X = 89.0  # goal line is 89 ft from centre ice; nets sit at x = +/-89

SHOT_TYPES = ["wrist", "snap", "slap", "backhand", "tip-in", "deflected", "wrap-around", "other"]
CONTEXTS = ["none", "rebound", "rush", "turnover", "faceoff"]
STRENGTHS = ["5v5", "pp", "sh", "ev_other"]
SCORE_STATES = ["tied", "leading", "trailing"]

# First level of each categorical is the reference level (absorbed by the intercept).
CATEGORICALS = {
    "shot_type": SHOT_TYPES,
    "context": CONTEXTS,
    "strength": STRENGTHS,
    "score_state": SCORE_STATES,
}


def rcs_basis(x: np.ndarray, knots: list[float]) -> np.ndarray:
    """Restricted (natural) cubic spline basis, Harrell's parameterisation.

    Returns k-1 columns for k knots: x itself, then k-2 cubic terms that are forced
    to be linear beyond the boundary knots.
    """
    x = np.asarray(x, dtype=float)
    t = np.asarray(knots, dtype=float)
    k = len(t)
    scale = (t[-1] - t[0]) ** 2
    pos3 = lambda v: np.clip(v, 0, None) ** 3  # noqa: E731
    cols = [x]
    for j in range(k - 2):
        term = (
            pos3(x - t[j])
            - pos3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
            + pos3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2])
        )
        cols.append(term / scale)
    return np.column_stack(cols)


def geometry(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance (ft) and angle (deg) to the centre of the attacked net at (89, 0).

    Angle is 0 straight in front, 90 on the goal line, >90 behind the net.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dist = np.hypot(NET_X - x, y)
    angle = np.degrees(np.arctan2(np.abs(y), NET_X - x))
    return dist, angle


def design_matrix(shots: dict[str, np.ndarray], spec: dict) -> tuple[np.ndarray, list[str]]:
    """Build the model's columns from a dict/DataFrame of shot features.

    Needs: dist, angle, shot_type, context, rebound_angle_change, strength, score_state.
    """
    dist = np.clip(np.asarray(shots["dist"], dtype=float), 0, spec["dist_cap"])
    angle = np.clip(np.asarray(shots["angle"], dtype=float), 0, spec["angle_cap"])
    cols: list[np.ndarray] = []
    names: list[str] = []

    d = rcs_basis(dist, spec["dist_knots"])
    cols.append(d)
    names += ["dist"] + [f"dist_rcs{j}" for j in range(1, d.shape[1])]

    a = rcs_basis(angle, spec["angle_knots"])
    cols.append(a)
    names += ["angle"] + [f"angle_rcs{j}" for j in range(1, a.shape[1])]

    cols.append((dist * angle / 100.0)[:, None])
    names.append("dist_x_angle/100")

    n = len(dist)
    for var, levels in CATEGORICALS.items():
        vals = np.asarray(shots[var]).astype(str)
        for lvl in levels[1:]:
            cols.append((vals == lvl).astype(float)[:, None])
            names.append(f"{var}={lvl}")

    # Shot types age differently with distance (a slap shot from the point is not a
    # wrister from the point), so let the distance slope differ for the big types.
    st = np.asarray(shots["shot_type"]).astype(str)
    for lvl in spec.get("type_distance_interactions", []):
        cols.append(((st == lvl) * dist)[:, None])
        names.append(f"dist*shot_type={lvl}")

    ctx = np.asarray(shots["context"]).astype(str)
    rac = np.clip(np.asarray(shots["rebound_angle_change"], dtype=float), 0, 90)
    cols.append(((ctx == "rebound") * rac)[:, None])
    names.append("rebound_angle_change")

    # Seconds since the previous on-ice event (no previous event in the period = cap).
    if "secs_knots" in spec:
        secs = np.asarray(shots["secs_since_prev"], dtype=float)
        secs = np.clip(np.nan_to_num(secs, nan=spec["secs_cap"]), 0, spec["secs_cap"])
        s = rcs_basis(secs, spec["secs_knots"])
        cols.append(s)
        names += ["secs"] + [f"secs_rcs{j}" for j in range(1, s.shape[1])]
        # A rebound one second later is a scramble; two or three seconds later the
        # goalie is usually out of position. Same idea for the other contexts.
        for lvl in spec.get("context_secs_interactions", []):
            cols.append(((ctx == lvl) * secs)[:, None])
            names.append(f"secs*context={lvl}")
        # Same-second follow-ups (0-1 s) behave differently from everything else:
        # a 0-1 s "rebound" is usually a jam play the goalie is already on.
        for lvl in spec.get("context_quick_interactions", []):
            cols.append(((ctx == lvl) & (secs <= 1)).astype(float)[:, None])
            names.append(f"quick(<=1s)*context={lvl}")

    X = np.column_stack(cols) if n else np.zeros((0, len(names)))
    return X, names


class XGotModel:
    """Two-stage model: P(on net | shot) and P(goal | on net, shot)."""

    def __init__(self, params: dict):
        self.params = params
        self.spec = params["spec"]

    @classmethod
    def load(cls, path: str | Path) -> "XGotModel":
        return cls(json.loads(Path(path).read_text()))

    def _stage(self, name: str, shots) -> np.ndarray:
        stage = self.params["stages"][name]
        X, names = design_matrix(shots, self.spec)
        assert names == stage["columns"], "feature spec does not match saved model"
        z = stage["intercept"] + X @ np.asarray(stage["coef"])
        return 1.0 / (1.0 + np.exp(-z))

    def p_on_net(self, shots) -> np.ndarray:
        return self._stage("on_net", shots)

    def xgot(self, shots) -> np.ndarray:
        """xGOT-lite: probability of a goal given the shot reached the net."""
        return self._stage("goal_given_on_net", shots)

    def predict(self, shots) -> dict[str, np.ndarray]:
        p_on = self.p_on_net(shots)
        p_g = self.xgot(shots)
        return {"p_on_net": p_on, "xgot": p_g, "xg": p_on * p_g}
