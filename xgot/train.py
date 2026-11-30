"""Fit, test and save the two-stage model.

Usage:
    python -m xgot.train --test-season 2025

1. Fit both stages on every season except --test-season and score that season
   (out-of-sample metrics, calibration, comparison against a gradient-boosting
   benchmark and a distance+angle baseline).
2. Refit both stages on all seasons and save models/xgot_model.json.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from xgot.model import CATEGORICALS, XGotModel, design_matrix

SHOTS = Path("data/shots.parquet")
MODEL_OUT = Path("models/xgot_model.json")
REPORTS = Path("reports")

KNOT_QUANTILES = [0.05, 0.275, 0.5, 0.725, 0.95]  # Harrell's default for 5 knots
TYPE_DISTANCE_INTERACTIONS = ["snap", "slap", "backhand", "tip-in", "deflected"]
SECS_CAP = 30.0
SECS_KNOTS = [1.0, 3.0, 6.0, 12.0, 25.0]  # fixed: timestamps are whole seconds


def make_spec(train: pd.DataFrame) -> dict:
    return {
        "dist_cap": 100.0,
        "angle_cap": 180.0,
        "dist_knots": [round(float(v), 2) for v in train["dist"].clip(0, 100).quantile(KNOT_QUANTILES)],
        "angle_knots": [round(float(v), 2) for v in train["angle"].quantile(KNOT_QUANTILES)],
        "type_distance_interactions": TYPE_DISTANCE_INTERACTIONS,
        "secs_cap": SECS_CAP,
        "secs_knots": SECS_KNOTS,
        "context_secs_interactions": ["rebound", "rush", "turnover", "faceoff"],
        "context_quick_interactions": ["none", "rebound", "rush", "turnover", "faceoff"],
    }


def fit_logit(X: np.ndarray, y: np.ndarray, C: float = 10.0) -> tuple[float, np.ndarray]:
    """L2-logistic fit on standardised columns, coefficients returned on the raw scale."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    lr = LogisticRegression(C=C, max_iter=5000)
    lr.fit((X - mu) / sd, y)
    coef = lr.coef_[0] / sd
    intercept = float(lr.intercept_[0] - np.sum(lr.coef_[0] * mu / sd))
    return intercept, coef


def fit_two_stage(train: pd.DataFrame, spec: dict) -> dict:
    X, names = design_matrix(train, spec)
    on = train["on_net"].to_numpy()
    params = {"spec": spec, "stages": {}}
    for stage, mask, target in [
        ("on_net", np.ones(len(train), bool), on),
        ("goal_given_on_net", on == 1, train["goal"].to_numpy()),
    ]:
        b0, b = fit_logit(X[mask], target[mask])
        params["stages"][stage] = {
            "columns": names,
            "intercept": b0,
            "coef": [float(v) for v in b],
            "n_train": int(mask.sum()),
            "base_rate": float(target[mask].mean()),
        }
    return params


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "base_rate": round(float(y.mean()), 4),
        "mean_pred": round(float(p.mean()), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    return (
        pd.DataFrame({"bin": q, "pred": p, "obs": y})
        .groupby("bin")
        .agg(n=("obs", "size"), mean_pred=("pred", "mean"), observed=("obs", "mean"))
        .reset_index()
    )


def gbm_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["x", "y", "dist", "angle", "rebound_angle_change"]].copy()
    out["y"] = out["y"].abs()
    out["secs_since_prev"] = df["secs_since_prev"].fillna(SECS_CAP).clip(0, SECS_CAP)
    for var, levels in CATEGORICALS.items():
        out[var] = pd.Categorical(df[var], categories=levels)
    return out


def evaluate(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    spec = make_spec(train)
    model = XGotModel(fit_two_stage(train, spec))
    pred = model.predict(test)
    on_test = test["on_net"].to_numpy() == 1
    y_on = test["on_net"].to_numpy()
    y_goal = test["goal"].to_numpy()

    results = {
        "two_stage_logit": {
            "stage1_on_net": metrics(y_on, pred["p_on_net"]),
            "stage2_xgot_lite": metrics(y_goal[on_test], pred["xgot"][on_test]),
            "xg_all_attempts": metrics(y_goal, pred["xg"]),
        }
    }

    # Baseline: distance + angle only (both stages), to show what context adds.
    base_spec = {**spec, "type_distance_interactions": []}
    Xb_tr, _ = design_matrix(train, base_spec)
    Xb_te, _ = design_matrix(test, base_spec)
    keep = slice(0, 9)  # dist (4) + angle (4) + dist x angle (1)
    on_tr = train["on_net"].to_numpy() == 1
    b0, b = fit_logit(Xb_tr[on_tr][:, keep], train["goal"].to_numpy()[on_tr])
    p_base = 1 / (1 + np.exp(-(b0 + Xb_te[on_test][:, keep] @ b)))
    results["baseline_dist_angle"] = {"stage2_xgot_lite": metrics(y_goal[on_test], p_base)}

    # Benchmark: gradient boosting on the same inputs. If it barely beats the logit,
    # the transparent formula is worth keeping.
    gtr, gte = gbm_features(train), gbm_features(test)
    gbm = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200,
        categorical_features="from_dtype", random_state=0,
    )
    gbm.fit(gtr[on_tr], train["goal"].to_numpy()[on_tr])
    p_gbm = gbm.predict_proba(gte[on_test])[:, 1]
    results["gradient_boosting"] = {"stage2_xgot_lite": metrics(y_goal[on_test], p_gbm)}

    cal = pd.concat([
        calibration_table(y_goal[on_test], pred["xgot"][on_test]).assign(model="xgot_lite"),
        calibration_table(y_goal, pred["xg"]).assign(model="xg"),
    ])
    return {"results": results, "calibration": cal}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-season", type=int, default=2025)
    args = p.parse_args()

    shots = pd.read_parquet(SHOTS)
    seasons = sorted(shots["season"].unique().tolist())
    train = shots[shots["season"] != args.test_season]
    test = shots[shots["season"] == args.test_season]
    print(f"train {sorted(train.season.unique())}: {len(train):,} shots | test {args.test_season}: {len(test):,}")

    ev = evaluate(train, test)
    print(json.dumps(ev["results"], indent=2))
    REPORTS.mkdir(exist_ok=True)
    ev["calibration"].round(4).to_csv(REPORTS / "calibration.csv", index=False)

    # Final model on everything.
    spec = make_spec(shots)
    params = fit_two_stage(shots, spec)
    params["meta"] = {
        "seasons": [f"{s}-{(s + 1) % 100:02d}" for s in seasons],
        "trained_on": str(date.today()),
        "n_attempts": int(len(shots)),
        "n_on_net": int(shots["on_net"].sum()),
        "n_goals": int(shots["goal"].sum()),
        "out_of_sample": {"test_season": args.test_season, **ev["results"]},
    }
    MODEL_OUT.parent.mkdir(exist_ok=True)
    MODEL_OUT.write_text(json.dumps(params, indent=1))
    print(f"saved {MODEL_OUT}")

    coefs = pd.DataFrame({
        "column": params["stages"]["on_net"]["columns"],
        "on_net_coef": params["stages"]["on_net"]["coef"],
        "xgot_coef": params["stages"]["goal_given_on_net"]["coef"],
    })
    coefs.round(5).to_csv(REPORTS / "coefficients.csv", index=False)
    (REPORTS / "metrics.json").write_text(json.dumps(params["meta"]["out_of_sample"], indent=2))


if __name__ == "__main__":
    main()
