# NHL Expected Goal on Target-Lite (xGOT)

**Live app: [nhl-xgot-lucapfi.streamlit.app](https://nhl-xgot-lucapfi.streamlit.app/)**

---

## The app

[nhl-xgot-lucapfi.streamlit.app](https://nhl-xgot-lucapfi.streamlit.app/)

![Shot simulator](docs/shot-simulator.png)

### Shot simulator

Set up a shot and the app scores it.

- **Inputs:**
  - Two sliders place the puck: feet out from the goal line (negative = behind the net) and feet left/right of the net.
  - Shot type.
  - What happened just before: nothing special, rebound, rush, turnover or faceoff.
  - Seconds since that event, plus the rebound angle change for rebounds.
  - Strength and score state.
- **Outputs:**
  - **xGOT-lite:** the chance of a goal if the shot reaches the net.
  - **P(on net):** the chance the attempt reaches the net.
  - **xG (pre-shot):** the two multiplied, i.e. the chance of a goal before you know whether it hits the net.
  - Under the numbers: the shot's distance, its angle, and how many degrees of the net mouth the shooter can see.
- **Rink:**
  - A heat map of xGOT-lite at every spot in the offensive zone, using the same settings. The colour scale tops out at 30%.
  - The puck, with dotted lines to the posts showing the shooting window.
  - Hover anywhere to read the value.

With the default settings (a wrist shot 20 ft out and 8 ft off-centre, 5v5, tied, nothing special 10 s before), the app gives **xGOT-lite 18.5%, P(on net) 70.9%, xG 13.1%**.

### Goalies (GSAx)

Goals saved above expected for 2025-26, for the 65 goalies with ≥ 500 shots on net:

- A bar chart of the top 10 and bottom 10.
- A full sortable table: shots on net, goals allowed, xGOT, GSAx, GSAx per 100 shots, Sv% and expected Sv%.

### Shooters

The 481 skaters with ≥ 100 unblocked attempts in 2025-26, with a name filter. Columns:

- attempts
- on net vs expected on net
- goals vs xG
- goals − xG, split into **accuracy added** and **finishing added**

---

## Why it isn't real xGOT

Football xGOT (also called post-shot xG) is fit **only on shots on target** and uses **where the ball crossed the goal line**: its height and side, often its speed, sometimes the keeper's position. A shot into the top corner gets a high xGOT. The same shot straight at the keeper gets a low one. That placement is what separates the shooter's skill from the keeper's.

The NHL's public play-by-play (`api-web.nhle.com/v1/gamecenter/{id}/play-by-play`) gives each shot:

| Available | Missing |
|---|---|
| Where the shot was taken from (`xCoord`, `yCoord`) | Where on the net it went |
| Shot type, shooter, goalie in net | Shot speed |
| Strength (`situationCode`), score, timing of the previous event | Puck/player tracking for saved shots |
| For misses, a `reason` (`wide-left`, `above-crossbar`, `hit-right-post`, …) | |

There is a `pptReplayUrl` with puck and player tracking, but **only on goals**. A model trained on it would just learn "tracking data exists = goal", so it's useless here.

So the most we can condition on is **"the shot reached the net"**, not **where** it reached the net. That is xGOT-lite:

> **xGOT-lite = P(goal | the shot was on net, everything known before the shot)**

What this costs: in football, `xGOT − xG` measures shot placement and `goals − xGOT` measures the keeper. Here we can't see placement, so **a shooter's finishing and a goalie's goals saved above expected (GSAx) are the same leftover number seen from opposite sides**. A goal could be a perfect shot or a weak goalie, and the data can't tell which.

---

## The model

Split every unblocked shot attempt into two steps:

```
xG  =  P(on net | shot)  ×  P(goal | on net, shot)
           stage 1               stage 2 = xGOT-lite
```

Each stage is a logistic regression with the same set of terms (fit separately):

```
logit p = β0
        + s_d(d) + s_θ(θ) + β_dθ · d·θ/100                       location
        + β_type[type] + Σ_k β_type·d[k] · d · 1[type = k]        shot type (+ its own distance slope)
        + β_ctx[ctx] + β_reb · Δθ · 1[ctx = rebound]               what happened just before
        + s_t(t) + Σ_c β_ctx·t[c] · t · 1[ctx = c]
                 + Σ_c β_quick[c] · 1[t ≤ 1] · 1[ctx = c]
        + β_str[strength] + β_score[score state]
```

**Stage 1** is fit on all unblocked attempts (target: on net or not). **Stage 2** is fit only on shots on net and goals (target: goal or not).

### Terms

| Symbol | Meaning |
|---|---|
| `d` | Distance (ft) from the shot to the centre of the net at (89, 0). Capped at 100. |
| `θ` | Angle (°) from straight-on: 0 = dead centre, 90 = on the goal line, >90 = behind the net. |
| `type` | wrist (reference), snap, slap, backhand, tip-in, deflected, wrap-around, other. Snap, slap, backhand, tip-in and deflected also get their own distance slope. |
| `ctx` | Checked in this order. **rebound**: the previous event was a teammate's shot on goal ≤ 3 s earlier. **faceoff**: a faceoff anywhere ≤ 3 s earlier. **rush**: the previous event was live play outside the offensive blue line ≤ 4 s earlier, and the shot is from inside the zone. **turnover**: own takeaway or opponent giveaway ≤ 4 s earlier. **none**: anything else (reference). |
| `Δθ` | Rebounds only: how far the angle moved between the first shot and the rebound (°, capped at 90). This captures the goalie having to move side to side. |
| `t` | Seconds since the previous on-ice event in the same period, capped at 30. The play-by-play clock is in whole seconds. |
| `strength` | 5v5 (reference), power play, shorthanded, 4v4/3v3, read from the shooter's side. |
| `score state` | tied (reference), leading, trailing. |

### Splines

`s_d`, `s_θ` and `s_t` are **restricted cubic splines** with 5 knots (Harrell's form). They are curved between the knots and straight beyond the outer ones:

```
s(x) = b1·x + Σ_{j=1..3} b_{j+1} · h_j(x)

h_j(x) = [ (x−t_j)₊³ − (x−t_4)₊³·(t_5−t_j)/(t_5−t_4) + (x−t_5)₊³·(t_4−t_j)/(t_5−t_4) ] / (t_5−t_1)²
```

| Spline | Knots |
|---|---|
| distance (ft) | 7.0, 18.0, 32.5, 46.2, 68.8 (5/27.5/50/72.5/95th percentiles) |
| angle (°) | 2.1, 18.1, 31.2, 45.0, 74.6 (same percentiles) |
| seconds since previous event | 1, 3, 6, 12, 25 (fixed) |

Every coefficient is in [`models/xgot_model.json`](models/xgot_model.json) and [`reports/coefficients.csv`](reports/coefficients.csv). Scoring a shot takes numpy and that JSON file; [`xgot/model.py`](xgot/model.py) is the whole scorer.

### Why a logistic formula and not gradient boosting

I fit a gradient-boosted model on the same inputs as a benchmark. On the held-out season it beats the formula by **0.006 AUC** (0.767 vs 0.760). That gap isn't worth giving up a model you can write down, check coefficient by coefficient, and run anywhere.

---

## Data

- **Seasons:** 2023-24, 2024-25 and 2025-26 regular seasons, 3,936 games.
- **Shots:** 336,353 unblocked attempts (shots on goal + misses + goals), 225,185 on net, 22,565 goals.
- **Excluded:**
  - Blocked shots: their coordinates are where the block happened, not where the shot was taken.
  - Empty-net shots.
  - Shootouts and penalty shots.
- **Coordinates:** flipped so every team attacks the net at x = +89, using `homeTeamDefendingSide`. If a shot is logged in the offensive zone but lands in the wrong half after the flip, it is flipped back (this happened 0 times in these seasons).
- **Shooter's team:** taken from the roster via `shootingPlayerId`, not `eventOwnerTeamId`.

---

## How good is it

The model was trained on 2023-24 and 2024-25 and tested on 2025-26, a season it never saw:

| Model | n | Actual rate | Mean predicted | AUC | Log loss | Brier |
|---|---|---|---|---|---|---|
| Stage 1: P(on net) | 111,066 | 65.3% | 67.9% | 0.611 | 0.627 | 0.219 |
| **Stage 2: xGOT-lite** | 72,525 | 10.4% | 10.6% | **0.760** | 0.292 | 0.085 |
| xG (stage 1 × stage 2) | 111,066 | 6.8% | 7.2% | 0.765 | 0.219 | 0.059 |
| xGOT-lite, distance + angle only | 72,525 | 10.4% | 10.3% | 0.719 | 0.304 | 0.088 |
| xGOT-lite, gradient boosting | 72,525 | 10.4% | 10.6% | 0.767 | 0.289 | 0.085 |

Calibration of xGOT-lite on the test season (10 equal-sized bins of predicted probability):

| Predicted | 0.5% | 1.4% | 2.9% | 4.6% | 6.6% | 9.1% | 12.4% | 16.5% | 21.2% | 31.4% |
|---|---|---|---|---|---|---|---|---|---|---|
| Actual | 0.7% | 2.0% | 2.9% | 4.5% | 6.2% | 9.0% | 13.0% | 17.2% | 20.8% | 28.2% |

The model is well calibrated except in the top bin, where it overrates the most dangerous chances by about 3 points.

**Stage 1 is weak, and that's expected.** Whether a shot hits the net mostly comes down to execution, screens and sticks in lanes, none of which the play-by-play records. Scorekeepers also changed how they log misses: `failed-bank-attempt` first appears in 2024-25, and post and crossbar counts move around. The league on-net rate fell from 69.3% to 66.2% to 65.3% over these three seasons, so stage 1 drifts from season to season. Stage 2 is much more stable.

---

## What it's for

### Goalies: goals saved above expected

```
GSAx = Σ xGOT-lite over shots on net faced − goals allowed
```

Only shots that reached the net count against the goalie. Goalies get no credit for shots that missed.

### Shooters: accuracy vs finishing

The gap between goals and xG splits exactly into two parts:

```
goals − xG = Σ (on − p_on) · xGOT   +   Σ on · (goal − xGOT)
             └── accuracy added ──┘     └─ finishing added ─┘
```

Here `on` and `goal` are 0 or 1 for each attempt. The split is exact algebra, not an approximation, since `on·goal − p_on·xGOT = (on − p_on)·xGOT + on·(goal − xGOT)`.

- **Accuracy added:** extra goals from hitting the net more often than expected, valued at each shot's xGOT.
- **Finishing added:** extra goals from beating the goalie more often than expected once on net.

## Limitations

1. **No shot placement.** This is the whole reason it's "lite". Finishing and GSAx share one residual.
2. **League-average shooter against league-average goalie.** Who shoots and who's in net aren't model inputs.
3. **No pre-shot movement.** The public feed has no pass data (no cross-ice passes before the shot), screens or shooter handedness. `t` and the context flags are rough stand-ins.
4. **Scorekeeper bias by rink isn't corrected.** Some arenas log shots closer to or farther from the net than others.
5. **Miss logging changes year to year.** This mostly affects stage 1.

The data comes from the NHL's public, undocumented web API. This project is not affiliated with the NHL.
