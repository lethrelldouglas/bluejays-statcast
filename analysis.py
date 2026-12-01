"""Blue Jays 2026: who hit better (or worse) than their contact deserved?

Builds an expected-outcome model for batted balls from the 2026 MLB season,
checks it against Statcast's own expected stats, then compares each Blue Jays
hitter's actual results on contact with what the model expected.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

TEAM = "TOR"
MIN_BBE = 100          # batted balls needed for a hitter to be shown
JAYS_BLUE, JAYS_RED, GREY = "#134A8E", "#E8291C", "#9AA5B1"
FIG = "figures/"

# ---------------------------------------------------------------- data
d = pd.read_csv("data/batted_balls_2026.csv", encoding="utf-8")
raw_rows = len(d)
d = d[d["events"] != "sac_bunt"]                      # bunts aren't swings
d = d.dropna(subset=["launch_speed", "launch_angle", "hc_x", "hc_y"])
d["bat_team"] = np.where(d["inning_topbot"] == "Top", d["away_team"], d["home_team"])

# Spray angle: 0 = straight to centre field. Flip it for lefties so that a
# positive number always means "pulled".
angle = np.degrees(np.arctan2(d["hc_x"] - 125.42, 198.27 - d["hc_y"]))
d["pull_angle"] = np.where(d["stand"] == "R", -angle, angle)
# Coarse direction only. The exact angle leaks the answer: Statcast logs where the
# ball was FIELDED, so a ball recorded right where a fielder stands was usually caught.
d["direction"] = np.select([d["pull_angle"] > 15, d["pull_angle"] < -15], [1, -1], 0)

OUTCOME = {"single": 1, "double": 2, "triple": 3, "home_run": 4}
d["outcome"] = d["events"].map(OUTCOME).fillna(0).astype(int)   # 0 = out (errors count as outs)
d["is_hit"] = (d["outcome"] > 0).astype(int)

# wOBA weight of each outcome, taken from the season's own data
weights = d.groupby("outcome")["woba_value"].mean().round(3).to_dict()
print("rows kept:", len(d), "of", raw_rows, "| wOBA weights:", weights)

# ---------------------------------------------------------------- models
groups = d["game_pk"]
cv = GroupKFold(n_splits=5)    # whole games stay in the same fold


def oof_proba(model, cols):
    """Out-of-fold class probabilities, so no ball is scored by a model that saw it."""
    out = np.zeros((len(d), 5))
    for train, test in cv.split(d, d["outcome"], groups):
        model.fit(d.iloc[train][cols], d.iloc[train]["outcome"])
        out[test] = model.predict_proba(d.iloc[test][cols])
    return out


gbm = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=7)
logit = make_pipeline(PolynomialFeatures(2), StandardScaler(), LogisticRegression(max_iter=2000))

base_cols = ["launch_speed", "launch_angle"]
full_cols = ["launch_speed", "launch_angle", "direction"]
leaky_cols = ["launch_speed", "launch_angle", "pull_angle"]
p_logit = oof_proba(logit, base_cols)
p_base = oof_proba(gbm(), base_cols)
p_full = oof_proba(gbm(), full_cols)
p_leaky = oof_proba(gbm(), leaky_cols)

w = np.array([weights[k] for k in range(5)])
results = {}
for name, p in [("Logistic, EV + LA", p_logit), ("Boosted, EV + LA", p_base),
                ("Boosted, EV + LA + pull/centre/oppo", p_full),
                ("REJECTED: exact spray angle (leaks fielder position)", p_leaky)]:
    results[name] = {
        "log_loss": round(log_loss(d["outcome"], p), 4),
        "hit_auc": round(roc_auc_score(d["is_hit"], 1 - p[:, 0]), 4),
    }
print(json.dumps(results, indent=2))

d["xhit"] = 1 - p_full[:, 0]
d["xwoba"] = p_full @ w
d["xwoba_base"] = p_base @ w
d["xwoba_leaky"] = p_leaky @ w

# ---------------------------------------------------------------- benchmark vs Statcast
both = d.dropna(subset=["estimated_woba_using_speedangle"])
ball_corr = both["xwoba"].corr(both["estimated_woba_using_speedangle"])
players = both.groupby("batter").agg(
    bbe=("xwoba", "size"), mine=("xwoba", "mean"),
    statcast=("estimated_woba_using_speedangle", "mean"), actual=("woba_value", "mean"))
players = players[players["bbe"] >= MIN_BBE]
player_corr = players["mine"].corr(players["statcast"])
r_mine = players["mine"].corr(players["actual"])
r_sc = players["statcast"].corr(players["actual"])
print(f"per-ball r vs Statcast {ball_corr:.3f} | per-player r vs Statcast {player_corr:.3f} "
      f"| r with actual: mine {r_mine:.3f}, Statcast {r_sc:.3f} ({len(players)} hitters)")

# ---------------------------------------------------------------- Blue Jays hitters
jays = d[d["bat_team"] == TEAM]
tbl = jays.groupby("player_name").agg(
    bbe=("xwoba", "size"), actual=("woba_value", "mean"), expected=("xwoba", "mean"),
    statcast=("estimated_woba_using_speedangle", "mean"), avg_ev=("launch_speed", "mean"),
    hard_hit=("launch_speed", lambda s: (s >= 95).mean()))
tbl = tbl[tbl["bbe"] >= MIN_BBE].copy()
tbl["diff"] = tbl["actual"] - tbl["expected"]
tbl = tbl.sort_values("diff").round(3)
tbl.to_csv("results/jays_hitters.csv")
print(tbl.to_string())

# team view: every club's actual vs expected on contact
teams = d.groupby("bat_team").agg(actual=("woba_value", "mean"), expected=("xwoba", "mean"))
teams["diff"] = teams["actual"] - teams["expected"]
teams = teams.sort_values("diff")
jays_rank = int((teams["diff"].rank(ascending=False))[TEAM])
print("team diff rank (1 = luckiest):", jays_rank, teams.loc[TEAM].round(3).to_dict())

# ---------------------------------------------------------------- charts
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})

# 1. Hit probability by exit velocity and launch angle
ev, la = np.meshgrid(np.linspace(60, 115, 111), np.linspace(-30, 60, 91))
grid = pd.DataFrame({"launch_speed": ev.ravel(), "launch_angle": la.ravel()})
surface = gbm().fit(d[base_cols], d["outcome"]).predict_proba(grid)
fig, ax = plt.subplots(figsize=(8, 5.2))
im = ax.pcolormesh(ev, la, (1 - surface[:, 0]).reshape(ev.shape), cmap="Blues", vmin=0, vmax=1, shading="auto")
fig.colorbar(im, label="Chance the ball is a hit")
ax.set(xlabel="Exit velocity (mph)", ylabel="Launch angle (degrees)",
       title="Where hits come from: 2026 MLB batted balls")
for label, xy, xytext in [("Home-run zone", (109, 30), (96, 52)),
                          ("Line drives", (90, 15), (78, -12)),
                          ("Bloop singles", (68, 28), (61, 50))]:
    ax.annotate(label, xy=xy, xytext=xytext, color=JAYS_RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=JAYS_RED))
fig.tight_layout(); fig.savefig(FIG + "1_hit_probability.png", dpi=160); plt.close(fig)

# 2. Calibration: predicted vs actual wOBA on contact
d["bin"] = pd.qcut(d["xwoba"], 20, duplicates="drop")
cal = d.groupby("bin", observed=True).agg(pred=("xwoba", "mean"), act=("woba_value", "mean"))
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.plot([0, 1.6], [0, 1.6], color=GREY, ls="--", lw=1, label="Perfect")
ax.plot(cal["pred"], cal["act"], "o-", color=JAYS_BLUE, label="My model (5-fold, by game)")
ax.set(xlabel="Predicted wOBA on contact", ylabel="Actual wOBA on contact",
       title="Calibration: predictions match reality")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG + "2_calibration.png", dpi=160); plt.close(fig)

# 3. Blue Jays hitters: actual vs expected
fig, ax = plt.subplots(figsize=(8, 0.42 * len(tbl) + 1.4))
y = np.arange(len(tbl))
ax.hlines(y, tbl["expected"], tbl["actual"], color=GREY, lw=2)
ax.scatter(tbl["expected"], y, color=GREY, s=50, label="Expected (quality of contact)", zorder=3)
ax.scatter(tbl["actual"], y, color=np.where(tbl["diff"] > 0, JAYS_BLUE, JAYS_RED), s=60,
           label="Actual", zorder=3)
ax.set_yticks(y, [f"{n}  ({b})" for n, b in zip(tbl.index, tbl["bbe"])])
ax.set(xlabel="wOBA on contact", title="2026 Blue Jays: actual vs expected results on contact")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(FIG + "3_jays_hitters.png", dpi=160); plt.close(fig)

# 4. Every team: actual minus expected
fig, ax = plt.subplots(figsize=(8, 7))
colors = [JAYS_BLUE if t == TEAM else GREY for t in teams.index]
ax.barh(teams.index, teams["diff"] * 1000, color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set(xlabel="Actual minus expected wOBA on contact (points)",
       title="Which teams out-hit their contact in 2026?")
fig.tight_layout(); fig.savefig(FIG + "4_teams.png", dpi=160); plt.close(fig)

summary = {
    "batted_balls_raw": raw_rows, "batted_balls_modelled": len(d), "weights": weights,
    "models": results, "benchmark": {"ball_r": round(ball_corr, 3), "player_r": round(player_corr, 3),
                                     "r_actual_mine": round(r_mine, 3), "r_actual_statcast": round(r_sc, 3),
                                     "hitters": len(players)},
    "jays_team": {k: round(v, 3) for k, v in teams.loc[TEAM].items()}, "jays_rank_luckiest": jays_rank,
}
json.dump(summary, open("results/summary.json", "w"), indent=2)
print("done")
