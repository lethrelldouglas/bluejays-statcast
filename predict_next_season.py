"""The real test: does contact quality predict next season better than results do?

Scores every 2025 batted ball with the same model (out-of-fold, grouped by game),
then asks which 2025 number best predicts each hitter's 2026 wOBA on contact:
his actual 2025 results, my expected wOBA, or Statcast's expected wOBA.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

MIN_BBE = 100
JAYS_BLUE, JAYS_RED, GREY = "#134A8E", "#E8291C", "#9AA5B1"
OUTCOME = {"single": 1, "double": 2, "triple": 3, "home_run": 4}
COLS = ["launch_speed", "launch_angle", "direction"]


def prepare(season):
    d = pd.read_csv(f"data/batted_balls_{season}.csv", encoding="utf-8")
    d = d[d["events"] != "sac_bunt"]
    d = d.dropna(subset=["launch_speed", "launch_angle", "hc_x", "hc_y"]).copy()
    angle = np.degrees(np.arctan2(d["hc_x"] - 125.42, 198.27 - d["hc_y"]))
    pull = np.where(d["stand"] == "R", -angle, angle)
    d["direction"] = np.select([pull > 15, pull < -15], [1, -1], 0)
    d["outcome"] = d["events"].map(OUTCOME).fillna(0).astype(int)
    return d.reset_index(drop=True)


def expected_woba(d):
    """Same model as analysis.py; every ball scored by a model that never saw its game."""
    weights = d.groupby("outcome")["woba_value"].mean()
    w = np.array([weights[k] for k in range(5)])
    proba = np.zeros((len(d), 5))
    for train, test in GroupKFold(n_splits=5).split(d, d["outcome"], d["game_pk"]):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=7)
        m.fit(d.loc[train, COLS], d.loc[train, "outcome"])
        proba[test] = m.predict_proba(d.loc[test, COLS])
    return proba @ w


d25, d26 = prepare(2025), prepare(2026)
d25["xwoba"] = expected_woba(d25)
print(f"2025 balls modelled: {len(d25):,}")

y25 = d25.groupby("batter").agg(name=("player_name", "first"), bbe25=("woba_value", "size"),
                                actual25=("woba_value", "mean"), mine25=("xwoba", "mean"),
                                statcast25=("estimated_woba_using_speedangle", "mean"))
y26 = d26.groupby("batter").agg(bbe26=("woba_value", "size"), actual26=("woba_value", "mean"))
both = y25.join(y26, how="inner")
both = both[(both["bbe25"] >= MIN_BBE) & (both["bbe26"] >= MIN_BBE)].dropna()
n = len(both)

predictors = {"2025 actual results": "actual25", "My 2025 expected wOBA": "mine25",
              "Statcast 2025 expected wOBA": "statcast25"}
r = {label: both[col].corr(both["actual26"]) for label, col in predictors.items()}

# Bootstrap the gap between "expected" and "actual" as predictors (resampling hitters).
rng = np.random.default_rng(7)
gaps = []
for _ in range(2000):
    s = both.iloc[rng.integers(0, n, n)]
    gaps.append(s["mine25"].corr(s["actual26"]) - s["actual25"].corr(s["actual26"]))
lo, hi = np.percentile(gaps, [2.5, 97.5])
share_better = float(np.mean(np.array(gaps) > 0))

# Regression to the mean: hitters who beat their contact in 2025, what happened next?
both["luck25"] = both["actual25"] - both["mine25"]
both["change"] = both["actual26"] - both["actual25"]
q = pd.qcut(both["luck25"], 5, labels=False)
lucky = both[q == 4]
unlucky = both[q == 0]

print(f"hitters with {MIN_BBE}+ batted balls in both seasons: {n}")
for label, val in r.items():
    print(f"  r with 2026 actual  {label:30s} {val:.3f}")
print(f"  expected minus actual: {r['My 2025 expected wOBA'] - r['2025 actual results']:+.3f} "
      f"(95% bootstrap CI {lo:+.3f} to {hi:+.3f}; expected better in {share_better:.1%} of resamples)")
print(f"  luckiest fifth in 2025 changed by {lucky['change'].mean() * 1000:+.0f} points in 2026; "
      f"unluckiest fifth by {unlucky['change'].mean() * 1000:+.0f}")

# Blue Jays hitters from 2025 who also played in 2026
d25["bat_team"] = np.where(d25["inning_topbot"] == "Top", d25["away_team"], d25["home_team"])
jays25 = set(d25.loc[d25["bat_team"] == "TOR", "batter"])
jays = both[both.index.isin(jays25)].sort_values("luck25")
print(jays[["name", "bbe25", "actual25", "mine25", "luck25", "actual26"]].round(3).to_string())
jays[["name", "bbe25", "actual25", "mine25", "luck25", "bbe26", "actual26", "change"]].round(3) \
    .to_csv("results/jays_2025_to_2026.csv", index=False)

# Chart: the two predictors side by side
plt.rcParams.update({"font.family": "Calibri", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
for ax, (col, label, color) in zip(axes, [("actual25", "2025 actual wOBA on contact", GREY),
                                          ("mine25", "2025 expected wOBA on contact (my model)", JAYS_BLUE)]):
    ax.scatter(both[col], both["actual26"], s=14, alpha=0.6, color=color)
    fit = np.polyfit(both[col], both["actual26"], 1)
    xs = np.linspace(both[col].min(), both[col].max(), 50)
    ax.plot(xs, np.polyval(fit, xs), color=JAYS_RED, lw=2)
    ax.set(xlabel=label, title=f"r = {both[col].corr(both['actual26']):.2f}")
axes[0].set_ylabel("2026 actual wOBA on contact")
fig.suptitle(f"Which 2025 number better predicts 2026? ({n} hitters, {MIN_BBE}+ batted balls both years)",
             fontweight="bold")
fig.tight_layout(); fig.savefig("figures/5_next_season.png", dpi=160); plt.close(fig)

json.dump({
    "hitters": n, "min_bbe_each_season": MIN_BBE, "balls_2025": len(d25),
    "r_with_2026_actual": {k: round(v, 3) for k, v in r.items()},
    "expected_minus_actual_r": round(r["My 2025 expected wOBA"] - r["2025 actual results"], 3),
    "bootstrap_95ci": [round(lo, 3), round(hi, 3)], "share_resamples_expected_better": round(share_better, 3),
    "luckiest_fifth_change_pts": round(lucky["change"].mean() * 1000, 1),
    "unluckiest_fifth_change_pts": round(unlucky["change"].mean() * 1000, 1),
}, open("results/next_season.json", "w"), indent=2)
print("done")
