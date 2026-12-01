"""Download every batted ball from the 2026 MLB regular season from Baseball Savant.

Savant's CSV export returns at most 25,000 rows per request, so the season is
pulled one week at a time and saved to data/batted_balls_<season>.csv.
Usage: python fetch_data.py [2025|2026]   (default 2026)
"""
import io
import sys
import time
from datetime import date, timedelta

import pandas as pd
import requests

SEASON = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
SEASON_DATES = {2025: (date(2025, 3, 15), date(2025, 10, 1)), 2026: (date(2026, 3, 20), date(2026, 10, 5))}
START, END = SEASON_DATES[SEASON]
URL = "https://baseballsavant.mlb.com/statcast_search/csv"
COLUMNS = [
    "game_date", "game_pk", "player_name", "batter", "pitcher", "stand", "p_throws",
    "home_team", "away_team", "inning_topbot", "events", "description", "bb_type",
    "launch_speed", "launch_angle", "hc_x", "hc_y", "hit_distance_sc",
    "estimated_ba_using_speedangle", "estimated_woba_using_speedangle",
    "woba_value", "babip_value", "iso_value",
]


def fetch_week(start, end):
    # hfBBT keeps only balls put in play (fly balls, grounders, line drives, popups)
    params = {
        "all": "true", "hfGT": "R|", "hfSea": f"{SEASON}|", "player_type": "batter",
        "hfBBT": "fly_ball|ground_ball|line_drive|popup|", "game_date_gt": start.isoformat(),
        "game_date_lt": end.isoformat(), "type": "details",
    }
    for attempt in range(3):
        resp = requests.get(URL, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
        resp.encoding = "utf-8"  # Savant doesn't declare it; without this, accented names break
        if resp.ok and resp.text.strip():
            return pd.read_csv(io.StringIO(resp.text.lstrip("﻿")), low_memory=False)
        time.sleep(5)
    raise RuntimeError(f"Failed {start}..{end}: HTTP {resp.status_code}")


def main():
    frames, day = [], START
    while day <= END:
        stop = min(day + timedelta(days=6), END)
        df = fetch_week(day, stop)
        if len(df) >= 25000:
            raise RuntimeError(f"Hit the 25,000-row cap for {day}..{stop}; use smaller chunks")
        frames.append(df)
        print(f"{day} to {stop}: {len(df):,} batted balls")
        day = stop + timedelta(days=1)
        time.sleep(1.5)
    data = pd.concat([f for f in frames if len(f)], ignore_index=True)
    keep = [c for c in COLUMNS if c in data.columns]
    data = data[keep].drop_duplicates()
    data.to_csv(f"data/batted_balls_{SEASON}.csv", index=False)
    print(f"Saved {len(data):,} batted balls")


if __name__ == "__main__":
    main()
