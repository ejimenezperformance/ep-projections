"""Download Baseball Savant custom leaderboards (regular season), one CSV per type and year."""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://baseballsavant.mlb.com/leaderboard/custom"
SEL = {
    "batter": "pa,player_age,k_percent,bb_percent,woba,xwoba,barrel_batted_rate,hard_hit_percent,"
              "exit_velocity_avg,launch_angle_avg,sweet_spot_percent,whiff_percent,oz_swing_percent,sprint_speed",
    "pitcher": "pa,player_age,p_formatted_ip,p_era,k_percent,bb_percent,woba,xwoba,whiff_percent,"
               "barrel_batted_rate,hard_hit_percent,groundballs_percent,oz_swing_percent,fastball_avg_speed,"
               "p_game,p_starting_p",
}
YEARS = range(2015, 2027)


def fetch(kind: str, year: int) -> pd.DataFrame:
    params = dict(year=year, type=kind, filter="", min=0, selections=SEL[kind], chart="false",
                  x="pa", y="pa", r="no", chartType="beeswarm", sort="pa", sortDir="desc", csv="true")
    r = requests.get(URL, params=params, timeout=120)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")))
    if df.empty or "player_id" not in df:
        raise RuntimeError(f"empty response for {kind} {year}")
    return df


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for kind in ("batter", "pitcher"):
        for y in YEARS:
            out = RAW / f"{kind}_{y}.csv"
            if out.exists():
                continue
            df = fetch(kind, y)
            df.to_csv(out, index=False)
            print(kind, y, len(df), "rows", file=sys.stderr)
            time.sleep(1)


if __name__ == "__main__":
    main()
