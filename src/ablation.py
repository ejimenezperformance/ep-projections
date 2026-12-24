"""Exploratory (not pre-registered): which input groups carry the Statcast gain?
Each group is removed, the full backtest is rerun, and the loss in RMSE gain vs. recalibrated Marcel is reported."""
from dataclasses import replace

import pandas as pd

import projections as P

GROUPS = {
    "batter": {"xwOBA": ["xwoba"], "plate discipline (K%, BB%, whiff%, chase%)": ["k_percent", "bb_percent", "whiff_percent", "oz_swing_percent"],
               "contact quality (barrel%, hard-hit%, EV, LA, sweet spot)": ["barrel_batted_rate", "hard_hit_percent", "exit_velocity_avg", "launch_angle_avg", "sweet_spot_percent"],
               "sprint speed": ["sprint_speed"]},
    "pitcher": {"xwOBA allowed": ["xwoba"], "strikeouts and walks (K%, BB%, whiff%, chase%)": ["k_percent", "bb_percent", "whiff_percent", "oz_swing_percent"],
                "contact allowed (barrel%, hard-hit%, GB%)": ["barrel_batted_rate", "hard_hit_percent", "groundballs_percent"],
                "fastball velocity": ["fastball_avg_speed"], "role (share of starts)": ["gs_share"]},
}

rows = []
for spec in (P.HIT, P.PIT):
    df = P.load(spec)
    full = P.gain(P.backtest(spec, df), "recal")
    rows.append({"kind": spec.kind, "removed": "(none)", "gain_vs_recal": round(full, 4)})
    for name, cols in GROUPS[spec.kind].items():
        s = replace(spec, feats=tuple(c for c in spec.feats if c not in cols))
        g = P.gain(P.backtest(s, df), "recal")
        rows.append({"kind": spec.kind, "removed": name, "gain_vs_recal": round(g, 4)})
out = pd.DataFrame(rows)
out["gain_lost_pts"] = (out.groupby("kind").gain_vs_recal.transform("first") - out.gain_vs_recal).mul(100).round(2)
out.to_csv(P.ROOT / "output" / "ablation.csv", index=False)
print(out.to_string(index=False))
