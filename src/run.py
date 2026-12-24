"""Run the pre-registered tests on real data and write the 2027 projections."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

import projections as P

OUT = P.ROOT / "output"


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def verdict(g, c):
    return "CONFIRMED" if (g >= 0.02 and c[0] > 0) else "NOT CONFIRMED"


def disagreement(bt, other):
    """H4: top 10% of |model - other|; share of rows where the model is closer to the actual result."""
    diff = (bt.model - bt[other]).abs()
    top = bt[diff >= diff.quantile(0.9)]
    wins = int(((top.model - top.y).abs() < (top[other] - top.y).abs()).sum())
    n = len(top)
    p = stats.binomtest(wins, n, 0.5, alternative="greater").pvalue
    return {"n": n, "model_closer": wins, "share": round(wins / n, 3), "p_one_sided": float(p),
            "label": "CONFIRMED" if p < 0.05 else "NOT CONFIRMED",
            "threshold_woba_points": round(float(diff.quantile(0.9)) * 1000, 1)}


def evaluate(spec: P.Spec, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    bt = P.backtest(spec, df)
    res = {"n_rows": len(bt), "n_players": int(bt.player_id.nunique()),
           "rmse_woba_points": {k: round(P.wrmse(bt[k] - bt.y, bt.n_t) * 1000, 2) for k in ("marcel", "recal", "model")},
           "alphas": sorted(map(float, bt.alpha.unique()))}
    for base in ("marcel", "recal"):
        g = P.gain(bt, base)
        d = P.bootstrap(bt, lambda x, b=base: P.gain(x, b))
        res[f"vs_{base}"] = {"gain": round(g, 4), "ci95": ci(d), "label": verdict(g, ci(d))}
    res["recal_vs_marcel"] = round(P.gain(bt, "marcel", "recal"), 4)
    med = bt.wn.median()
    bt["short"] = bt.wn < med
    for base in ("marcel", "recal"):
        def diff(x, b=base):
            s, l = x[x.short], x[~x.short]
            return P.gain(s, b) - P.gain(l, b)
        d = P.bootstrap(bt, diff)
        c = ci(d)
        res[f"H3_vs_{base}"] = {"gain_short": round(P.gain(bt[bt.short], base), 4),
                                "gain_long": round(P.gain(bt[~bt.short], base), 4),
                                "diff": round(diff(bt), 4), "ci95": c,
                                "label": "CONFIRMED" if c[0] > 0 else "NOT CONFIRMED",
                                "median_weighted_n": float(med)}
    res["H4_vs_marcel"] = disagreement(bt, "marcel")
    res["H4_vs_recal"] = disagreement(bt, "recal")
    res["by_season"] = {int(t): {k: round(P.wrmse(g[k] - g.y, g.n_t) * 1000, 2) for k in ("marcel", "recal", "model")}
                        | {"n": len(g)} for t, g in bt.groupby("t")}
    if spec.kind == "pitcher":
        e = bt[(bt.ip_t >= 60) & bt.y_era.notna()]
        w = e.ip_t
        def wcorr(a, b):
            a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
            return float(np.sum(w * a * b) / np.sqrt(np.sum(w * a * a) * np.sum(w * b * b)))
        res["secondary_era_corr"] = {k: round(wcorr(e[k], e.y_era), 3) for k in ("marcel", "recal", "model")} | {"n": len(e)}
    return res, bt


def intervals(bt: pd.DataFrame) -> pd.DataFrame:
    """80% intervals from model residuals in the test seasons, by history tercile."""
    bt = bt.copy()
    edges = np.quantile(bt.wn, [1 / 3, 2 / 3])
    bt["bucket"] = np.digitize(bt.wn, edges)
    r = bt.model - bt.y
    q = bt.assign(r=r).groupby("bucket").r.quantile([0.1, 0.9]).unstack()
    q.attrs["edges"] = edges
    return q


def project_2027(spec, df, bt) -> pd.DataFrame:
    sets = {t: P.build(spec, df, t) for t in range(2016, 2027) if t != 2020}
    train = pd.concat([P.scored(spec, s) for s in sets.values()], ignore_index=True)
    m, b = P.Model(spec).fit(train), P.Model(spec, statcast=False).fit(train)
    names = ([f"m_{c}" for c in spec.feats] + [f"miss_{c}" for c in spec.feats
             if c in ("sprint_speed", "fastball_avg_speed", "xwoba")] + ["marcel", "age", "age2", "log_wn"])
    coef = pd.DataFrame({"input": names, "coef_per_sd_woba_pts": (m.r.coef_ * 1000).round(2)})
    coef.reindex(coef.coef_per_sd_woba_pts.abs().sort_values(ascending=False).index).to_csv(
        OUT / f"coefficients_{spec.kind}.csv", index=False)
    d = P.build(spec, df, 2027)
    d["model"], d["recal"] = m.predict(d), b.predict(d)
    lg = df[df.year == 2026].lg_woba.iloc[0]
    q = intervals(bt)
    bucket = np.digitize(d.wn, q.attrs["edges"])
    d["lo80"] = d.model - q.loc[bucket, 0.9].to_numpy()
    d["hi80"] = d.model - q.loc[bucket, 0.1].to_numpy()
    for c in ("marcel", "recal", "model", "lo80", "hi80"):
        d[f"{c}_woba"] = (d[c] + lg).round(3)
    d["model_minus_marcel_pts"] = ((d.model - d.marcel) * 1000).round(1)
    d["n_2026"] = d.player_id.map(df[df.year == 2026].set_index("player_id").n)
    cols = ["player_id", "name", "age", "n_2026", "marcel_woba", "recal_woba", "model_woba",
            "lo80_woba", "hi80_woba", "model_minus_marcel_pts"]
    return d[cols].sort_values("model_woba", ascending=spec.allowed)


def main():
    OUT.mkdir(exist_ok=True)
    allres = {}
    for spec, tag in ((P.HIT, "hitters"), (P.PIT, "pitchers")):
        df = P.load(spec)
        res, bt = evaluate(spec, df)
        allres[tag] = res
        bt.to_csv(OUT / f"backtest_{tag}.csv", index=False)
        pr = project_2027(spec, df, bt)
        pr.to_csv(OUT / f"projections_2027_{tag}.csv", index=False)
        reg = pr[pr.n_2026 >= 300]
        up = reg.nsmallest(10, "model_minus_marcel_pts") if spec.allowed else reg.nlargest(10, "model_minus_marcel_pts")
        dn = reg.nlargest(10, "model_minus_marcel_pts") if spec.allowed else reg.nsmallest(10, "model_minus_marcel_pts")
        pd.concat([up.assign(direction="model projects better than Marcel"), dn.assign(direction="model projects worse than Marcel")]
                  ).to_csv(OUT / f"disagreements_2027_{tag}.csv", index=False)
        print(tag, json.dumps({k: v for k, v in res.items() if k != "by_season"}, indent=1))
    (OUT / "results.json").write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
