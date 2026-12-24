"""Marcel-style baseline vs. a ridge model with Statcast inputs, scored out of sample.
Implements PREREGISTRATION.md; any departure is listed in the README."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
YEARS = list(range(2015, 2027))


@dataclass(frozen=True)
class Spec:
    kind: str
    weights: tuple          # t-1, t-2, t-3
    reg: float              # PA/BF of league-mean regression
    min_target: int         # PA/BF in t to be scored
    min_prev: int           # PA/BF in t-1 to be projected
    feats: tuple            # columns blended Marcel-style (all league-centered)
    allowed: bool           # True for pitchers (lower is better)


HIT = Spec("batter", (5, 4, 3), 1200, 200, 100,
           ("woba", "xwoba", "k_percent", "bb_percent", "barrel_batted_rate", "hard_hit_percent",
            "exit_velocity_avg", "launch_angle_avg", "sweet_spot_percent", "whiff_percent",
            "oz_swing_percent", "sprint_speed"), False)
PIT = Spec("pitcher", (3, 2, 1), 1200, 200, 100,
           ("woba", "xwoba", "k_percent", "bb_percent", "whiff_percent", "barrel_batted_rate",
            "hard_hit_percent", "groundballs_percent", "oz_swing_percent", "fastball_avg_speed", "gs_share"), True)


def ip_to_float(s) -> float:
    try:
        whole, _, frac = str(s).partition(".")
        return int(whole) + (int(frac or 0)) / 3
    except ValueError:
        return np.nan


def load(spec: Spec, raw: Path = RAW) -> pd.DataFrame:
    """One row per player-season with league-centered rates. League means are n-weighted.
    Before the universal DH, pitchers batting are removed from the hitter league mean."""
    frames = []
    for y in YEARS:
        f = raw / f"{spec.kind}_{y}.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
    df = pd.concat(frames, ignore_index=True)
    # Savant repeats identical rows for the one switch-pitcher (Pat Venditte, 2015-2020); keep one.
    df = df.drop_duplicates(["player_id", "year"])
    df = df.rename(columns={"last_name, first_name": "name", "pa": "n", "player_age": "age"})
    for c in df.columns:
        if c not in ("name", "p_formatted_ip"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if spec.kind == "pitcher":
        df["ip"] = df["p_formatted_ip"].map(ip_to_float)
        df["gs_share"] = df["p_starting_p"] / df["p_game"]
        df["era"] = df["p_era"]
    df = df[df.n > 0].copy()
    league_pool = df
    if spec.kind == "batter":
        p = pd.concat([pd.read_csv(raw / f"pitcher_{y}.csv")[["player_id", "year", "pa"]]
                       for y in YEARS if (raw / f"pitcher_{y}.csv").exists()]).drop_duplicates(["player_id", "year"])
        m = df.merge(p.rename(columns={"pa": "bf"}), on=["player_id", "year"], how="left")
        league_pool = df[~((m.bf.fillna(0) > 3 * m.n).values)]
    for c in spec.feats:
        ok = league_pool[c].notna()
        lg = (league_pool[c].where(ok) * league_pool.n).groupby(league_pool.year).sum() / \
             league_pool.n.where(ok).groupby(league_pool.year).sum()
        df[f"lg_{c}"] = df.year.map(lg)
        df[f"c_{c}"] = df[c] - df[f"lg_{c}"]
    if spec.kind == "pitcher":
        q = df[df.ip > 0]
        lg_era = (q.era * q.ip).groupby(q.year).sum() / q.ip.groupby(q.year).sum()
        df["c_era"] = df.era - df.year.map(lg_era)
    return df


def age_factor(age, allowed: bool):
    age = np.asarray(age, float)
    f = np.where(age < 29, 1 + 0.006 * (29 - age), 1 - 0.003 * (age - 29))
    return 2 - f if allowed else f   # for allowed stats, getting better means going down


def build(spec: Spec, df: pd.DataFrame, t: int) -> pd.DataFrame:
    """Rows to project for season t: Marcel blends of every feature, Marcel projection, target if known."""
    prev = df[df.year == t - 1]
    ids = prev.loc[prev.n >= spec.min_prev, "player_id"].unique()
    hist = df[df.player_id.isin(ids) & df.year.between(t - 3, t - 1)].copy()
    hist["w"] = hist.year.map({t - 1: spec.weights[0], t - 2: spec.weights[1], t - 3: spec.weights[2]}) * hist.n
    out = pd.DataFrame(index=pd.Index(ids, name="player_id"))
    g = hist.groupby("player_id")
    out["wn"] = g.w.sum()
    for c in spec.feats:
        v = hist[f"c_{c}"]
        num = (v * hist.w).groupby(hist.player_id).sum(min_count=1)
        den = hist.w.where(v.notna()).groupby(hist.player_id).sum()
        out[f"m_{c}"] = (num / (den + spec.reg)).fillna(0.0)
        out[f"miss_{c}"] = num.isna().astype(float).reindex(out.index).fillna(1.0)
    last = prev.set_index("player_id")
    out["name"] = last.name.reindex(out.index)
    out["age"] = last.age.reindex(out.index) + 1
    lg_prev = last["lg_woba"].reindex(out.index)
    f = age_factor(out.age, spec.allowed)
    out["marcel"] = out["m_woba"] * f + lg_prev * (f - 1)
    out["t"] = t
    cur = df[df.year == t].set_index("player_id")
    out["n_t"] = cur.n.reindex(out.index)
    out["y"] = cur["c_woba"].reindex(out.index)
    if spec.kind == "pitcher":
        out["ip_t"] = cur.ip.reindex(out.index)
        out["y_era"] = cur.c_era.reindex(out.index)
    return out.reset_index()


def design(spec: Spec, d: pd.DataFrame, statcast: bool = True) -> np.ndarray:
    """statcast=False gives the 'recalibrated Marcel': same ridge, only the wOBA history, age and playing time."""
    if statcast:
        cols = [f"m_{c}" for c in spec.feats] + [f"miss_{c}" for c in spec.feats
                                                  if c in ("sprint_speed", "fastball_avg_speed", "xwoba")]
    else:
        cols = ["m_woba"]
    a = (d.age.fillna(d.age.median()) - 29) / 5
    X = np.column_stack([d[cols].to_numpy(float), d.marcel.to_numpy(float), a, a ** 2, np.log1p(d.wn)])
    return X


ALPHAS = (0.1, 1, 3, 10, 30, 100, 300, 1000)


def wrmse(e, w) -> float:
    e, w = np.asarray(e, float), np.asarray(w, float)
    return float(np.sqrt(np.sum(w * e ** 2) / np.sum(w)))


class Model:
    """Standardized ridge, penalty picked by leave-one-season-out CV inside the training data."""

    def __init__(self, spec: Spec, statcast: bool = True):
        self.spec, self.statcast = spec, statcast

    def fit(self, d: pd.DataFrame):
        X, y, w = design(self.spec, d, self.statcast), d.y.to_numpy(float), d.n_t.to_numpy(float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd
        seasons = d.t.to_numpy()
        best = None
        for a in ALPHAS:
            errs, ws = [], []
            for s in np.unique(seasons):
                tr, te = seasons != s, seasons == s
                if tr.sum() < 30:
                    continue
                r = Ridge(alpha=a).fit(Z[tr], y[tr], sample_weight=w[tr])
                errs.append(np.sum(w[te] * (r.predict(Z[te]) - y[te]) ** 2))
                ws.append(np.sum(w[te]))
            score = np.sqrt(np.sum(errs) / np.sum(ws)) if errs else 0
            if best is None or score < best[0]:
                best = (score, a)
        self.alpha = best[1]
        self.r = Ridge(alpha=self.alpha).fit(Z, y, sample_weight=w)
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return self.r.predict((design(self.spec, d, self.statcast) - self.mu) / self.sd)


def scored(spec: Spec, d: pd.DataFrame) -> pd.DataFrame:
    return d[d.n_t >= spec.min_target].dropna(subset=["y"])


def backtest(spec: Spec, df: pd.DataFrame, test_years=range(2021, 2027), first_target=2016) -> pd.DataFrame:
    sets = {t: build(spec, df, t) for t in range(first_target, max(test_years) + 1) if t != 2020}
    rows = []
    for t in test_years:
        train = pd.concat([scored(spec, sets[s]) for s in sets if s < t], ignore_index=True)
        m = Model(spec).fit(train)
        b = Model(spec, statcast=False).fit(train)
        te = scored(spec, sets[t]).copy()
        te["model"] = m.predict(te)
        te["recal"] = b.predict(te)
        te["alpha"] = m.alpha
        rows.append(te)
    return pd.concat(rows, ignore_index=True)


def bootstrap(bt: pd.DataFrame, stat, B=2000, seed=7) -> np.ndarray:
    """Paired bootstrap over players: all of a player's test seasons are drawn together."""
    rng = np.random.default_rng(seed)
    groups = bt.groupby("player_id").indices
    keys = np.array(list(groups))
    idx = [groups[k] for k in keys]
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        out[b] = stat(bt.iloc[np.concatenate([idx[i] for i in pick])])
    return out


def gain(d: pd.DataFrame, base: str = "marcel", new: str = "model") -> float:
    """Relative RMSE reduction of `new` vs. `base` (positive = new is better)."""
    rb, rn = wrmse(d[base] - d.y, d.n_t), wrmse(d[new] - d.y, d.n_t)
    return 1 - rn / rb
