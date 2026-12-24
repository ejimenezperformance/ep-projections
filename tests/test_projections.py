"""Known-answer checks on synthetic leagues, in both directions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import projections as P  # noqa: E402


def synth_league(tmp: Path, xwoba_signal: bool, n_players=500, seed=1, talent_sd=0.0144):
    """talent_sd 0.0144 makes Marcel's 1,200-PA regression about right (0.5**2 / 0.0144**2)."""
    rng = np.random.default_rng(seed)
    talent = rng.normal(0.320, talent_sd, n_players)
    born = rng.integers(1985, 2000, n_players)
    for y in P.YEARS:
        talent = talent + rng.normal(0, 0.006, n_players)
        pa = rng.integers(60, 680, n_players)
        if y == 2020:
            pa = (pa * 0.37).astype(int) + 1
        woba = talent + rng.normal(0, 0.5, n_players) / np.sqrt(pa)
        if xwoba_signal:
            xwoba = talent + rng.normal(0, 0.15, n_players) / np.sqrt(pa)
        else:
            xwoba = 0.320 + rng.normal(0, 0.03, n_players)
        df = pd.DataFrame({
            "last_name, first_name": [f"P{i}" for i in range(n_players)], "player_id": np.arange(n_players),
            "year": y, "pa": pa, "player_age": y - born, "woba": woba, "xwoba": xwoba})
        for c in P.HIT.feats:
            if c not in df:
                df[c] = rng.normal(10, 2, n_players)
        df.to_csv(tmp / f"batter_{y}.csv", index=False)
        pd.DataFrame({"player_id": [-1], "year": [y], "pa": [1]}).to_csv(tmp / f"pitcher_{y}.csv", index=False)
    return P.load(P.HIT, tmp)


def h1(bt, base="marcel"):
    d = P.bootstrap(bt, lambda x: P.gain(x, base), B=300)
    return P.gain(bt, base), np.percentile(d, [2.5, 97.5])


def wins(g, ci):
    return g >= 0.02 and ci[0] > 0


def test_model_beats_marcel_when_xwoba_has_signal(tmp_path):
    bt = P.backtest(P.HIT, synth_league(tmp_path, True))
    assert wins(*h1(bt)) and wins(*h1(bt, "recal"))


def test_model_does_not_beat_marcel_when_xwoba_is_noise(tmp_path):
    bt = P.backtest(P.HIT, synth_league(tmp_path, False))
    # Synthetic talent has no aging curve, so raw Marcel's age step costs it a little here;
    # the property that matters is that noise adds nothing over the same model without Statcast.
    g, ci = h1(bt, "recal")
    assert not wins(g, ci) and abs(g) < 0.01


def test_recalibration_is_not_credited_to_statcast(tmp_path):
    """When Marcel's regression is wrong for the league, ridge fixes it with or without Statcast.
    The recalibrated-Marcel comparator must absorb that, so xwOBA noise earns no credit."""
    bt = P.backtest(P.HIT, synth_league(tmp_path, False, talent_sd=0.030))
    assert wins(*h1(bt))                 # beats raw Marcel only through recalibration
    assert not wins(*h1(bt, "recal"))    # but adds nothing over recalibrated Marcel


def test_marcel_regresses_and_weights():
    spec = P.Spec("batter", (5, 4, 3), 1200, 200, 100, ("woba",), False)
    df = pd.DataFrame({"player_id": [1, 1, 1], "year": [2023, 2024, 2025], "n": [600, 600, 600],
                       "c_woba": [0.0, 0.0, 0.060], "lg_woba": [0.31] * 3, "name": ["A"] * 3, "age": [27, 28, 29]})
    d = P.build(spec, df, 2026)
    # weighted: 5*600*0.060 / (12*600 + 1200) = 0.0214; age 30 in 2026 -> factor 0.997
    exp_m = 5 * 600 * 0.060 / (12 * 600 + 1200)
    assert d.m_woba.iloc[0] == pytest.approx(exp_m)
    assert d.marcel.iloc[0] == pytest.approx(exp_m * 0.997 + 0.31 * (0.997 - 1))


def test_age_factor_direction():
    assert P.age_factor([24], False)[0] > 1 and P.age_factor([34], False)[0] < 1
    assert P.age_factor([24], True)[0] < 1 and P.age_factor([34], True)[0] > 1


def test_ip_parse():
    assert P.ip_to_float("10.2") == pytest.approx(10 + 2 / 3)
