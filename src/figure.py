"""README figure in EP colors. Every value is written on the chart; color is never the only cue."""
import json

import matplotlib.pyplot as plt

import projections as P

NAVY, GOLD, GRAY, OFF, INK, LIGHT = "#0B1B33", "#B8862A", "#8A8F98", "#F5F3EC", "#1E2530", "#C9CED8"


def main():
    r = json.loads((P.ROOT / "output" / "results.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=170, gridspec_kw={"width_ratios": [1.1, 1]})
    fig.patch.set_facecolor(OFF)

    ax = axes[0]
    methods = [("marcel", "Marcel", GRAY), ("recal", "Marcel, recalibrated", OFF), ("model", "Marcel + Statcast", NAVY)]
    for i, (tag, lab) in enumerate((("hitters", "Hitters\n(wOBA)"), ("pitchers", "Pitchers\n(wOBA allowed)"))):
        rm = r[tag]["rmse_woba_points"]
        for j, (k, name, col) in enumerate(methods):
            y = i + (j - 1) * 0.24
            ax.plot([27, rm[k]], [y, y], color=LIGHT, lw=1.2, zorder=1)
            ax.scatter([rm[k]], [y], s=90, color=col, edgecolor=NAVY, linewidth=0.8, zorder=3)
            ax.text(rm[k] + 0.18, y, f"{rm[k]:.1f}  {name}", va="center", fontsize=8.6, color=INK)
        g = r[tag]["vs_recal"]
        ax.text(27.05, i + 0.4, f"Statcast adds {g['gain']*100:.1f}% vs recalibrated "
                f"(95% CI {g['ci95'][0]*100:.1f}–{g['ci95'][1]*100:.1f}%)", fontsize=8.4, color=GOLD, fontweight="bold")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Hitters\n(wOBA)", "Pitchers\n(wOBA allowed)"])
    ax.set_ylim(1.62, -0.45)
    ax.set_xlim(27, 36.5)
    ax.set_xlabel("Next-season error, wOBA points (RMSE, 2021–2026, out of sample). Lower is better.", color=INK)
    ax.set_title("Projection error by method", loc="left", fontsize=11, color=INK)

    ax = axes[1]
    rows = [("hitters", "Hitters"), ("pitchers", "Pitchers")]
    for i, (tag, lab) in enumerate(rows):
        for j, (k, name, col) in enumerate((("H4_vs_marcel", "vs Marcel", NAVY), ("H4_vs_recal", "vs recalibrated", GOLD))):
            h = r[tag][k]
            y = i + (j - 0.5) * 0.32
            ax.barh(y, h["share"] * 100, height=0.28, color=col, edgecolor=OFF)
            ax.text(h["share"] * 100 + 1, y, f"{h['share']*100:.0f}% {name}  ({h['model_closer']}/{h['n']})",
                    va="center", fontsize=8.6, color=INK)
    ax.axvline(50, color=INK, lw=1, ls=(0, (3, 3)))
    ax.text(50.8, 1.55, "coin flip", fontsize=8.5, color=INK)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([lab for _, lab in rows])
    ax.set_ylim(1.7, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of cases where Statcast was closer to the real result", color=INK)
    ax.set_title("When the two disagree most (top 10%), who was right?", loc="left", fontsize=11, color=INK)

    for ax in axes:
        ax.set_facecolor(OFF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK)
    fig.suptitle("Adding Statcast to Marcel lowers next-season error, and wins most of the big disagreements",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.01, "Baseball Savant, regular season 2015–2026. Six test seasons, each predicted only from earlier data.  ·  Emerson Performance",
             fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0.035, 1, 0.93))
    (P.ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(P.ROOT / "figures" / "projection_error.png", facecolor=OFF)


if __name__ == "__main__":
    main()
