"""Plot the RL learning curves stored in docs/results/rl/*_curve.json.

Each method gets one colour: thin lines for the individual training seeds, a thick line for
their mean. Usage:
    python scripts/plot_rl_curves.py        # writes docs/images/rl_curves.png
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STYLE = {  # validated categorical slots 1 and 2 (blue, orange)
    "demo_sac": ("#257de0", "demo-guided SAC"),
    "sac": ("#f47230", "SAC from scratch"),
}
TEXT, MUTED = "#191919", "#666666"


def main() -> None:
    runs = defaultdict(list)
    for path in sorted((ROOT / "docs" / "results" / "rl").glob("*_curve.json")):
        data = json.loads(path.read_text())
        steps = [p["steps"] for p in data["curve"]]
        rate = [100 * p["successes"] / p["episodes"] for p in data["curve"]]
        runs[data["method"]].append((steps, rate))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for method, curves in runs.items():
        colour, label = STYLE[method]
        steps = np.array(curves[0][0]) / 1000
        for _, rate in curves:
            ax.plot(steps, rate, color=colour, linewidth=1, alpha=0.35)
        mean = np.mean([rate for _, rate in curves], axis=0)
        seeds = f"mean of {len(curves)} seeds" if len(curves) > 1 else "1 seed"
        ax.plot(
            steps,
            mean,
            color=colour,
            linewidth=2.5,
            marker="o",
            markersize=5,
            label=f"{label} ({seeds})",
        )
        ax.annotate(
            f"{label}\n{mean[-1]:.0f}%",
            (steps[-1], mean[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=TEXT,
            fontsize=9,
        )

    ax.set_xlabel(
        "Training steps (thousands); 0 = before RL (demo-guided: imitation only)", color=MUTED
    )
    ax.set_ylabel("Success on validation scenes (%)", color=MUTED)
    ax.set_ylim(-4, 104)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.12)  # room for the end labels
    ax.grid(alpha=0.25, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.42, 0.33), fontsize=9)
    ax.set_title(
        "Pick-and-place: thin lines are single seeds, thick lines their mean",
        color=TEXT,
        fontsize=11,
    )
    fig.tight_layout()
    out = ROOT / "docs" / "images" / "rl_curves.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
