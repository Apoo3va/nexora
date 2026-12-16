"""Ablation: how much do checks and retries help when skills are chained?

Runs the two-step stacking task (see nexora/tasks/stack.py) with the skills in nexora/skills.py
under three strategies and increasing perception noise:
- checked_retry: look again before every step, check every step, retry a failed move twice
- checked: look again and check, but give up at the first failed check
- plan_once: look once at the start and run the whole plan without checking

Noise is a random horizontal error (standard deviation in cm) added to every position the
robot sees, drawn fresh at each look, imitating an imperfect detector.

Writes runs/stack_ablation.json and, if matplotlib is installed, runs/stack_ablation.png.

Usage:
    python scripts/evaluate_stack.py                  # 50 scenes per setting (about 8 minutes)
    python scripts/evaluate_stack.py --episodes 5     # quick check
"""

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np

from nexora import __version__
from nexora.control.panda import PandaController
from nexora.core.log import setup_logging
from nexora.core.stats import wilson_interval
from nexora.sim.scenes import load_panda_table
from nexora.skills import STRATEGIES, Perception, Skills, stack
from nexora.tasks.stack import StackTask

NOISE_CM = (0.0, 0.5, 1.0, 1.5, 2.0)
log = logging.getLogger("evaluate_stack")


def run_setting(task: StackTask, strategy: str, noise_cm: float, episodes: int) -> dict:
    successes, thought_ok_but_failed = 0, 0
    failures = Counter()
    for seed in range(episodes):
        setup = task.reset(seed)
        rng = np.random.default_rng([seed, 2])  # same noise draws for every strategy
        skills = Skills(
            PandaController(task.model, task.data), Perception(task.data, noise_cm / 100, rng)
        )
        result = stack(skills, setup.base_colour, setup.top_colour, strategy)
        success = task.is_success()
        successes += success
        if not success:
            if result.ok:
                thought_ok_but_failed += strategy != "plan_once"
                failures["unnoticed" if strategy != "plan_once" else "not checked"] += 1
            else:
                failures[result.reason] += 1
    return {
        "strategy": strategy,
        "noise_cm": noise_cm,
        "episodes": episodes,
        "successes": successes,
        "success_rate": round(successes / episodes, 3),
        "success_rate_95ci": wilson_interval(successes, episodes),
        "reported_success_but_failed": thought_ok_but_failed,
        "failures": dict(sorted(failures.items())),
    }


def plot(report: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the plot")
        return
    style = {
        "checked_retry": ("#2b6cb0", "-", "look again, check, retry"),
        "checked": ("#38a169", "-.", "look again, check, no retry"),
        "plan_once": ("#c05621", "--", "plan once, no checks"),
    }
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for strategy in STRATEGIES:
        rows = [r for r in report["results"] if r["strategy"] == strategy]
        x = [r["noise_cm"] for r in rows]
        y = [100 * r["success_rate"] for r in rows]
        lo = [100 * (r["success_rate"] - r["success_rate_95ci"][0]) for r in rows]
        hi = [100 * (r["success_rate_95ci"][1] - r["success_rate"]) for r in rows]
        colour, line, label = style[strategy]
        ax.errorbar(
            x, y, yerr=[lo, hi], marker="o", capsize=3, color=colour, linestyle=line, label=label
        )
    ax.set_xlabel("Perception noise (cm, standard deviation per axis)")
    ax.set_ylabel("Stacking success (%)")
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(
        f"Two-cube stacking with chained skills ({report['episodes_per_setting']} scenes each)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Plot saved to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--episodes", type=int, default=50, help="scenes per setting (seeds 0..n-1)"
    )
    args = parser.parse_args()
    setup_logging()

    model, data = load_panda_table()
    task = StackTask(model, data)
    start = time.time()
    report = {
        "nexora_version": __version__,
        "episodes_per_setting": args.episodes,
        "noise_cm": list(NOISE_CM),
        "results": [],
    }
    for strategy in STRATEGIES:
        for noise in NOISE_CM:
            row = run_setting(task, strategy, noise, args.episodes)
            report["results"].append(row)
            log.info(
                "%-13s noise %.1f cm  success %d/%d  failures %s",
                strategy,
                noise,
                row["successes"],
                args.episodes,
                row["failures"],
            )
    report["wall_time_s"] = round(time.time() - start, 1)

    out = Path("runs")
    out.mkdir(exist_ok=True)
    (out / "stack_ablation.json").write_text(json.dumps(report, indent=2) + "\n")
    log.info("Report saved to %s", out / "stack_ablation.json")
    plot(report, out / "stack_ablation.png")


if __name__ == "__main__":
    main()
