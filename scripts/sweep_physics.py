"""How heavy or slippery can the cube get before the grasp fails?

Runs the scripted pick-and-place on the hard scenes while changing one physical property at a
time: the cube mass (friction kept at 1.0) and the cube friction (mass kept at 0.1 kg). The
scripted policy is used because it is fast and the vision policy performs exactly the same
grasp; perception does not change with mass or friction.

Writes runs/physics_sweep.json and, if matplotlib is installed, runs/physics_sweep.png.

Usage:
    python scripts/sweep_physics.py                 # 20 scenes per value (about 10 minutes)
    python scripts/sweep_physics.py --episodes 5    # quick check
"""

import argparse
import json
import math
import time
from pathlib import Path

from nexora.control.panda import PandaController
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import DEFAULT_CUBE_FRICTION, DEFAULT_CUBE_MASS, PickPlaceTask

MASSES_KG = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
FRICTIONS = (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def success_rate(model, data, episodes: int, mass: float, friction: float) -> dict:
    task = PickPlaceTask(model, data, "hard", cube_mass=mass, cube_friction=friction)
    successes = 0
    for seed in range(episodes):
        task.reset(seed)
        ctrl = PandaController(model, data)
        scripted_pick_place(ctrl, task.cube_position(), task.target_position(), task.cube_yaw())
        successes += task.is_success()
    return {
        "cube_mass_kg": mass,
        "cube_friction": friction,
        "episodes": episodes,
        "successes": successes,
        "success_rate": round(successes / episodes, 3),
        "success_rate_95ci": wilson_interval(successes, episodes),
    }


def plot(report: dict, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the plot")
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, key, label, rows in [
        (axes[0], "cube_mass_kg", "Cube mass (kg), friction 1.0", report["mass_sweep"]),
        (axes[1], "cube_friction", "Cube friction, mass 0.1 kg", report["friction_sweep"]),
    ]:
        x = [r[key] for r in rows]
        y = [100 * r["success_rate"] for r in rows]
        lo = [100 * (r["success_rate"] - r["success_rate_95ci"][0]) for r in rows]
        hi = [100 * (r["success_rate_95ci"][1] - r["success_rate"]) for r in rows]
        ax.errorbar(x, y, yerr=[lo, hi], marker="o", capsize=3, color="#2b6cb0")
        ax.set_xlabel(label)
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3)
    axes[1].invert_xaxis()  # left to right: easier to harder in both panels
    axes[0].set_ylabel("Success rate (%)")
    fig.suptitle(f"Scripted grasp vs. cube physics ({report['episodes_per_value']} scenes each)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Plot saved to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=20, help="scenes per value (seeds 0..n-1)")
    args = parser.parse_args()

    model, data = load_panda_table()
    start = time.time()
    report = {"episodes_per_value": args.episodes, "mass_sweep": [], "friction_sweep": []}
    for mass in MASSES_KG:
        row = success_rate(model, data, args.episodes, mass, DEFAULT_CUBE_FRICTION[0])
        report["mass_sweep"].append(row)
        print(f"mass {mass:5.2f} kg  friction 1.0  success {row['successes']}/{args.episodes}")
    for friction in FRICTIONS:
        row = success_rate(model, data, args.episodes, DEFAULT_CUBE_MASS, friction)
        report["friction_sweep"].append(row)
        print(f"mass  0.10 kg  friction {friction:.1f}  success {row['successes']}/{args.episodes}")
    report["wall_time_s"] = round(time.time() - start, 1)

    out = Path("runs")
    out.mkdir(exist_ok=True)
    (out / "physics_sweep.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report saved to {out / 'physics_sweep.json'}")
    plot(report, out / "physics_sweep.png")


if __name__ == "__main__":
    main()
