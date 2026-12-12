"""Open a NEXORA scene in the MuJoCo viewer.

Usage:
    python scripts/view_scene.py               # default: panda_table
    python scripts/view_scene.py table_cube
"""

import sys

import mujoco.viewer

from nexora.sim.scenes import load_panda_table, load_scene


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "panda_table"
    model, data = load_panda_table() if name == "panda_table" else load_scene(name)
    print(f"Opening scene '{name}'. Close the window to exit.")
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
