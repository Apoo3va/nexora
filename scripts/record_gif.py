"""Record the scripted pick-and-place as an animated GIF (for the README).

Usage:
    python scripts/record_gif.py --seed 7
    python scripts/record_gif.py --seed 7 --out docs/images/pick_place.gif
    python scripts/record_gif.py --seed 1 --difficulty hard --out docs/images/pick_place_hard.gif
    python scripts/record_gif.py --task stack --seed 0 --speed 2 --out docs/images/stack.gif

Renders off-screen, so no viewer window opens.
"""

import argparse
from pathlib import Path

import mujoco
from PIL import Image

from nexora.control.panda import PandaController
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import load_panda_table
from nexora.skills import Perception, Skills, stack
from nexora.tasks.pick_place import DIFFICULTIES, PickPlaceTask
from nexora.tasks.stack import StackTask

WIDTH, HEIGHT = 480, 360
FPS = 12


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="runs/pick_place.gif")
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="easy")
    parser.add_argument(
        "--task", choices=["pick_place", "stack"], default="pick_place", help="stack: two cubes"
    )
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed-up, e.g. 2")
    args = parser.parse_args()

    model, data = load_panda_table()
    if args.task == "stack":
        task = StackTask(model, data)
    else:
        task = PickPlaceTask(model, data, difficulty=args.difficulty)
    setup = task.reset(args.seed)
    print(f"Instruction: {setup.instruction}")

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    view = mujoco.MjvCamera()
    view.lookat[:] = [0.0, 0.0, 0.85]
    view.distance = 1.6
    view.azimuth = 100
    view.elevation = -28

    steps_per_frame = round(args.speed / (FPS * model.opt.timestep))
    frames: list[Image.Image] = []
    counter = {"n": 0}

    def capture() -> None:
        counter["n"] += 1
        if counter["n"] % steps_per_frame == 0:
            renderer.update_scene(data, camera=view)
            frames.append(Image.fromarray(renderer.render()))

    ctrl = PandaController(model, data, on_step=capture)
    if args.task == "stack":
        stack(Skills(ctrl, Perception(data)), setup.base_colour, setup.top_colour)
    else:
        scripted_pick_place(ctrl, task.cube_position(), task.target_position(), task.cube_yaw())
    renderer.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / FPS),
        loop=0,
        optimize=False,
    )
    result = "success" if task.is_success() else "failed"
    size_mb = out.stat().st_size / 1e6
    print(f"Saved {out}: {len(frames)} frames, {size_mb:.1f} MB, episode {result}")


if __name__ == "__main__":
    main()
