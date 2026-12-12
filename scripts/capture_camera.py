"""Save what the robot's camera sees (colour and depth) as PNG images.

Usage:
    python scripts/capture_camera.py            # seed 0
    python scripts/capture_camera.py --seed 7

Writes runs/camera_seed<seed>_rgb.png and runs/camera_seed<seed>_depth.png
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from nexora.sim.camera import Camera
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import PickPlaceTask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, data = load_panda_table()
    PickPlaceTask(model, data).reset(args.seed)
    camera = Camera(model, "front")
    rgb, depth = camera.render(data)
    camera.close()

    out = Path("runs")
    out.mkdir(exist_ok=True)
    rgb_path = out / f"camera_seed{args.seed}_rgb.png"
    depth_path = out / f"camera_seed{args.seed}_depth.png"
    Image.fromarray(rgb).save(rgb_path)
    near, far = np.percentile(depth, [1, 99])
    depth_vis = (255 * (1 - np.clip((depth - near) / (far - near), 0, 1))).astype(np.uint8)
    Image.fromarray(depth_vis).save(depth_path)
    print(f"Saved {rgb_path} and {depth_path} (depth range {near:.2f}-{far:.2f} m)")


if __name__ == "__main__":
    main()
