"""Find objects in the camera image from a text description, using a pretrained model.

Usage:
    python scripts/detect_objects.py --seed 7
    python scripts/detect_objects.py --seed 7 --object "a red cube" --target "a green square"

Saves runs/detections_seed<seed>.png with boxes drawn, and prints how far each estimated
3D position is from the true position in the simulator.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from nexora.perception.detector import OpenVocabDetector
from nexora.perception.localize import locate_object
from nexora.sim.camera import Camera
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import TABLE_TOP_Z, PickPlaceTask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--object", default="a red cube")
    parser.add_argument("--target", default="a green square")
    args = parser.parse_args()

    model, data = load_panda_table()
    task = PickPlaceTask(model, data)
    task.reset(args.seed)
    camera = Camera(model, "front")
    rgb, depth = camera.render(data)

    print("Loading pretrained detector (first run downloads ~600 MB)...")
    detector = OpenVocabDetector()
    print(f"Running on: {detector.device}")
    start = time.time()
    found = detector.detect(rgb, [args.object, args.target])
    print(f"Detection took {time.time() - start:.1f} s")

    truth = {args.object: task.cube_position(), args.target: task.target_position()}
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    for query, colour in [(args.object, "yellow"), (args.target, "cyan")]:
        det = found[query]
        if det is None:
            print(f"'{query}': NOT FOUND")
            continue
        estimate = locate_object(
            camera, data, depth, det.box, TABLE_TOP_Z, flat=(query == args.target)
        )
        error_mm = 1000 * np.linalg.norm(estimate[:2] - truth[query][:2])
        print(
            f"'{query}': score {det.score:.2f}, position "
            f"({estimate[0]:.3f}, {estimate[1]:.3f}, {estimate[2]:.3f}) m, "
            f"error vs truth {error_mm:.1f} mm"
        )
        draw.rectangle(det.box, outline=colour, width=3)
        draw.text((det.box[0], det.box[1] - 12), f"{query} {det.score:.2f}", fill=colour)
    camera.close()

    out = Path("runs") / f"detections_seed{args.seed}.png"
    out.parent.mkdir(exist_ok=True)
    image.save(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
