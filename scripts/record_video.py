"""Record a narrated MP4 of the vision pipeline solving one scene (for the README).

Usage:
    python scripts/record_video.py
    python scripts/record_video.py --seed 1 --difficulty hard --out docs/videos/nexora_demo.mp4

The video shows the instruction, what the robot's camera sees with the detector's boxes, and the
pick-and-place, all rendered off-screen (no viewer window). Needs ffmpeg on the PATH and the
vision extras (pip install -e ".[vision]"); the first run downloads OWLv2 (~600 MB).
"""

import argparse
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nexora.control.panda import PandaController
from nexora.perception.detector import OpenVocabDetector
from nexora.policies.vision import vision_pick_place
from nexora.sim.camera import Camera
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import CUBE_HALF_SIZE, DIFFICULTIES, TABLE_TOP_Z, PickPlaceTask

WIDTH, HEIGHT = 1280, 720
FPS = 30
TARGET_QUERY = "a green square"
INSET_W = 400  # width of the camera picture-in-picture
BOX_COLOURS = {"object": (255, 214, 10), "target": (60, 230, 120)}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ["DejaVuSans-Bold.ttf", "arialbd.ttf"] if bold else ["DejaVuSans.ttf", "arial.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def draw_boxes(rgb: np.ndarray, boxes: dict[str, tuple[str, tuple]], scale: float) -> Image.Image:
    """Camera image with the detector's boxes and labels drawn on it."""
    img = Image.fromarray(rgb).convert("RGB")
    if scale != 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    f = font(max(12, round(18 * scale)), bold=True)
    for kind, (label, box) in boxes.items():
        x0, y0, x1, y1 = (v * scale for v in box)
        colour = BOX_COLOURS[kind]
        d.rectangle([x0, y0, x1, y1], outline=colour, width=max(2, round(3 * scale)))
        tw = d.textlength(label, font=f)
        th = f.size + 6
        ty = y0 - th if y0 - th > 0 else y1
        d.rectangle([x0, ty, x0 + tw + 10, ty + th], fill=colour)
        d.text((x0 + 5, ty + 2), label, fill=(20, 20, 20), font=f)
    return img


def caption(img: Image.Image, text: str, sub: str = "") -> None:
    """Dark bar along the bottom with one or two lines of text."""
    d = ImageDraw.Draw(img, "RGBA")
    bar_h = 92 if sub else 64
    d.rectangle([0, HEIGHT - bar_h, WIDTH, HEIGHT], fill=(15, 18, 24, 215))
    d.text((32, HEIGHT - bar_h + 14), text, fill=(255, 255, 255), font=font(30, bold=True))
    if sub:
        d.text((32, HEIGHT - bar_h + 54), sub, fill=(190, 198, 210), font=font(22))


def card(title: str, lines: list[str]) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), (15, 18, 24))
    d = ImageDraw.Draw(img)
    d.text((96, 230), title, fill=(255, 255, 255), font=font(56, bold=True))
    for i, line in enumerate(lines):
        d.text((96, 320 + i * 46), line, fill=(190, 198, 210), font=font(30))
    return img


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="hard")
    parser.add_argument("--out", default="runs/nexora_demo.mp4")
    parser.add_argument("--speed", type=float, default=1.5, help="playback speed-up")
    parser.add_argument(
        "--compare-gif",
        default="docs/images/smolvla_wrong_cube.gif",
        help="clip of the fine-tuned SmolVLA, shown for comparison (skipped if missing)",
    )
    args = parser.parse_args()

    model, data = load_panda_table()
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, WIDTH)
    model.vis.global_.offheight = max(model.vis.global_.offheight, HEIGHT)
    task = PickPlaceTask(model, data, difficulty=args.difficulty)
    setup = task.reset(args.seed)
    instruction = f'"{setup.instruction}"'
    object_query = f"a {setup.object_colour} cube"
    print(f"Instruction: {setup.instruction}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE,
    )  # fmt: skip

    def emit(img: Image.Image, seconds: float = 1 / FPS) -> None:
        raw = img.convert("RGB").tobytes()
        for _ in range(max(1, round(seconds * FPS))):
            ffmpeg.stdin.write(raw)

    # 1. Title card.
    emit(
        card(
            "NEXORA",
            [
                "Robot pick-and-place in simulation (MuJoCo, Franka Panda)",
                "Pretrained OWLv2 detector + depth + inverse kinematics, no training",
                f"Instruction: {instruction}",
            ],
        ),
        3.0,
    )

    # 2. What the robot's camera sees, and what the detector finds in it.
    camera = Camera(model, "front")
    detector = OpenVocabDetector()
    rgb, _ = camera.render(data)
    found = detector.detect(rgb, [object_query, TARGET_QUERY])
    boxes = {}
    for kind, query in [("object", object_query), ("target", TARGET_QUERY)]:
        hit = found[query]
        if hit is not None:
            boxes[kind] = (f"{query} {hit.score:.2f}", hit.box)
    scale = 1.2
    view_cam = draw_boxes(rgb, {}, scale)
    view_det = draw_boxes(rgb, boxes, scale)
    look = "The robot's only input: one camera image (plus depth) and the text"
    find = f'OWLv2 finds "{object_query}" and "{TARGET_QUERY}" from text alone'
    for img, text, sub, secs in [
        (view_cam, "1. Look", look, 2.5),
        (view_det, "2. Find", find, 3.5),
    ]:
        frame = Image.new("RGB", (WIDTH, HEIGHT), (15, 18, 24))
        frame.paste(img, ((WIDTH - img.width) // 2, 24))
        caption(frame, text, sub)
        emit(frame, secs)

    # 3. The pick-and-place, from a slowly orbiting view, with the camera's detections inset.
    inset = draw_boxes(rgb, boxes, INSET_W / rgb.shape[1])
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    view = mujoco.MjvCamera()
    view.lookat[:] = [0.0, 0.0, 0.9]
    view.distance = 1.9
    view.elevation = -24
    steps_per_frame = max(1, round(args.speed / (FPS * model.opt.timestep)))
    state = {"n": 0, "frame": 0}

    def on_step() -> None:
        state["n"] += 1
        if state["n"] % steps_per_frame:
            return
        state["frame"] += 1
        view.azimuth = 88 + 0.06 * state["frame"]
        renderer.update_scene(data, camera=view)
        frame = Image.fromarray(renderer.render())
        frame.paste(inset, (WIDTH - INSET_W - 20, 20))
        border = [WIDTH - INSET_W - 20, 20, WIDTH - 20, 20 + inset.height]
        ImageDraw.Draw(frame).rectangle(border, outline=(255, 255, 255), width=2)
        sub = f"Depth gives 3D position and rotation; IK moves the arm   ({args.speed:g}x speed)"
        caption(frame, "3. Locate and act", sub)
        emit(frame)

    ctrl = PandaController(model, data, on_step=on_step)
    result = vision_pick_place(
        ctrl, data, camera, detector, object_query, TARGET_QUERY,
        table_z=TABLE_TOP_Z, grasp_depth=CUBE_HALF_SIZE,
    )  # fmt: skip
    success = bool(result.executed and task.is_success())
    error_mm = task.placement_error() * 1000

    # 4. Hold the last view, then the result card.
    renderer.update_scene(data, camera=view)
    last = Image.fromarray(renderer.render())
    verdict = "Success" if success else "Failed"
    caption(last, f"{verdict}: placed {error_mm:.1f} mm from the target centre", "")
    emit(last, 2.0)
    # 5. For comparison: the end-to-end model on the same kind of scene (recorded on Kaggle).
    gif_path = Path(args.compare_gif)
    if gif_path.exists():
        gif = Image.open(gif_path)
        side = 560
        for i in range(gif.n_frames):
            gif.seek(i)
            frame = Image.new("RGB", (WIDTH, HEIGHT), (15, 18, 24))
            clip = gif.convert("RGB").resize((side, side), Image.LANCZOS)
            frame.paste(clip, (96, 40))
            d = ImageDraw.Draw(frame)
            d.text((700, 150), "End-to-end model", fill=(255, 255, 255), font=font(36, bold=True))
            for j, line in enumerate(
                [
                    "SmolVLA (450M), fine-tuned on",
                    "100 demonstrations",
                    "",
                    "Asked for the yellow cube,",
                    "it moves the red one.",
                    "0% on 50 held-out scenes",
                ]
            ):
                d.text((700, 210 + j * 40), line, fill=(190, 198, 210), font=font(28))
            sub = "It learned the motion, not which cube the words name"
            caption(frame, "For comparison: SmolVLA", sub)
            emit(frame, gif.info.get("duration", 250) / 1000)

    emit(
        card(
            "Results on 50 held-out scenes",
            [
                "Vision pipeline, no training: 100% (93-100, 95% CI)",
                "SmolVLA, fine-tuned end-to-end: 0% (0-7)",
                "Demo-guided RL, one cube, exact positions: 87% (80-91)",
                "",
                "github.com/Apoo3va/nexora",
            ],
        ),
        3.5,
    )
    renderer.close()
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB), episode {verdict.lower()}")


if __name__ == "__main__":
    main()
