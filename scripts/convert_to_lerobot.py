"""Convert recorded NEXORA demonstrations (.npz + .json) into a LeRobot dataset.

Run this where LeRobot is installed (for example Google Colab), not in the main NEXORA env:
    pip install "lerobot[smolvla,dataset,training]"
    python scripts/convert_to_lerobot.py --demos runs/demos --out lerobot_data/nexora_pick_place

The dataset is written locally; nothing is uploaded.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
STATE_NAMES = JOINT_NAMES + ["gripper_opening"]
ACTION_NAMES = [f"{j}_target" for j in JOINT_NAMES] + ["gripper_closed"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos", default="runs/demos")
    parser.add_argument("--out", default="lerobot_data/nexora_pick_place")
    parser.add_argument("--repo-id", default="local/nexora_pick_place")
    args = parser.parse_args()

    episodes = sorted(Path(args.demos).glob("episode_*.npz"))
    if not episodes:
        raise SystemExit(f"No episodes found in {args.demos}")
    first = np.load(episodes[0])
    meta = json.loads(episodes[0].with_suffix(".json").read_text())
    size = first["front"].shape[1]

    image = {"dtype": "image", "shape": (size, size, 3), "names": ["height", "width", "channels"]}
    features = {
        "observation.images.front": image,
        "observation.images.wrist": image,
        "observation.state": {"dtype": "float32", "shape": (8,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (8,), "names": ACTION_NAMES},
    }
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=meta["fps"],
        features=features,
        root=args.out,
        robot_type="franka_panda_sim",
        use_videos=False,
    )

    for i, path in enumerate(episodes):
        ep = np.load(path)
        task = json.loads(path.with_suffix(".json").read_text())["instruction"]
        for t in range(len(ep["state"])):
            dataset.add_frame(
                {
                    "observation.images.front": ep["front"][t],
                    "observation.images.wrist": ep["wrist"][t],
                    "observation.state": ep["state"][t],
                    "action": ep["action"][t],
                    "task": task,
                }
            )
        dataset.save_episode()
        print(f"converted {i + 1}/{len(episodes)}: {path.name} ({len(ep['state'])} frames) {task}")

    dataset.finalize()
    n_eps, n_frames = dataset.num_episodes, dataset.num_frames
    print(f"\nDataset written to {args.out}: {n_eps} episodes, {n_frames} frames")


if __name__ == "__main__":
    main()
