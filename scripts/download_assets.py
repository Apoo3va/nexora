"""Download third-party robot models into third_party/ (not committed to Git).

Downloads only the Franka Panda folder from MuJoCo Menagerie (Apache-2.0),
pinned to a fixed commit so everyone gets identical files.

Usage:
    python scripts/download_assets.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"
COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
FOLDERS = ["franka_emika_panda"]

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "third_party" / "mujoco_menagerie"


def git(*args: str) -> None:
    subprocess.run(["git", *args], cwd=DEST, check=True)


def main() -> int:
    if shutil.which("git") is None:
        print("ERROR: git is not installed or not on PATH.")
        return 1
    if (DEST / FOLDERS[0] / "panda.xml").is_file():
        print(f"Already downloaded: {DEST}")
        return 0
    DEST.mkdir(parents=True, exist_ok=True)
    git("init", "-q")
    git("remote", "add", "origin", REPO_URL)
    git("sparse-checkout", "set", *FOLDERS)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("checkout", "-q", "FETCH_HEAD")
    print(f"Downloaded {FOLDERS} at commit {COMMIT[:7]} to {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
