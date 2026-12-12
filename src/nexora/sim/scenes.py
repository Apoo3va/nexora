"""Load MuJoCo scenes shipped with NEXORA."""

from pathlib import Path

import mujoco

SCENES_DIR = Path(__file__).parent / "scenes"


def load_scene(name: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a scene by file name (without .xml) and return (model, data)."""
    path = SCENES_DIR / f"{name}.xml"
    if not path.is_file():
        available = sorted(p.stem for p in SCENES_DIR.glob("*.xml"))
        raise FileNotFoundError(f"scene {name!r} not found. Available: {available}")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    return model, data
