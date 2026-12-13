"""Load MuJoCo scenes used by NEXORA."""

from pathlib import Path

import mujoco

SCENES_DIR = Path(__file__).parent / "scenes"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
PANDA_XML = PROJECT_ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda" / "panda.xml"

# Panda base sits on the table top, 0.4 m behind the table centre (metres, world frame).
PANDA_BASE_POS = (-0.4, 0.0, 0.75)


def load_scene(name: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load a scene by file name (without .xml) and return (model, data)."""
    path = SCENES_DIR / f"{name}.xml"
    if not path.is_file():
        available = sorted(p.stem for p in SCENES_DIR.glob("*.xml"))
        raise FileNotFoundError(f"scene {name!r} not found. Available: {available}")
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    return model, data


def load_panda_table() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Table + red cube scene with a Franka Panda arm, starting in its 'home' pose."""
    if not PANDA_XML.is_file():
        raise FileNotFoundError(
            f"Panda model not found at {PANDA_XML}. Run: python scripts/download_assets.py"
        )
    world = mujoco.MjSpec.from_file(str(SCENES_DIR / "table_cube.xml"))
    panda = mujoco.MjSpec.from_file(str(PANDA_XML))
    # Tool centre point: midway between the fingertips, 10.34 cm below the hand body.
    panda.body("hand").add_site(name="gripper", pos=[0, 0, 0.1034])
    # Wrist camera on the hand, tilted to see the fingertips and the object being grasped.
    panda.body("hand").add_camera(
        name="wrist", pos=[0.1, 0, 0.02], quat=[0, 0.966, 0, 0.259], fovy=70
    )
    frame = world.worldbody.add_frame(pos=list(PANDA_BASE_POS))
    world.attach(panda, frame=frame, prefix="panda/")
    model = world.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("panda/home").id)
    return model, data
