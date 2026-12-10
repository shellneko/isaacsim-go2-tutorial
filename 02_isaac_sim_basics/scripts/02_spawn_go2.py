"""Chapter 2 Tutorial 02: Spawn Unitree Go2 in Isaac Sim 6.1.

Loads the official Unitree Go2 USD asset, inspects its 12 joints and bodies,
applies default standing joint positions, and saves a rendered screenshot.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spawn Unitree Go2 in Isaac Sim 6.1")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument(
        "--save-image",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "images" / "go2_spawn_sim.png"),
        help="Output path for the rendered screenshot",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

    import numpy as np
    from PIL import Image
    from pxr import Sdf, UsdLux
    import omni.usd

    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.rotations import euler_angles_to_quat
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.core.utils.types import ArticulationAction
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from isaacsim.storage.native import get_assets_root_path

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 200.0, rendering_dt=1.0 / 50.0)
    world.scene.add_default_ground_plane()

    stage = omni.usd.get_context().get_stage()
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr(900.0)

    assets_root = get_assets_root_path()
    go2_usd_path = f"{assets_root}/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd"
    print(f"Loading Unitree Go2 USD from: {go2_usd_path}")
    add_reference_to_stage(usd_path=go2_usd_path, prim_path="/World/Go2")

    go2 = world.scene.add(
        SingleArticulation(
            prim_path="/World/Go2",
            name="unitree_go2",
            position=np.array([0.0, 0.0, 0.42]),
        )
    )

    eye = np.array([1.75, -1.45, 0.85])
    target = np.array([-0.05, 0.0, 0.25])
    set_camera_view(eye=eye, target=target, camera_prim_path="/OmniverseKit_Persp")

    direction = target - eye
    yaw = float(np.arctan2(direction[1], direction[0]))
    pitch = float(-np.arctan2(direction[2], float(np.hypot(direction[0], direction[1]))))
    render_cam = Camera(
        prim_path="/World/RenderCamera",
        position=eye,
        orientation=euler_angles_to_quat(np.array([0.0, pitch, yaw])),
        resolution=(1280, 720),
    )

    world.reset()
    render_cam.initialize()

    print(f"Go2 DOF count  : {go2.num_dof}")
    print(f"Go2 joint names: {go2.dof_names}")

    # Default standing pose matching Isaac Lab UNITREE_GO2_CFG
    default_pose_map = {
        "FL_hip_joint": 0.1,
        "RL_hip_joint": 0.1,
        "FR_hip_joint": -0.1,
        "RR_hip_joint": -0.1,
        "FL_thigh_joint": 0.8,
        "FR_thigh_joint": 0.8,
        "RL_thigh_joint": 1.0,
        "RR_thigh_joint": 1.0,
        "FL_calf_joint": -1.5,
        "FR_calf_joint": -1.5,
        "RL_calf_joint": -1.5,
        "RR_calf_joint": -1.5,
    }
    default_q = np.array([default_pose_map[name] for name in go2.dof_names], dtype=np.float32)

    go2.set_joint_positions(default_q)
    go2.get_articulation_controller().set_gains(
        kps=np.full(go2.num_dof, 25.0, dtype=np.float32),
        kds=np.full(go2.num_dof, 0.5, dtype=np.float32),
    )

    for step in range(200):
        go2.apply_action(ArticulationAction(joint_positions=default_q))
        world.step(render=(step % 4 == 0))

    pos, quat = go2.get_world_pose()
    print(f"Go2 settled root position: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")

    for _ in range(10):
        go2.apply_action(ArticulationAction(joint_positions=default_q))
        world.step(render=True)

    rgba = render_cam.get_rgba()
    if rgba is not None and rgba.size > 0:
        out_path = Path(args.save_image)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgba[..., :3].astype(np.uint8)).save(out_path)
        print(f"Saved screenshot to: {out_path}")
    else:
        print("WARNING: Camera returned empty frame.")

    simulation_app.close()


if __name__ == "__main__":
    main()
