"""Chapter 2 Tutorial 01: Hello World in Isaac Sim 6.1.

Creates a World with a ground plane, lighting, a falling DynamicCuboid,
and a camera that renders a PNG screenshot in headless or GUI mode.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isaac Sim 6.1 Hello World tutorial")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument(
        "--save-image",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "images" / "hello_world_sim.png"),
        help="Output path for the rendered screenshot",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

    import numpy as np
    from PIL import Image
    from pxr import Gf, Sdf, UsdLux
    import omni.usd

    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, VisualSphere
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / 60.0)
    world.scene.add_default_ground_plane()

    # Add a DomeLight and DistantLight so shadows and colors look crisp
    stage = omni.usd.get_context().get_stage()
    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr(800.0)

    # Spawn a falling cyan cube and a static orange reference sphere
    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/FancyCube",
            name="fancy_cube",
            position=np.array([0.0, 0.0, 1.8]),
            scale=np.array([0.5, 0.5, 0.5]),
            color=np.array([0.1, 0.65, 0.95]),
        )
    )
    world.scene.add(
        VisualSphere(
            prim_path="/World/MarkerSphere",
            name="marker_sphere",
            position=np.array([0.85, 0.0, 0.25]),
            radius=0.25,
            color=np.array([0.95, 0.45, 0.1]),
        )
    )

    # Set viewport view & attach a Camera prim for deterministic PNG capture
    eye = np.array([3.3, -2.9, 1.85])
    target = np.array([0.35, 0.0, 0.25])
    set_camera_view(eye=eye, target=target, camera_prim_path="/OmniverseKit_Persp")

    # Compute camera orientation (Isaac Camera looks along +X in USD camera wrapper? Wait: set via LookAt)
    from isaacsim.core.utils.rotations import euler_angles_to_quat

    direction = target - eye
    yaw = float(np.arctan2(direction[1], direction[0]))
    horiz = float(np.hypot(direction[0], direction[1]))
    pitch = float(-np.arctan2(direction[2], horiz))
    quat_wxyz = euler_angles_to_quat(np.array([0.0, pitch, yaw]))

    render_cam = Camera(
        prim_path="/World/RenderCamera",
        position=eye,
        orientation=quat_wxyz,
        frequency=30,
        resolution=(1280, 720),
    )

    world.reset()
    render_cam.initialize()

    for step in range(90):
        world.step(render=True)
        if step % 20 == 0:
            pos, _ = cube.get_world_pose()
            print(f"[step {step:03d}] cube position = [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")

    # Let renderer settle for a few frames before capture
    for _ in range(10):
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
