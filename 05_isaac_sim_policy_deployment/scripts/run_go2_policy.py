"""Chapter 5: Deploy the Isaac Lab-trained Go2 policy into standalone Isaac Sim 6.1.

Uses Isaac Sim 6.1's official RobotPolicyRunner / PolicySpec / PolicyArtifact API
with World(backend="torch", device="cuda") and SimulationManager's POST_PHYSICS_STEP
callback (200 Hz physics / 50 Hz policy), matching LocomotionPolicySample.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy trained Go2 RL policy in Isaac Sim 6.1")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "models"),
        help="Bundle directory containing policy.pt, policy.onnx, env.yaml, and IO_descriptors.yaml",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "images"),
        help="Output directory for rendered screenshots and tracking plot",
    )
    return parser.parse_args()


def to_numpy(arr) -> "np.ndarray":
    import numpy as np

    if hasattr(arr, "numpy"):
        return np.asarray(arr.numpy(), dtype=np.float32)
    return np.asarray(arr, dtype=np.float32)


def main() -> None:
    args = parse_args()
    models_dir = Path(args.models_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_pt = models_dir / "policy.pt"
    model_sha256 = hashlib.sha256(policy_pt.read_bytes()).hexdigest()

    simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    from pxr import Sdf, UsdLux, UsdPhysics, UsdShade
    import omni.usd

    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.api import World
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents
    from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_rot_matrix
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.robot.policy.examples import PolicyArtifact, PolicySpec, RobotPolicyRunner
    from isaacsim.sensors.camera import Camera
    from isaacsim.storage.native import get_assets_root_path

    physics_dt = 0.005  # 200 Hz physics
    decimation = 4      # 50 Hz policy rate

    SimulationManager.set_backend("torch")
    SimulationManager.set_physics_sim_device("cuda")
    world = World(
        stage_units_in_meters=1.0,
        physics_dt=physics_dt,
        rendering_dt=physics_dt * decimation,
        backend="torch",
        device="cuda",
    )

    assets_root = get_assets_root_path()
    stage_utils.add_reference_to_stage(
        usd_path=f"{assets_root}/Isaac/Environments/Grid/default_environment.usd",
        path="/World/ground",
    )

    # Apply ground physics material matching training friction (1.0 / 1.0)
    stage = omni.usd.get_context().get_stage()
    mat = UsdShade.Material.Define(stage, "/World/ground/Looks/PhysicsMaterial")
    phys_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys_mat.CreateStaticFrictionAttr().Set(1.0)
    phys_mat.CreateDynamicFrictionAttr().Set(1.0)
    phys_mat.CreateRestitutionAttr().Set(0.0)
    ground_geom = stage.GetPrimAtPath("/World/ground/GroundPlane/CollisionPlane")
    if ground_geom.IsValid():
        UsdShade.MaterialBindingAPI.Apply(ground_geom).Bind(mat)

    dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
    dome.CreateIntensityAttr(850.0)

    artifact = PolicyArtifact.from_bundle(
        str(models_dir),
        backend="torchscript",
        model_sha256=model_sha256,
    )
    spec = PolicySpec(
        name="go2_flat_custom",
        engines={"physx": artifact},
        usd_path=f"{assets_root}/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd",
        default_spawn_orientation=(1.0, 0.0, 0.0, 0.0),
    )

    runner = RobotPolicyRunner(
        spec=spec,
        prim_path="/World/Go2",
        position=[0.0, 0.0, 0.50],
        training_engine="physx",
    )
    runner.spawn()
    print(
        f"Spawned Go2 with RobotPolicyRunner (physics_dt={runner.physics_dt}, "
        f"decimation={runner.decimation}, engine={runner.engine})"
    )

    cam = Camera(
        prim_path="/World/ChaseCamera",
        position=np.array([1.8, -1.6, 0.9]),
        orientation=euler_angles_to_quat(np.array([0.0, 0.3, 2.3])),
        resolution=(1280, 720),
    )

    # Multi-phase command schedule: (duration_s, [vx, vy, wz], label)
    schedule = [
        (1.5, np.array([0.0, 0.0, 0.0], dtype=np.float32), "Stand"),
        (3.5, np.array([0.55, 0.0, 0.0], dtype=np.float32), "Walk Forward"),
        (3.5, np.array([0.35, 0.0, 0.65], dtype=np.float32), "Walk + Turn Left"),
        (3.5, np.array([0.35, 0.0, -0.65], dtype=np.float32), "Walk + Turn Right"),
        (2.0, np.array([0.0, 0.0, 0.0], dtype=np.float32), "Stop"),
    ]
    total_time = sum(d for d, _, _ in schedule)
    max_accel = np.array([1.5, 1.2, 2.0], dtype=np.float32)

    def get_command(t_sec: float) -> np.ndarray:
        acc = 0.0
        for dur, cmd, _ in schedule:
            if t_sec < acc + dur:
                return cmd
            acc += dur
        return schedule[-1][1]

    def read_pose_and_body_vel():
        pos_arr, quat_arr = runner.articulation.get_world_poses()
        lin_arr, ang_arr = runner.articulation.get_velocities()
        pos = to_numpy(pos_arr).reshape(-1)
        quat = to_numpy(quat_arr).reshape(-1)  # wxyz
        lin_w = to_numpy(lin_arr).reshape(-1)
        ang_w = to_numpy(ang_arr).reshape(-1)
        rot_bw = quat_to_rot_matrix(quat).T
        return pos, rot_bw @ lin_w, rot_bw @ ang_w

    def aim_camera_at_robot(offset: np.ndarray) -> None:
        pos, _, _ = read_pose_and_body_vel()
        eye = pos + offset
        target = pos + np.array([0.0, 0.0, 0.10], dtype=np.float32)
        d = target - eye
        yaw = float(np.arctan2(d[1], d[0]))
        pitch = float(-np.arctan2(d[2], float(np.hypot(d[0], d[1]))))
        cam.set_world_pose(position=eye, orientation=euler_angles_to_quat(np.array([0.0, pitch, yaw])))
        set_camera_view(eye=eye, target=target, camera_prim_path="/OmniverseKit_Persp")

    state = {"ready": False, "t": 0.0, "ticks": 0, "cmd": np.zeros(3, dtype=np.float32)}
    hist_t, hist_vx_cmd, hist_vx, hist_wz_cmd, hist_wz, hist_z = [], [], [], [], [], []

    def on_physics_step(step_size: float, context: object) -> None:
        del context
        if runner.articulation is None:
            return
        if not runner.articulation.is_physics_tensor_entity_valid():
            state["ready"] = False
        target_cmd = get_command(state["t"])
        dv = np.clip(target_cmd - state["cmd"], -max_accel * step_size, max_accel * step_size)
        state["cmd"] = state["cmd"] + dv
        cmd = state["cmd"]
        if state["ready"]:
            runner.step(step_size, cmd.tolist())
        else:
            runner.restart_from_default_state(cmd.tolist())
            state["ready"] = True

        if state["ticks"] % runner.decimation == 0:
            pos, lin_b, ang_b = read_pose_and_body_vel()
            hist_t.append(state["t"])
            hist_vx_cmd.append(float(cmd[0]))
            hist_vx.append(float(lin_b[0]))
            hist_wz_cmd.append(float(cmd[2]))
            hist_wz.append(float(ang_b[2]))
            hist_z.append(float(pos[2]))
        state["t"] += step_size
        state["ticks"] += 1

    cb_id = SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)
    world.reset()
    cam.initialize()

    saved_walk_img = False
    saved_turn_img = False
    try:
        while simulation_app.is_running() and state["t"] < total_time:
            if not saved_walk_img and state["t"] >= 3.8:
                aim_camera_at_robot(np.array([1.5, -1.4, 0.75], dtype=np.float32))
                for _ in range(3):
                    world.step(render=True)
                rgba = cam.get_rgba()
                if rgba is not None and rgba.size > 0:
                    Image.fromarray(rgba[..., :3].astype(np.uint8)).save(out_dir / "go2_policy_walk.png")
                    saved_walk_img = True
                    print("Saved go2_policy_walk.png")
            elif not saved_turn_img and state["t"] >= 7.8:
                aim_camera_at_robot(np.array([1.6, -1.4, 0.80], dtype=np.float32))
                for _ in range(3):
                    world.step(render=True)
                rgba = cam.get_rgba()
                if rgba is not None and rgba.size > 0:
                    Image.fromarray(rgba[..., :3].astype(np.uint8)).save(out_dir / "go2_policy_turn.png")
                    saved_turn_img = True
                    print("Saved go2_policy_turn.png")
            else:
                world.step(render=False)
    finally:
        SimulationManager.deregister_callback(cb_id)

    min_z = min(hist_z)
    final_pos, _, _ = read_pose_and_body_vel()
    print(f"Final Go2 position: [{final_pos[0]:.3f}, {final_pos[1]:.3f}, {final_pos[2]:.3f}]")
    print(f"Minimum base height z during run: {min_z:.3f} m")
    assert min_z > 0.22, f"Go2 fell or sagged too low! min_z={min_z:.3f}"

    # Plot commanded vs actual velocity tracking
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, dpi=150)

    axes[0].plot(hist_t, hist_vx_cmd, "k--", linewidth=1.8, label="Commanded vx")
    axes[0].plot(hist_t, hist_vx, color="#1f77b4", linewidth=1.5, label="Actual vx")
    axes[0].set_ylabel("Linear Vel X (m/s)")
    axes[0].set_title("Standalone Isaac Sim 6.1 Policy Deployment (RobotPolicyRunner): Velocity Tracking", fontweight="bold")
    axes[0].legend(loc="upper right")

    axes[1].plot(hist_t, hist_wz_cmd, "k--", linewidth=1.8, label="Commanded wz")
    axes[1].plot(hist_t, hist_wz, color="#d62728", linewidth=1.5, label="Actual wz")
    axes[1].set_ylabel("Angular Vel Z (rad/s)")
    axes[1].legend(loc="upper right")

    axes[2].plot(hist_t, hist_z, color="#2ca02c", linewidth=1.6, label="Base Height z")
    axes[2].axhline(0.22, color="r", linestyle=":", linewidth=1.2, label="Fall threshold (0.22 m)")
    axes[2].set_ylabel("Base Height (m)")
    axes[2].set_xlabel("Simulation Time (s)")
    axes[2].set_ylim(0.15, 0.55)
    axes[2].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "velocity_tracking.png", dpi=150)
    plt.close(fig)
    print(f"Saved velocity_tracking.png to {out_dir / 'velocity_tracking.png'}")

    runner.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
