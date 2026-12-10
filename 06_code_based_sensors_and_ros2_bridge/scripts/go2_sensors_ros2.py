"""Chapter 6: Code-mounted RGB-D camera + 360 RTX LiDAR on Unitree Go2 with ROS 2 Jazzy bridge.

This script:
1. Builds a 14 m x 10 m walled indoor arena with a dividing wall (2.8 m doorway) and colored obstacles.
2. Spawns Unitree Go2 using Isaac Sim 6.1's RobotPolicyRunner and our trained upright/turning policy.
3. Attaches an RGB-D Camera and a 360-degree RTX LiDAR purely via Python code (NO GUI) as child
   prims under `/World/Go2/base`, complete with non-colliding USD visual housings.
4. Bridges sensors, odometry, TF/TF_static, simulation /clock, and /cmd_vel over ROS 2 Jazzy DDS.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
import traceback
from pathlib import Path

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Go2 with code-mounted RGB-D + RTX LiDAR over ROS 2 Jazzy")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim headless")
    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[2] / "05_isaac_sim_policy_deployment" / "models"),
        help="Path to exported policy bundle (policy.pt, env.yaml, IO_descriptors.yaml)",
    )
    parser.add_argument("--spawn-x", type=float, default=-3.5, help="Initial Go2 X position [m]")
    parser.add_argument("--spawn-y", type=float, default=-2.0, help="Initial Go2 Y position [m]")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional max sim duration [s] (0 = run until closed)")
    parser.add_argument("--capture-dir", type=str, default=None, help="Save Chapter 6 sensor diagnostic images here")
    parser.add_argument("--snapshot-path", type=str, default=None, help="Optional bird's-eye arena snapshot path")
    parser.add_argument("--snapshot-time", type=float, default=12.0, help="Sim time [s] to capture arena snapshot")
    parser.add_argument(
        "--rtf",
        type=float,
        default=1.0,
        help="Real-time pacing factor (1.0 = 1x wall-clock time for ROS 2/Nav2, 0.0 = unthrottled)",
    )
    return parser.parse_args()


def to_numpy(arr, dtype=None) -> "np.ndarray":
    import numpy as np

    target_dtype = np.float32 if dtype is None else dtype
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        return np.asarray(arr.numpy(), dtype=target_dtype)
    return np.asarray(arr, dtype=target_dtype)


def add_visual_box(stage, prim_path: str, translation: tuple[float, float, float], scale: tuple[float, float, float], rgb: tuple[float, float, float]) -> None:
    from pxr import Gf, UsdGeom

    cube = UsdGeom.Cube.Define(stage, prim_path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    xf = UsdGeom.XformCommonAPI(cube.GetPrim())
    xf.SetTranslate(Gf.Vec3d(*translation))
    xf.SetScale(Gf.Vec3f(*scale))


def add_visual_cylinder(stage, prim_path: str, translation: tuple[float, float, float], radius: float, height: float, rgb: tuple[float, float, float]) -> None:
    from pxr import Gf, UsdGeom

    cyl = UsdGeom.Cylinder.Define(stage, prim_path)
    cyl.CreateAxisAttr("Z")
    cyl.CreateRadiusAttr(radius)
    cyl.CreateHeightAttr(height)
    cyl.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    xf = UsdGeom.XformCommonAPI(cyl.GetPrim())
    xf.SetTranslate(Gf.Vec3d(*translation))


def build_arena(FixedCuboid, np_mod) -> None:
    """Create a 14 m x 10 m walled room divided by a wall with a 2.8 m central doorway."""
    wall_color = np_mod.array([0.70, 0.72, 0.76], dtype=float)
    wall_h = 1.40
    wall_t = 0.30

    blocks = [
        # Perimeter walls
        ("/World/Arena/WallNorth", (0.0, 5.0, wall_h * 0.5), (14.3, wall_t, wall_h), wall_color),
        ("/World/Arena/WallSouth", (0.0, -5.0, wall_h * 0.5), (14.3, wall_t, wall_h), wall_color),
        ("/World/Arena/WallEast", (7.0, 0.0, wall_h * 0.5), (wall_t, 10.0, wall_h), wall_color),
        ("/World/Arena/WallWest", (-7.0, 0.0, wall_h * 0.5), (wall_t, 10.0, wall_h), wall_color),
        # Interior dividing wall at x = 0.0 leaving y in [-1.4, +1.4] open (2.8 m doorway)
        ("/World/Arena/DividerSouth", (0.0, -3.20, wall_h * 0.5), (wall_t, 3.60, wall_h), wall_color),
        ("/World/Arena/DividerNorth", (0.0, 3.20, wall_h * 0.5), (wall_t, 3.60, wall_h), wall_color),
        # Colored obstacle boxes/pillars for SLAM features & camera depth perception
        ("/World/Arena/ObstacleOrange", (-2.6, 2.2, 0.45), (0.85, 0.85, 0.90), np_mod.array([0.90, 0.42, 0.12])),
        ("/World/Arena/ObstacleTeal", (-4.8, 0.8, 0.40), (0.90, 0.70, 0.80), np_mod.array([0.12, 0.65, 0.65])),
        ("/World/Arena/ObstacleBlue", (2.2, -1.9, 0.45), (0.85, 0.85, 0.90), np_mod.array([0.18, 0.45, 0.88])),
        ("/World/Arena/ObstacleGreen", (4.8, -0.6, 0.45), (0.80, 1.00, 0.90), np_mod.array([0.22, 0.70, 0.30])),
    ]
    for path, pos, scale, color in blocks:
        FixedCuboid(
            prim_path=path,
            position=np_mod.array(pos, dtype=float),
            scale=np_mod.array(scale, dtype=float),
            color=color,
        )


def make_ros_stamp(sim_time_s: float):
    from builtin_interfaces.msg import Time

    sec = int(math.floor(sim_time_s))
    nanosec = int(round((sim_time_s - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    msg = Time()
    msg.sec = sec
    msg.nanosec = nanosec
    return msg


def main() -> None:
    args = parse_args()
    models_dir = Path(args.models_dir)
    model_sha256 = hashlib.sha256((models_dir / "policy.pt").read_bytes()).hexdigest()

    simulation_app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

    import omni.kit.app
    ext_mgr = omni.kit.app.get_app().get_extension_manager()
    ext_mgr.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    import omni.usd
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents
    from isaacsim.core.utils.rotations import euler_angles_to_quat, quat_to_rot_matrix
    from isaacsim.robot.policy.examples import PolicyArtifact, PolicySpec, RobotPolicyRunner
    from isaacsim.sensors.camera import Camera
    from isaacsim.sensors.experimental.rtx import (
        Lidar,
        LidarSensor,
        parse_generic_model_output_data,
    )
    from isaacsim.sensors.experimental.rtx.generic_model_output import CoordsType
    from isaacsim.storage.native import get_assets_root_path

    import rclpy
    from geometry_msgs.msg import Quaternion, TransformStamped, Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CameraInfo, Image as RosImage, LaserScan, PointCloud2, PointField
    from tf2_msgs.msg import TFMessage

    physics_dt = 0.005  # 200 Hz physics
    decimation = 4      # 50 Hz RL policy + render loop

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

    # Apply training ground friction (1.0 / 1.0)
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
    dome.CreateIntensityAttr(950.0)

    build_arena(FixedCuboid, np)

    # Spawn Unitree Go2 with trained upright/turning RL policy
    artifact = PolicyArtifact.from_bundle(str(models_dir), backend="torchscript", model_sha256=model_sha256)
    spec = PolicySpec(
        name="go2_nav_policy",
        engines={"physx": artifact},
        usd_path=f"{assets_root}/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd",
        default_spawn_orientation=(1.0, 0.0, 0.0, 0.0),
    )
    runner = RobotPolicyRunner(
        spec=spec,
        prim_path="/World/Go2",
        position=[args.spawn_x, args.spawn_y, 0.50],
        training_engine="physx",
    )
    runner.spawn()

    # -------------------------------------------------------------------------
    # Code-based Sensor Mounting on /World/Go2/base (NO GUI)
    # -------------------------------------------------------------------------
    # 1) RGB-D Camera visual bracket + Camera prim
    cam_offset = (0.32, 0.0, 0.06)
    add_visual_box(stage, "/World/Go2/base/camera_housing", (0.31, 0.0, 0.06), (0.035, 0.095, 0.030), (0.12, 0.12, 0.14))
    rgbd_cam = Camera(
        prim_path="/World/Go2/base/rgbd_camera",
        translation=np.array(cam_offset, dtype=float),
        orientation=euler_angles_to_quat(np.array([0.0, 0.0, 0.0])),
        resolution=(640, 480),
    )
    rgbd_cam.set_focal_length(1.8)

    # 2) 360-deg RTX LiDAR visual pedestal + OmniLidar prim + LidarSensor wrapper
    lidar_offset = (0.08, 0.0, 0.18)
    add_visual_cylinder(stage, "/World/Go2/base/lidar_housing", (0.08, 0.0, 0.095), radius=0.050, height=0.065, rgb=(0.10, 0.10, 0.12))
    rtx_lidar = Lidar.create(
        path="/World/Go2/base/rtx_lidar",
        config="Example_Rotary_2D",
        tick_rate=10.0,
        translations=[list(lidar_offset)],
    )
    lidar_sensor = LidarSensor(rtx_lidar, annotators=["generic-model-output"])

    # Observer cameras strictly for tutorial documentation screenshots
    obs_cam = None
    arena_cam = None
    if args.capture_dir is not None or args.snapshot_path is not None:
        obs_cam = Camera(
            prim_path="/World/ObserverCamera",
            position=np.array([args.spawn_x + 1.35, args.spawn_y - 1.15, 0.72]),
            orientation=euler_angles_to_quat(np.array([0.0, 0.25, 2.40])),
            resolution=(1280, 720),
        )
        arena_cam = Camera(
            prim_path="/World/ArenaOverviewCamera",
            position=np.array([0.0, -11.5, 11.5]),
            orientation=euler_angles_to_quat(np.array([0.0, 0.78, 1.5708])),
            resolution=(1280, 720),
        )
        arena_cam.set_focal_length(1.8)

    # -------------------------------------------------------------------------
    # ROS 2 Jazzy Bridge Node
    # -------------------------------------------------------------------------
    rclpy.init()

    class Go2RosBridgeNode(Node):
        def __init__(self) -> None:
            super().__init__("go2_isaac_sim_bridge")
            reliable_qos = QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST,
            )
            static_tf_qos = QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
                history=HistoryPolicy.KEEP_LAST,
            )
            self.clock_pub = self.create_publisher(Clock, "/clock", reliable_qos)
            self.tf_pub = self.create_publisher(TFMessage, "/tf", reliable_qos)
            self.tf_static_pub = self.create_publisher(TFMessage, "/tf_static", static_tf_qos)
            self.odom_pub = self.create_publisher(Odometry, "/odom", reliable_qos)
            self.scan_pub = self.create_publisher(LaserScan, "/scan", reliable_qos)
            self.pc_pub = self.create_publisher(PointCloud2, "/lidar/points", reliable_qos)
            self.rgb_pub = self.create_publisher(RosImage, "/camera/rgb/image_raw", reliable_qos)
            self.depth_pub = self.create_publisher(RosImage, "/camera/depth/image_rect_raw", reliable_qos)
            self.cam_info_pub = self.create_publisher(CameraInfo, "/camera/camera_info", reliable_qos)

            self.cmd_vel = [0.0, 0.0, 0.0]
            self.last_cmd_wall_t = 0.0
            self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
            self.publish_static_transforms(0.0)

        def _on_cmd_vel(self, msg: Twist) -> None:
            import time

            vx = max(-0.30, min(0.60, float(msg.linear.x)))
            vy = max(-0.25, min(0.25, float(msg.linear.y)))
            wz = max(-0.70, min(0.70, float(msg.angular.z)))
            self.cmd_vel = [vx, vy, wz]
            self.last_cmd_wall_t = time.monotonic()

        def active_command(self) -> list[float]:
            import time

            if (time.monotonic() - self.last_cmd_wall_t) > 0.5:
                return [0.0, 0.0, 0.0]
            return self.cmd_vel

        def publish_static_transforms(self, sim_time_s: float) -> None:
            stamp = make_ros_stamp(sim_time_s)
            transforms = []
            for child, trans, rot_xyzw in [
                ("lidar_link", lidar_offset, (0.0, 0.0, 0.0, 1.0)),
                ("camera_link", cam_offset, (0.0, 0.0, 0.0, 1.0)),
            ]:
                t = TransformStamped()
                t.header.stamp = stamp
                t.header.frame_id = "base_link"
                t.child_frame_id = child
                t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = trans
                t.transform.rotation = Quaternion(x=rot_xyzw[0], y=rot_xyzw[1], z=rot_xyzw[2], w=rot_xyzw[3])
                transforms.append(t)

            # Standard ROS camera_link -> camera_optical_frame (+Z fwd, +X right, +Y down)
            t_opt = TransformStamped()
            t_opt.header.stamp = stamp
            t_opt.header.frame_id = "camera_link"
            t_opt.child_frame_id = "camera_optical_frame"
            t_opt.transform.rotation = Quaternion(x=-0.5, y=0.5, z=-0.5, w=0.5)
            transforms.append(t_opt)
            self.tf_static_pub.publish(TFMessage(transforms=transforms))

    ros_node = Go2RosBridgeNode()

    state = {
        "ready": False,
        "t": 0.0,
        "ticks": 0,
        "capture_done": False,
        "snap_done": False,
        "cmd": np.zeros(3, dtype=np.float32),
    }
    max_accel = np.array([1.5, 1.2, 2.0], dtype=np.float32)
    latest_lidar_xy = [None]
    latest_rgbd = [None, None]

    def on_physics_step(step_size: float, context: object) -> None:
        del context
        if runner.articulation is None:
            return
        if not runner.articulation.is_physics_tensor_entity_valid():
            state["ready"] = False
        target_cmd = np.asarray(ros_node.active_command(), dtype=np.float32)
        state["cmd"] = state["cmd"] + np.clip(target_cmd - state["cmd"], -max_accel * step_size, max_accel * step_size)
        cmd = state["cmd"].tolist()
        if state["ready"]:
            runner.step(step_size, cmd)
        else:
            runner.restart_from_default_state(cmd)
            state["ready"] = True

        state["t"] += step_size
        state["ticks"] += 1

        # Publish /clock, /tf, and /odom at policy rate (50 Hz)
        if state["ticks"] % decimation == 0 and rclpy.ok():
            stamp = make_ros_stamp(state["t"])
            ros_node.clock_pub.publish(Clock(clock=stamp))

            pos_arr, quat_arr = runner.articulation.get_world_poses()
            lin_arr, ang_arr = runner.articulation.get_velocities()
            pos = to_numpy(pos_arr).reshape(-1)
            quat = to_numpy(quat_arr).reshape(-1)  # wxyz
            lin_w = to_numpy(lin_arr).reshape(-1)
            ang_w = to_numpy(ang_arr).reshape(-1)
            rot_bw = quat_to_rot_matrix(quat).T
            lin_b = rot_bw @ lin_w
            ang_b = rot_bw @ ang_w

            tf_odom = TransformStamped()
            tf_odom.header.stamp = stamp
            tf_odom.header.frame_id = "odom"
            tf_odom.child_frame_id = "base_link"
            tf_odom.transform.translation.x = float(pos[0])
            tf_odom.transform.translation.y = float(pos[1])
            tf_odom.transform.translation.z = float(pos[2])
            tf_odom.transform.rotation = Quaternion(
                x=float(quat[1]), y=float(quat[2]), z=float(quat[3]), w=float(quat[0])
            )
            ros_node.tf_pub.publish(TFMessage(transforms=[tf_odom]))

            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = "odom"
            odom.child_frame_id = "base_link"
            odom.pose.pose.position.x = float(pos[0])
            odom.pose.pose.position.y = float(pos[1])
            odom.pose.pose.position.z = float(pos[2])
            odom.pose.pose.orientation = tf_odom.transform.rotation
            odom.twist.twist.linear.x = float(lin_b[0])
            odom.twist.twist.linear.y = float(lin_b[1])
            odom.twist.twist.linear.z = float(lin_b[2])
            odom.twist.twist.angular.x = float(ang_b[0])
            odom.twist.twist.angular.y = float(ang_b[1])
            odom.twist.twist.angular.z = float(ang_b[2])
            ros_node.odom_pub.publish(odom)

    def publish_lidar_and_camera(sim_time_s: float) -> None:
        stamp = make_ros_stamp(sim_time_s)

        # --- RTX LiDAR ---
        gmo_raw, _ = lidar_sensor.get_data("generic-model-output")
        if gmo_raw is not None and len(gmo_raw) > 28:
            gmo = parse_generic_model_output_data(gmo_raw)
            if gmo.numElements > 0:
                if gmo.elementsCoordsType == CoordsType.SPHERICAL:
                    az = np.radians(np.asarray(gmo.x, dtype=np.float32))
                    el = np.radians(np.asarray(gmo.y, dtype=np.float32))
                    rng = np.asarray(gmo.z, dtype=np.float32)
                    x_l = rng * np.cos(el) * np.cos(az)
                    y_l = rng * np.cos(el) * np.sin(az)
                    z_l = rng * np.sin(el)
                else:
                    x_l = np.asarray(gmo.x, dtype=np.float32)
                    y_l = np.asarray(gmo.y, dtype=np.float32)
                    z_l = np.asarray(gmo.z, dtype=np.float32)
                    rng = np.sqrt(x_l * x_l + y_l * y_l + z_l * z_l)
                    az = np.arctan2(y_l, x_l)

                intens = np.asarray(gmo.scalar, dtype=np.float32) if gmo.scalar is not None and len(gmo.scalar) == len(x_l) else np.ones_like(x_l)
                valid = np.isfinite(rng) & (rng >= 0.35) & (rng <= 25.0)
                if np.any(valid):
                    xv, yv, zv, iv, azv, rv = x_l[valid], y_l[valid], z_l[valid], intens[valid], az[valid], rng[valid]
                    latest_lidar_xy[0] = (xv.copy(), yv.copy())

                    # 360-bin LaserScan in lidar_link
                    n_bins = 360
                    ranges = np.full(n_bins, np.inf, dtype=np.float32)
                    horiz = np.abs(zv) <= 0.35
                    if np.any(horiz):
                        az_h = np.mod(azv[horiz] + math.pi, 2.0 * math.pi) - math.pi
                        idx = np.clip(np.floor((az_h + math.pi) / (2.0 * math.pi / n_bins)).astype(np.int32), 0, n_bins - 1)
                        np.minimum.at(ranges, idx, rv[horiz])

                    scan = LaserScan()
                    scan.header.stamp = stamp
                    scan.header.frame_id = "lidar_link"
                    scan.angle_min = -math.pi
                    scan.angle_max = math.pi - (2.0 * math.pi / n_bins)
                    scan.angle_increment = 2.0 * math.pi / n_bins
                    scan.time_increment = 0.0
                    scan.scan_time = 0.1
                    scan.range_min = 0.25
                    scan.range_max = 25.0
                    scan.ranges = ranges.tolist()
                    ros_node.scan_pub.publish(scan)

                    # PointCloud2
                    pts = np.stack([xv, yv, zv, iv], axis=1).astype(np.float32)
                    pc = PointCloud2()
                    pc.header.stamp = stamp
                    pc.header.frame_id = "lidar_link"
                    pc.height = 1
                    pc.width = int(pts.shape[0])
                    pc.fields = [
                        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
                    ]
                    pc.is_bigendian = False
                    pc.point_step = 16
                    pc.row_step = 16 * pc.width
                    pc.is_dense = True
                    pc.data = pts.tobytes()
                    ros_node.pc_pub.publish(pc)

        # --- RGB-D Camera ---
        rgba = rgbd_cam.get_rgba()
        frame = rgbd_cam.get_current_frame()
        depth = frame.get("distance_to_image_plane") if isinstance(frame, dict) else None
        if rgba is not None and (rgba.numel() if hasattr(rgba, "numel") else rgba.size) > 0:
            rgb_np = to_numpy(rgba)
            rgb = np.ascontiguousarray(np.clip(rgb_np[..., :3], 0, 255).astype(np.uint8))
            latest_rgbd[0] = rgb.copy()
            h, w, _ = rgb.shape
            img_msg = RosImage()
            img_msg.header.stamp = stamp
            img_msg.header.frame_id = "camera_optical_frame"
            img_msg.height = h
            img_msg.width = w
            img_msg.encoding = "rgb8"
            img_msg.is_bigendian = 0
            img_msg.step = w * 3
            img_msg.data = rgb.tobytes()
            ros_node.rgb_pub.publish(img_msg)

            k_mat = to_numpy(rgbd_cam.get_intrinsics_matrix(), dtype=np.float64)
            ci = CameraInfo()
            ci.header = img_msg.header
            ci.width = w
            ci.height = h
            ci.distortion_model = "plumb_bob"
            ci.d = [0.0, 0.0, 0.0, 0.0, 0.0]
            ci.k = k_mat.reshape(-1).tolist()
            ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            ci.p = [
                float(k_mat[0, 0]), 0.0, float(k_mat[0, 2]), 0.0,
                0.0, float(k_mat[1, 1]), float(k_mat[1, 2]), 0.0,
                0.0, 0.0, 1.0, 0.0,
            ]
            ros_node.cam_info_pub.publish(ci)

        if depth is not None and (depth.numel() if hasattr(depth, "numel") else depth.size) > 0:
            depth_f32 = np.ascontiguousarray(to_numpy(depth, dtype=np.float32))
            latest_rgbd[1] = depth_f32.copy()
            h, w = depth_f32.shape
            d_msg = RosImage()
            d_msg.header.stamp = stamp
            d_msg.header.frame_id = "camera_optical_frame"
            d_msg.height = h
            d_msg.width = w
            d_msg.encoding = "32FC1"
            d_msg.is_bigendian = 0
            d_msg.step = w * 4
            d_msg.data = depth_f32.tobytes()
            ros_node.depth_pub.publish(d_msg)

    cb_id = SimulationManager.register_callback(on_physics_step, IsaacEvents.POST_PHYSICS_STEP)
    world.reset()
    rgbd_cam.initialize()
    rgbd_cam.add_distance_to_image_plane_to_frame()
    if obs_cam is not None:
        obs_cam.initialize()
    if arena_cam is not None:
        arena_cam.initialize()

    print(
        f"Go2 ROS 2 Jazzy bridge running (spawn=({args.spawn_x}, {args.spawn_y}), "
        f"rtf={args.rtf}, domain={rclpy.utilities.get_default_context()})",
        flush=True,
    )

    step_idx = 0
    render_dt = physics_dt * decimation
    try:
        while simulation_app.is_running() and rclpy.ok():
            if args.duration > 0.0 and state["t"] >= args.duration:
                break
            wall_start = time.monotonic()
            world.step(render=True)
            rclpy.spin_once(ros_node, timeout_sec=0.0)
            step_idx += 1

            # Publish sensors at ~10 Hz (every 5th 50 Hz render frame)
            if step_idx % 5 == 0:
                publish_lidar_and_camera(state["t"])
                if step_idx % 50 == 0:
                    ros_node.publish_static_transforms(state["t"])

            # Save Chapter 6 diagnostic plots once sensors have valid data
            if (
                args.capture_dir is not None
                and not state["capture_done"]
                and state["t"] >= 2.5
                and latest_lidar_xy[0] is not None
                and latest_rgbd[0] is not None
                and latest_rgbd[1] is not None
            ):
                cap_dir = Path(args.capture_dir)
                cap_dir.mkdir(parents=True, exist_ok=True)
                rgba_obs = obs_cam.get_rgba() if obs_cam is not None else None
                if rgba_obs is not None and (rgba_obs.numel() if hasattr(rgba_obs, "numel") else rgba_obs.size) > 0:
                    obs_np = np.clip(to_numpy(rgba_obs)[..., :3], 0, 255).astype(np.uint8)
                    Image.fromarray(obs_np).save(cap_dir / "go2_mounted_sensors_sim.png")

                # Side-by-side RGB + colorized depth
                rgb_img, depth_img = latest_rgbd
                fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
                axes[0].imshow(rgb_img)
                axes[0].set_title("Go2 Front RGB Camera (/camera/rgb/image_raw)", fontweight="bold")
                axes[0].axis("off")
                depth_clip = np.clip(np.nan_to_num(depth_img, nan=12.0, posinf=12.0), 0.2, 10.0)
                im = axes[1].imshow(depth_clip, cmap="turbo", vmin=0.2, vmax=10.0)
                axes[1].set_title("Depth Image (/camera/depth/image_rect_raw) [m]", fontweight="bold")
                axes[1].axis("off")
                fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="Depth [m]")
                fig.tight_layout()
                fig.savefig(cap_dir / "rgbd_capture.png", dpi=150)
                plt.close(fig)

                # Polar / XY plot of 360 RTX LiDAR scan
                lx, ly = latest_lidar_xy[0]
                fig2, ax2 = plt.subplots(figsize=(7.5, 6.8), dpi=150)
                ax2.scatter(lx, ly, s=6, c=np.hypot(lx, ly), cmap="viridis", label="RTX LiDAR Hits (lidar_link)")
                ax2.scatter([0.0], [0.0], s=90, c="red", marker="^", label="Go2 LiDAR Origin (0, 0)")
                ax2.set_title("Code-Mounted 360° RTX LiDAR Scan in Arena (/scan)", fontweight="bold")
                ax2.set_xlabel("X in lidar_link [m] (Forward)")
                ax2.set_ylabel("Y in lidar_link [m] (Left)")
                ax2.set_aspect("equal")
                ax2.grid(True, alpha=0.3)
                ax2.legend(loc="upper right")
                fig2.tight_layout()
                fig2.savefig(cap_dir / "lidar_scan_plot.png", dpi=150)
                plt.close(fig2)

                print(f"Saved Chapter 6 sensor captures to {cap_dir} (lidar points={len(lx)})", flush=True)
                state["capture_done"] = True

            # Optional mid-navigation overview snapshot for Chapter 7
            if (
                args.snapshot_path is not None
                and not state["snap_done"]
                and state["t"] >= args.snapshot_time
                and arena_cam is not None
            ):
                rgba_ar = arena_cam.get_rgba()
                if rgba_ar is not None and (rgba_ar.numel() if hasattr(rgba_ar, "numel") else rgba_ar.size) > 0:
                    ar_np = np.clip(to_numpy(rgba_ar)[..., :3], 0, 255).astype(np.uint8)
                    snap_p = Path(args.snapshot_path)
                    snap_p.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(ar_np).save(snap_p)
                    print(f"Saved arena overview snapshot to {snap_p} at t={state['t']:.2f}s", flush=True)
                    state["snap_done"] = True

            if args.rtf > 0.0:
                target_wall = render_dt / args.rtf
                elapsed = time.monotonic() - wall_start
                if elapsed < target_wall:
                    time.sleep(target_wall - elapsed)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        SimulationManager.deregister_callback(cb_id)
        ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        simulation_app.close()


if __name__ == "__main__":
    main()
