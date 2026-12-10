"""Chapter 7: Send a Nav2 NavigateToPose goal and plot the SLAM map + executed trajectory."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_ros import Buffer, TransformListener


class NavGoalRunner(Node):
    """Waits for SLAM + Nav2 readiness, dispatches a NavigateToPose goal, and logs results."""

    def __init__(self) -> None:
        super().__init__(
            "go2_nav_goal_runner",
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.action_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        map_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )
        self.latest_map: OccupancyGrid | None = None
        self.latest_plan: list[tuple[float, float]] = []
        self.initial_plan: list[tuple[float, float]] = []
        self.odom_traj: list[tuple[float, float]] = []
        self.last_distance: float | None = None

        self.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos)
        self.create_subscription(NavPath, "/plan", self._on_plan, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 20)

    def _on_map(self, msg: OccupancyGrid) -> None:
        self.latest_map = msg

    def _on_plan(self, msg: NavPath) -> None:
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        if pts:
            self.latest_plan = pts
            if not self.initial_plan:
                self.initial_plan = list(pts)

    def _on_odom(self, msg: Odometry) -> None:
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        if not self.odom_traj or math.hypot(x - self.odom_traj[-1][0], y - self.odom_traj[-1][1]) > 0.04:
            self.odom_traj.append((x, y))

    def wait_until_ready(self, timeout_s: float = 90.0) -> bool:
        start = time.monotonic()
        last_log = 0.0
        while rclpy.ok() and (time.monotonic() - start) < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.2)
            has_server = self.action_client.server_is_ready()
            has_map = self.latest_map is not None
            has_tf = False
            try:
                self.tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())
                has_tf = True
            except Exception:
                pass
            if has_server and has_map and has_tf:
                self.get_logger().info("SLAM /map, TF map->base_link, and Nav2 action server are all ready.")
                return True
            if time.monotonic() - last_log > 3.0:
                self.get_logger().info(
                    f"Waiting for readiness: server={has_server}, map={has_map}, tf_map_base={has_tf}"
                )
                last_log = time.monotonic()
        return False

    def send_and_wait(self, goal_x: float, goal_y: float, goal_yaw: float, timeout_s: float = 120.0) -> int:
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = "map"
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(goal_x)
        goal_msg.pose.pose.position.y = float(goal_y)
        goal_msg.pose.pose.orientation.z = math.sin(goal_yaw * 0.5)
        goal_msg.pose.pose.orientation.w = math.cos(goal_yaw * 0.5)

        self.get_logger().info(f"Sending NavigateToPose goal: ({goal_x:.2f}, {goal_y:.2f}, yaw={goal_yaw:.2f})")
        send_future = self.action_client.send_goal_async(goal_msg, feedback_callback=self._on_feedback)

        start = time.monotonic()
        while rclpy.ok() and not send_future.done():
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.monotonic() - start > 15.0:
                self.get_logger().error("Timed out waiting for goal acceptance.")
                return GoalStatus.STATUS_ABORTED

        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Goal was rejected by bt_navigator.")
            return GoalStatus.STATUS_ABORTED

        self.get_logger().info("Goal accepted! Navigating...")
        result_future = goal_handle.get_result_async()
        last_print = time.monotonic()
        while rclpy.ok() and not result_future.done():
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.monotonic() - start > timeout_s:
                self.get_logger().error("Navigation timed out before reaching goal.")
                return GoalStatus.STATUS_ABORTED
            if time.monotonic() - last_print > 3.0 and self.odom_traj:
                px, py = self.odom_traj[-1]
                dist_str = f"{self.last_distance:.2f} m" if self.last_distance is not None else "n/a"
                self.get_logger().info(f"Progress: pos=({px:.2f}, {py:.2f}), distance_remaining={dist_str}")
                last_print = time.monotonic()

        result = result_future.result()
        return int(result.status)

    def _on_feedback(self, feedback_msg) -> None:
        self.last_distance = float(feedback_msg.feedback.distance_remaining)

    def save_plot(self, out_path: Path, goal_x: float, goal_y: float) -> None:
        if self.latest_map is None:
            return
        info = self.latest_map.info
        w, h, res = info.width, info.height, info.resolution
        ox, oy = info.origin.position.x, info.origin.position.y
        grid = np.asarray(self.latest_map.data, dtype=np.int16).reshape((h, w))

        # Render OccupancyGrid: unknown=-1 (gray 0.78), free=0 (white 1.0), occupied>=50 (black 0.1)
        img = np.full((h, w), 0.78, dtype=np.float32)
        img[grid == 0] = 1.0
        img[grid >= 50] = 0.10

        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(10, 7.2), dpi=150)
        extent = [ox, ox + w * res, oy, oy + h * res]
        ax.imshow(img, origin="lower", cmap="gray", vmin=0.0, vmax=1.0, extent=extent)

        plan_to_draw = self.initial_plan if len(self.initial_plan) > 2 else self.latest_plan
        if plan_to_draw:
            px, py = zip(*plan_to_draw)
            ax.plot(px, py, "--", color="#1f77b4", linewidth=2.2, label="Nav2 Global Plan (/plan)")

        if self.odom_traj:
            tx, ty = zip(*self.odom_traj)
            ax.plot(tx, ty, "-", color="#d62728", linewidth=2.5, label="Executed Go2 Path (/odom)")
            ax.scatter([tx[0]], [ty[0]], s=110, c="#2ca02c", marker="o", zorder=5, label=f"Start ({tx[0]:.1f}, {ty[0]:.1f})")

        ax.scatter([goal_x], [goal_y], s=180, c="#ff7f0e", marker="*", edgecolors="black", zorder=6, label=f"Goal ({goal_x:.1f}, {goal_y:.1f})")
        ax.set_title("SLAM Toolbox Occupancy Grid + Nav2 Autonomous Path (Unitree Go2 in Isaac Sim 6.1)", fontweight="bold")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.set_xlim(-7.8, 7.8)
        ax.set_ylim(-5.8, 5.8)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", frameon=True)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved SLAM + Nav2 path figure to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Send a Nav2 goal and plot SLAM + path")
    parser.add_argument("--goal-x", type=float, default=3.5)
    parser.add_argument("--goal-y", type=float, default=2.0)
    parser.add_argument("--goal-yaw", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--out-plot",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "images" / "slam_map_and_nav2_path.png"),
    )
    args = parser.parse_args()

    rclpy.init()
    node = NavGoalRunner()
    exit_code = 1
    try:
        if not node.wait_until_ready(timeout_s=90.0):
            node.get_logger().error("Timed out waiting for SLAM + Nav2 stack readiness.")
        else:
            status = node.send_and_wait(args.goal_x, args.goal_y, args.goal_yaw, timeout_s=args.timeout)
            node.save_plot(Path(args.out_plot), args.goal_x, args.goal_y)
            if status == GoalStatus.STATUS_SUCCEEDED:
                node.get_logger().info("Navigation SUCCEEDED (GoalStatus.STATUS_SUCCEEDED)!")
                exit_code = 0
            else:
                node.get_logger().error(f"Navigation finished with status code: {status}")
    finally:
        node.destroy_node()
        rclpy.shutdown()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
