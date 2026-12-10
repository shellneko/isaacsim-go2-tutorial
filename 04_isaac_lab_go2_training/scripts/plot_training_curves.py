"""Plot TensorBoard training curves and reward breakdown from Isaac Lab RSL-RL logs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def find_latest_run(log_root: Path) -> Path:
    runs = sorted([p for p in log_root.iterdir() if p.is_dir()])
    if not runs:
        raise FileNotFoundError(f"No training runs found in {log_root}")
    return runs[-1]


def load_scalars(run_dir: Path) -> dict[str, tuple[list[int], list[float]]]:
    ea = EventAccumulator(str(run_dir))
    ea.Reload()
    data: dict[str, tuple[list[int], list[float]]] = {}
    for tag in ea.Tags().get("scalars", []):
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        vals = [e.value for e in events]
        data[tag] = (steps, vals)
    return data


def smooth(values: list[float], alpha: float = 0.85) -> list[float]:
    if not values:
        return values
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * out[-1] + (1.0 - alpha) * v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Isaac Lab Go2 training metrics")
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Path to specific RSL-RL run directory (defaults to latest in /tmp/IsaacLab/logs/rsl_rl/unitree_go2_flat_nav)",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "images"),
        help="Output directory for PNG plots",
    )
    args = parser.parse_args()

    log_root = Path("/tmp/IsaacLab/logs/rsl_rl/unitree_go2_flat_nav")
    if not log_root.exists():
        log_root = Path("/tmp/IsaacLab/logs/rsl_rl/unitree_go2_flat")
    run_dir = Path(args.run_dir) if args.run_dir else find_latest_run(log_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scalars = load_scalars(run_dir)
    print(f"Loaded {len(scalars)} scalar tags from {run_dir}")

    # Figure 1: Core Training Curves (2x2)
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)

    panels = [
        ("Train/mean_reward", "Mean Episode Reward", "Reward", "#1f77b4"),
        ("Train/mean_episode_length", "Mean Episode Length (max = 1000 steps / 20s)", "Steps", "#2ca02c"),
        ("Episode_Reward/track_lin_vel_xy_exp", "Linear Velocity Tracking Reward (vx, vy)", "Episodic Sum", "#d62728"),
        ("Episode_Reward/track_ang_vel_z_exp", "Angular Velocity Tracking Reward (wz)", "Episodic Sum", "#9467bd"),
    ]

    for ax, (tag, title, ylabel, color) in zip(axes.flat, panels):
        if tag in scalars:
            steps, vals = scalars[tag]
            ax.plot(steps, vals, color=color, alpha=0.28, linewidth=1.0, label="Raw")
            ax.plot(steps, smooth(vals), color=color, linewidth=2.2, label="Smoothed (EMA)")
            ax.legend(loc="lower right", frameon=True)
        else:
            ax.text(0.5, 0.5, f"Missing: {tag}", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Training Iteration")
        ax.set_ylabel(ylabel)

    fig.suptitle("Unitree Go2 Flat Locomotion PPO Training (Isaac Lab + PhysX, 4096 Envs)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_path = out_dir / "training_curves.png"
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {fig1_path}")

    # Figure 2: Velocity Errors, Termination Rate, and Regularization Penalties
    fig2, axes2 = plt.subplots(2, 3, figsize=(15.5, 8.5), dpi=150)
    panels2 = [
        ("Metrics/base_velocity/error_vel_xy", "Linear Velocity Tracking Error (XY)", "RMSE (m/s)", "#e6550d"),
        ("Metrics/base_velocity/error_vel_yaw", "Yaw Angular Velocity Tracking Error (Z)", "RMSE (rad/s)", "#756bb1"),
        ("Episode_Termination/base_contact", "Fall / Base Contact Termination Rate", "Fraction", "#de2d26"),
        ("Episode_Reward/flat_orientation_l2", "Flat Orientation Penalty (Roll/Pitch)", "Episodic Penalty", "#3182bd"),
        ("Episode_Reward/base_height_l2", "Base Height Penalty (Target z = 0.30 m)", "Episodic Penalty", "#17becf"),
        ("Episode_Reward/undesired_contacts", "Undesired Contact Penalty (Thigh/Calf)", "Episodic Penalty", "#8c564b"),
    ]
    for ax, (tag, title, ylabel, color) in zip(axes2.flat, panels2):
        if tag in scalars:
            steps, vals = scalars[tag]
            ax.plot(steps, vals, color=color, alpha=0.28, linewidth=1.0, label="Raw")
            ax.plot(steps, smooth(vals), color=color, linewidth=2.2, label="Smoothed (EMA)")
            ax.legend(loc="best", frameon=True)
        else:
            ax.text(0.5, 0.5, f"Missing: {tag}", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Training Iteration")
        ax.set_ylabel(ylabel)

    fig2.suptitle("Unitree Go2 Locomotion Quality & Stability Metrics", fontsize=14, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    fig2_path = out_dir / "reward_breakdown.png"
    fig2.savefig(fig2_path, dpi=150)
    plt.close(fig2)
    print(f"Saved: {fig2_path}")


if __name__ == "__main__":
    main()
