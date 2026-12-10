"""Navigation-grade Unitree Go2 flat locomotion task with posture, turning & braking shaping.

Extends Isaac Lab's UnitreeGo2FlatEnvCfg to solve three locomotion failure modes critical
for autonomous SLAM + Nav2 deployment:
1. Prevents low-crouching reward hacking by enforcing target base height (0.34 m) and
   penalizing non-foot body contacts.
2. Enables reliable turning by removing heading-error drift, sampling explicit pure
   turn-in-place environments, and gating feet_air_time on either linear or yaw speed.
3. Stabilizes deceleration and standing braking via frequent command resampling (3-5 s),
   15% standing probability, and a stand-still joint deviation penalty.
"""

from __future__ import annotations

import gymnasium as gym
import torch

import isaaclab.envs.mdp as mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import isaaclab_tasks.core.velocity.mdp as vel_mdp
from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg
from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg


def make_nav_velocity_command(cfg: "NavVelocityCommandCfg", env):
    """Lazy factory so NavVelocityCommand (and pxr) loads only after SimulationApp starts."""
    from go2_nav_commands import NavVelocityCommand

    return NavVelocityCommand(cfg, env)


@configclass
class NavVelocityCommandCfg(mdp.UniformVelocityCommandCfg):
    """Configuration for NavVelocityCommand with explicit pure-rotation sampling."""

    class_type: object = make_nav_velocity_command
    rel_turn_in_place_envs: float = 0.15


def nav_feet_air_time(
    env, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward feet stepping when EITHER linear OR yaw velocity command is non-zero."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    cmd = env.command_manager.get_command(command_name)
    is_moving = (torch.linalg.norm(cmd[:, :2], dim=1) > 0.1) | (torch.abs(cmd[:, 2]) > 0.15)
    return reward * is_moving


def stand_still_joint_deviation_l1(
    env, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Strongly anchor joints to nominal stance when velocity command is near zero."""
    asset = env.scene[asset_cfg.name]
    angle = (
        asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos.torch[:, asset_cfg.joint_ids]
    )
    cmd = env.command_manager.get_command(command_name)
    is_standing = (torch.linalg.norm(cmd[:, :2], dim=1) < 0.05) & (torch.abs(cmd[:, 2]) < 0.05)
    return torch.sum(torch.abs(angle), dim=1) * is_standing


@configclass
class UnitreeGo2FlatNavEnvCfg(UnitreeGo2FlatEnvCfg):
    """Flat locomotion environment tuned for upright sensor-carrying navigation."""

    def __post_init__(self):
        super().__post_init__()

        # Direct 3-axis commands with balanced Walk <-> Turn <-> Stop transitions
        self.commands.base_velocity = NavVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(4.0, 7.0),
            rel_standing_envs=0.10,
            rel_turn_in_place_envs=0.15,
            heading_command=False,
            debug_vis=True,
            ranges=NavVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.6, 0.9),
                lin_vel_y=(-0.5, 0.5),
                ang_vel_z=(-1.0, 1.0),
                heading=None,
            ),
        )

        # Balanced linear & yaw tracking weights
        self.rewards.track_lin_vel_xy_exp.weight = 1.5
        self.rewards.track_ang_vel_z_exp.weight = 1.0

        # Preserve natural compliant knee flexion (~0.30 m) while preventing spider-crouch (0.14 m)
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2,
            weight=-3.0,
            params={"target_height": 0.30},
        )
        # Penalize thigh/hip/calf/head scraping on the ground
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-1.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_hip", ".*_calf", "Head_.*"]),
                "threshold": 1.0,
            },
        )
        # Moderate walking posture anchor + gentle standing braking anchor
        self.rewards.joint_deviation_l1 = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.05,
        )
        self.rewards.stand_still = RewTerm(
            func=stand_still_joint_deviation_l1,
            weight=-0.20,
            params={"command_name": "base_velocity"},
        )
        # Foot-slide regularization
        self.rewards.feet_slide = RewTerm(
            func=vel_mdp.feet_slide,
            weight=-0.05,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            },
        )
        # Reward dynamic stepping during both translation and yaw turns
        self.rewards.feet_air_time = RewTerm(
            func=nav_feet_air_time,
            weight=0.25,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "command_name": "base_velocity",
                "threshold": 0.25,
            },
        )
        # Terminate if belly or head contacts ground
        self.terminations.base_contact.params["sensor_cfg"].body_names = ["base", "Head_.*"]


@configclass
class UnitreeGo2FlatNavPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    """PPO runner configuration for navigation-grade Go2 flat locomotion."""

    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 1000
        self.experiment_name = "unitree_go2_flat_nav"


def register_go2_nav_task():
    """External callback invoked by Isaac Lab CLI (--external_callback) to register the task."""
    task_id = "Isaac-Velocity-Flat-UnitreeGo2-Nav"
    if task_id not in gym.registry:
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}:UnitreeGo2FlatNavEnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}:UnitreeGo2FlatNavPPORunnerCfg",
                "default_agent": "rsl_rl",
            },
        )
    return None
