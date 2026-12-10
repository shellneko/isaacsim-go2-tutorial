"""Custom velocity command generator for navigation-grade Go2 RL training.

Kept in a separate module and imported lazily so `pxr` / `VisualizationMarkers`
are never loaded before Isaac Sim's `SimulationApp` initializes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands import UniformVelocityCommand

if TYPE_CHECKING:
    from go2_nav_env_cfg import NavVelocityCommandCfg


class NavVelocityCommand(UniformVelocityCommand):
    """UniformVelocityCommand with explicit pure turn-in-place sampling."""

    cfg: NavVelocityCommandCfg

    def __init__(self, cfg: NavVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.is_turn_in_place_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        r = torch.empty(len(env_ids), device=self.device)
        self.is_turn_in_place_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_turn_in_place_envs
        turn_mask = self.is_turn_in_place_env[env_ids] & (~self.is_standing_env[env_ids])
        if torch.any(turn_mask):
            idx_tensor = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            turn_ids = idx_tensor[turn_mask]
            signs = torch.where(torch.rand(len(turn_ids), device=self.device) < 0.5, -1.0, 1.0)
            mags = torch.empty(len(turn_ids), device=self.device).uniform_(0.35, 1.20)
            self.vel_command_b[turn_ids, :2] = 0.0
            self.vel_command_b[turn_ids, 2] = signs * mags

    def _update_command(self):
        super()._update_command()
        turn_ids = (self.is_turn_in_place_env & ~self.is_standing_env).nonzero(as_tuple=False).flatten()
        if len(turn_ids) > 0:
            self.vel_command_b[turn_ids, :2] = 0.0
