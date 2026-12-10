#!/usr/bin/env bash
set -euo pipefail

# Play & export the latest trained navigation-grade Unitree Go2 policy
export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:$PYTHONPATH}"

ISAACLAB_DIR="${ISAACLAB_DIR:-/tmp/IsaacLab}"
MAMBA_BIN="${MAMBA_BIN:-$(command -v mamba || echo "$HOME/miniforge3/bin/mamba")}"
CONDA_BASE="${CONDA_BASE:-$(dirname "$(dirname "$MAMBA_BIN")")}"
ISAAC_PY="${ISAAC_PY:-$HOME/miniforge3/envs/isaac/bin/python}"
if [ ! -x "$ISAAC_PY" ]; then
    ISAAC_PY="$CONDA_BASE/envs/isaac/bin/python"
fi

NUM_ENVS="${NUM_ENVS:-16}"
VISUALIZER="${VISUALIZER:-kit}"

cd "$ISAACLAB_DIR"
"$ISAAC_PY" scripts/reinforcement_learning/play.py \
    --rl_library rsl_rl \
    --external_callback go2_nav_env_cfg.register_go2_nav_task \
    --task Isaac-Velocity-Flat-UnitreeGo2-Nav \
    --num_envs "$NUM_ENVS" \
    --checkpoint latest \
    --visualizer "$VISUALIZER" \
    physics=isaacsim_physx \
    "$@"
