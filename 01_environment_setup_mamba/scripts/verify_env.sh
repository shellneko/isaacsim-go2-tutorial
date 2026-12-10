#!/usr/bin/env bash
set -euo pipefail

export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y

MAMBA_BIN="${MAMBA_BIN:-$(command -v mamba || echo "$HOME/miniforge3/bin/mamba")}"
CONDA_BASE="${CONDA_BASE:-$(dirname "$(dirname "$MAMBA_BIN")")}"
CONDA_SH="${CONDA_SH:-$CONDA_BASE/etc/profile.d/conda.sh}"

ISAAC_ENV="${ISAAC_ENV:-isaac}"
ROS2_ENV="${ROS2_ENV:-ros2_nav}"

resolve_env_prefix() {
    local env_name="$1"
    if [ -d "$HOME/miniforge3/envs/$env_name" ]; then
        echo "$HOME/miniforge3/envs/$env_name"
    elif [ -d "$CONDA_BASE/envs/$env_name" ]; then
        echo "$CONDA_BASE/envs/$env_name"
    else
        "$MAMBA_BIN" run -n "$env_name" printenv CONDA_PREFIX
    fi
}

ISAAC_PREFIX="$(resolve_env_prefix "$ISAAC_ENV")"
ROS2_PREFIX="$(resolve_env_prefix "$ROS2_ENV")"
ISAAC_PY="$ISAAC_PREFIX/bin/python"

echo "=== [1/4] Checking Mamba ==="
"$MAMBA_BIN" --version

echo "=== [2/4] Checking '$ISAAC_ENV' environment ($ISAAC_PREFIX) ==="
"$ISAAC_PY" -c "
import torch, isaacsim, isaaclab, isaaclab_tasks, rsl_rl
print('  PyTorch     :', torch.__version__)
print('  CUDA avail  :', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
print('  isaacsim    :', isaacsim.__file__)
print('  isaaclab    :', isaaclab.__file__)
print('  rsl_rl      :', rsl_rl.__file__)
assert torch.cuda.is_available(), 'CUDA is not available!'
"

echo "=== [3/4] Checking Isaac Sim internal ROS 2 Jazzy libraries ==="
ROS2_CORE_JAZZY="$("$ISAAC_PY" -c "import isaacsim, os; print(os.path.join(os.path.dirname(isaacsim.__file__), 'exts/isaacsim.ros2.core/jazzy/lib'))")"
if [ ! -d "$ROS2_CORE_JAZZY" ]; then
    echo "ERROR: Missing internal ROS 2 Jazzy libs at $ROS2_CORE_JAZZY"
    exit 1
fi
echo "  Internal ROS 2 Jazzy lib dir: $ROS2_CORE_JAZZY"

echo "=== [4/4] Checking '$ROS2_ENV' environment ($ROS2_PREFIX) ==="
# RoboStack activate.d scripts may reference unset variables such as CONDA_BUILD
set +u
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$ROS2_PREFIX"
set -u
ros2 --help >/dev/null
echo "  nav2_bringup : $(ros2 pkg prefix nav2_bringup)"
echo "  slam_toolbox : $(ros2 pkg prefix slam_toolbox)"
echo "  rviz2        : $(which rviz2)"
set +u
conda deactivate
set -u

echo "=== All environment checks PASSED! ==="
