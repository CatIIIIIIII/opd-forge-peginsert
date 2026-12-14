#!/usr/bin/env bash
# Launch a Python script inside the exact Isaac Sim 5.1.0 + IsaacLab 2.3.2 + ForceVLA runtime.
# Usage:
#   bash env/scripts/run_python.sh env/scripts/eval_forge_peginsert.py --checkpoint ...
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -f "$ENV_ROOT/local.env" ]]; then
  # shellcheck disable=SC1091
  source "$ENV_ROOT/local.env"
fi

: "${ISAAC_PATH:?Set ISAAC_PATH in local.env or environment (path to Isaac Sim 5.1.0)}"
: "${ISAACLAB_PATH:?Set ISAACLAB_PATH in local.env or environment (path to patched IsaacLab 2.3.2)}"

VENV_DIR="${VENV_DIR:-/.venv}"
VENV_PYTHON="${VENV_PYTHON:-$VENV_DIR/bin/python}"

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "ERROR: Python interpreter not found or not executable: $VENV_PYTHON" >&2
  exit 1
fi
if [[ ! -f "$ISAAC_PATH/setup_python_env.sh" ]]; then
  echo "ERROR: $ISAAC_PATH/setup_python_env.sh not found. Verify ISAAC_PATH." >&2
  exit 1
fi

export ISAAC_PATH
export EXP_PATH="${EXP_PATH:-$ISAAC_PATH/apps}"
export CARB_APP_PATH="${CARB_APP_PATH:-$ISAAC_PATH/kit}"
export ISAACLAB_PATH
export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}"
export OMNI_KIT_ALLOW_ROOT="${OMNI_KIT_ALLOW_ROOT:-1}"

# Isaac Sim 5.1 expands both variables while setting up its bundled libraries.
: "${PYTHONPATH:=}" "${LD_LIBRARY_PATH:=}"
# shellcheck disable=SC1091
source "$ISAAC_PATH/setup_python_env.sh"

if [[ -n "${EXTRA_SYSTEM_LIBS:-}" && -d "${EXTRA_SYSTEM_LIBS}" ]]; then
  export LD_LIBRARY_PATH="${EXTRA_SYSTEM_LIBS}:${LD_LIBRARY_PATH:-}"
fi

SITE_PACKAGES="$("$VENV_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

export PYTHONPATH="${SITE_PACKAGES}:${ISAACLAB_PATH}/source/isaaclab:${ISAACLAB_PATH}/source/isaaclab_assets:${ISAACLAB_PATH}/source/isaaclab_tasks:${ENV_ROOT}/model_src:${PYTHONPATH:-}"

if [[ $# -eq 0 ]]; then
  exec "$VENV_PYTHON"
fi

# Run .py targets through bootstrap.py so venv PyTorch is pinned before Kit modifies sys.path.
if [[ "$1" == *.py && "$(basename "$1")" != "bootstrap.py" ]]; then
  exec "$VENV_PYTHON" "$ENV_ROOT/scripts/bootstrap.py" "$@"
else
  exec "$VENV_PYTHON" "$@"
fi
