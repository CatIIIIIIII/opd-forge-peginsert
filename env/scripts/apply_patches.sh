#!/usr/bin/env bash
# Idempotently apply:
#   1. The 4-file IsaacLab v2.3.2 Forge PegInsert camera/wrench overlay
#   2. The OpenPI transformers==4.53.2 modeling replacement (Gemma / PaliGemma / SigLIP)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -f "$ENV_ROOT/local.env" ]]; then
  # shellcheck disable=SC1091
  source "$ENV_ROOT/local.env"
fi

VENV_PYTHON="${VENV_PYTHON:-}"
ISAACLAB_DIR="${ISAACLAB_PATH:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv-python)
      VENV_PYTHON="$2"
      shift 2
      ;;
    --isaaclab-dir)
      ISAACLAB_DIR="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--venv-python /path/to/python] [--isaaclab-dir /path/to/IsaacLab]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

apply_one() {
  local src="$1"
  local dst="$2"
  local label="$3"
  if [[ ! -f "$src" ]]; then
    echo "ERROR: Missing source file: $src" >&2
    exit 1
  fi
  if [[ -f "$dst" ]] && cmp -s "$src" "$dst"; then
    echo "[ok]    $label (already up to date)"
    return
  fi
  if [[ -f "$dst" && ! -f "${dst}.orig" ]]; then
    cp -p "$dst" "${dst}.orig"
  fi
  mkdir -p "$(dirname "$dst")"
  cp "$src" "$dst"
  echo "[patch] $label"
}

# 1. Apply transformers==4.53.2 replacement
if [[ -n "$VENV_PYTHON" ]]; then
  if [[ ! -x "$VENV_PYTHON" ]]; then
    echo "ERROR: --venv-python is not executable: $VENV_PYTHON" >&2
    exit 1
  fi
  TF_INFO="$("$VENV_PYTHON" -c 'import pathlib, transformers; print(transformers.__version__); print(pathlib.Path(transformers.__file__).parent)')"
  TF_VER="$(echo "$TF_INFO" | sed -n '1p')"
  TF_DIR="$(echo "$TF_INFO" | sed -n '2p')"
  if [[ "$TF_VER" != "4.53.2" ]]; then
    echo "WARNING: Expected transformers==4.53.2, found $TF_VER at $TF_DIR" >&2
  fi
  TF_SRC="$ENV_ROOT/model_src/openpi/models_pytorch/transformers_replace"
  for rel in \
    models/gemma/configuration_gemma.py \
    models/gemma/modeling_gemma.py \
    models/paligemma/modeling_paligemma.py \
    models/siglip/modeling_siglip.py \
    models/siglip/check.py; do
    apply_one "$TF_SRC/$rel" "$TF_DIR/$rel" "transformers/$rel"
  done
else
  echo "[skip]  transformers patch (set VENV_PYTHON or pass --venv-python)"
fi

# 2. Apply IsaacLab v2.3.2 overlay
if [[ -n "$ISAACLAB_DIR" ]]; then
  if [[ ! -d "$ISAACLAB_DIR/source" ]]; then
    echo "ERROR: $ISAACLAB_DIR/source does not exist. Check --isaaclab-dir." >&2
    exit 1
  fi
  if [[ -f "$ISAACLAB_DIR/VERSION" ]]; then
    IL_VER="$(tr -d '[:space:]' < "$ISAACLAB_DIR/VERSION")"
    if [[ "$IL_VER" != "2.3.2" ]]; then
      echo "WARNING: Expected IsaacLab 2.3.2, found $IL_VER at $ISAACLAB_DIR" >&2
    fi
  fi
  OVERLAY_SRC="$ENV_ROOT/isaaclab_overlay"
  for rel in \
    source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_env.py \
    source/isaaclab_tasks/isaaclab_tasks/direct/forge/__init__.py \
    source/isaaclab_tasks/isaaclab_tasks/direct/forge/forge_env.py \
    source/isaaclab_tasks/isaaclab_tasks/direct/forge/forge_env_cfg.py; do
    apply_one "$OVERLAY_SRC/$rel" "$ISAACLAB_DIR/$rel" "IsaacLab/$rel"
  done
else
  echo "[skip]  IsaacLab overlay (set ISAACLAB_PATH or pass --isaaclab-dir)"
fi

echo "Done."
