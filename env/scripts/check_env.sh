#!/usr/bin/env bash
# Verify the ForceVLA + Forge PegInsert runtime environment before launching evaluation.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -f "$ENV_ROOT/local.env" ]]; then
  # shellcheck disable=SC1091
  source "$ENV_ROOT/local.env"
fi

VENV_PYTHON="${VENV_PYTHON:-/.venv/bin/python}"
ISAAC_PATH="${ISAAC_PATH:-}"
ISAACLAB_PATH="${ISAACLAB_PATH:-}"
TEACHER_CKPT_DIR="${TEACHER_CKPT_DIR:-}"

echo "=== 1. Python / CUDA / Transformers patch / ForceVLA import ==="
JAX_PLATFORMS=cpu PYTHONPATH="$ENV_ROOT/model_src:${PYTHONPATH:-}" "$VENV_PYTHON" - "$ENV_ROOT/model_src" <<'PY'
import pathlib
import sys
import torch
import torchvision
import transformers
import safetensors
import numpy
import gymnasium
import scipy

print(f"Python:       {sys.version.split()[0]}")
print(f"PyTorch:      {torch.__version__} (cuda={torch.version.cuda}, available={torch.cuda.is_available()})")
if torch.cuda.is_available():
    print(f"GPU[0]:       {torch.cuda.get_device_name(0)}")
print(f"Torchvision:  {torchvision.__version__}")
print(f"Transformers: {transformers.__version__}")
print(f"Safetensors:  {safetensors.__version__}")
print(f"NumPy:        {numpy.__version__}")
print(f"Gymnasium:    {gymnasium.__version__}")
print(f"SciPy:        {scipy.__version__}")

# Verify transformers_replace patch matches installed transformers files.
tf_dir = pathlib.Path(transformers.__file__).parent
src_dir = pathlib.Path(sys.argv[1]) / "openpi" / "models_pytorch" / "transformers_replace"
for rel in [
    "models/gemma/configuration_gemma.py",
    "models/gemma/modeling_gemma.py",
    "models/paligemma/modeling_paligemma.py",
    "models/siglip/modeling_siglip.py",
    "models/siglip/check.py",
]:
    if (tf_dir / rel).read_bytes() != (src_dir / rel).read_bytes():
        raise SystemExit(f"ERROR: transformers patch not applied for {rel}. Run scripts/apply_patches.sh")
print("Transformers patch: OK")

from openpi.training import config as _config
from openpi.models_pytorch.pi0_force_concat_pytorch import Pi0ForceConcatPytorch
from openpi.models_pytorch.pi0_force_pytorch import make_pytorch_config

cfg = _config.get_config("forcevla_forge_lora_concat_stage2_wrench")
pt_cfg = make_pytorch_config(cfg.model)
print(f"OpenPI config: OK ({type(cfg.model).__name__}, action_dim={pt_cfg.action_dim}, action_horizon={pt_cfg.action_horizon})")
PY

echo "=== 2. Isaac Sim & IsaacLab overlay ==="
if [[ -n "$ISAAC_PATH" && -f "$ISAAC_PATH/setup_python_env.sh" ]]; then
  echo "Isaac Sim:    OK ($ISAAC_PATH)"
  if [[ -f "$ISAAC_PATH/VERSION" ]]; then
    echo "Isaac Sim VERSION: $(cat "$ISAAC_PATH/VERSION")"
  fi
else
  echo "WARNING: ISAAC_PATH not set or missing setup_python_env.sh ($ISAAC_PATH)"
fi

if [[ -n "$ISAACLAB_PATH" && -d "$ISAACLAB_PATH/source" ]]; then
  for rel in \
    source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_env.py \
    source/isaaclab_tasks/isaaclab_tasks/direct/forge/__init__.py \
    source/isaaclab_tasks/isaaclab_tasks/direct/forge/forge_env.py \
    source/isaaclab_tasks/isaaclab_tasks/direct/forge/forge_env_cfg.py; do
    if ! cmp -s "$ENV_ROOT/isaaclab_overlay/$rel" "$ISAACLAB_PATH/$rel"; then
      echo "ERROR: IsaacLab overlay mismatch at $rel. Run scripts/apply_patches.sh" >&2
      exit 1
    fi
  done
  echo "IsaacLab overlay: OK ($ISAACLAB_PATH)"
else
  echo "WARNING: ISAACLAB_PATH not set or missing source/ ($ISAACLAB_PATH)"
fi

echo "=== 3. Optional Teacher Checkpoint & Tokenizer ==="
if [[ -n "$TEACHER_CKPT_DIR" && -d "$TEACHER_CKPT_DIR" ]]; then
  for req in \
    model.safetensors \
    config.json \
    assets/forge_peg_insert_wrench/norm_stats.json; do
    if [[ ! -f "$TEACHER_CKPT_DIR/$req" ]]; then
      echo "ERROR: Missing teacher file: $TEACHER_CKPT_DIR/$req" >&2
      exit 1
    fi
  done
  echo "Teacher checkpoint: OK ($TEACHER_CKPT_DIR)"
else
  echo "Teacher checkpoint: not checked (set TEACHER_CKPT_DIR or run scripts/download_teacher.py)"
fi

TOKENIZER_PATH="${OPENPI_DATA_HOME:-$HOME/.cache/openpi}/big_vision/paligemma_tokenizer.model"
if [[ -f "$TOKENIZER_PATH" ]]; then
  echo "PaliGemma tokenizer: OK ($TOKENIZER_PATH)"
else
  echo "PaliGemma tokenizer: not cached yet (will auto-download from gs://big_vision/paligemma_tokenizer.model on first run)"
fi

echo "All checks completed."
