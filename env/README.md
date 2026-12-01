# Reproducible Runtime Environment: IsaacLab Forge Peg-in-Hole + ForceVLA (PyTorch)

This directory provides the exact sanitized runtime environment required to run the public 18-layer ForceVLA teacher (`nwang227/forcevla-forge-peginsert-teacher`) and paired-depth pruned student policies on the IsaacLab Forge PegInsert task.

It includes:
- Pinned Python 3.11.9 runtime dependencies (`requirements.txt` + full 264-package snapshot in `verified/pip_freeze_reference.txt`).
- Exact 4-file overlay for upstream `IsaacLab v2.3.2` (`isaaclab_overlay/`, BSD-3-Clause).
- Exact sanitized ForceVLA / OpenPI PyTorch model-loading code (`model_src/`, Apache-2.0), including `models_pytorch/transformers_replace/` for `transformers==4.53.2` and paired-depth `transformer_depth` support.
- Setup, patching, environment verification, ModelScope teacher download, and closed-loop evaluation scripts (`scripts/`).
- Container template (`Dockerfile.example`) and environment variable template (`env.example`).

It intentionally excludes OPD training scripts and training hyperparameters (see `../opd_pseudocode.txt`).

---

## Verified Reference Configuration

| Component | Verified Reference Version |
|---|---|
| Operating system | Ubuntu 22.04 LTS (`x86_64`) |
| GPU requirement | NVIDIA RTX / A-series GPU with Vulkan + CUDA driver (>= 24 GB VRAM recommended for 18-layer teacher + 4 parallel camera envs) |
| Simulation engine | NVIDIA Isaac Sim `5.1.0-rc.19+release.26219.9c81211b.gl` (standalone Isaac Sim 5.1.0 release) |
| IsaacLab base | `isaac-sim/IsaacLab` tag `v2.3.2` + 4-file overlay in `isaaclab_overlay/` |
| Python | `3.11.9` |
| PyTorch / CUDA wheels | `torch==2.7.1+cu126`, `torchvision==0.22.1+cu126` |
| Transformers | `transformers==4.53.2` + `model_src/openpi/models_pytorch/transformers_replace/` |
| Key runtime packages | `safetensors==0.5.3`, `numpy==1.26.4`, `gymnasium==0.29.1`, `scipy==1.15.3`, `jax==0.5.3`, `flax==0.10.2` (`JAX_PLATFORMS=cpu`) |
| Public teacher checkpoint | ModelScope `nwang227/forcevla-forge-peginsert-teacher` (`Pi0GuidanceConcatConfig`, 18 layers, 6-DOF wrench layout) |

---

## Step-by-Step Installation (Linux x86_64 + NVIDIA GPU)

### 1. System libraries and tools

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  build-essential git curl ca-certificates \
  libglu1-mesa libice6 libopengl0 libsm6 libxt6 \
  libvulkan1 libgl1 libglib2.0-0
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Prepare Isaac Sim 5.1.0 and IsaacLab v2.3.2

1. Download and extract standalone NVIDIA Isaac Sim 5.1.0 (Linux x86_64) into `$WORK_DIR/isaac-sim` so `$WORK_DIR/isaac-sim/setup_python_env.sh` exists. Accept the Isaac Sim license agreement as required by NVIDIA.
2. Clone upstream IsaacLab at exact tag `v2.3.2`:

```bash
cd env
cp env.example local.env
# Edit local.env to match your disk paths (WORK_DIR, ISAAC_PATH, ISAACLAB_PATH, etc.)
source local.env
mkdir -p "$WORK_DIR"

git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_PATH"
```

### 3. Create the Python 3.11.9 virtual environment

```bash
uv venv --python 3.11.9 "$VENV_DIR"

# Install PyTorch CUDA 12.6 wheels first
uv pip install --python "$VENV_PYTHON" \
  --index-url https://download.pytorch.org/whl/cu126 \
  'torch==2.7.1+cu126' 'torchvision==0.22.1+cu126'

# Install exact pinned runtime dependencies
uv pip install --python "$VENV_PYTHON" -r requirements.txt

# Optional: install modelscope (either in this venv or a separate download venv) for teacher download
uv pip install --python "$VENV_PYTHON" modelscope
```

*(Alternatively, build a container using `Dockerfile.example` and mount `/isaac-sim` and `/workspace/IsaacLab`.)*

### 4. Apply required patches (IsaacLab overlay + `transformers==4.53.2` replacement)

```bash
bash scripts/apply_patches.sh --venv-python "$VENV_PYTHON" --isaaclab-dir "$ISAACLAB_PATH"
```

What this patches:
1. **Transformers modeling replacement** (`transformers==4.53.2`): installs the 4 OpenPI Gemma/PaliGemma/SigLIP files from `model_src/openpi/models_pytorch/transformers_replace/` required by `PI0Pytorch` / `Pi0ForceConcatPytorch`.
2. **IsaacLab v2.3.2 overlay** (4 files):
   - `direct/factory/factory_env.py`: exposes per-env `extras["ep_succeeded_vec"]`.
   - `direct/forge/__init__.py`: registers `Isaac-Forge-PegInsert-Camera-Direct-v0`.
   - `direct/forge/forge_env.py`: adds `TiledCamera` wrist/front RGB rendering, computes and exposes `env.unwrapped.noisy_torque` (6-DOF wrench), and supports optional `FORGE_TABLE_USD_PATH` offline table override.
   - `direct/forge/forge_env_cfg.py`: sets `ft_force=0.25`, `ft_torque=0.18`, defines 224x224 `TiledCameraCfg` sensors, and sets `render_interval=decimation`, `scene.clone_in_fabric=False`.

### 5. Download the public 18-layer ForceVLA teacher checkpoint

```bash
"$VENV_PYTHON" scripts/download_teacher.py \
  --output_dir "$TEACHER_CKPT_DIR" \
  --prefetch_tokenizer
```

This downloads `nwang227/forcevla-forge-peginsert-teacher` (`model.safetensors` ~14.2 GB, `config.json`, `assets/forge_peg_insert_wrench/norm_stats.json`) and pre-caches `paligemma_tokenizer.model` (~4.3 MB) into `$OPENPI_DATA_HOME/big_vision/`.

> **Offline asset note**: On first simulation launch, Isaac Sim fetches NVIDIA's public Forge/Factory USD assets (`factory_peg_8mm.usd`, `factory_hole_8mm.usd`, `franka_mimic.usd`, `table_instanceable.usd`) from `ISAAC_NUCLEUS_DIR` / `ISAACLAB_NUCLEUS_DIR`. If using a local mirror for the table USD, set `FORGE_TABLE_USD_PATH` in `local.env`.

### 6. Verify installation

```bash
bash scripts/check_env.sh
```

---

## Running Closed-Loop Teacher Evaluation

Always launch Isaac Sim scripts through `scripts/run_python.sh` (which sources `$ISAAC_PATH/setup_python_env.sh` and invokes `scripts/bootstrap.py` so the venv's `torch==2.7.1+cu126` is pinned before Kit appends its bundled libraries):

```bash
bash scripts/run_python.sh scripts/eval_forge_peginsert.py \
  --checkpoint "$TEACHER_CKPT_DIR" \
  --config_name forcevla_forge_lora_concat_stage2_wrench \
  --force_wrapper wrench \
  --camera_profile left_gap \
  --headless \
  --num_envs 4 \
  --start_seeds 3 --start_seed_base 9100 --repeats 1 \
  --noise_mode fixed --noise_seed 84123 --env_step_seed fixed \
  --action_horizon 5 --denoise_steps 5 --num_steps 200 \
  --video_dir ./eval_out/videos --max_videos 2 \
  --summary_path ./eval_out/summary.json
```

### Evaluating a paired-depth pruned student checkpoint

Place a `pruning_manifest.json` alongside `model.safetensors` and `assets/forge_peg_insert_wrench/norm_stats.json` in the student checkpoint directory:

```json
{
  "format_version": 1,
  "paired_stacks": true,
  "transformer_depth": 12,
  "keep_layer_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
}
```

*(Indices above are illustrative only; replace with your chosen sorted layer indices.)* `scripts/policy_runtime.py` detects `pruning_manifest.json` automatically and instantiates `Pi0ForceConcatPytorch` with `transformer_depth`.

---

## Key Runtime Notes

- **Why `bootstrap.py` is mandatory**: Isaac Sim 5.1.0 bundles its own CUDA/PyTorch extensions inside Kit. Importing `torch`, `torchvision`, `numpy`, and `gymnasium` before `AppLauncher` prevents ABI/version conflicts.
- **Why `JAX_PLATFORMS=cpu` is set**: `openpi.training.config` imports JAX/Flax dataclasses for config/schema definitions, while all actual policy inference and distillation run on PyTorch CUDA. Forcing JAX to CPU avoids GPU memory pre-allocation conflicts with Isaac Sim PhysX/RTX.
- **Image augmentation warning for downstream distillation**: When training students with `openpi`'s `preprocess_observation_pytorch(..., train=True)`, random crop/rotation/color jitter is applied by default. Disable image augmentation if replicating clean on-policy velocity matching.
