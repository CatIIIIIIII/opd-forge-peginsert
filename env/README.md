# Reproducible Runtime Environment: IsaacLab Forge Peg-in-Hole + ForceVLA (PyTorch)

This directory provides the exact sanitized runtime environment required to run the public 18-layer ForceVLA teacher (`nwang227/forcevla-forge-peginsert-teacher`) and paired-depth pruned student policies on the IsaacLab Forge PegInsert task.

It includes:
- Pinned Python 3.11.9 runtime dependencies (`requirements.txt` + full 264-package snapshot in `verified/pip_freeze_reference.txt`).
- Exact 4-file overlay for upstream `IsaacLab v2.3.2` (`isaaclab_overlay/`, BSD-3-Clause).
- Exact sanitized ForceVLA / OpenPI PyTorch model-loading code (`model_src/`, Apache-2.0), including `models_pytorch/transformers_replace/` for `transformers==4.53.2` and paired-depth `transformer_depth` support.
- Setup, patching, environment verification, ModelScope teacher download, and closed-loop evaluation scripts (`scripts/`).
- Container template (`Dockerfile.example`) and environment variable template (`env.example`).

The reference release provides the algorithm pseudocode. This repository adds an OPD trainer and records the hyperparameters used for its own experiments.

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

# IsaacLab is imported directly from its source tree. Install the packages used
# by its task registry and dataset utilities into the same Python environment.
# flatdict 4.0.1 uses pkg_resources during its isolated setuptools build.
uv pip install --python "$VENV_PYTHON" \
  --build-constraint <(printf 'setuptools==80.9.0\n') \
  setuptools==80.9.0 toml==0.10.2 prettytable==3.18.0 \
  hidapi==0.14.0.post2 flatdict==4.0.1 h5py==3.13.0

# Optional: install modelscope (either in this venv or a separate download venv) for teacher download
uv pip install --python "$VENV_PYTHON" modelscope
```

*(Alternatively, build a container using `Dockerfile.example` and mount `/isaac-sim` and `/workspace/IsaacLab`.)*

### 4. Apply required patches (IsaacLab overlay + `transformers==4.53.2` replacement)

```bash
bash scripts/apply_patches.sh --venv-python "$VENV_PYTHON" --isaaclab-dir "$ISAACLAB_PATH"
```

What this patches:
1. **Transformers modeling replacement** (`transformers==4.53.2`) installs the five vendored files, including `models/siglip/check.py`, from `model_src/openpi/models_pytorch/transformers_replace/`.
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
  --video_dir "$WORK_DIR/opd_runs/teacher-reference/videos" --max_videos 2 \
  --summary_path "$WORK_DIR/opd_runs/teacher-reference/summary.json"
```

After each environment reset, the evaluator renders 24 frames before reading either camera. This refreshes the scene and lets the two RTX views settle without advancing physics. The setting is recorded as `reset_renders` in the evaluation summary and the capture manifest. Pass `--reset-renders 0` only to reproduce historical runs that could return the previous episode's last RGB frame at the first query.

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

## Prepare a labeled OPD batch

Run the following from the repository root **after** preparing the reference environment, teacher checkpoint, tokenizer and Isaac assets. Paths below assume Bash and a local `env/local.env`. Each export, capture and labeling command takes a new output directory.

```bash
source env/local.env
OUT="$WORK_DIR/opd_runs/first"

# M3 conversion control. The check compares complete 50×32 outputs with a fixed observation and noise.
"$VENV_PYTHON" env/scripts/prune_forge.py --teacher "$TEACHER_CKPT_DIR" \
  --output "$WORK_DIR/checkpoints/full18" --strategy-name identity --keep-layers {0..17}
"$VENV_PYTHON" env/scripts/verify_full_depth.py --teacher "$TEACHER_CKPT_DIR" --student "$WORK_DIR/checkpoints/full18"

# First shallow student. Change the name and the list to test another selection.
"$VENV_PYTHON" env/scripts/prune_forge.py --teacher "$TEACHER_CKPT_DIR" \
  --output "$WORK_DIR/checkpoints/first12" --strategy-name first12 --keep-layers {0..11}

# Use a separate rollout seed from the teacher/student comparison at reset seed 9100.
bash env/scripts/run_python.sh env/scripts/eval_forge_peginsert.py \
  --checkpoint "$WORK_DIR/checkpoints/first12" --collect-dir "$OUT/samples" --headless \
  --num_envs 1 --start_seeds 1 --start_seed_base 19100 --noise_mode fixed --noise_seed 184123 \
  --action_horizon 5 --denoise_steps 5 --num_steps 200 --summary_path "$OUT/rollout.json"

"$VENV_PYTHON" env/scripts/label_opd.py --samples "$OUT/samples" --teacher "$TEACHER_CKPT_DIR" \
  --output "$OUT/labels" --device cuda:0 --batch-size 1 --verify-count 5
"$VENV_PYTHON" env/scripts/opd_data.py --samples "$OUT/samples" --labels "$OUT/labels" --batch-size 8
```

For the teacher single-episode check, run the evaluation command above without `--collect-dir`, set `--checkpoint` to the teacher and provide `--video_dir`. For the 12-episode teacher and shallow-student comparison, run the reference evaluation command in the preceding section for each checkpoint, with identical seeds and separate output paths. The JSON arrays `results` and `episode_steps` share episode order. Check the actual step counts as well as the successful-episode total.

**Layer selection (paired & asymmetric).** For paired-depth pruning, both transformer stacks share zero-based teacher indices in strictly increasing order via `--keep-layers` (e.g., `--keep-layers 0 6 11 17 --strategy-name uniform_ends_4`). For asymmetric VLM/expert depth pruning, specify `--keep-vlm-layers` and `--keep-expert-layers` separately (e.g., `--keep-vlm-layers 0 6 11 17 --keep-expert-layers 0 2 4 6 8 9 11 13 15 17 --strategy-name asym_4_10`); `prune_forge.py` records the nearest-layer `expert_to_vlm_kv_map` in `pruning_manifest.json`, and `policy_runtime.py` routes read-only prefix KV caches (`ReadOnlyKV`) consistently during both evaluation and training. The manifest records the strategy, teacher weight SHA-256 and explicit teacher-to-student mapping.

**Data format.** Each `samples/NNNNNNNN.npz` stores the query, episode and environment IDs, control step, denoising index, two uint8 RGB images, raw float32 state of length 14, prompt, Euler time and complete pre-update `x_t`. Each matching label stores the sample ID and float32 `v_target`. Both flow tensors have shape `(50,32)`. Environment control takes the first seven action channels. The manifest associates labels with a specific capture run and records input-asset fingerprints. A manifest marks a completed directory. Use a new output path if collection was interrupted before completion.

`iter_labeled_batches(samples, labels, batch_size)` in `env/scripts/opd_data.py` yields `observations`, `x_t`, `t`, `v_target` and `sample_id`. With one environment and the settings above, expect 40 records and `time_counts = [8,8,8,8,8]`. Parallel environments share the selected Euler index per batched policy query. The final partial rollout batch contributes only its requested episodes.

**Lightweight regression.** From the repository root, run `python -B -m unittest discover -s env/scripts/tests -v` in an environment with NumPy and PyTorch. The serialized checkpoint round-trip also requires safetensors. The suite uses synthetic weights and inputs and runs on CPU.

---

## Train a student on a labeled OPD batch

Use the student checkpoint that collected the samples. The command below makes ten optimizer updates on the 40-record, single-episode example above. The effective batch is four, accumulated one observation at a time.

```bash
source env/local.env
OUT="$WORK_DIR/opd_runs/first"
"$VENV_PYTHON" env/scripts/train_opd.py \
  --student "$WORK_DIR/checkpoints/first12" --samples "$OUT/samples" --labels "$OUT/labels" \
  --output "$OUT/trained" --steps 10 --batch-size 4 --seed 34123 \
  --lr 0.00001 --clip-norm 1 --device cuda:0
```

The loss matches the teacher velocity at the recorded student flow state over all 50 positions and the first seven action channels. Training reuses inference preprocessing and disables dropout. The optimizer updates FP32 master parameters with `--optimizer {adafactor,adamw}` (default `adafactor`) and `--lr-schedule {constant,cosine}` (with `--warmup-steps`, `--schedule-total-steps`, and `--min-lr-ratio`). Optional intermediate-layer feature distillation (LIMoE output + source-matched action expert anchors) is enabled via `label_opd.py --save-aux-features` and `train_opd.py --aux-limoe-weight / --aux-expert-weight`, with `--aux-schedule {constant,linear_decay}` (`--aux-hold-steps`, `--aux-decay-end-steps`). The vision encoder and vocabulary parameters stay frozen. A seeded shuffle covers the data without replacement in each pass.

The standard evaluation and collection commands accept `$OUT/trained/checkpoint`. The adjacent `training_state.pt` stores the optimizer state. To continue, point `--student` to that checkpoint, add `--resume`, choose a new output directory and supply the number of additional steps. With the same capture, reuse the original optimizer settings and shuffle seed. For a new OPD round, first collect fresh trajectories with that checkpoint and label them with the frozen teacher.

## Main experiment scripts (SLEB-V & Asymmetric Pruning)

1. **Method 1 — SLEB-V iterative greedy layer selection** (`env/scripts/select_layers_sleb.py`): selects paired layers on a stratified calibration capture by iteratively removing the layer with the smallest velocity-MSE increase, writes per-round layer sensitivity diagnostics to JSON, and optionally exports the pruned student directly:
```bash
source env/local.env
"$VENV_PYTHON" env/scripts/select_layers_sleb.py \
  --teacher "$TEACHER_CKPT_DIR" --samples "$OUT/samples" --labels "$OUT/labels" \
  --target-depth 6 --objective mse --num-calibration 64 \
  --output "$WORK_DIR/opd_runs/sleb_v_6_report.json" \
  --export-student "$WORK_DIR/checkpoints/sleb_v_6"
```

2. **Unified closed-loop multi-round OPD runner** (`env/scripts/run_opd_experiment.py`): orchestrates pruning, 10 rounds of on-policy rollout capture (8 episodes/round), frozen teacher labeling, OPD training (50 steps/round, effective batch 16), and isolated 100-episode evaluation. Built-in presets cover baseline reproduction (`baseline_12`, `baseline_6`), Method 1 (`sleb_v_6`, or pass `--sleb-report`), and Method 2 (`asym_4_10`):
```bash
source env/local.env
# Preview commands without executing (--dry-run), or remove --dry-run to execute:
"$VENV_PYTHON" env/scripts/run_opd_experiment.py \
  --preset sleb_v_6 --teacher "$TEACHER_CKPT_DIR" \
  --output-dir "$WORK_DIR/opd_runs/sleb_v_6" --eval-at-rounds 2 4 10 --dry-run

"$VENV_PYTHON" env/scripts/run_opd_experiment.py \
  --preset asym_4_10 --teacher "$TEACHER_CKPT_DIR" \
  --output-dir "$WORK_DIR/opd_runs/asym_4_10" --eval-at-rounds 2 4 10 --dry-run
```

## Key Runtime Notes

- **Why `bootstrap.py` is mandatory**: Isaac Sim 5.1.0 bundles its own CUDA/PyTorch extensions inside Kit. Importing `torch`, `torchvision`, `numpy`, and `gymnasium` before `AppLauncher` prevents ABI/version conflicts.
- **Why `JAX_PLATFORMS=cpu` is set**: `openpi.training.config` imports JAX/Flax dataclasses for config/schema definitions, while all actual policy inference and distillation run on PyTorch CUDA. Forcing JAX to CPU avoids GPU memory pre-allocation conflicts with Isaac Sim PhysX/RTX.
- **Image augmentation warning for downstream distillation**: When training students with `openpi`'s `preprocess_observation_pytorch(..., train=True)`, random crop/rotation/color jitter is applied by default. Disable image augmentation if replicating clean on-policy velocity matching.
