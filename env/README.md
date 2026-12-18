# 可复现运行环境：IsaacLab Forge 插销任务与 ForceVLA（PyTorch）

本目录提供在 **IsaacLab Forge PegInsert** 任务上运行公开 18 层 ForceVLA 教师模型（`nwang227/forcevla-forge-peginsert-teacher`）、执行对称/非对称深度剪枝与在线策略蒸馏（OPD）所需的完整运行环境与代码。

主要内容包括：
- 锁定的 Python 3.11.9 依赖清单（`requirements.txt` 及 `verified/pip_freeze_reference.txt` 中的 264 项完整快照）。
- 针对上游 `IsaacLab v2.3.2` 的 4 文件精确补丁（`isaaclab_overlay/`，BSD-3-Clause）。
- ForceVLA / OpenPI PyTorch 模型与推理源码（`model_src/`，Apache-2.0），包含 `transformers==4.53.2` 替换补丁、对称深度 `transformer_depth` 与非对称深度 `ReadOnlyKV` 前缀缓存路由支持。
- 环境安装、补丁应用、环境自检、教师下载、剪枝导出、SLEB-V 选层、在线采样标注、OPD 训练、闭环评测与主实验脚本（`scripts/`）以及 44 项 CPU 单元测试（`scripts/tests/`）。
- 容器构建模板（`Dockerfile.example`）与本地环境变量模板（`env.example`）。

---

## 参考运行配置

| 组件 | 验证通过的版本 |
| --- | --- |
| 操作系统 | Ubuntu 22.04 / 24.04 LTS（`x86_64`） |
| GPU 要求 | 支持 Vulkan 与 CUDA 的 NVIDIA RTX / A 系列 GPU（建议显存 ≥ 24 GB，用于 18 层教师 + 4 并行相机环境；NVIDIA 580 系列驱动已验证稳定支持双相机 RTX 渲染） |
| 仿真引擎 | NVIDIA Isaac Sim `5.1.0` 独立发行包（`5.1.0-rc.19+release.26219.9c81211b.gl`） |
| IsaacLab 基线 | `isaac-sim/IsaacLab` 标签 `v2.3.2` + `isaaclab_overlay/` 中的 4 个补丁文件 |
| Python | `3.11.9` |
| PyTorch / CUDA | `torch==2.7.1+cu126`、`torchvision==0.22.1+cu126` |
| Transformers | `transformers==4.53.2` + `model_src/openpi/models_pytorch/transformers_replace/`（5 个文件） |
| 关键依赖 | `safetensors==0.5.3`、`numpy==1.26.4`、`gymnasium==0.29.1`、`scipy==1.15.3`、`jax==0.5.3`、`flax==0.10.2`（`JAX_PLATFORMS=cpu`） |
| 公开教师权重 | ModelScope `nwang227/forcevla-forge-peginsert-teacher`（已更新为 Now 纯视觉 18 层原生 `PI0Pytorch` 合并权重，`2.5 mm XY + Z ±1.0 mm` 闭环 `93.8%`；详见 `../environment.md` 与 `../scene_changes.html`） |

---

## 分步安装指南（Linux x86_64 + NVIDIA GPU）

### 1. 安装系统依赖与 `uv`

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  build-essential git curl ca-certificates \
  libglu1-mesa libice6 libopengl0 libsm6 libxt6 \
  libvulkan1 libgl1 libglib2.0-0
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 准备 Isaac Sim 5.1.0 与 IsaacLab v2.3.2

1. 下载并解压 Linux x86_64 独立版 NVIDIA Isaac Sim 5.1.0 至 `$WORK_DIR/isaac-sim`，确保存在 `$WORK_DIR/isaac-sim/setup_python_env.sh`。
2. 检出精确标签 `v2.3.2` 的上游 IsaacLab：

```bash
cd env
cp env.example local.env
# 按本机磁盘路径编辑 local.env（WORK_DIR、ISAAC_PATH、ISAACLAB_PATH 等）
source local.env
mkdir -p "$WORK_DIR"

git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_PATH"
```

### 3. 创建 Python 3.11.9 虚拟环境

```bash
uv venv --python 3.11.9 "$VENV_DIR"

# 先安装 CUDA 12.6 版 PyTorch
uv pip install --python "$VENV_PYTHON" \
  --index-url https://download.pytorch.org/whl/cu126 \
  'torch==2.7.1+cu126' 'torchvision==0.22.1+cu126'

# 安装锁定依赖
uv pip install --python "$VENV_PYTHON" -r requirements.txt

# IsaacLab 直接从源码导入，补齐其任务注册与数据工具所需依赖
uv pip install --python "$VENV_PYTHON" \
  --build-constraint <(printf 'setuptools==80.9.0\n') \
  setuptools==80.9.0 toml==0.10.2 prettytable==3.18.0 \
  hidapi==0.14.0.post2 flatdict==4.0.1 h5py==3.13.0

# 可选：安装 modelscope 用于下载公开教师模型
uv pip install --python "$VENV_PYTHON" modelscope
```

*(也可以基于 `Dockerfile.example` 构建容器，并挂载 `/isaac-sim` 与 `/workspace/IsaacLab`。)*

### 4. 应用补丁（IsaacLab 4 文件补丁 + `transformers==4.53.2` 5 文件补丁）

```bash
bash scripts/apply_patches.sh --venv-python "$VENV_PYTHON" --isaaclab-dir "$ISAACLAB_PATH"
```

补丁内容说明：
1. **Transformers 模型替换补丁**（`transformers==4.53.2`）：安装 `model_src/openpi/models_pytorch/transformers_replace/` 下的全部 5 个文件（含 `models/siglip/check.py`）。
2. **IsaacLab v2.3.2 补丁**（4 个文件）：
   - `direct/factory/factory_env.py`：暴露逐环境成功标记 `extras["ep_succeeded_vec"]`。
   - `direct/forge/__init__.py`：注册双相机任务 `Isaac-Forge-PegInsert-Camera-Direct-v0`。
   - `direct/forge/forge_env.py`：增加前视/腕部 `TiledCamera` 渲染，计算并暴露 6 维力/力矩观测 `env.unwrapped.noisy_torque`，支持通过 `FORGE_TABLE_USD_PATH` 指定离线桌面 USD 路径。
   - `direct/forge/forge_env_cfg.py`：配置力觉噪声（`ft_force=0.25`、`ft_torque=0.18`）、224×224 双相机参数，以及 `render_interval=decimation`、`scene.clone_in_fabric=False`。

### 5. 下载公开 18 层教师检查点

```bash
"$VENV_PYTHON" scripts/download_teacher.py \
  --output_dir "$TEACHER_CKPT_DIR" \
  --prefetch_tokenizer
```

该命令从 ModelScope 下载 `nwang227/forcevla-forge-peginsert-teacher`（`model.safetensors` 约 13.0 GiB 原生 `PI0Pytorch` 合并权重、`config.json` 与归一化统计文件 `norm_stats.json`），并预缓存 `paligemma_tokenizer.model`（约 4.3 MB）至 `$OPENPI_DATA_HOME/big_vision/`。

> **离线场景资产说明**：首次启动仿真时，Isaac Sim 会从 `ISAAC_NUCLEUS_DIR` / `ISAACLAB_NUCLEUS_DIR` 拉取公开 Forge/Factory USD 资产（`factory_peg_8mm.usd`、`factory_hole_8mm.usd`、`franka_mimic.usd`、`table_instanceable.usd`）。如需离线本地镜像，可通过 `--kit_args` 指定资产根目录，或在 `local.env` 设置 `FORGE_TABLE_USD_PATH`。

### 6. 环境自检

```bash
bash scripts/check_env.sh
```

---

## 最新纯视觉全空间（Now）数据采集与闭环评估

以下脚本直接对应 `../environment.md` 中的最新设定（全桌面 `0.40 × 0.84 m` + Common Home + 零力觉 + `2.5 mm XY + Z ±1.0 mm` 粗锚点），并直接兼容 ModelScope 公开合并权重：

### A. 生成空间隔离网格并采集专家演示（Common Home + 45 步腕部对准）

```bash
# 1. 生成 768 train / 64 val / 64 test 空间不重叠网格用例（CPU）
"$VENV_PYTHON" scripts/collect_pure_vision_demos.py prepare \
  --out ./pure_vision_data/cases.json

# 2. 在 Isaac Sim 中并行采集双目 224×224 RGB 与专家轨迹
bash scripts/run_python.sh scripts/collect_pure_vision_demos.py collect \
  --case-file ./pure_vision_data/cases.json \
  --episodes-dir ./pure_vision_data/episodes \
  --num-envs 16 \
  --out-json ./pure_vision_data/collect_summary.json

# 3. 拟合 8D 状态与 (50, 7) 分步长各向同性 XY 标准化统计量（CPU）
"$VENV_PYTHON" scripts/collect_pure_vision_demos.py fit-stats \
  --case-file ./pure_vision_data/cases.json \
  --episodes-dir ./pure_vision_data/episodes \
  --out-dir ./pure_vision_data
```

### B. 一键闭环评估 ModelScope 最新纯视觉 `PI0Pytorch` 权重

```bash
bash scripts/run_python.sh scripts/eval_pure_vision_pi0.py \
  --checkpoint "$TEACHER_CKPT_DIR" \
  --num-envs 16 \
  --noise-xy-mm 2.5 --noise-z-mm 1.0 \
  --exec-steps 5 --denoise-steps 5 \
  --out-json ./eval_out/pure_vision_2p5mm.json
```

*(不传 `--case-file` 时自动按默认随机种子生成 64 个空间隔离测试格；传 `--noise-xy-mm 0 --noise-z-mm 0` 可评测无噪参考上限。)*

---

## 运行闭环教师评估（历史 ForceVLA 力觉接口）

所有涉及 Isaac Sim 的脚本均需通过 `scripts/run_python.sh` 启动（该脚本先加载 `$ISAAC_PATH/setup_python_env.sh` 并调用 `scripts/bootstrap.py`，确保在 Kit 加载自带库前优先锁定虚拟环境的 `torch==2.7.1+cu126`）：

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

每次环境重置后，评估入口默认先重绘 24 帧（`--reset-renders 24`，不推进物理步进）再读取双路相机图像，以避免读到上一回合末帧缓存；该配置会记录在评估汇总与采样清单的 `reset_renders` 字段中。

### 评估剪枝后的学生检查点

在学生权重目录中与 `model.safetensors` 和 `assets/forge_peg_insert_wrench/norm_stats.json` 同级放置 `pruning_manifest.json`（由 `prune_forge.py` 自动生成）：

```json
{
  "format_version": 1,
  "paired_stacks": true,
  "transformer_depth": 12,
  "keep_layer_indices": [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17]
}
```

`scripts/policy_runtime.py` 会自动检测 `pruning_manifest.json`，并按对称深度（`paired_stacks: true`）或非对称深度（`paired_stacks: false` + `expert_to_vlm_kv_map`）实例化模型。

---

## 准备带标注的 OPD 数据批次

完成环境、教师权重、分词器与仿真资产准备后，可在仓库根目录执行以下步骤（每次导出、采样与标注使用新的输出目录）：

```bash
source env/local.env
OUT="$WORK_DIR/opd_runs/first"

# 全 18 层转换核验：在固定观测与噪声下对比完整 50×32 动作输出（期望最大绝对误差为 0）
"$VENV_PYTHON" env/scripts/prune_forge.py --teacher "$TEACHER_CKPT_DIR" \
  --output "$WORK_DIR/checkpoints/full18" --strategy-name identity --keep-layers {0..17}
"$VENV_PYTHON" env/scripts/verify_full_depth.py --teacher "$TEACHER_CKPT_DIR" --student "$WORK_DIR/checkpoints/full18"

# 导出浅层学生（对称剪枝示例）
"$VENV_PYTHON" env/scripts/prune_forge.py --teacher "$TEACHER_CKPT_DIR" \
  --output "$WORK_DIR/checkpoints/sleb_v_6" --strategy-name sleb_v_6 --keep-layers 0 10 13 14 16 17

# 学生闭环采样（与测试池使用独立种子）
bash env/scripts/run_python.sh env/scripts/eval_forge_peginsert.py \
  --checkpoint "$WORK_DIR/checkpoints/sleb_v_6" --collect-dir "$OUT/samples" --headless \
  --num_envs 4 --start_seeds 2 --start_seed_base 70100 --noise_mode fixed --noise_seed 184001 \
  --action_horizon 5 --denoise_steps 5 --num_steps 200 --summary_path "$OUT/rollout.json"

# 冻结 18 层教师单步速度场标注与读取校验
"$VENV_PYTHON" env/scripts/label_opd.py --samples "$OUT/samples" --teacher "$TEACHER_CKPT_DIR" \
  --output "$OUT/labels" --device cuda:0 --batch-size 1 --verify-count 5
"$VENV_PYTHON" env/scripts/opd_data.py --samples "$OUT/samples" --labels "$OUT/labels" --batch-size 8
```

- **层选择方式（对称与非对称）**：
  - **对称剪枝**：使用 `--keep-layers` 指定递增的 0 起始教师层索引（例如 `--keep-layers 0 6 11 17 --strategy-name uniform_ends_4`）。
  - **非对称剪枝**：同时指定 `--keep-vlm-layers` 与 `--keep-expert-layers`（例如 `--keep-vlm-layers 0 6 11 17 --keep-expert-layers 0 2 4 6 8 9 11 13 15 17 --strategy-name asym_4_10`）；`prune_forge.py` 会在 `pruning_manifest.json` 中记录按原始教师层号就近映射的 `expert_to_vlm_kv_map`，评估与训练共用 `ReadOnlyKV` 只读前缀缓存路由。
- **数据格式**：每条样本 `samples/NNNNNNNN.npz` 保存查询/回合/环境编号、控制步、去噪步索引、双路 224×224 uint8 RGB 图像、14 维状态、文本指令、Euler 时间 `t` 与更新前完整 `x_t`（形状 `50×32`）；对应标签保存 `sample_id` 与 float32 `v_target`（形状 `50×32`）。清单 `manifest.json` 记录运行 ID 与资产 SHA-256 指纹，仅在完整落盘后写出。
- **轻量 CPU 回归测试**：在仓库根目录运行 `JAX_PLATFORMS=cpu PYTHONPATH=env/model_src:env/scripts "$VENV_PYTHON" -B -m unittest discover -s env/scripts/tests -v`（全部 44 项单测使用合成权重在 CPU 上运行，数秒完成）。

---

## 在带标注数据上训练学生模型

使用采集该批样本的同一学生检查点进行参数更新：

```bash
source env/local.env
OUT="$WORK_DIR/opd_runs/first"
"$VENV_PYTHON" env/scripts/train_opd.py \
  --student "$WORK_DIR/checkpoints/sleb_v_6" --samples "$OUT/samples" --labels "$OUT/labels" \
  --output "$OUT/trained" --steps 50 --batch-size 16 --seed 34101 \
  --optimizer adamw --lr 5e-5 --lr-schedule cosine \
  --warmup-steps 20 --schedule-total-steps 500 --min-lr-ratio 0.1 \
  --clip-norm 1.0 --device cuda:0
```

- **训练目标与优化器**：在全部 50 个动作步的前 7 个有效动作通道计算流速度均方误差，复用推理预处理并关闭 Dropout，冻结视觉编码器与词表嵌入层。使用 FP32 主参数更新可训练权重，支持 `--optimizer {adafactor,adamw}`（默认 `adafactor`）与 `--lr-schedule {constant,cosine}`（含 `--warmup-steps`、`--schedule-total-steps`、`--min-lr-ratio`）。
- **可选中间层特征对齐与动态衰减**：在 `label_opd.py` 开启 `--save-aux-features` 缓存教师 LIMoE 与动作专家特征后，可在 `train_opd.py` 启用 `--aux-limoe-weight`（如 `0.05`）与 `--aux-expert-weight`（如 `0.02`），并支持 `--aux-schedule {constant,linear_decay}`（配合 `--aux-hold-steps` 与 `--aux-decay-end-steps` 实现前期保持约束、后期线性衰减至零）。
- **断点续训与多轮迭代**：训练输出 `$OUT/trained/checkpoint` 可直接用于闭环评估与下一轮采样；同目录 `training_state.pt` 保存优化器与调度状态，下一轮将 `--student` 指向新检查点并附加 `--resume` 即可无缝继承状态。

---

## 主实验脚本（基线复现、SLEB-V 与非对称剪枝）

1. **方法一（SLEB-V）逐层贪心选层脚本**（`env/scripts/select_layers_sleb.py`）：在按去噪步与高/低接触力分层的校准集上，逐轮试删剩余各层并移除导致速度场 MSE 增量最小的层，输出首轮单层敏感度与完整迭代日志 JSON，并支持 `--export-student` 直接导出剪枝学生：

```bash
source env/local.env
"$VENV_PYTHON" env/scripts/select_layers_sleb.py \
  --teacher "$TEACHER_CKPT_DIR" --samples "$OUT/samples" --labels "$OUT/labels" \
  --target-depth 6 --objective mse --num-calibration 64 \
  --output "$WORK_DIR/opd_runs/sleb_v_6_report.json" \
  --export-student "$WORK_DIR/checkpoints/sleb_v_6"
```

2. **统一闭环多轮 OPD 主实验脚本**（`env/scripts/run_opd_experiment.py`）：自动串联模型剪枝、10 轮在线采样（每轮 8 回合）、冻结教师打标、OPD 更新（每轮 50 步、有效批量 16）与隔离 100 回合闭环评测。内置 4 个预设对应基线复现（`baseline_12`、`baseline_6`）、方法一（`sleb_v_6`，也支持 `--sleb-report` 直接读取选层结果）与方法二（`asym_4_10`）：

```bash
source env/local.env
# 加 --dry-run 可先预览全部命令，去掉 --dry-run 即正式执行：
"$VENV_PYTHON" env/scripts/run_opd_experiment.py \
  --preset sleb_v_6 --teacher "$TEACHER_CKPT_DIR" \
  --output-dir "$WORK_DIR/opd_runs/sleb_v_6" --eval-at-rounds 2 4 10 --dry-run

"$VENV_PYTHON" env/scripts/run_opd_experiment.py \
  --preset asym_4_10 --teacher "$TEACHER_CKPT_DIR" \
  --output-dir "$WORK_DIR/opd_runs/asym_4_10" --eval-at-rounds 2 4 10 --dry-run
```

---

## 关键运行注意事项

- **为什么必须通过 `bootstrap.py` 启动仿真脚本**：Isaac Sim 5.1.0 内置了自有版本的 CUDA/PyTorch 扩展；在加载 `AppLauncher` 之前先导入虚拟环境的 `torch`、`torchvision`、`numpy` 与 `gymnasium`，可避免动态库 ABI 与版本冲突。
- **为什么需要设置 `JAX_PLATFORMS=cpu`**：`openpi.training.config` 仅借助 JAX/Flax dataclass 定义配置结构，实际策略推理与蒸馏全部在 PyTorch CUDA 上执行；将 JAX 限制在 CPU 可避免与 Isaac Sim PhysX/RTX 争抢显存。
- **图像数据增强说明**：若使用 `openpi` 的 `preprocess_observation_pytorch(..., train=True)`，默认会启用随机裁剪、旋转与颜色抖动；进行纯在策略速度场匹配蒸馏时，应保持 `train=False`（`train_opd.py` 已默认复用推理预处理）。
