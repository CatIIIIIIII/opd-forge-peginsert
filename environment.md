# Desensitized Simulation Environment Specification (Peg-in-Hole)

本文档给出与算法配套的**脱敏后仿真环境说明**。底层任务与 3D 资产均基于 NVIDIA 开源的 IsaacLab 标准基准（BSD-3-Clause），不包含任何私有 CAD 模型或内部场景。

## 1. 基础运行依赖与可直接安装的环境包

> **完整可运行环境已随包提供**：请参见同目录 `env/README.md`，其中包含精确的 `requirements.txt`、`Dockerfile.example`、`IsaacLab v2.3.2` 4 文件补丁、`ForceVLA` PyTorch 代码及 `transformers==4.53.2` 替换补丁、ModelScope 公开教师下载脚本（`nwang227/forcevla-forge-peginsert-teacher`）与闭环评估脚本。

| 组件 | 已验证版本 / 要求 |
|---|---|
| 操作系统与架构 | Linux `x86_64`（Ubuntu 22.04 LTS） |
| 硬件要求 | NVIDIA CUDA / RTX GPU（支持 Vulkan 渲染，建议 >= 24 GB 显存） |
| 仿真器 | NVIDIA Isaac Sim `5.1.0`（standalone） |
| 任务框架 | NVIDIA IsaacLab `2.3.2` + `env/isaaclab_overlay/`（4 文件补丁） |
| Python / 深度学习框架 | Python `3.11.9`，`torch==2.7.1+cu126`，`torchvision==0.22.1+cu126`，`transformers==4.53.2`（需执行 `env/scripts/apply_patches.sh`） |
| 公开教师模型 | ModelScope `nwang227/forcevla-forge-peginsert-teacher`（18 层 ForceVLA，`forcevla_forge_lora_concat_stage2_wrench`） |

## 2. 基础任务（开源标准默认项）

基于 IsaacLab 内置的 **Forge PegInsert** 任务（继承自 `Factory` 的 `PegInsert`）：

- **公开资产**：`ISAACLAB_NUCLEUS_DIR/Factory/` 下的标准资产
  - 机械臂：`franka_mimic.usd`
  - 手持插销：`factory_peg_8mm.usd`（8 mm 圆柱销，高度 50 mm）
  - 固定底座：`factory_hole_8mm.usd`（8 mm 孔底座）
- **文本指令**：`"insert peg into socket"`
- **保持原版默认的参数**：
  - 物理仿真步长：`sim.dt = 1/120 s`，`decimation = 8`（控制频率 15 Hz）
  - 初始末端位姿与随机化：`hand_init_pos = [0.0, 0.0, 0.047]` m（相对底座口沿），`hand_init_pos_noise = [0.02, 0.02, 0.01]` m，`hand_init_orn = [3.1416, 0.0, 0.0]`，`hand_init_orn_noise = [0.0, 0.0, 0.785]` rad
  - 固定底座与夹持物随机化：`fixed_asset_init_pos_noise = [0.05, 0.05, 0.05]` m，偏航角 `[0, 360]` 度；`held_asset_pos_noise = [0.003, 0.0, 0.003]` m
  - 物理材质、质量微扰、控制器增益、死区随机化及任务成功判据（`success_threshold = 0.04`，`engage_threshold = 0.9`）

## 3. 相对原版 IsaacLab 的 4 处定制项

原版 `Isaac-Forge-PegInsert-Direct-v0` 仅提供状态观测且不含相机。本环境在此基础上增加了以下 4 处可复现定制（参考代码见同目录 `env_patch_pseudocode.py`）：

### (1) 双 RGB 相机变体
- 新增固定前视相机（`front_camera`，挂在 `/World/envs/env_.*/FrontCamera`）与腕部相机（`wrist_camera`，挂在 `/World/envs/env_.*/Robot/panda_hand/WristCamera`）。
- 共同参数：`TiledCameraCfg`，分辨率 `224 x 224`，`data_types = ["rgb"]`，针孔内参 `focal_length = 24.0`、`focus_distance = 400.0`、`horizontal_aperture = 20.955`。
- 渲染设置：`sim.render_interval = decimation`，`scene.clone_in_fabric = False`（保证多环境 USD 相机 prim 可见），关闭抗锯齿（`antialiasing_mode = "Off"`），输出归一化 RGB 或 `uint8` 图像。

### (2) 相机外参（评估/蒸馏视角）
- **前视相机（world 坐标系）**：
  - 位置：`pos = (0.92, -0.18, 0.25)`
  - 朝向：光轴指向工作空间目标点 `(0.57, 0.0, 0.04)`，向上参考轴为世界 `+Z`
- **腕部相机（`panda_hand` 局部坐标系，ROS 相机约定）**：
  - 位置：`pos = (0.08, 0.0, 0.035)`
  - 朝向：光轴指向夹爪前方目标点 `(0.0, 0.0, 0.125)`

### (3) 6-DOF 力/力矩（Wrench）观测与降噪
- 仿真内对 6 维力/力矩平滑系数保持 `ft_smoothing_factor = 0.25`，在原版仅暴露 3 维 `ft_force` 的基础上，额外暴露加噪后的 3 维力矩 `noisy_torque = force_sensor_smooth[:, 3:6] + N(0, ft_torque^2)`。
- 观测噪声配置：
  - `obs_rand.ft_force = 0.25`（原版默认 `1.0`）
  - `obs_rand.ft_torque = 0.18`
- 策略输入的 14 维本体/力觉状态向量布局（`float32`）：
  - `state[0:3]`：相对固定底座的指尖位置（`fingertip_pos_rel_fixed`）
  - `state[3:7]`：指尖四元数（`fingertip_quat`）
  - `state[7:10]`：3 维接触力（`ft_force`）
  - `state[10:13]`：3 维接触力矩（`ft_torque`）
  - `state[13]`：保留位（置 `0.0`）

### (4) 回合长度与策略交互超参
- **回合长度**按 200 个实际控制步配置。IsaacLab v2.3.2 先递增计数器，Factory 在 `ceil(episode_length_s / step_dt) - 1` 步超时。入口因此使用 `episode_length_s = (200 + 0.5) * step_dt`，回合结束时记录成功标记和实际步数。参考包原先的 `-0.5` 按该计数顺序对应 199 步。[上游计数顺序](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/direct_rl_env.py) · [Factory 超时判据](env/isaaclab_overlay/source/isaaclab_tasks/isaaclab_tasks/direct/factory/factory_env.py)
- **动作空间**：7 维（前 3 维相对位置目标，中 3 维姿态目标，第 7 维任务状态量；有效维度 `d_act = 7`）。
- **动作块与去噪步数**：`action_horizon = 5`（每次推理连续执行 5 步），`denoise_steps = 5`。

## 4. 变更对照汇总

| 维度 | 原版 IsaacLab Forge PegInsert | 当前实验设置 |
|---|---|---|
| 机械臂 / 销孔 USD / 公差 | Franka + 8mm Peg/Hole | 不变 |
| 初始位姿与随机化 / 摩擦 / 成功阈值 | 原版默认 | 不变 |
| RGB 视觉输入 | 无 | 前视 + 腕部双 `224x224` 相机（自定义侧视/腕部外参） |
| 力觉观测与噪声 | 仅 3 维力，`ft_force = 1.0` | 6-DOF Wrench，`ft_force = 0.25`, `ft_torque = 0.18` |
| 单回合步数 | 150 步（10.0 s） | 200 步（~13.3 s） |
| 策略动作块 / 去噪步 | — | `action_horizon = 5`, `denoise_steps = 5` |
