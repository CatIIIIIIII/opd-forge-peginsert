# Desensitized Simulation Environment Specification (Peg-in-Hole · Pure-Vision Noisy-Anchor Setting)

本文档给出与算法配套的**脱敏后最新 Peg-in-Hole 仿真环境规格**。底层任务与 3D 资产均基于 NVIDIA 开源的 IsaacLab 标准基准（BSD-3-Clause），不包含任何私有 CAD 模型、内部路径、主机信息或训练超参数。

> **核心升级摘要（Before → Now，详见交互式可视化 `scene_changes.html`）**：
> 1. **工作空间与场景变化**：从 Before 的 `±5 cm`（`10 × 10 cm`，距孔 4.7 cm 起始）扩展至 Now 的全桌面 **`40 × 84 cm`（面积 33.6×）** + 固定 **Common Home 公共起始位**（水平接近跨度 `202–562 mm`，不泄露目标位置）。
> 2. **纯视觉无力觉**：移除 6-DOF 力/力矩（Wrench）输入（`force_inputs = false`），保持双目 `224 × 224` RGB（`left_gap` 前视 + `wrist` 腕部）不变，不增加顶部或高清相机。
> 3. **3D 加噪粗锚点（防目标泄露，难度为 Before 的 2×）**：状态中仅提供带 3D 误差的粗锚点 `mouth_noisy = mouth + noise_3d`（模拟上游 3D/6D 粗位姿估计）；相对 Before 的 `σ = 1.0 mm` 高斯噪声，闭环采用 **`2.5 mm XY + Z ±1.0 mm`** 评测（纯视觉闭环成功率 **`93.8%`**，`60/64`）。
> 4. **8D 本体+进度状态 & Live-EE 分步长归一化动作空间**：采用 8 维状态（含归一化进度 `t / 340`）与实时末端（Live-EE）查询锚定的 7 维动作块（`H = 50`），按预测步长 `h ∈ [0, 49]` 做各向同性 XY 标准化以保留亚毫米近距精度。

---

## 1. 基础运行依赖与模型底座

> **可复现运行环境包**：参见同目录 `env/README.md`（含锁定版 `requirements.txt`、`Dockerfile.example`、`IsaacLab v2.3.2` 4 文件补丁、`OpenPI` PyTorch 模型代码及 `transformers==4.53.2` 替换补丁）。

| 组件 | 已验证版本 / 规格 |
|---|---|
| 操作系统与架构 | Linux `x86_64`（Ubuntu 22.04 LTS） |
| 硬件要求 | NVIDIA CUDA / RTX GPU（支持 Vulkan 渲染，建议 >= 24 GB 显存） |
| 仿真器 | NVIDIA Isaac Sim `5.1.0`（standalone） |
| 任务框架 | NVIDIA IsaacLab `2.3.2` + `env/isaaclab_overlay/`（4 文件补丁） |
| Python / 深度学习框架 | Python `3.11.9`，`torch==2.7.1+cu126`，`torchvision==0.22.1+cu126`，`transformers==4.53.2` |
| 策略底座（最新纯视觉设定） | 原生 OpenPI `π0`（`lerobot/pi0_base`，18 层 PaliGemma-3B + Gemma-300M 动作专家，`PI0Pytorch`，零力觉分支；支持配对层剪枝 `transformer_depth`） |

---

## 2. 基础任务与全桌面工作空间

基于 IsaacLab 内置的 **Forge PegInsert** 任务（继承自 `Factory` 的 `PegInsert`）：

- **公开资产**：`ISAACLAB_NUCLEUS_DIR/Factory/` 下的标准资产（均未修改）
  - 机械臂：`franka_mimic.usd`
  - 手持插销：`factory_peg_8mm.usd`（8 mm 圆柱销，高度 50 mm）
  - 固定底座：`factory_hole_8mm.usd`（8 mm 孔底座，孔口带约 1.8 mm 倒角）
- **文本指令**：`"insert peg into socket"`
- **全桌面工作空间与空间不重叠划分**：
  - 底座随机范围覆盖完整桌面合法区域 **`0.40 × 0.84 m`**（`x ∈ [0.28, 0.68] m`，`y ∈ [-0.42, +0.42] m`），训练 / 验证 / 测试按空间网格单元严格隔离（disjoint spatial cells，`768 / 64 / 64`）。
- **公共起始位（Common Home Reset）**：
  - 所有回合重置到完全一致的 Panda 准备关节角、零关节速度与固定 nullspace 目标；在首帧采样前物理闭合夹爪并静置夹稳插销，**严禁在 `t = 0` 前执行任何依赖目标底座位置的 IK 或预对准动作**。
- **保持原版默认的基础物理参数**：
  - 仿真步长 `sim.dt = 1/120 s`，`decimation = 8`（控制频率 15 Hz）；原始摩擦、质量与任务成功判据不变。

---

## 3. 相对原版 IsaacLab 的 5 处核心定制项

参考精简实现见同目录 `env_patch_pseudocode.py`：

### (1) 双 RGB 相机（保持原版 `224 × 224` 相机与外参，不增加顶部或高清相机）
- 固定前视相机（`front_camera`，`/World/envs/env_.*/FrontCamera`）与腕部相机（`wrist_camera`，`/World/envs/env_.*/Robot/panda_hand/WristCamera`）。
- 共同内参：`TiledCameraCfg`，分辨率 `224 × 224`，`data_types = ["rgb"]`，`focal_length = 24.0`，`focus_distance = 400.0`，`horizontal_aperture = 20.955`。
- 渲染设置：`sim.render_interval = decimation`，`scene.clone_in_fabric = False`，`antialiasing_mode = "Off"`。
- **相机外参**：
  - **前视相机（`left_gap`，world 坐标系）**：`pos = (0.92, -0.18, 0.25)`，光轴指向 `(0.57, 0.0, 0.04)`，向上参考轴 `+Z`。
  - **腕部相机（`panda_hand` 局部坐标系，ROS 约定）**：`pos = (0.08, 0.0, 0.035)`，光轴指向 `(0.0, 0.0, 0.125)`。

### (2) 3D 加噪粗锚点（去精确目标泄露）
- 每回合重置时，仅向策略暴露加噪后的 3D 粗锚点 `mouth_noisy = mouth_true + noise_3d`（机器人基座坐标系）：
  - **数据采集 / 训练分布**：`15%` 零噪声 `(0, 0, 0)` + `85%` `XY` 均匀圆盘 `R ≤ 6.0 mm`、`Z` 均匀分布 `[-3.0, +3.0] mm`（平均 `XY ≈ 3.4 mm`，`|Z| ≈ 1.3 mm`）。
  - **闭环噪声评测协议（相对 Before 默认 `σ = 1.0 mm` 噪声约 2×）**：
    - **`2.5 mm XY + Z ±1.0 mm`**：`XY` 固定半径 `2.5 mm` 随机方向 + `Z ∈ {-1.0, +1.0} mm`（总 3D 误差 `2.69 mm`，单侧超 8 mm 孔倒角 1.8 mm 约 `1.4×`）。
    - 另保留零噪声 `clean` `(0.0 mm, 0.0 mm)` 作为无误差参考上限。

### (3) 8 维纯视觉本体 + 进度状态向量（零力/力矩）
策略不接收任何力/力矩传感器通道（`force_inputs = false`），状态向量为 **8 维 `float32`**（输入网络前按训练集统计量标准化并零填充至 32 维）：

| 维度 | 名称 | 定义 |
|---|---|---|
| `state[0:3]` | `p_ee - mouth_noisy` | 当前末端指尖中心相对 3D 加噪粗锚点的位置（机器人基座坐标系，m） |
| `state[3:7]` | `q_ee` | 半球符号规范化后的末端四元数 `wxyz`（统一约束 `q[1] >= 0` 以消除 `q/-q` 双覆盖跳变） |
| `state[7]` | `progress` | 归一化任务进度 `min(t / 340.0, 1.0)` |
| `state[8:32]` | padding | 严格置 `0.0`（无力觉、无额外特权特征） |

### (4) Live-EE 查询锚定动作空间 + 按预测步长各向同性 XY 归一化
- 每次推理预测 `H = 50` 步连续动作块（`d_act = 7`），闭环执行前 `exec_steps = 5` 步，流匹配去噪步数 `denoise_steps = 5`。
- **实时末端（Live-EE）相对编码**：在查询步 `t` 以当前实时末端位姿 `(p_ee[t], R_ee[t])` 为锚点，将未来第 `h ∈ [0, 49]` 步目标位姿 `(p_cmd[t+h], R_cmd[t+h], grip[t+h])` 编码为：
  - `Δp[h] = p_cmd[t+h] - p_ee[t]`（3D 相对平移）
  - `Δr[h] = rotvec(R_cmd[t+h] · R_ee[t]⁻¹)`（3D 相对旋转向量）
  - `grip[h]`（1D 夹爪目标）
- **按预测步长（Per-Horizon-Step）各向同性 XY 标准化（`shape = (50, 7)`）**：
  - 仅在训练集上按每个未来步长 `h` 单独统计 `action_mean[h]` 与 `action_std[h]`，其中 `XY` 合并为各向同性标准差 `std_xy[h] = sqrt(0.5 * (std_x[h]² + std_y[h]²))`，并施加下限保护（位置 `1e-3 m`，旋转与夹爪 `1e-2`）。
  - 该设计避免近距 `h = 0..4`（`std_xy ≈ 2.2–7.8 mm`）的精细视觉纠偏信号被远距飞行 `h = 49`（`std_xy ≈ 69 mm`）的全局方差淹没。

### (5) 400 步全流程控制、固定阻抗增益与 45 步腕部对准窗口
- **回合长度**：`400` 控制步（`15 Hz`，约 `26.7 s`，由 `episode_length_s = (400 - 0.5) * decimation * sim.dt` 控制）。
- **固定末端阻抗增益**：推理阶段统一使用固定 OSC 增益 `(g_xy, g_z, g_rot) = (720.0, 700.0, 55.0)`，不依赖分阶段特权状态切换。
- **两阶段接近与腕部对准轨迹（专家参考结构）**：
  - `t = 0..189`：从公共起始位下降至安全高度 `z = 0.22 m`，飞至加噪粗锚点上方悬停位 `p_pre_noisy = (mouth_noisy_x, mouth_noisy_y, mouth_noisy_z + offset + 16 mm)`。
  - `t = 190..234`（45 步）：在腕部相机清晰视野下做平滑 3D 视觉对准，消除 `R ≤ 6 mm / Z ±3 mm` 偏移到达真实孔口正上方。
  - `t = 235..399`：柔顺螺旋插入并保持。

---

## 4. 场景变化对照汇总（Before → Now）

> **交互式可视化**：直接用浏览器打开同目录 [`scene_changes.html`](scene_changes.html)，可交互查看（1）`Before (10 × 10 cm)` vs `Now (40 × 84 cm + Common Home)` 工作空间与轨迹对比、（2）按真实毫米比例绘制的 8 mm 孔 / 1.8 mm 倒角与 `2.5 mm XY + Z ±1.0 mm` 噪声尺度对比、（3）完整环境与接口变更清单。

| 维度 | Before（小空间力觉设定） | **Now（全空间纯视觉 3D 粗锚点设定）** |
|---|---|---|
| 机械臂 / 销孔 USD / 公差 | Franka + 8 mm Peg/Hole | **不变** |
| 工作空间与起始位 | `10 × 10 cm`（`±5 cm`），距孔 4.7 cm 起始 | **全桌面 `40 × 84 cm`（33.6× 面积）+ Common Home 公共起始位（202–562 mm）** |
| RGB 视觉输入 | `left_gap` + `wrist` (`224×224`) | **不变**（`left_gap` + `wrist`, `224×224`） |
| 力/力矩输入 | 6-DOF Wrench（`14D` 状态） | **纯视觉零力觉（`force_inputs = false`）** |
| 目标位置输入 | `σ = [1, 1, 1] mm` 高斯噪声（均值 XY ≈ 1.25 mm） | **3D 加噪粗锚点 `mouth_noisy`**（评测 **`2.5 mm XY + Z ±1.0 mm`**，为 Before 的 2×；训练 `R≤6 mm, Z±3 mm`） |
| 状态维度 | `14D`（含 6-DOF Wrench） | **`8D`**（`[p_ee - mouth_noisy, q_ee, progress]`） |
| 动作编码与归一化 | 全局标量 Z-Score | **Live-EE 查询锚定 + `(50, 7)` 分步长各向同性 XY 标准化** |
| 回合长度 / 增益 | 200 步 | **400 步 / 固定增益 `(720, 700, 55)` + 45 步腕部对准窗口** |
| 动作块 / 去噪步 | `horizon=50, exec=5, denoise=5` | `horizon=50, exec=5, denoise=5` |
| 文本指令 | `"insert peg into socket"` | `"insert peg into socket"` |

### 4.1 闭环参考成功率（64 空间隔离测试格，纯视觉零力觉）

| 闭环评测条件 | 相对 Before `σ = 1.0 mm` 倍率 | **Now 闭环成功率** | 说明 |
|---|---:|---:|---|
| **`2.5 mm XY + Z ±1.0 mm`** | **~2.0×** | **`93.8%`** (`60/64`) | **标准噪声评测**，跨倒角误差下保持高成功率 |
| `Clean` (`0.0 mm, 0.0 mm`) | 0× | **`96.9%`** (`62/64`) | 无噪锚点参考上限 |

> **可执行脚本与公开权重**：
> - 最新纯视觉环境与专家轨迹采集：`env/scripts/collect_pure_vision_demos.py`（`prepare` / `collect` / `fit-stats`）与共享模块 `env/scripts/pure_vision_common.py`。
> - ModelScope 公开仓库 `nwang227/forcevla-forge-peginsert-teacher` 已更新为上述 **Now 纯视觉全空间 3D 粗锚点 `PI0Pytorch` 合并权重**（`model.safetensors`、`config.json`、`norm_stats.json`），可通过 `env/scripts/download_teacher.py` 下载，并用 `env/scripts/eval_pure_vision_pi0.py` 一键跑闭环评测。
