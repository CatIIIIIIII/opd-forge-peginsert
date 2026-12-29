# Peg-in-Hole 深度剪枝与在线策略蒸馏（OPD）

本仓库面向 **IsaacLab Forge PegInsert** 精密插销任务，提供最新**纯视觉全空间 3D 粗锚点环境设定（Before → Now）**、交互式场景演进可视化（`scene_changes.html`），以及深度剪枝、学生闭环采样、冻结教师原地打标与在线策略蒸馏（On-Policy Distillation, OPD）的完整可复现实现（含基线复现、**SLEB-V 逐层贪心选层**与**非对称剪枝 `ReadOnlyKV` 路由**），不含内部路径、主机信息或私有资产。

## 目录结构

```text
opd-forge-peginsert/
├── README.md                          # 项目总览（最新任务设定、目录说明、符号定义与算法伪代码）
├── scene_changes.html                 # 交互式场景演进可视化（Before → Now，浏览器直接打开）
├── environment.md                     # 最新纯视觉全空间 3D 粗锚点仿真环境规格与 Before → Now 对照表
├── env_patch_pseudocode.py            # 在 IsaacLab v2.3.2 上复现双 224×224 相机、3D 粗锚点、8D 状态与 Live-EE 动作的参考代码
├── opd_pseudocode.txt                 # OPD 算法伪代码纯文本参考
├── opd_kv_counterfactual_guide.md     # 1/3 剪枝（18L→12L）纯 OPD 进阶复现指南：VLM Prefix K/V 蒸馏 + 成对反事实状态一致性（公式、伪代码、超参与消融）
└── env/                               # 完整运行环境与训练/剪枝/评测代码（详见 env/README.md）
    ├── README.md                      # 中文安装、复现、剪枝、蒸馏与主实验脚本使用指南
    ├── Dockerfile.example             # 容器构建模板
    ├── env.example                    # 本地路径与环境变量模板
    ├── requirements.txt               # Python 3.11.9 精确依赖锁定清单
    ├── verified/                      # 264 个运行期依赖的完整冻结参考快照
    ├── isaaclab_overlay/              # 针对 IsaacLab v2.3.2 的 4 文件精确补丁
    ├── model_src/                     # ForceVLA / OpenPI PyTorch 源码与 transformers 4.53.2 补丁
    │   └── openpi/models_pytorch/     # 含对称/非对称深度支持与 ReadOnlyKV 前缀缓存路由
    └── scripts/                       # 全部可执行脚本与单元测试
        ├── apply_patches.sh           # 一键应用 IsaacLab 与 Transformers 补丁
        ├── check_env.sh               # 运行环境与补丁一致性自检
        ├── run_python.sh / bootstrap.py # Isaac Sim 5.1.0 启动包装（优先锁定虚拟环境 PyTorch）
        ├── download_teacher.py        # 从 ModelScope 下载公开 18 层教师模型与分词器
        ├── pure_vision_common.py      # 最新全桌面 40×84 cm + Common Home 纯视觉环境、3D 粗锚点、8D 状态与 Live-EE 编解码
        ├── collect_pure_vision_demos.py # 最新纯视觉数据采集流水线（prepare 网格划分 / collect 专家轨迹采集 / fit-stats 归一化统计）
        ├── eval_pure_vision_pi0.py    # 最新 ModelScope 原生 PI0Pytorch 纯视觉权重闭环评估（默认 2.5 mm + Z ±1.0 mm）
        ├── policy_runtime.py          # 教师/对称学生/非对称学生统一加载与前向推理接口
        ├── eval_forge_peginsert.py    # 闭环评估与在线流状态采样入口（含 reset_renders=24）
        ├── prune_forge.py             # 对称配对层剪枝与非对称 VLM/动作专家剪枝导出
        ├── verify_full_depth.py       # 全 18 层导出零误差数值对齐核验
        ├── select_layers_sleb.py      # 方法一（SLEB-V）：校准集逐层贪心速度误差选层
        ├── flow_sampling.py           # 去噪步轮询采样工具
        ├── label_opd.py               # 冻结 18 层教师单步速度场与中间层特征标注
        ├── merge_captures.py          # 多轮采样与标注数据合并工具
        ├── opd_data.py                # 样本/标签配对读取与 SHA-256 指纹校验
        ├── train_opd.py               # OPD 训练器（Adafactor/AdamW、余弦调度、中间层对齐与动态衰减、续训）
        ├── run_opd_experiment.py      # 基线复现、SLEB-V 与非对称剪枝统一闭环多轮主实验脚本
        └── tests/                     # 9 个测试文件、共 44 项 CPU 单元测试
```

详细安装与命令示例请见 [env/README.md](env/README.md)（[剪枝与采样标注](env/README.md#准备带标注的-opd-数据批次) · [OPD 训练与续训](env/README.md#在带标注数据上训练学生模型) · [主实验脚本](env/README.md#主实验脚本基线复现sleb-v-与非对称剪枝)）。

## 最新任务设定摘要（Now：纯视觉全空间 3D 粗锚点）

- **工作空间与场景变化**（交互演示见 [`scene_changes.html`](scene_changes.html)）：从 Before 的 `10 × 10 cm`（距孔 4.7 cm 起始）扩展至 Now 的全桌面 **`0.40 × 0.84 m`（33.6× 面积）**（`x ∈ [0.28, 0.68] m`，`y ∈ [-0.42, +0.42] m`）+ 固定 **Common Home 公共起始位**（不泄露目标位置），`768 / 64 / 64` 空间网格单元严格隔离划分。
- **模态与相机**：**纯视觉、零力/力矩（`force_inputs = false`）**；沿用 `left_gap` 前视 + `wrist` 腕部双 `224 × 224` RGB 相机（无顶部/高清相机）。
- **防泄露 3D 粗锚点与闭环成功率**：仅向状态输入加噪粗锚点 `mouth_noisy = mouth + noise_3d`（训练 `15%` clean + `85%` `XY R ≤ 6 mm, Z ±3 mm`）；闭环评测采用 **`2.5 mm XY + Z ±1.0 mm`**（为 Before `σ = 1.0 mm` 的 2×），纯视觉闭环成功率 **`93.8%` (`60/64`)**（无噪参考 `96.9%`，`62/64`）。
- **接口与控制**：`8D` 状态 `[p_ee - mouth_noisy (3), hemisphere-aligned q_ee (4), progress min(t/340, 1.0) (1)]`；`7D` Live-EE 查询锚定动作块（`H = 50`，`exec_steps = 5`，`denoise_steps = 5`，`(50, 7)` 分步长各向同性 XY 标准化）；`400` 控制步（15 Hz），固定阻抗增益 `(720, 700, 55)`；文本指令 `"insert peg into socket"`。

## 公开教师模型

- **ModelScope 公开仓库**：`nwang227/forcevla-forge-peginsert-teacher`（已更新为上述 **Now 纯视觉全空间 3D 粗锚点 18 层原生 `PI0Pytorch` 合并权重**：`model.safetensors`、`config.json`、`norm_stats.json`，不含训练超参数）。
- 可直接使用 `env/scripts/download_teacher.py` 下载，并用 `env/scripts/eval_pure_vision_pi0.py` 一键复现 `2.5 mm XY + Z ±1.0 mm` 闭环成功率；完整数据采集流程见 `env/scripts/collect_pure_vision_demos.py`。

## 1/3 剪枝（18L → 12L）纯 OPD 进阶方法与复现指南

在最新纯视觉全空间 3D 粗锚点设定下，仅用流速度 MSE 做 12L 纯 OPD 会受限于 **VLM 视觉梯度衰减** 与 **状态噪声捷径（+5 mm 偏移泄漏达教师 6–7 倍）**。完整方法定义、伪代码、超参、自检标准与消融见 [**`opd_kv_counterfactual_guide.md`**](opd_kv_counterfactual_guide.md)：

1. **逐层 VLM Prefix K/V 特征蒸馏（修视觉）**：冻结 18L 教师仅跑一次 Prefix 前向，对保留层 Post-RoPE 前缀 K/V 施加按层能量归一化的相对 MSE（`kv_weight = 0.5`），消除后期视觉退化与坍缩。
2. **成对反事实状态噪声一致性（掐状态捷径）**：同图复用学生 VLM Prefix K/V，并行对注入 `±6 mm XY / ±3 mm Z` 锚点扰动的状态跑 51-token Action Expert，显式对齐动作变化量 $\Delta v_S \approx \Delta v_T$（`cf_vel_weight = 0.5`, `cf_diff_weight = 20.0`），将状态泄漏从 `-0.07 mm` 压至 **`-0.00 / -0.01 mm`**。
3. **两阶段实测结果（留出 `TEST64`，零 SFT / 零 Reward）**：`clean` **`92.2% (59/64, 0.40 mm)`** · `±2.5 mm` **`89.1% (57/64, 0.43 mm)`** · `±5.0 mm` **`59.4% (38/64, 0.49 mm, 64/64 <5 mm)`** · `blind` **`0.0%`**。

## 符号说明

| 符号 | 含义 |
|---|---|
| $v_T, v_S$ | $L$ 层教师策略与剪枝后的 $\|\mathcal{K}\|$ 层学生策略（均为 VLM + Flow-Matching 动作专家结构） |
| $\mathcal{K}$ | 保留的层索引集合（$\mathcal{K} \subset \{0,\dots,L-1\},\; \|\mathcal{K}\| < L$）；对称剪枝时双分支共享 $\mathcal{K}$，非对称剪枝时分别指定 $\mathcal{K}_{\text{VLM}}, \mathcal{K}_{\text{exp}}$ |
| $\mathcal{E}$ | 交互式控制环境 |
| $o$ | 策略接收的多模态观测 |
| $x_t, t$ | 流匹配去噪过程中的中间噪声动作与时间步 $t \in (0, 1]$ |
| $K_{\text{step}}, H$ | 单次动作块生成的 ODE 去噪步数与实际执行的动作步数（action horizon） |
| $d_{\text{act}}$ | 有效动作维度 |
| $R, N, U$ | 蒸馏轮数、每轮学生采样回合数、每轮参数更新步数 |

## 核心流程

1. **深度剪枝（对称配对剪枝 / SLEB-V / 非对称剪枝）**：从教师 $v_T$ 的视觉语言主干与动作专家中截取保留层并连续重编号，保持视觉编码器不变；非对称剪枝通过 `ReadOnlyKV` 按原始教师层号就近映射共享前缀 KV 缓存；训练阶段冻结视觉编码器与词表嵌入层。
2. **学生在策略采样与均匀时间步记录**：每轮由当前学生 $v_S$ 在环境 $\mathcal{E}$ 中闭环执行；每次动作块推理按 `query_id mod K_step` 轮询选定一个去噪步，记录学生真实访问到的 $(o, x_t, t)$。
3. **冻结教师原地打标**：固定教师 $v_T$，在学生采到的 $(o, x_t, t)$ 上直接查询目标速度场 $v_{\text{target}} = \text{StopGrad}(v_T(o, x_t, t))$，全程无需环境奖励或离线专家演示。
4. **流速度场匹配更新**：在有效动作维度上最小化学生与教师的速度场 MSE，并在多轮之间延续优化器状态：
   $$\mathcal{L}(\theta) = \mathbb{E}_{(o, x_t, t) \sim \mathcal{D}_r}\!\left[\left\|v_{S_\theta}(o, x_t, t)_{[:, :d_{\text{act}}]} - v_T(o, x_t, t)_{[:, :d_{\text{act}}]}\right\|_2^2\right]$$

## 伪代码

```text
Algorithm: Paired-Depth Pruning with On-Policy Flow-Velocity Distillation (OPD)

Input:
  Teacher policy v_T          // L-layer paired VLM + Flow-Matching action expert (frozen)
  Kept layer indices K        // sorted subset of {0, ..., L-1}, |K| < L
  Environment E               // interactive control environment
  Valid action dimension d_act
  Rounds R, rollout budget N, updates per round U, denoise steps K_step, action horizon H

1. Paired Layer Pruning:
   Construct student v_S from v_T by keeping the identical layer subset K in both
   the VLM backbone and the paired action expert (re-indexed to 0, ..., |K|-1),
   while keeping the vision encoder intact.
   Freeze vision encoder and token embeddings; initialize optimizer Opt for v_S.

2. Iterative On-Policy Distillation:
   for round r = 1 to R do
     // (a) Student On-Policy Rollout & Balanced Flow-State Capture
     D_r <- empty buffer
     query_id <- 0
     for episode = 1 to N do
       o <- E.reset()
       while not done do
         x <- Normal(0, I)
         k_sel <- query_id mod K_step                 // uniformly cover all denoise timesteps
         for k = 0 to K_step - 1 do
           t <- 1 - k / K_step
           u <- v_S(o, x, t)
           if k == k_sel then
             D_r.append((o, x, t))                    // store student-visited (o, x_t, t)
           x <- x - (1 / K_step) * u                  // Euler ODE step
         execute first H steps of x in E, update o
         query_id <- query_id + 1

     // (b) Frozen Teacher Velocity Labeling (in-place on student states)
     for each (o, x, t) in D_r do
       v_target <- StopGrad(v_T(o, x, t))             // no reward, no offline demos required

     // (c) Flow-Velocity Matching Update
     for step = 1 to U do
       Sample minibatch B = {(o, x, t, v_target)} from D_r
       L <- Mean_{(o, x, t, v_target) in B} || v_S(o, x, t)[:d_act] - v_target[:d_act] ||_2^2
       Update trainable parameters of v_S via Opt (with gradient clipping)

return distilled pruned student v_S
```
