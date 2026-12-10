# Paired-Depth Pruning with On-Policy Flow-Velocity Distillation (OPD)

本目录为脱敏后的独立参考包，包含方法伪代码与仿真环境配置说明，不含内部路径、主机信息或私有资产。

## 目录结构

- `opd_pseudocode.txt`：纯文本算法伪代码（不含训练超参数，可直接复制使用）。
- `environment.md`：脱敏后的 Peg-in-Hole 仿真环境规格与 4 处定制项说明（基于公开 IsaacLab Forge PegInsert）。
- `env_patch_pseudocode.py`：在原版 IsaacLab 2.3.2 上复现双相机、6-DOF Wrench 与 200 步回合配置的精简参考代码。
- `env/`：**可直接复现的原版运行环境包**，详见 `env/README.md`：
  - `env/requirements.txt` 与 `env/verified/pip_freeze_reference.txt`：Python 3.11.9 精确依赖锁定（含 `torch==2.7.1+cu126`、`transformers==4.53.2`）。
  - `env/isaaclab_overlay/`：针对公开 `IsaacLab v2.3.2` 的 4 文件精确补丁。
  - `env/model_src/`：脱敏后的 ForceVLA / OpenPI PyTorch 推理代码、配对剪枝深度支持（`transformer_depth`）及 `transformers==4.53.2` 替换补丁。
  - `env/scripts/`：补丁安装（`apply_patches.sh`）、启动包装（`run_python.sh` / `bootstrap.py`）、环境校验（`check_env.sh`）、ModelScope 教师下载（`download_teacher.py`）与闭环评估（`eval_forge_peginsert.py` / `policy_runtime.py`）。
  - `env/Dockerfile.example` 与 `env/env.example`：容器构建与环境变量模板。
- `README.md`：本总览文档（符号定义、算法流程与伪代码）。

本仓现已提供完整的剪枝与在线策略蒸馏（OPD）实现，包括对称配对层剪枝与非对称 VLM/动作专家深度剪枝（`ReadOnlyKV` 最近层前缀缓存路由）、学生闭环采样、冻结教师速度与中间层特征标注，以及支持 Adafactor/AdamW、余弦学习率调度与动态衰减中间层对齐的 OPD 训练器。教师、仅剪枝学生和蒸馏学生共用同一闭环评估入口。[采样与标注](env/README.md#prepare-a-labeled-opd-batch) · [训练与重载](env/README.md#train-a-student-on-a-labeled-opd-batch)

## 公开教师模型

- **ModelScope 公开仓库**：`nwang227/forcevla-forge-peginsert-teacher`（18 层 ForceVLA 教师权重 `model.safetensors`、`config.json` 与归一化统计量 `assets/forge_peg_insert_wrench/norm_stats.json`，不含训练超参数）。
- 可直接使用 `env/scripts/download_teacher.py` 下载，并通过 `env/scripts/eval_forge_peginsert.py` 验证闭环成功率。

## 符号说明

| 符号 | 含义 |
|---|---|
| $v_T, v_S$ | $L$ 层教师策略与剪枝后的 $\|\mathcal{K}\|$ 层学生策略（均为配对 VLM + Flow-Matching 动作专家结构） |
| $\mathcal{K}$ | 保留的层索引集合（$\mathcal{K} \subset \{0,\dots,L-1\},\; \|\mathcal{K}\| < L$），VLM 主干与动作专家共享同一组层号 |
| $\mathcal{E}$ | 交互式控制环境 |
| $o$ | 策略接收的多模态观测 |
| $x_t, t$ | 流匹配去噪过程中的中间噪声动作与时间步 $t \in (0, 1]$ |
| $K_{\text{step}}, H$ | 单次动作块生成的 ODE 去噪步数与实际执行的动作步数（action horizon） |
| $d_{\text{act}}$ | 有效动作维度 |
| $R, N, U$ | 蒸馏轮数、每轮学生采样回合数、每轮参数更新步数 |

## 核心流程

1. **配对层剪枝（Paired Layer Pruning）**：从教师 $v_T$ 的 VLM 主干与动作专家中同步截取同一组保留层 $\mathcal{K}$ 并重新连续编号，保持视觉编码器不变；训练阶段冻结视觉编码器与词表嵌入层。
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
