# 1/3 剪枝 VLA 纯 OPD 恢复方法：VLM Prefix K/V 蒸馏 + 成对反事实状态噪声一致性

本文档总结在 **纯视觉全空间 3D 粗锚点 Peg-in-Hole** 任务上，将 18 层原生 `π0`（PaliGemma 2B VLM + Gemma 300M Action Expert）均匀剪枝 1/3 至 12 层后，在 **零示范 SFT 损失、零 Reward 损失（100% Pure OPD）** 约束下，将学生闭环成功率恢复至接近 18 层教师水平的完整方法、数学定义、两阶段配方、自检标准与消融结果。

> **核心实测结果（18L → 12L，留出 64 场景 `TEST64`，`exec_steps = 5`，`denoise_steps = 5`）**：  
> - `clean (0 mm)`：**92.2% (59/64)**，终点中位 XY 误差 **`0.40 mm`**（18L 教师 `96.9% / 0.40 mm`）  
> - `±2.5 mm XY + Z ±1.0 mm`：**89.1% (57/64)**，终点中位 XY 误差 **`0.43 mm`**（18L 教师 `95.3% / 0.43 mm`）  
> - `±5.0 mm XY + Z ±2.0 mm`：**59.4% (38/64)**，终点中位 XY 误差 **`0.49 mm`**，**64/64 全部进入 `<5 mm`**（18L 教师 `81.2% / 0.43 mm`）  
> - `blind + 5.0 mm XY + Z ±2.0 mm`：**0.0% (0/64)**（确认 100% 纯视觉闭环，无状态捷径）

---

## 1. 问题诊断：为什么纯速度 MSE 的 OPD 恢复受限？

在完成基础 OPD 工程修复（FP32 主权重、解冻多模态投影头 `multi_modal_projector`、冻结 `vision_tower / embed_tokens / lm_head`、执行段 `h0..4` 加权、腕部对准窗口重采样与多轮滑动 Replay）后，仅靠流匹配速度 MSE（$\|v_S - v_T\|_2^2$）的 12L 学生在 `TEST64` 上最高仅达 `clean 79.7% / ±2.5mm 68.8% / ±5.0mm 43.8%`，且在后期轮次容易坍缩（R12 跌至 `45.3% / 39.1%`）。

通过梯度审计与 **Vision-vs-State 敏感度探针**（固定 16 帧腕部精对准观测，分别置零腕部图像或给本体状态加 `+5 mm` 偏移，测 5 步 Euler `h4` 动作变化）定位出两个根本原因：

1. **VLM 视觉梯度衰减与表征退化**：速度 MSE 施加在最末端 `action_out_proj`，反传到 VLM 第 0 层的梯度范数比动作输出头小 **200 倍以上**。剪掉 6 层后的视觉-空间表征长期修不回来，腕部视觉敏感度随轮次反而从教师的 `0.69 mm` 衰减到 `0.47 mm`（`-32%`），Z 轴过早下压偏差翻倍。
2. **状态捷径（State Shortcut）**：VLM 受损而 `state_proj → Action Expert` 链路完好，学生偷懒依赖带噪的粗锚点本体状态。给腕部对齐帧的状态加 `+5 mm` 偏移时，18L 教师动作仅偏移 `-0.01 mm`/query（几乎完全无视锚点噪声），而基线 12L 学生偏移达 **`-0.07 mm`/query（7 倍泄漏）**，闭环累积 40–60 步后直接偏离孔心 `~2.5–3.5 mm`，导致失败样本 100% 停在孔口边缘。

---

## 2. 方法一：逐层 VLM Prefix K/V 特征蒸馏（修视觉）

### 思路
训练时在每张 GPU 上常驻一份冻结的 BF16 18L 教师模型。每个 microbatch 仅对教师运行一次 **Prefix-only 前向**（仅图像 + 文本 token，`use_cache=True`，不运行 Action Expert），取出与学生 12 层一一对应的保留层索引 $\mathcal{K}_{12} = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17]$ 处的 **Post-RoPE 前缀 Key / Value**：

$$\big(K_T^{(\ell)}, V_T^{(\ell)}\big) \in \mathbb{R}^{B \times n_{\text{kv}} \times L_{\text{pref}} \times d_{\text{head}}}, \quad \ell = 0, \dots, |\mathcal{K}|-1$$

### 损失函数
在学生正常联合前向的每一层内（完成 RoPE 之后），直接切片取出前缀部分 $K_S^{(\ell)} = K_{\text{joint}, :, :, :L_{\text{pref}}, :}$、$V_S^{(\ell)} = V_{\text{joint}, :, :, :L_{\text{pref}}, :}$，计算**按教师每层能量归一化的相对 MSE**：

$$\mathcal{L}_{\text{kv}} = \frac{1}{|\mathcal{K}|} \sum_{\ell=0}^{|\mathcal{K}|-1} \frac{1}{2} \left( \frac{\sum m \odot \|K_S^{(\ell)} - K_T^{(\ell)}\|_2^2}{\max(\sum m \odot \|K_T^{(\ell)}\|_2^2,\; \epsilon)} + \frac{\sum m \odot \|V_S^{(\ell)} - V_T^{(\ell)}\|_2^2}{\max(\sum m \odot \|V_T^{(\ell)}\|_2^2,\; \epsilon)} \right)$$

其中 $m \in \{0,1\}^{B \times 1 \times L_{\text{pref}} \times 1}$ 为有效 prefix token 掩码（排除右侧 padding 文本 token），$\epsilon = 10^{-4}$。

### 关键实现要点
- **必须做逐层能量归一化**：PaliGemma 不同深度的 K/V 范数差异显著；若用 raw MSE，深层会主导梯度而浅层仍被饿死。相对归一化后全部 12 层误差均落在同一 `[0, 1]` 尺度。
- **零额外学生前向 & 兼容梯度检查点**：每层 `compute_layer` 只额外返回一个标量 `layer_kv_loss`，在 `torch.utils.checkpoint(..., use_reentrant=False)` 与 DDP 下几乎不增加显存占用，也不需要任何磁盘特征缓存。
- **推荐权重**：$\lambda_{\text{kv}} = 0.5$。

---

## 3. 方法二：成对反事实状态噪声一致性（掐状态捷径）

### 思路
保持同一组图像观测（顶视 + 腕部）与流匹配插值点 $(x_t, t)$ **完全不变**，仅对本体状态前 3 维（末端相对粗锚点位移）注入处于教师训练支持集内的反事实扰动：

$$s_{\text{cf}} = s + \delta, \quad \delta_{xy} \sim \text{UniformDisk}(R = 6.0\,\text{mm}), \quad \delta_z \sim \text{Uniform}[-3.0, +3.0]\,\text{mm}$$

（在归一化状态空间中除以 `state_std[:3]` 叠加到 `state[:, :3]`，四元数与进度维保持不动。）

### 零额外 VLM 算力的成对结构
由于 `π0` 的块注意力掩码中 Prefix（图像 + 文本）永远不关注 Suffix（状态 + 动作），因此 $(o_{\text{img}}, s)$ 与 $(o_{\text{img}}, s_{\text{cf}})$ 拥有**完全一致的 VLM Prefix K/V**：
- **教师侧**：直接复用方法一已算好的 18L Prefix KV 缓存，对 $s$ 和 $s_{\text{cf}}$ 分别调用一次轻量 Action Expert 去噪步（`denoise_step`），得到 $v_T(s)$ 与 $v_T(s_{\text{cf}})$（同路径计算可抵消 BF16 舍入偏差）。
- **学生侧**：在每一层 Attention 内，主分支计算 `[prefix, suffix]` 并产出 `(k_pref, v_pref)`；反事实分支直接复用该 `(k_pref, v_pref)`，仅让 51 个 token 的 `suffix_cf` 并行经过 `Action Expert`（`q_cf` 对 `[k_pref, k_cf]` 做 `51 × (L_pref + 51)` 注意力），在**单次前向内**同时输出 $v_S(s)$ 与 $v_S(s_{\text{cf}})$。该实现在数学上与独立跑两次完整前向严格等价（最大绝对误差 `0.0000000`），仅增加约 15% 计算耗时且几乎不增显存。

### 损失函数（对称速度项 + 显式差值 / 雅可比匹配）

$$\mathcal{L}_{\text{total}} = (1 - w_{\text{cf}})\,\mathcal{L}_{\text{vel}}\big(v_S(s), v_T(s)\big) + w_{\text{cf}}\,\mathcal{L}_{\text{vel}}\big(v_S(s_{\text{cf}}), v_T(s_{\text{cf}})\big) + \lambda_{\text{kv}}\,\mathcal{L}_{\text{kv}} + \lambda_{\text{cf}}\,\mathcal{L}_{\text{cf\_diff}}$$

$$\mathcal{L}_{\text{cf\_diff}} = \mathbb{E}\!\left[ w_h \odot \Big\| \big(v_S(s_{\text{cf}}) - v_S(s)\big)_{[:, :d_{\text{act}}]} - \big(v_T(s_{\text{cf}}) - v_T(s)\big)_{[:, :d_{\text{act}}]} \Big\|_2^2 \right]$$

### 关键实现要点
- **自动分阶段，不伤粗接近**：
  - 远处粗接近期（腕部看不到孔），教师确实依赖状态，$v_T(s_{\text{cf}}) - v_T(s) \neq 0$，学生照学不会破坏接近轨迹；
  - 近处腕部精对准期（腕部看清孔），教师几乎无视状态偏移，$v_T(s_{\text{cf}}) - v_T(s) \approx 0$，$\mathcal{L}_{\text{cf\_diff}}$ 用差值消掉基准动作误差的背景噪音，像手术刀一样直接将学生对状态噪声的敏感度压零。
- **速度项必须对称混合**：取 $w_{\text{cf}} = 0.5$，保证两侧速度项总权重为 `1.0`，避免把速度项放大到 `1.5×` 从而稀释 $\mathcal{L}_{\text{kv}}$。
- **差值权重需按梯度量级标定**：`0.05 mm` 泄漏在归一化速度空间中平方后仅约 `~1e-4`（比 $\mathcal{L}_{\text{vel}}$ 小约 15 倍），需设置 $\lambda_{\text{cf}} = 20.0$ 才能让反事实梯度在 `state_proj` 上与速度项达到约 1:1 相当的驱动力。

---

## 4. 伪代码

```text
Algorithm: Two-Stage Pure OPD with VLM Prefix K/V + Paired Counterfactual Consistency

Input:
  Frozen L-layer teacher v_T, kept layer indices K (|K| < L)
  Pruned |K|-layer student v_S (FP32 master weights for trainable layers;
    vision_tower, embed_tokens, lm_head frozen; multi_modal_projector unfrozen)
  Horizon weights w_h (e.g. 5x on h0..4, mean-normalized to 1)
  Extra padded-dim weight w_extra = 0.05
  Hyperparameters: kv_weight = 0.5, cf_vel_weight = 0.5, cf_diff_weight = 20.0
  Anchor jitter distribution: XY uniform disk R = 6mm, Z uniform [-3mm, +3mm]

Function TrainStep(batch = {(img, s, x_t, t, v_saved)}, use_cf):
  // 1. Frozen Teacher Prefix-only Pass (once per microbatch)
  (teacher_kv_K, pref_pad, pkv_full) <- TeacherPrefixForward(v_T, img, K)

  if use_cf then
    delta_m <- SampleAnchorNoise(R_xy=6mm, Z=3mm)
    s_cf <- s.clone();  s_cf[:, :3] += delta_m / state_std[:3]
    // Reuse pkv_full via lightweight Action-Expert denoise_step
    v_T_ref <- StopGrad(v_T.denoise_step(s,    pref_pad, pkv_full, x_t, t))
    v_T_cf  <- StopGrad(v_T.denoise_step(s_cf, pref_pad, pkv_full, x_t, t))
  else
    s_cf <- None

  // 2. Single-Pass Student Joint Forward
  //    - Computes per-layer normalized relative MSE kv_loss against teacher_kv_K
  //    - When s_cf is not None, reuses student (k_pref, v_pref) for suffix_cf stream
  (v_S, kv_loss, v_S_cf) <- StudentForwardWithKVAndCF(v_S, img, s, s_cf, x_t, t, teacher_kv_K)

  L_vel <- WeightedMSE(v_S, v_saved, w_h, w_extra)

  if use_cf then
    L_cf_vel  <- WeightedMSE(v_S_cf, v_T_cf, w_h, w_extra)
    L_cf_diff <- Mean(w_h * ((v_S_cf - v_S) - (v_T_cf - v_T_ref))[:, :, :d_act]^2)
    L_total <- (1 - cf_vel_weight) * L_vel
             + cf_vel_weight * L_cf_vel
             + kv_weight * kv_loss
             + cf_diff_weight * L_cf_diff
  else
    L_total <- L_vel + kv_weight * kv_loss

  Backprop(L_total), ClipGradNorm(1.0), AdamW.step()
```

---

## 5. 两阶段课程配方与超参数

实测**先修视觉、再掐状态捷径**显著优于从 R0 同步开启两项（早期 VLM 尚未修复时强行去状态依赖会拖慢前几轮收敛）：

| 配置项 | Stage 1（仅方法一：修视觉） | Stage 2（方法一 + 方法二：掐状态捷径） |
|---|---|---|
| 初始化权重 | 剪枝后 12L R0 | Stage 1 最终/最优权重（R12） |
| 训练轮数 × 每轮更新步 | 12 轮 × 150 updates | 6 轮 × 150 updates（每轮评测选优） |
| 每轮采样与 Replay | 64 条轨迹 / 轮，`capture_prob = 0.35`，8 轮滑动 Replay（512 条） | 同左 |
| 关键帧重采样 | 腕部对准窗 `step ∈ [180, 260]` 3×；后期 `step > 260` 0.3× | 同左 |
| 动作加权 | `h0..4` 5×（均值归一化）+ 非激活维 `0.05×` | 同左 |
| 优化器与学习率 | AdamW (`β=(0.9,0.95)`, `wd=0.01`, `clip=1.0`, `global_batch=16`)<br>Cosine `1.5e-5 → 2e-6` | 同左<br>Cosine `8e-6 → 1.5e-6` |
| 蒸馏权重 | `kv_weight = 0.5`，`cf = off` | `kv_weight = 0.5`，`cf_vel_weight = 0.5`，`cf_diff_weight = 20.0` |
| 状态扰动半径 | 无 | `XY` 圆盘 `6.0 mm`，`Z` `±3.0 mm` |

---

## 6. 复现必查自检与诊断指标

1. **数学零误差自检（训练前 1 分钟干跑）**：
   - 18L 教师自比：新前向与原 `PI0Pytorch.forward` 速度输出最大绝对差应为 `0.0000000`，`kv_self ≈ 1.3e-4`；
   - 成对 Suffix 分支 vs 独立全前向 `obs_cf`：最大绝对差应为 `0.0000000`。
2. **Stage 1 健康曲线**：
   - `kv_loss` 应从 R0 初始 `~0.44` 单调下降至 R12 `~0.050`；
   - VLM `layers.0.k_proj` 与 `layers.11.k_proj` 梯度全程保持在 `action_out_proj` 的 `~5–8%`（不再出现 `<0.5%` 的梯度消失）。
3. **Stage 2 健康曲线**：
   - R1–R2 因新开优化器状态且初始 LR 抬升，闭环率可能有短暂回撤，属正常现象；R3–R4 随 Replay 扩充与 LR 降至 `3e-6–4.8e-6` 显著跃升；
   - `mean_vel_loss` 降至 `~0.002–0.003`，`kv_loss` 进一步降至 `~0.044–0.046`，`mean_cf_diff` 从 `~1.4e-4` 压至 `<1.0e-4`。
4. **Vision-vs-State 敏感度探针验收**：
   - 固定 16 帧腕部精对准观测，在相同初始噪声下运行 5 步 Euler，对 `state[0:2]` 加 `+5 mm` 偏移：学生 `h4` 动作偏移均值应从 `-0.06/-0.07 mm` 压至 **`≤ 0.01 mm`**（与 18L 教师一致）。

---

## 7. Peg-in-Hole V4 (`18L → 12L`) 完整消融基准表

全部在严格留出 `TEST64` 上评测（`exec_steps = 5`，`denoise_steps = 5`，零 SFT / 零 Reward）：

| 实验阶段 | 核心改动 | `clean` | `±2.5 mm + Z ±1 mm` | `±5.0 mm + Z ±2 mm` | `blind + 5 mm` | `+5 mm` 状态泄漏 (`x / y`) |
|---|---|---:|---:|---:|---:|---:|
| **18L 教师** | Pure SFT 上限 | 96.9% (`0.40mm`) | 95.3% (`0.43mm`) | 81.2% (`0.43mm`) | 0.0% | `+0.00 / -0.00 mm` |
| **12L R0** | 均匀剪枝、未蒸馏 | — | 0.0% (`311mm`) | 0.0% (`310mm`) | — | — |
| **初版 BF16 OPD** | BF16 主权重、冻结投影头、无 Replay | 26.6% | 28.1% | 28.1% | 0.0% | — |
| **v1 (FP32 修复)** | FP32 主权重 + 解冻投影头 + 3R Replay | 39.1% | 50.0% (`1.32mm`) | 32.8% (`3.15mm`) | 0.0% | — |
| **v2 (OPD 基线)** | `h0..4` 5× + 腕部 3× + 8R Replay + Cosine LR | 79.7% (`0.42mm`) | 68.8% R10 *(R12 跌至 45.3%)* | 43.8% R10 (`2.41mm`) | 0.0% | `-0.07 / -0.07 mm` |
| **v3 (+方法一)** | +12 层 VLM Prefix K/V (`kv_w = 0.5`) | 78.1% R12 (`0.47mm`) | **78.1% R10** / **73.4% R12** | **46.9% R12** (`2.06mm`, 64/64 `<5mm`) | 0.0% | `-0.05 / -0.07 mm` |
| **v4 (+方法一+二, Stage-2 R4)** | 续跑叠加成对反事实状态一致性 (`cf_diff_w = 20`) | **92.2%** (`59/64`, **`0.40mm`**) | **89.1%** (`57/64`, **`0.43mm`**) | **59.4%** (`38/64`, **`0.49mm`**, 64/64 `<5mm`) | **0.0%** | **`-0.00 / -0.01 mm`** |
