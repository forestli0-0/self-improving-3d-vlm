# VLM 3D 建模强化学习可行性报告

- **项目名称**：Self-Improving 3D Modeling VLM
- **阶段**：Phase 1（可行性调研与技术定型，暂不全面开发）
- **预算上限**：人民币 1,000 元
- **报告日期**：2026-12-14
- **状态标注规范**：本报告严格区分 **[已实测]**、**[已核实（公开来源）]**、**[工程估算]** 与 **[尚未实现]**。

---

## 一、核心结论（先看判断）

1. **技术路线整体可行，但必须修正模型尺寸与算力匹配**：用开源 VLM + Blender 结构化动作空间 + 多视角几何/视觉 Reward + SFT + 多轮 GRPO 训练“真正掌握 3D 建模技能的模型”在 2026 年的技术生态下**具备完整开源工具链**（`ms-swift` / `veRL` + `vLLM` + `Blender 4.2 LTS`）。
2. **27B/32B 直接上 RL 与 RMB 1,000 预算存在硬冲突**：27B–32B 模型仅 BF16 权重即占 54–64 GB，多轮带图 GRPO（需并发 Rollout + 多图 KV Cache + 梯度激活）至少需要 **2×80GB（A800/A100）或 1×H20-141G**，双卡按量约 ¥12.5/小时，1,000 元预算极易在调试阶段耗尽。
3. **最优务实方案**：**Phase 1 以 8B/9B 级开源 VLM（主选 `Qwen/Qwen3-VL-8B-Instruct`，备选 `Qwen/Qwen3.5-9B`，稳健对照 `Qwen/Qwen2.5-VL-7B-Instruct`）在单卡 80GB（A800/H20-96G）上跑通“多轮工具调用 → 轨迹采集 → 真实参数更新 SFT → 真实参数更新 GRPO → 独立测试集定量对比”全闭环**；链路完全稳定后，若仍有预算余额再向 `Qwen/Qwen3.6-27B` 或 `Qwen/Qwen3-VL-32B-Instruct` 迁移。
4. **Antigravity Remote Agent 定位明确**：**[已实测]** 当前沙盒为 2 vCPU / 7.8 GiB RAM / 剩余 19 GB 磁盘 / **无 GPU**，无法存放 16–65 GB 模型权重，也无法执行 VLM 推理或梯度训练；但已实测跑通 Blender 4.2.23 LTS 后台建模与 Cycles CPU 渲染，非常适合作为**研发主机、Blender 动作空间与 Evaluator 验证环境、以及实验调度中心**。

---

## 二、九大核心问题逐项解答

### 问题 1：哪些 Qwen-VL 开放权重模型适合作为基础策略模型？

以下所有型号均 **[已核实（Hugging Face 官方仓库，2026 年 12 月）]**，均为开放权重、非门控（ungated）、支持直接下载权重并获取完整 logits/logprobs 与梯度：

| 模型型号（Hugging Face ID） | 规模 / 架构 | 许可证 | 发布时间 | 核心优势与 3D 建模适配性 | 风险与限制 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen3-VL-8B-Instruct`** *(Phase 1 主推)* | ~8B–9B Dense（ViT + DeepStack + Interleaved-MRoPE） | Apache-2.0 | 2025-05（2025-10 更新） | 原生强化 Visual Agent、Visual Coding 与 2D/3D Grounding；单卡 80GB 可宽裕跑通 LoRA SFT + 多轮 GRPO；生态成熟 | 复杂几何规划上限弱于 27B/32B，需要 SFT 冷启动 |
| **`Qwen/Qwen2.5-VL-7B-Instruct`** *(最稳健基线)* | ~7B Dense（动态分辨率 ViT） | Apache-2.0 | 2025-02 | `veRL`、`ms-swift`、`TRL` 官方多轮多模态 GRPO 适配最成熟、社区坑最少 | 3D 空间推理与代码规划能力弱于 Qwen3-VL / Qwen3.5 |
| **`Qwen/Qwen3.5-9B`** *(高潜力备选)* | ~9B–10B 统一早融合多模态（Gated DeltaNet + Gated Attention） | Apache-2.0 | 2026-03 | 原生统一视觉语言架构，官方称超越 Qwen3-VL，且同时开放 `Qwen3.5-9B-Base` | 混合线性注意力架构（Gated DeltaNet）在部分 RL 框架中的多轮多图适配较新，需先测通 |
| **`Qwen/Qwen3-VL-32B-Instruct`** *(32B 级主力)* | 32B Dense | Apache-2.0 | 2025-05 | 3D Grounding、视觉代码与多轮 Agent 能力强；标准密集架构，RL 稳定性好 | BF16 权重 ~64 GB，多轮带图 GRPO 需 2×80GB 起步 |
| **`Qwen/Qwen3.6-27B`** *(27B 级最强候选)* | 27B Dense 混合架构（Gated DeltaNet + Gated Attention），262K 上下文 | Apache-2.0 | 2026-04 | 原生带 Vision Encoder，Agentic Coding 极强（SWE-bench Verified 77.2%，Terminal-Bench 2.0 59.3%），支持 Thinking Preservation | 无 Base 权重（仅 post-trained）；BF16 权重 ~54 GB，多轮 GRPO 同样需多卡 80GB |
| **`Qwen/Qwen3.5-27B`** | 27B Dense 混合架构 | Apache-2.0 | 2026-03 | 与 Qwen3.6-27B 同架构前代，开源生态支持更早 | 综合 Agentic Coding 指标低于 Qwen3.6-27B |
| **`Qwen/Qwen3.8-27B`** | 27B 级多模态 | Apache-2.0 | 2026-12 | 最新一代 27B 多模态开放权重 | 刚发布，RL 框架与 vLLM 适配可能存在短期兼容风险，不建议作为 Phase 1 首选 |
| **`Qwen/Qwen3-VL-30B-A3B-Instruct`** | 30B MoE（激活 3B） | Apache-2.0 | 2025-11 | Rollout 推理吞吐快 | MoE 显存仍按 30B 总参占用，且 RL 阶段 MoE 路由抖动易导致 KL 发散 |

**其他开放权重对照**：`Gemma4-31B` 在 Agentic Coding 基准（SWE-bench Verified 52.0%）明显弱于 `Qwen3.6-27B`（77.2%）；`InternVL3.5` 虽被 `ms-swift` 支持，但在工具调用与代码生成生态上不如 Qwen-VL 系列成熟。

---

### 问题 2：这些模型能否进行视觉输入、多轮工具调用和参数微调？

**可以，全部满足真实参数更新条件** **[已核实]**：
- **多图视觉输入**：均支持在多轮对话的 `user` / `tool` 消息中动态插入新渲染的场景截图（支持动态分辨率），模型可同时看到「目标参考图」与「当前 Blender 渲染图」。
- **多轮工具调用**：均原生支持标准 OpenAI/Hermes 风格 Function Calling（JSON tool_call / tool_response 模板）及思维链输出。
- **真实参数微调（SFT & RL）**：全部开放 Safetensors 权重，兼容 PyTorch + Hugging Face `transformers` + `peft`（LoRA / QLoRA）+ `ms-swift` / `veRL` / `TRL`，**可直接访问 token-level logits/logprobs 并反向传播更新参数**（完全区别于商业 API 调 Prompt）。
- **关键工程风险提示**：
  - Hugging Face `TRL` 的 `GRPOTrainer` 在 Qwen VLM 多轮工具返回图像时曾出现 `pixel_values` 与 `image_grid_thw` 切片错位问题（`huggingface/trl#6274`），需使用修复后的版本或改用 `ms-swift`。
  - `ms-swift` 原生提供 `MultiTurnScheduler` 支持多轮带环境反馈的 GRPO 训练；`veRL` / `verl-agent` 支持大规模多轮 VLM RL，但 `Qwen2.5-VL` 路径验证最充分，`Qwen3-VL` / `Qwen3.5` 需在 Phase 1 阶段 A 先做 10 步冒烟验证。

---

### 问题 3：如何将 Blender 操作设计成强化学习动作空间？

不能把“造船/造车流程”写死成模板，而应设计**组合式、参数化、有界且可验证的结构化原子动作空间（Tool-Call Action Space）**：

1. **动作表示形式**：模型每轮输出 `<think>...</think>`（可选推理链）+ 严格 JSON Schema 的 `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`。
2. **初期 12 个核心原子工具（对齐任务书第四节）**：
   - **几何创建**：`create_primitive(type, name, location, rotation, scale, params)`、`create_mesh(name, vertices, faces)`（限顶点数上限防 token 爆炸）
   - **空间与编辑**：`set_transform(name, location, rotation, scale)`、`extrude_face(name, face_selector, offset)`、`bevel(name, width, segments)`、`boolean_difference(target, cutter, delete_cutter)`、`add_modifier(name, mod_type, params)`、`delete_object(name)`
   - **观测与交付**：`inspect_mesh(name)`（返回顶点数、面数、包围盒、非流形边数、体积）、`get_scene_state()`（返回所有物体列表与整体包围盒）、`render_scene(views, resolution)`（返回当前多视角渲染图路径并注入下一轮视觉观测）、`export_model(filepath, format="glb")`（同时可作为显式终止信号 `finish_modeling`）
3. **防非法动作与稳定设计**：
   - 参数边界裁剪与 Schema 校验：解析失败或非法参数不崩溃环境，返回结构化 `{"ok": false, "error": "..."}` 给模型自我纠错，同时计入 `invalid_tool_call` 惩罚。
   - 统一世界坐标系规范：强制所有物体归一化于标准尺度（如最长边 ≈ 2.0 单位、底面贴齐 `Z=0`），降低策略探索难度。
   - **最大步数上限（Horizon）**：第一阶段设为 `max_turns = 8~12`，避免超长多图上下文撑爆显存。

---

### 问题 4：如何采集完整的多轮策略轨迹？

构建独立的 **Episode Collector（交互采样器）**，采用「状态机 + 隔离 Blender Worker」架构：

1. **每条 Episode 的完整生命周期**：
   - **Reset**：启动/重置空白 Blender 场景，记录 `initial_scene`，向 VLM 注入系统提示（工具文档）+ 目标 `input_image`。
   - **Step $t = 1 \dots T$**：
     - VLM 接收当前历史上下文（控制保留最近 2–3 张渲染图 + 目标参考图，防止视觉 token 溢出），生成 `assistant_text` 与 `tool_call`。
     - 环境解析并执行 Blender 工具，返回 `tool_result`（文本 JSON + 若调用渲染则返回新图像路径）。
     - **关键**：同步记录每步生成的 `action_token_ids`、`old_logprobs`（RL 阶段）与 `loss_mask`（仅对模型生成的 assistant/tool_call token 计算梯度，对 `tool_response` 与图像 token 置 0！）。
   - **Terminate**：模型调用 `export_model` 或达到 `max_turns` 或连续 3 次致命错误后终止，触发 `Evaluator` 计算几何/视觉/拓扑指标与 `reward`。
2. **统一落盘格式（JSONL + 资产目录）**：每条 Episode 严格记录任务书要求的全部 13 个字段（`episode_id`, `asset_id`, `input_image`, `initial_scene`, `observation_history`, `action_history`, `tool_results`, `intermediate_renders`, `final_model`, `geometry_metrics`, `reward`, `termination_reason`, `model_version`），外加训练必需的 `token_logprobs_ref` 与 `prompt_hash`。
3. **Blender 渲染速度瓶颈处理**：**[已实测]** 当前 2 vCPU 单张 `960×540 @ 32 samples` 耗时 22 秒；但在外部 GPU 节点上（A800/4090），Cycles GPU（OptiX/CUDA）渲染 `512×512 @ 16 samples` 单张仅需 **~0.2–0.5 秒**，多轮 Rollout 吞吐可提升 **40–100 倍**！

---

### 问题 5：如何获得真实策略 Logprobs 并实施 GRPO / PPO？

1. **为什么优先 GRPO 而非 PPO（Phase 1）**：
   - **PPO** 需要额外维护一个同尺寸 Critic（Value）网络，显存翻倍（对 VLM 极不友好），且多模态长轨迹的 Value 函数极难收敛。
   - **GRPO（Group Relative Policy Optimization）** 无需 Critic 网络：对同一个输入任务（目标图片）采样 $G$ 条完整多轮轨迹（Phase 1 建议 $G = 4$ 或 $6$），用每条轨迹最终的标量 Reward $R_i$ 做组内归一化得到优势函数：
     $$A_i = \frac{R_i - \text{mean}(\{R_1, \dots, R_G\})}{\text{std}(\{R_1, \dots, R_G\}) + \epsilon}$$
2. **如何获得真实策略 Logprobs 并处理多轮 Mask**：
   - **Rollout 阶段**：使用本地 `vLLM` / `SGLang`（或 `transformers.generate`）加载当前策略权重采样 $G$ 条多轮轨迹，并开启 `logprobs` 返回（或随后在训练引擎中用当前策略前向重算 `old_logprobs`）。
   - **Action-Only Loss Masking（核心细节）**：在一条多轮对话序列 `[System, Img_target, Act_1, Obs_1(Img_1), Act_2, Obs_2(Img_2), ...]` 中，构造逐 token 掩码 $M_k \in \{0, 1\}$：**仅当 token $k$ 属于策略模型生成的思维链与工具调用（`Act_t`）时 $M_k = 1$；环境返回的 JSON 与渲染图像 token 全部 $M_k = 0$**，确保梯度只更新策略决策，不拟合环境输出。
   - **策略更新与 Reference KL**：使用 **LoRA 权重**更新 Actor；计算参考策略 $\pi_{\text{ref}}$ 的 logprobs 时，只需在同一份基础模型上调用 `model.disable_adapter()` 执行无梯度前向即可，**节省整整一份基础模型显存**！
3. **长轨迹信用分配与防 Reward Hacking**：
   - **信用分配**：Phase 1 先采用 **Trajectory-level GRPO + 步级格式/有效动作塑形**（确保基础收敛），Phase 2 可升级为 `verl-agent` 的 **GiGPO**（步骤级 + 轨迹级双层优势）。
   - **防投机（Reward Hacking）**：
     - 禁止仅靠输出空物体/超大立方体骗取轮廓 IoU：要求几何与多视角视觉指标**乘性门控（Multiplicative Gating）**而非简单线性相加；
     - 引入 **导出成功门控**（未成功导出有效非空 GLB 则几何与视觉分直接归零）；
     - 限制面数爆炸与重复无意义调用（步数与无效调用惩罚）。

---

### 问题 6：如何设计几何质量 Reward？

遵循“**硬门控 + 分层加权 + 人工排序校准**”原则，严禁简单线性相加：

1. **前置规范化（消除位姿/尺度歧义）**：将导出 GLB 与 Ground Truth Mesh 均平移至质心原点、按最大包围盒边长归一化至 $[-1, 1]^3$；必要时允许绕 Z 轴 90° 步进或 ICP 微调对齐（视任务是否要求绝对朝向而定）。
2. **四维指标体系**：
   - **几何质量 $R_{\text{geo}} \in [0, 1]$**：表面均匀采样 $N=4096$ 点计算双向 **Chamfer Distance (CD)** 与 **F-score (@ $\tau=0.05$)**、包围盒长宽高比例误差（L1 误差）、部件质心偏移误差。
   - **视觉质量 $R_{\text{vis}} \in [0, 1]$**：在 4–8 个固定相机视角下计算 **多视角轮廓 IoU（Silhouette IoU）**、归一化 **Depth L1 差异**、**Normal 余弦相似度**（Phase 1 可先落地 Silhouette IoU + Depth，RGB 差异作为辅助项避免光照干扰）。
   - **结构/拓扑质量 $R_{\text{topo}} \in [0, 1]$**：非流形边比例惩罚、翻转法线检查、连通分量合理性、面数区间约束（过低退化或过高冗余均扣分）。
   - **任务效率 $R_{\text{eff}} \in [-0.3, 0.1]$**：有效工具调用率、无效调用惩罚（每次 $-0.05$）、超时/未主动导出惩罚。
3. **门控聚合公式（初版待校准）**：
   $$R_{\text{total}} = \mathbb{I}(\text{export\_ok} \land \text{non\_empty}) \cdot \Big( 0.45 \cdot R_{\text{geo}} + 0.35 \cdot R_{\text{vis}} + 0.20 \cdot R_{\text{topo}} \Big) + R_{\text{eff}}$$
   *若未成功导出合法非空模型，主项直接为 0，仅保留格式与效率微弱梯度信号，杜绝“不建模但零惩罚”的投机行为。*
4. **实验校准机制**：构建 20–30 个由好到差梯度退化的扰动模型样本（精确模型 / 轻微缩放偏移 / 缺部件 / 粗糙方块 / 错误拓扑），人工排序后计算与 $R_{\text{total}}$ 的 **Spearman 秩相关系数**，要求 $\rho \ge 0.85$ 后方可投入 RL 训练。

---

### 问题 7：最低需要什么 GPU、显存和存储？

基于 2026 年主流训练框架（`ms-swift` / `veRL` + LoRA + Gradient Checkpointing + `disable_adapter` 共享 Ref）的 **[工程估算]**：

| 方案档位 | 目标模型 | 最低 GPU 与显存配置 | 最低磁盘存储 | 可执行任务范围 |
| :--- | :--- | :--- | :--- | :--- |
| **方案 1（Phase 1 推荐最低可行）** | `Qwen3-VL-8B-Instruct` 或 `Qwen2.5-VL-7B-Instruct` | **1× A800 80GB / A100 80GB / H20 96GB** | **120–150 GB**（权重 18 GB + 环境 20 GB + 轨迹/渲染图/Checkpoints 80 GB） | 完整跑通：本地推理 + 轨迹采样 + LoRA SFT + **多轮带图 GRPO（G=4~6）** + 独立评测 |
| **方案 2（极限省钱 SFT-only 调试）** | `Qwen3-VL-8B-Instruct` | 1× RTX 4090 24GB（QLoRA 4-bit） | 100 GB | 可跑通推理与 QLoRA SFT；**多轮多图 GRPO 显存极紧，不推荐用于 RL 阶段** |
| **方案 3（27B/32B 进阶档）** | `Qwen3.6-27B` 或 `Qwen3-VL-32B-Instruct` | **2× A800/A100 80GB**（160 GB）或 **1× H20-141G** | **250–300 GB**（权重 55–65 GB + Checkpoints） | 27B/32B LoRA SFT + 小规模多轮 GRPO；**超出 Phase 1 RMB 1,000 预算安全线** |

*注：GPU 节点同时可直接安装 Blender 4.2 LTS 并开启 Cycles CUDA/OptiX 渲染，避免跨机传输渲染图的延迟。*

---

### 问题 8：在 1,000 元人民币预算下，最小可行实验是什么？

**参考市场实时算力价格 [已核实]**：
- 国内算力平台（如 Wisemodel / AutoDL 等）：RTX 4090 24G 约 **¥1.7–¥2.0/卡时**；A800-80G / H20-96G 按量约 **¥5.98–¥6.68/卡时**。
- 海外平台（Thunder Compute / RunPod）：A100 80GB 约 **\$1.09–\$2.09/小时**（约 ¥8–¥15/小时）。

**RMB 1,000 最小可行实验（MVP）设计**：
- **核心模型**：`Qwen/Qwen3-VL-8B-Instruct`（若多轮多图 GRPO 遇到框架兼容阻力，立即回退至 `Qwen/Qwen2.5-VL-7B-Instruct`）。
- **数据集规模**：15 个硬表面 Ground Truth 3D 资产（10 艘不同类型船舶 + 5 辆简化汽车，来自免费开源 CC0 资产与程序化生成），每个资产 4–8 视角；划分为 **12 个训练资产 + 3 个严格独立测试资产**（测试集不参与 SFT 与 RL）。
- **三步走真实训练对比**：
  1. **Base Zero-Shot 基线**：记录未微调 `Qwen3-VL-8B-Instruct` 在 3 个独立测试资产上的导出成功率、Chamfer Distance、F-score、多视角 IoU。
  2. **真实参数更新 SFT（LoRA）**：用 100–150 条经过 Blender 实测校验的多轮轨迹（程序化专家轨迹 + 强模型筛选轨迹）做 3–5 epoch LoRA SFT，保存 Adapter 权重，在独立测试集评测。
  3. **真实参数更新 RL（多轮 GRPO，LoRA）**：基于 SFT 权重，用 `ms-swift`（`MultiTurnScheduler`）执行 50–100 个 RL update steps（每步 batch=4 tasks × G=4 rollouts × max_turns=6），保存 RL Adapter 权重，在独立测试集上定量对比 `Base vs SFT vs SFT+GRPO`。

**RMB 1,000 预算明细（按国内 A800-80G / H20-96G ≈ ¥6.25/小时估算）**：

| 开支项 | 资源与时长 | 预估费用（RMB） | 说明 |
| :--- | :--- | :--- | :--- |
| 1. 环境镜像搭建与工具调用冒烟 | 1× A800-80G × 10 小时 | ¥63 | 安装 PyTorch/vLLM/ms-swift/Blender CUDA、验证模型加载与 logprobs |
| 2. SFT 轨迹生成与校验 + LoRA SFT 训练 | 1× A800-80G × 25 小时 | ¥156 | 生成/筛选 150 条多轮轨迹 + 完成 2–3 轮 SFT 调参 |
| 3. 多轮 GRPO 强化学习实验（含调参与消融） | 1× A800-80G × 75 小时 | ¥469 | 核心预算：跑通多轮带图 GRPO、校准 Reward、完成 2–3 次有效训练 |
| 4. 独立测试集定量评测与复现 | 1× A800-80G × 10 小时 | ¥63 | Base / SFT / RL 三组模型统一多视角评测与可视化 |
| 5. 云盘存储与镜像快照费 | 150 GB × 1 个月 | ¥50–¥80 | 存放权重、轨迹数据与 LoRA Checkpoints |
| 6. 应急冗余 / 备选 27B 单次 SFT 探测 | 预留 | ¥169–¥199 | 应对框架排错、重跑或小规模 Qwen3.6-27B QLoRA SFT 探针 |
| **合计** | **~120 卡时 + 150 GB 存储** | **≤ ¥1,000** | **100% 真实 GPU 参数更新，不挪用 API 充当 RL** |

---

### 问题 9：Antigravity Remote Agent 与外部计算资源的明确分工

基于 **[已实测]** 的 Antigravity 沙盒规格（Debian 12, 2 vCPU, 7.8 GiB RAM, 19 GB 剩余磁盘, 无 GPU, Blender 4.2.23 LTS 已装好, 已装 `numpy/scipy/opencv/pillow`，未装 `torch/transformers/peft/trl`）：

| 模块 / 任务 | 执行环境 | 理由 |
| :--- | :--- | :--- |
| Blender 12 个原子工具封装（`environment/`） | **Antigravity Remote Agent** | 已实测跑通 Blender 4.2.23 LTS，零额外成本完成全部单测 |
| 几何/视觉/拓扑 Evaluator 与 Reward 校准（`evaluator/`） | **Antigravity Remote Agent** | 纯 CPU 几何与图像计算（安装轻量 `trimesh` 即可，不装 CUDA PyTorch） |
| 轨迹数据 Schema、解析器与程序化专家轨迹生成（`dataset/`、`agent/`） | **Antigravity Remote Agent** | 确定性脚本开发与离线格式校验，省下 GPU 租赁时长 |
| 文档、架构、实验日志与 Git 版本管理 | **Antigravity Remote Agent** | 作为研发与代码主控节点 |
| 开源 VLM 权重下载与本地部署（16–65 GB） | **外部 GPU 节点** | 超出当前沙盒 19 GB 剩余磁盘且无 GPU |
| VLM 多轮 Rollout（含 GPU Cycles 极速渲染） | **外部 GPU 节点** | CPU 无法实时推理 8B+ VLM；GPU 渲染比当前 CPU 快 40–100× |
| LoRA SFT 与多轮 GRPO 参数更新训练 | **外部 GPU 节点** | 必须具备 ≥ 80 GB 显存与 CUDA 算力完成真实梯度更新 |
| Base / SFT / RL 独立测试集批量评测 | **外部 GPU 节点** | 统一在同一 GPU 环境下保证推理与指标复现一致 |

---

## 三、技术选型定案（Phase 1）

- **基础策略模型**：主选 **`Qwen/Qwen3-VL-8B-Instruct`**（Apache-2.0）；稳健备选 **`Qwen/Qwen2.5-VL-7B-Instruct`**；进阶目标 **`Qwen/Qwen3.6-27B`**（预算允许或 Phase 2 升级）。
- **训练框架**：主选 **`ms-swift`**（原生 `MultiTurnScheduler` 多轮 GRPO + LoRA + vLLM 采样，对 Qwen-VL 系列支持最快最全）；备选 **`veRL` / `verl-agent`**（适合 Phase 2 多机扩展）。
- **3D 交互环境**：**Blender 4.2.23 LTS**（无头 CLI + 结构化 Python 工具调用，不依赖 MCP）。
- **几何与视觉评测库**：`trimesh` + `scipy.spatial.cKDTree`（Chamfer Distance / F-score）+ `opencv-python` / `numpy`（多视角 Silhouette IoU / Depth 差异）+ Blender `bmesh`（非流形边与法线拓扑检查）。
- **外部算力方案**：国内按量计费 **1× A800 80GB 或 H20 96GB**（~¥6.25/小时），按需开机训练、关机仅付极低存储费。

---

## 四、第一阶段执行清单（下一步行动项）

> 遵守原则：**先在 Antigravity 沙盒零成本把环境、工具、Evaluator、轨迹格式全部测通，再开外部 GPU 机器烧钱训练**，最大化压榨 RMB 1,000 预算。

1. **Step 1（Antigravity，¥0）**：重构目录为任务书第九节结构（`environment/`, `agent/`, `evaluator/`, `dataset/`, `training/`, `scripts/`, `docs/`），清理此前硬编码的固定船舶脚本思路。
2. **Step 2（Antigravity，¥0）**：实现并单元测试 12 个 Blender 原子工具（`environment/tools/`）与多轮状态管理器（`environment/scene_manager/`），确保任意工具序列可复现执行并保存完整轨迹 JSONL。
3. **Step 3（Antigravity，¥0）**：安装轻量 `trimesh`，实现 `evaluator/`（Chamfer Distance、F-score、包围盒比例、多视角 Silhouette IoU、非流形边检测），并用 20 个梯度扰动模型完成 Reward 人工排序校准（Spearman $\rho \ge 0.85$）。
4. **Step 4（Antigravity，¥0）**：准备首批 15 个 Ground Truth 硬表面资产（12 训练 + 3 独立测试）及其 8 视角渲染图，并用程序化方式产出首批 30–50 条合法多轮示范轨迹，验证 SFT 数据格式。
5. **Step 5（外部 1×A800/H20，~¥63）**：租用单卡 80GB GPU 节点，部署 `Qwen3-VL-8B-Instruct` + `ms-swift` + `vLLM` + Blender CUDA，跑通「图片输入 → VLM 多轮自主工具调用 → Blender 执行渲染回传 → 导出 GLB → Evaluator 打分」最小闭环（阶段 B），并记录 Base 基线分数。
6. **Step 6（外部 1×A800/H20，~¥156）**：补齐至 100–150 条多轮 SFT 轨迹，完成一次真实参数更新的 LoRA SFT（阶段 C），在 3 个独立测试资产上对比 `Base vs SFT`。
7. **Step 7（外部 1×A800/H20，~¥469）**：配置 `ms-swift` 多轮 `MultiTurnScheduler` + Action-Only Loss Masking，完成 50–100 steps 真实参数更新的 GRPO 实验（阶段 D），记录真实 Logprobs、KL、Reward 曲线，并在独立测试集上定量对比 `Base vs SFT vs SFT+GRPO`，产出最终 Phase 1 技术报告。
