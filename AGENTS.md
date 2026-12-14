# AGENTS.md — 工程协作与智能体运行规范

本项目目标为构建 **Self-Improving 3D Modeling Agent**：根据参考图片自主生成确定性 Blender Python 脚本、在无头环境中构建与渲染 3D 模型、并通过多视角自动评价进行迭代修正。

## 1. 工程铁律

1. **确定性脚本优先**：所有 3D 建模、材质、相机、灯光、保存与导出操作必须通过可复现的 Blender Python (`bpy` / `bmesh`) 脚本完成，禁止依赖交互式 GUI 状态或不可复现的随机操作。
2. **禁止引入非必要外部依赖**：不得将 MCP 作为核心执行路径的必要依赖；Blender 任务统一通过标准 CLI (`blender --background --factory-startup --python ...`) 调度。
3. **无 GPU 与低资源约束**：当前云端沙盒为 CPU-only（2 vCPU / 7.8 GiB RAM）。渲染统一使用 `CYCLES` + `CPU` + `OPENIMAGEDENOISE`，默认控制采样数（预览 16–32 samples，终稿 48–64 samples），禁止无限制并发渲染。
4. **实测为准**：严禁虚构命令执行结果、渲染耗时、峰值内存或文件校验状态。每次修改建模/评测代码后必须实际执行自动化测试并记录至 `docs/experiment_log.md`。
5. **预算与基础设施红线**：第一阶段预算上限 RMB 1,000，不训练模型、不购买商业资产、不租用 GPU 云主机。

## 2. 目录职责

- `agent/`：迭代规划器、提示词模板、代码生成与误差修正逻辑。
- `blender/`：可复用几何模块（船体放样、上层建筑、材质库、多视角相机与渲染封装）。
- `evaluator/`：渲染图与参考图的多视角自动评测模块（轮廓 IoU、边缘相似度、VLM 结构打分）。
- `dataset/`：参考图片与基准测试用例元数据（不含大体积商业资产）。
- `experiments/`：按实验编号归档的 `.blend`、`.glb`、渲染图及 JSON 指标报告。
- `scripts/`：环境初始化脚本（`setup_env.sh`）、冒烟测试（`smoke_test.py`）与自动化测试入口（`run_smoke_test.py`）。
- `docs/`：环境报告、架构设计、实验日志。

## 3. 常用命令

```bash
# 1. 初始化/校验 Blender 无头环境
bash scripts/setup_env.sh

# 2. 运行端到端自动化冒烟测试（建模 + 渲染 + 保存 .blend + 导出/重载 .glb + 资源统计）
python3 scripts/run_smoke_test.py
```
