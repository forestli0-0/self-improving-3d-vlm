# 实验日志（Experiment Log）

## EXP-001：Phase 1 云端环境可行性与 Blender 最小建模冒烟测试

- **日期**：2026-12-14
- **执行环境**：Debian 12 (bookworm), Intel Xeon 6985P-C (2 vCPU), 7.8 GiB RAM, CPU-only
- **Blender 版本**：Blender 4.2.23 LTS（官方 Linux x64 发行版，`~/.local/bin/blender`）
- **测试脚本**：`scripts/smoke_test.py`（通过 `scripts/run_smoke_test.py` 自动化执行）
- **输出目录**：`experiments/smoke_test/`

### 1. 执行与验证结果

| 验证项 | 结果 | 实测详情 |
| :--- | :--- | :--- |
| 进程正常退出 | **PASS** | `returncode = 0` |
| 有效渲染图片（PNG） | **PASS** | `ship_render.png`，`960×540`，`564,280 bytes`（551.1 KB），人工目视检查构图、光照、阴影与水面反射正常 |
| 有效 `.blend` 文件 | **PASS** | `ship_scene.blend`，文件头 `BLENDER`，`597,568 bytes`（583.6 KB） |
| 有效 `.glb` 文件 | **PASS** | `ship_model.glb`，glTF v2 二进制魔数 `glTF`，`20,076 bytes`（19.6 KB） |
| 重新加载 `.glb` | **PASS** | 独立 Blender 进程导入耗时 `0.528s`，成功还原全部 6 个船舶 Mesh 对象 |

### 2. 场景网格统计

- `ShipHull`（`bmesh` 程序化放样船体）：56 顶点 / 51 多边形（导出 GLB 三角化后 160 顶点 / 108 三角面）
- `CargoCube`（甲板货箱 Cube）：8 顶点 / 6 多边形
- `FunnelCylinder`（倾斜烟囱 Cylinder）：64 顶点 / 34 多边形
- `BridgeCabin`、`Wheelhouse`、`BridgeWindow`（上层建筑与驾驶室窗）：各 8 顶点 / 6 多边形
- `WaterPlane`（水面参考平面，仅用于渲染与 `.blend`，未导出至 `.glb`）：4 顶点 / 1 多边形

### 3. 运行耗时与峰值资源占用（实测）

| 指标 | 实测值 | 说明 |
| :--- | :--- | :--- |
| **总挂钟时间（Wall Time）** | **22.776 s** | 包含 Blender 启动、建模、渲染、保存、导出全过程 |
| ├ 场景构建（`scene_build`） | 0.096 s | 纯 `bpy`/`bmesh` 建模与材质/灯光配置 |
| ├ Cycles CPU 渲染（`render`） | 22.031 s | `960×540`，32 samples，OpenImageDenoise，max_bounces=4 |
| ├ 保存 `.blend`（`save_blend`） | 0.001 s | 写入 XFS 本地卷 |
| └ 导出 `.glb`（`export_glb`） | 0.094 s | 仅导出船舶本体 6 个 Mesh |
| **CPU 时间（User / Sys）** | **40.996 s / 3.188 s** | 平均并行度 ~1.94×（充分跑满 2 vCPU） |
| **峰值常驻内存（Peak RSS）** | **731.54 MB** | 仅占总内存（7.8 GiB）的 **9.2%**，无 OOM 风险 |
| **独立重载 `.glb` 耗时** | **0.528 s** | 启动空场景并执行 `import_scene.gltf` |

### 4. 结论

云端无 GPU 沙盒完全具备执行确定性 Blender Python 建模、Cycles CPU 渲染与 GLB 资产管线的能力。单次渲染耗时 ~22 秒、峰值内存 ~732 MB，为第二阶段引入多视角低采样快速迭代（预计 512×512 @ 16 samples < 6 秒/视角）与 VLM 自动评测奠定了可靠基线。
