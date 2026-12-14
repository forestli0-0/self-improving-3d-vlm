# 环境探测与可行性报告

- **探测日期**：2026-12-14
- **运行环境**：Google Antigravity Remote Agents 云端沙盒环境

## 1. 硬件与操作系统实测结果

| 探测项 | 实测结果 | 工程影响评估 |
| :--- | :--- | :--- |
| **操作系统与内核** | Debian GNU/Linux 12 (bookworm)，Linux `6.12.117+` `x86_64` | 主流 Linux 发行版，glibc 2.36（满足 Blender 4.2 LTS 要求的 glibc 2.28+） |
| **CPU** | Intel Xeon 6985P-C，**2 物理核心 / 2 vCPU**（1 thread/core） | 可胜任轻量参数化建模与低采样 Cycles CPU 渲染，不支持高并发渲染 |
| **内存** | 总计 **7.8 GiB**，空闲约 **6.9 GiB**，Swap **0 B** | 无 Swap 保护，单任务内存需严格控制在 2–3 GiB 以内以防 OOM |
| **磁盘空间** | `/`（overlay）总 4.0G / 可用 3.9G；`/dev/vdb`（XFS，挂载 `/working_dir`、`/home/spark`、`/usr/local`）总 **20G / 可用 ~20G**；`/dev/shm` 2.0G | 需将 Blender 二进制及实验产物存放在 `/home/spark` 或 `/working_dir`（`/dev/vdb`），避免撑爆 4G 根分区 |
| **NVIDIA GPU** | **无 GPU**（无 `nvidia-smi`，无 `/dev/nvidia*`，无 `/dev/dri`） | 无法使用 CUDA/OptiX 加速；EEVEE 在无头无 EGL 环境下不可靠，渲染必须使用 **Cycles CPU** |
| **系统 Python 与工具** | Python `3.11.2`，pip `24.2`，git `2.39.5`，`tar`/`xz`/`curl`/`wget`/`bzip2` 齐全 | 满足自动化调度、文件校验及解压需求；Blender 自身内置独立 Python 运行时 |
| **图形依赖库** | 已预装 `libgl1`、`libgl1-mesa-dri`、`libglvnd0`、`libx11-6`、`libxi6`、`libxfixes3`、`libxxf86vm1`、`libxkbcommon0`、`libsm6`、`libxrender1` | 关键利好：满足 Blender 官方 Linux 二进制的全部共享库依赖，无需 `apt` 安装系统包 |
| **安装权限** | 普通用户 `spark`（`uid=1235`），**无免密 `sudo` 权限** | 无法执行 `apt-get install blender`，但可通过官方 `.tar.xz` 免 root 解压至 `~/.local/opt` |
| **网络下载能力** | 默认离线；开启沙盒外网后可访问公网。实测 `download.blender.org` 返回 Cloudflare `HTTP 403`，但官方镜像站（`mirrors.ocf.berkeley.edu`、`mirror.clarkson.edu`、`ftp.halifax.rwth-aachen.de`、`mirrors.dotsrc.org`）均返回 `HTTP 200`，下载速度约 **5.46 MB/s** | 可稳定下载官方发行版及 `.sha256` 校验文件，334 MB 压缩包约 63 秒完成下载 |
| **工作目录与持久化** | 当前目录位于 `/working_dir/<session_id>`（XFS `/dev/vdb`），与 `/home/spark` 同属会话级持久化卷，虚拟机重启后文件保留，但非永久对象存储 | 重要代码与轻量实验日志必须通过 Git 版本控制管理，并同步推送至远端 GitHub 仓库 |

## 2. Blender 官方发行版安装验证

- **安装版本**：**Blender 4.2.23 LTS**（官方 Linux x64 发行版 `blender-4.2.23-linux-x64.tar.xz`，SHA256 校验通过）
- **下载来源**：官方镜像 `https://mirrors.ocf.berkeley.edu/blender/release/Blender4.2/`
- **安装路径**：`~/.local/opt/blender-4.2.23-linux-x64/blender`，软链至 `~/.local/bin/blender`
- **功能验证清单**：
  1. 官方发行版本：通过（`Blender 4.2.23 LTS`, build hash `d0cbe84903e8`）
  2. 后台无头模式（`--background --factory-startup`）：通过
  3. Python API（`bpy` / `bmesh`）：通过
  4. 创建 Mesh（Cube、Cylinder、程序化船体 Mesh）：通过
  5. 保存 `.blend`：通过
  6. 导出 `.glb` 并重新导入校验：通过
  7. 基本渲染（Cycles CPU + OpenImageDenoise）：通过

## 3. 结论与风险提示

1. **可行性结论**：**可行（PASS）**。无需购买 GPU 或付费云服务器，当前免费云端沙盒已完整跑通「免 root 安装 Blender 4.2 LTS → 确定性建模 → Cycles CPU 渲染 → 保存 `.blend` → 导出并重载 `.glb`」全链路。
2. **已知限制**：
   - 无 GPU 导致单张 960×540（32 samples）渲染耗时约 22 秒；多视角迭代评测阶段建议采用「低分辨率草图（512×512，16 samples，预估 4–6 秒/视角）+ 终稿高清渲染」的两级策略。
   - 当前沙盒未配置 GitHub 远端地址与认证凭据，需在本地完成 Git 提交后由工程师配置远端仓库并推送。
