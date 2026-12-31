<div align="center">

# AutoDRRT 4.0

**AutoDRRT 是一个低延时、高容错、易编程的软件框架，面向单 batch 推理与延时敏感的自动驾驶与机器人场景。**

[English](README.md) | [简体中文](README.zh-CN.md)

<p align="center">
  <img src="https://komarev.com/ghpvc/?username=IEIAuto-AutoDRRT&label=Views&color=brightgreen" alt="Views">
  <img src="https://img.shields.io/github/stars/IEIAuto/AutoDRRT?style=flat&label=Stars&color=blueviolet" alt="Stars">
  <img src="https://img.shields.io/github/languages/top/IEIAuto/AutoDRRT?style=flat&color=blue" alt="Top Language">
  <a href="https://github.com/MShawon/github-clone-count-badge"><img alt="GitHub Clones" src="https://img.shields.io/badge/dynamic/json?color=success&label=Clone&query=count&url=https://gist.githubusercontent.com/IEIAuto-admin/4e49b2dd6dcd75c169ea850bec2dca1b/raw/clone.json&logo=github"></a>
  <img src="https://img.shields.io/github/last-commit/IEIAuto/AutoDRRT?style=flat&label=Last%20Update&color=blueviolet" alt="Last Update">
</p>

</div>

## 1. AutoDRRT 概述

- **易开发**：开箱即用支持 Orin / Thor / J6 域控，提供经过验证的传感器驱动、中间件与开发工具；开发环境搭建可缩短至 1 天，应用迁移可由 3 个月缩短至 1 个月。
- **低延时**：计算、通信、调度三大加速模块，端到端应用延时低于 100 ms，通信延时低至 100 μs。
- **高容错**：软件/算法层冗余计算实现 fail-operational，算法实时切换延时 1 ms。

![AutoDRRT 版本演进](docs/images/zh/version_timeline.png)

## 2. AutoDRRT 4.0 架构

AutoDRRT 4.0 整体代码架构功能分为**开发工具层**、**性能加速层**、**系统功能层**、**基础环境层**与**数据驱动层**，定位 BSP/OS 之上和应用算法之下的中间功能平台。框架充分考虑域控的开箱即用，解决新 SOC 架构迁移使用问题，并核心实现延时加速，解决智驾和机器人在单 batch 下端到端低延时的苛刻挑战。

![AutoDRRT 4.0 架构](docs/images/zh/architecture.png)

## 3. AutoDRRT 4.0 核心更新与特性

### 3.1 AutoDRRT_Infer — 低延时推理引擎

AutoDRRT_Infer：面向机器人和无人车场景的专用低延时推理引擎，实现感知模型推理加速。

- **多模型支持**：支持 CNN / BEV / VLA 等多类推理模型，覆盖多类感知方案要求。
- **计算延时低**：针对单 `batch_size` / 低延时要求场景开发，计算延时达 100 ms 以内。
- **多平台支持**：Jetson Orin / Thor 多设备支持。

![AutoDRRT_Infer 性能数据](docs/images/zh/infer_benchmark.png)

### 3.2 AutoDRRT_Comm — 高性能通信中间件

纯用户态的真零拷贝高性能通信中间件，可应用于机器人和无人车场景，实现 ROS2 / DDS 通信加速。

- **部署零门槛**：无缝支撑 ROS2 和 DDS。
- **通信延时低**：1 KiB–16 MiB 通信延时 38–215 μs，延时不随数据负载增长。
- **运行开销低**：内存消耗低于 16 MB，CPU 占用时间低于 1 μs。
- **系统高可靠**：内存管理机制，长稳测试零失误。
- **多平台支持**：NVIDIA Jetson Orin / Thor，地平线 J6，瑞芯微 RK3588。

![AutoDRRT_Comm 与 ROS2 / Fast DDS / Cyclone DDS 延时对比](docs/images/zh/comm_latency.png)

<sub>测试环境：NVIDIA Jetson AGX Orin（64 GB），每档 100 条样本、10 ms 发布周期，取纯传输延时 p50（发布端 payload 填充完成后打点 → 订阅端回调入口取 `now()`）。ROS2 组为 `rclcpp` + `rmw_fastrtps_cpp`、CPU 默认调频；Fast DDS / Cyclone DDS 组 CPU 锁频 2.2 GHz（请在同一面板内比较倍数）。</sub>

### 3.3 AutoDRRT_Sched — 性能加速调度器

面向无人车与机器人场景，基于资源编排与异步调度机制，实现资源的充分利用与整体应用延时加速。

- **CPU/GPU 异构调度**：支持 CPU 多线程、GPU 多模型及异构计算资源协同调度。
- **系统级延时优化**：通过 CPU 与 GPU 任务间资源调度、模型间与模型内异步调度，可实现应用整体延时下降 20–30%。
- **多模型兼容**：支持 YOLO、CenterPoint 等传统感知模型，以及 π0.5、AR-1 等 VLA 大模型。
- **多平台支持**：NVIDIA Jetson Orin / Thor 多设备支持。

![AutoDRRT_Sched 性能数据](docs/images/zh/sched_benchmark.png)

### 3.4 AutoDRRT_J6 — 地平线 J6 平台支持

全面升级支持 J6 平台，提供一套快速应用算法开发与系统适配的 SDK 和工具，实现从 Orin 到 J6 的快速迁移；AutoDRRT_J6 + J6 域控可面向无人车快速搭建整体智驾方案。

- **全栈适配主流框架**：兼容 Autoware.ai、Autoware.Universe，支持 YOLO、CenterPoint 等算法。
- **Orin → J6 快速迁移工具**：提供模型自动量化、CUDA 代码迁移 skill。
- **主流中间件**：支持 ROS、ROS2、Fast DDS、Cyclone DDS、CyberRT。
- **性能加速**：提供 CPU 调度器、高性能通信中间件 AutoDRRT_Comm。

![AutoDRRT_J6 软件栈](docs/images/j6_stack.png)

---

## 4. 快速开始（Quick Start）

从 v4.0 起，`IEIAuto/AutoDRRT` 采用基于 [`vcs2l`](https://github.com/ros-infrastructure/vcs2l) 与 **Ansible** 的轻量级**主仓 + 多模块子仓**架构，支持按目标硬件平台（`orin_thor` / `j6`）与运行形态（`board` / `x86`）按需拉取代码与部署环境。

> **其他分支说明**：
> - [`release/3.0`](https://github.com/IEIAuto/AutoDRRT/tree/release/3.0) / [`v3.0.0`](https://github.com/IEIAuto/AutoDRRT/tree/v3.0.0)：历史 V3.0 单体仓库基线。
> - [`factory_scene`](https://github.com/IEIAuto/AutoDRRT/tree/factory_scene)：适配无人小车的分支。
> - [`2.1`](https://github.com/IEIAuto/AutoDRRT/tree/2.1)：适配 51Sim-One 仿真器的版本。

### 4.1 一键拉取与工作区构建

#### 第 1 步：克隆主仓

```bash
git clone https://github.com/IEIAuto/AutoDRRT.git
cd AutoDRRT
```

#### 第 2 步：安装基础依赖（`vcs2l` + `Ansible`）

按目标平台 `--platform`（`orin_thor` 或 `j6`）与目标环境 `--target`（`board` 或 `x86`）执行：

```bash
# 示例：NVIDIA Jetson Orin / Thor 板端环境
./setup-dev-env.sh --platform orin_thor --target board

# 示例：地平线 J6 板端环境
# ./setup-dev-env.sh --platform j6 --target board

# 可附加 --rmw cyclonedds|fastdds|cyberrt 指定中间件，或附加 --dry-run 仅演练不改动系统包
```

#### 第 3 步：通过 `vcs2l` 拉取对应子仓到 `src/`

```bash
# Orin / Thor 板端工作区（repositories/orin_thor_board.repos）
./scripts/import_repos.sh --platform orin_thor --target board

# Orin / Thor x86 开发与标定工具（repositories/orin_thor_x86.repos）
./scripts/import_repos.sh --platform orin_thor --target x86

# 地平线 J6 工作区（repositories/j6.repos）
./scripts/import_repos.sh --platform j6
```

#### 第 4 步：编译 ROS 2 工作区（`colcon`）

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

> 非 `colcon` 构建的子工程（如基于 Bazel 的 `cyberrt_host`、独立编译的 `ros2_opt` 源码树、J6 板端脚本等）均已放置 `COLCON_IGNORE`，请按各自子仓 README 中的构建指引单独编译。

### 4.2 独立模块快速入口

- **低延时推理引擎（`autodrrt_infer`）**：见 [`IEIAuto/autodrrt_infer`](https://github.com/IEIAuto/autodrrt_infer/blob/main/README_zh-CN.md)（Jetson AGX Thor Alpamayo 1.5 容器启动与 BEV/CNN 推理）。
- **高性能零拷贝通信（`autodrrt_comm`）**：见 [`IEIAuto/autodrrt_comm`](https://github.com/IEIAuto/autodrrt_comm/blob/main/README.zh-CN.md)（3 分钟安装社区版 SDK、1 KiB–16 MiB 延时基准测试与 ROS 2 示例）。
- **性能加速调度器（`autodrrt_sched`）**：见 [`IEIAuto/autodrrt_sched`](https://github.com/IEIAuto/autodrrt_sched/blob/main/README.zh-CN.md)（`pi05-async` 两级异步调度与 `cpu-schedul` 实时绑核）。
- **Cyber RT 运行时（`autodrrt_middleware`）**：见 [`IEIAuto/autodrrt_middleware`](https://github.com/IEIAuto/autodrrt_middleware/blob/main/README.zh-CN.md)（ARM64 / x86_64 原生 Bazel 编译与 `.deb` 打包）。
- **地平线 J6 平台（`autodrrt_j6`）**：见 [`IEIAuto/autodrrt_j6`](https://github.com/IEIAuto/autodrrt_j6/blob/main/README.zh-CN.md)（J6 板端五层部署与 X86 工具链获取方式）。

## 5. 更多文档

更多历史安装、仿真与实车部署教程见 [`docs/en/`](docs/en/)。
