<div align="center">

# AutoDRRT 4.0

**A low-latency, fault-tolerant, and developer-friendly software framework for single-batch, latency-sensitive autonomous driving and robotics scenarios.**

[English](README.md) | [简体中文](README.zh-CN.md)

<p align="center">
  <img src="https://komarev.com/ghpvc/?username=IEIAuto-AutoDRRT&label=Views&color=brightgreen" alt="Views">
  <img src="https://img.shields.io/github/followers/IEIAuto?style=flat&label=Followers&color=blueviolet" alt="Followers">
  <img src="https://img.shields.io/github/languages/top/IEIAuto/AutoDRRT?style=flat&color=blue" alt="Top Language">
  <a href="https://github.com/MShawon/github-clone-count-badge"><img alt="GitHub Clones" src="https://img.shields.io/badge/dynamic/json?color=success&label=Clone&query=count&url=https://gist.githubusercontent.com/IEIAuto-admin/4e49b2dd6dcd75c169ea850bec2dca1b/raw/clone.json&logo=github"></a>
  <img src="https://img.shields.io/github/last-commit/IEIAuto/AutoDRRT?style=flat&label=Last%20Update&color=blueviolet" alt="Last Update">
</p>

</div>

## 1. AutoDRRT Overview

AutoDRRT is a low-latency, fault-tolerant, and developer-friendly software framework for single-batch, latency-sensitive autonomous driving and robotics scenarios.

- **Easy development**: Out-of-the-box support for Orin / Thor / J6 domain controllers, with a proven set of sensor drivers, middleware, and development tools. Development-environment setup can be reduced to 1 day, and application migration from 3 months to 1 month.
- **Low latency**: Three acceleration modules for computation, communication, and scheduling, achieving end-to-end application latency below 100 ms and communication latency down to 100 μs.
- **High fault tolerance**: Software/algorithm-layer redundant computation enables fail-operational capability, with a real-time algorithm switchover latency of 1 ms.

![AutoDRRT version timeline](docs/images/en/version_timeline.png)

## 2. AutoDRRT 4.0 Architecture

The AutoDRRT 4.0 code base is organized into five layers — **Development Tools**, **Performance Acceleration**, **System Functions**, **Base Environment**, and **Data Drivers**. It sits between the BSP/OS and the application algorithms as an intermediate functional platform: it is designed for out-of-the-box use on domain controllers, solves the problem of migrating to new SoC architectures, and puts latency acceleration at its core to meet the stringent end-to-end, single-batch low-latency requirements of autonomous driving and robotics.

![AutoDRRT 4.0 architecture](docs/images/en/architecture.png)

## 3. AutoDRRT 4.0 Key Updates and Features

### 3.1 AutoDRRT_Infer — Low-latency Inference Engine

A dedicated low-latency inference engine for robots and autonomous vehicles that accelerates perception-model inference.

- **Multi-model support**: CNN, BEV, VLA and other model families, covering a wide range of perception stacks.
- **Low compute latency**: Built for single-`batch_size` / low-latency scenarios, with compute latency within 100 ms.
- **Multi-platform support**: NVIDIA Jetson Orin / Thor and more.

![AutoDRRT_Infer benchmarks](docs/images/en/infer_benchmark.png)

### 3.2 AutoDRRT_Comm — High-performance Communication Middleware

A truly zero-copy, pure user-space communication middleware for robots and autonomous vehicles that accelerates ROS2 / DDS communication.

- **Zero deployment barrier**: Works seamlessly with ROS2 and DDS.
- **Low communication latency**: 38–215 μs from 1 KiB to 16 MiB; latency does not grow with payload size.
- **Low runtime overhead**: Memory footprint below 16 MB; CPU time below 1 μs per message.
- **High reliability**: Dedicated memory-management mechanism; zero failures in long-run stability tests.
- **Multi-platform support**: NVIDIA Jetson Orin / Thor, Horizon J6, Rockchip RK3588.

![AutoDRRT_Comm latency vs. ROS2 / Fast DDS / Cyclone DDS](docs/images/en/comm_latency.png)

<sub>Measured on NVIDIA Jetson AGX Orin (64 GB), 100 samples per size, 10 ms publish period, p50 of pure transport latency (timestamp embedded after payload fill, read at subscriber callback entry). ROS2 group: `rclcpp` + `rmw_fastrtps_cpp`, default CPU governor; Fast DDS / Cyclone DDS groups: CPU locked at 2.2 GHz (compare ratios within each panel).</sub>

### 3.3 AutoDRRT_Sched — Performance-accelerating Scheduler

A scheduler for autonomous vehicles and robots that uses resource orchestration and asynchronous scheduling to fully utilize compute resources and reduce end-to-end application latency.

- **CPU/GPU heterogeneous scheduling**: Coordinated scheduling across CPU multi-threading, multiple GPU models, and heterogeneous compute resources.
- **System-level latency optimization**: Resource scheduling between CPU and GPU tasks, plus inter-model and intra-model asynchronous scheduling, reduce overall application latency by 20–30%.
- **Multi-model compatibility**: YOLO, CenterPoint and other classic perception models, as well as VLA models such as π0.5 and AR-1.
- **Multi-platform support**: NVIDIA Jetson Orin / Thor and more.

![AutoDRRT_Sched benchmarks](docs/images/en/sched_benchmark.png)

### 3.4 AutoDRRT_J6 — J6 Platform Support

Full upgrade for the Horizon J6 platform, providing an SDK and toolchain for rapid application development and system adaptation, enabling fast migration from Orin to J6. Together with IEI J6 domain controllers, AutoDRRT_J6 can be used to build a complete autonomous-driving solution quickly.

- **Mainstream framework stack**: Compatible with Autoware.ai and Autoware.Universe; supports YOLO, CenterPoint and other algorithms.
- **Orin → J6 migration toolchain**: Automatic model quantization and CUDA-code migration skills.
- **Mainstream middleware**: ROS, ROS2, Fast DDS, Cyclone DDS, CyberRT.
- **Performance acceleration**: CPU scheduler and the high-performance AutoDRRT_Comm middleware.

![AutoDRRT_J6 software stack](docs/images/en/j6_stack.png)

---

## 4. Quick Start

Starting from v4.0, `IEIAuto/AutoDRRT` adopts a lightweight **meta-repository** layout powered by [`vcs2l`](https://github.com/ros-infrastructure/vcs2l) and **Ansible**, allowing you to pull only the repositories needed for your target platform (`orin_thor` or `j6`, `board` or `x86`).

> **Looking for the legacy V3.0 monolithic repository?** Check out branch [`release/3.0`](https://github.com/IEIAuto/AutoDRRT/tree/release/3.0) or tag [`v3.0.0`](https://github.com/IEIAuto/AutoDRRT/tree/v3.0.0).

### 4.1 Module Repositories

| Layer | Repository | Description |
| :--- | :--- | :--- |
| **Meta-Repo** | [`IEIAuto/AutoDRRT`](https://github.com/IEIAuto/AutoDRRT) | `.repos` manifests, Ansible playbooks, environment profiles, docs |
| **Middleware** | [`IEIAuto/autodrrt_middleware`](https://github.com/IEIAuto/autodrrt_middleware) | Optimized Autoware (`autoware_opt`), distributed & fault-tolerant ROS 2 (`ros2_opt`), and Cyber RT (`cyberrt_host`) |
| **System** | [`IEIAuto/autodrrt_system`](https://github.com/IEIAuto/autodrrt_system) | System diagnostic monitors (`node_state_monitor`, `autodrrt_system_monitor`) and time sync |
| **Accel · Infer** | [`IEIAuto/autodrrt_infer`](https://github.com/IEIAuto/autodrrt_infer) | Low-latency inference engine (`model/{vla,bev,cnn}`, Alpamayo 1.5, BEVDet, GeneralAccelerator) |
| **Accel · Comm** | [`IEIAuto/autodrrt_comm`](https://github.com/IEIAuto/autodrrt_comm) | True zero-copy user-space communication middleware & multi-middleware benchmarks |
| **Accel · Sched** | [`IEIAuto/autodrrt_sched`](https://github.com/IEIAuto/autodrrt_sched) | Two-level asynchronous VLA scheduler (`pi05-async`) & real-time CPU scheduler (`cpu-schedul`) |
| **Drivers** | [`IEIAuto/autodrrt_driver`](https://github.com/IEIAuto/autodrrt_driver) | Camera, LiDAR, Radar, IMU, CAN, serial, and HIL drivers (Orin / Thor) |
| **Dev Tools** | [`IEIAuto/autodrrt_tools`](https://github.com/IEIAuto/autodrrt_tools) | Calibration, auto/manual annotation, map conversion (`x86/`), deploy/perf/V2X tools (`board/`) |
| **J6 Platform** | [`IEIAuto/autodrrt_j6`](https://github.com/IEIAuto/autodrrt_j6) | Horizon Journey 6 (J6E / J6M) 5-layer board stack & X86 toolchain overview |

### 4.2 Clone & Set Up Workspace

#### Step 1: Clone the Meta-Repository

```bash
git clone https://github.com/IEIAuto/AutoDRRT.git
cd AutoDRRT
```

#### Step 2: Install Environment Dependencies (`vcs2l` + `Ansible`)

Choose your target `--platform` (`orin_thor` or `j6`) and `--target` (`board` or `x86`):

```bash
# Example: NVIDIA Jetson Orin / Thor on-board environment
./setup-dev-env.sh --platform orin_thor --target board

# Example: Horizon J6 on-board environment
# ./setup-dev-env.sh --platform j6 --target board

# Add --rmw cyclonedds|fastdds|cyberrt to select middleware; add --dry-run to preview without modifying system packages
```

#### Step 3: Import Module Repositories into `src/`

```bash
# Orin / Thor on-board workspace
./scripts/import_repos.sh --platform orin_thor --target board

# Orin / Thor x86 development / simulation workspace
./scripts/import_repos.sh --platform orin_thor --target x86

# Horizon J6 on-board workspace
./scripts/import_repos.sh --platform j6 --target board

# Add --with-third-party if you also need upstream Autoware / sensor third-party packages
```

#### Step 4: Build ROS 2 Packages (`colcon`)

```bash
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

> Non-colcon sub-projects (such as `cyberrt_host` using Bazel, `ros2_opt` standalone ROS 2 tree, and `autodrrt_j6` board scripts) include `COLCON_IGNORE` markers and follow the build instructions in their respective repository READMEs.

### 4.3 Standalone Module Guides

- **Inference Engine (`autodrrt_infer`)**: See [`IEIAuto/autodrrt_infer`](https://github.com/IEIAuto/autodrrt_infer) for Jetson AGX Thor Alpamayo 1.5 Docker quick start and BEV/CNN benchmarks.
- **Zero-Copy Communication (`autodrrt_comm`)**: See [`IEIAuto/autodrrt_comm`](https://github.com/IEIAuto/autodrrt_comm) for the 3-minute SDK installation, 1 KiB–16 MiB latency sweep, and ROS 2 examples.
- **Scheduler (`autodrrt_sched`)**: See [`IEIAuto/autodrrt_sched`](https://github.com/IEIAuto/autodrrt_sched) for `pi05-async` two-level asynchronous scheduling and `cpu-schedul` real-time affinity examples.
- **Cyber RT Host Runtime (`autodrrt_middleware`)**: See [`IEIAuto/autodrrt_middleware/cyberrt_host`](https://github.com/IEIAuto/autodrrt_middleware/tree/main/cyberrt_host) for native ARM64/x86_64 Bazel build and `.deb` packaging.
- **Horizon J6 (`autodrrt_j6`)**: See [`IEIAuto/autodrrt_j6`](https://github.com/IEIAuto/autodrrt_j6) for J6 board deployment and X86 toolchain contact details.

## 5. License & Maintainers

- Maintained by `@IEIAuto/maintainers`. All contributions must be submitted via feature branches and Pull Requests.
- For detailed legacy installation, simulation, and hardware guides, see [`docs/en/`](docs/en/).
