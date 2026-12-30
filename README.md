# Autonomous Driving Computing Framework AutoDRRT
<p align="center">
  <img src="https://komarev.com/ghpvc/?username=IEIAuto-AutoDRRT&label=Views&color=brightgreen">
  <img src="https://img.shields.io/github/followers/IEIAuto?style=flat&label=Followers&color=blueviolet">
  <img src="https://img.shields.io/github/languages/top/IEIAuto/AutoDRRT?style=flat&color=blue">
  <a href='https://github.com/MShawon/github-clone-count-badge'><img alt='GitHub Clones' src='https://img.shields.io/badge/dynamic/json?color=success&label=Clone&query=count&url=https://gist.githubusercontent.com/IEIAuto-admin/4e49b2dd6dcd75c169ea850bec2dca1b/raw/clone.json&logo=github'></a>
  <img src="https://img.shields.io/github/last-commit/IEIAuto/AutoDRRT?style=flat&label=Last%20Update&color=blueviolet">
</p>

AutoDRRT is an autonomous driving framework developed based on the [Autoware open-source framework](https://github.com/autowarefoundation/autoware/tree/main), with targeted optimizations for the onboard domain controller. These optimizations enhance the framework's real-time performance, distributability, and fault tolerance. A set of tools is provided to facilitate users in making use of these new features more easily. This framework is built upon the Robot Operating System 2 (ROS2). It encompasses all necessary functionalities from localization and target detection to path planning and control, striving to lower the entry barrier and aiming to involve as many individuals and organizations as possible in the open innovation of autonomous driving technology.

## Multi-Repository Architecture (v4.0 — `vcs2l` + `Ansible`)

Starting from v4.0, `IEIAuto/AutoDRRT` adopts a lightweight **meta-repository** layout powered by [`vcs2l`](https://github.com/ros-infrastructure/vcs2l) and **Ansible** (aligned with Autoware), enabling modular team ownership and multi-platform builds across **Orin/Thor** and **Horizon Journey 6 (J6)** (`x86` & `board`).

> **Looking for the legacy V3.0 monolithic repository?** Check out branch [`release/3.0`](https://github.com/IEIAuto/AutoDRRT/tree/release/3.0) or tag [`v3.0.0`](https://github.com/IEIAuto/AutoDRRT/tree/v3.0.0).

### Module Repositories & Ownership

| Layer | Repository | Maintainer Team | Description |
| :--- | :--- | :--- | :--- |
| **Meta-Repo** | [`IEIAuto/AutoDRRT`](https://github.com/IEIAuto/AutoDRRT) | `@IEIAuto/maintainers` | `.repos` manifests, Ansible playbooks, docs, release orchestration |
| **Base / Core** | [`IEIAuto/autodrrt_core`](https://github.com/IEIAuto/autodrrt_core) | `@IEIAuto/maintainers` | Core messages, common libraries, launch orchestration, simulator |
| **Middleware** | [`IEIAuto/autodrrt_middleware`](https://github.com/IEIAuto/autodrrt_middleware) | `@IEIAuto/maintainers` | Shared middleware runtime distributions (`cyberrt_host` standalone Cyber RT) |
| **System** | [`IEIAuto/autodrrt_system`](https://github.com/IEIAuto/autodrrt_system) | `@IEIAuto/maintainers` | Multi-SoC distributed computing, fault-tolerant ROS 2 (`ros2_opt`), system monitoring, time sync |
| **Application** | [`IEIAuto/autodrrt_application`](https://github.com/IEIAuto/autodrrt_application) | `@IEIAuto/maintainers` | Perception (BEVDet / VLA / Autoware), localization, mapping, planning, control |
| **Scene** | [`IEIAuto/autodrrt_scene`](https://github.com/IEIAuto/autodrrt_scene) | `@IEIAuto/maintainers` | Vehicle configurations, sensor kits, and scene parameters |
| **Accel · Infer** | [`IEIAuto/autodrrt_infer`](https://github.com/IEIAuto/autodrrt_infer) | `@IEIAuto/maintainers` | Heterogeneous inference acceleration (`GeneralAccelerator`, `pth_qdq`) |
| **Accel · Comm** | [`IEIAuto/autodrrt_comm`](https://github.com/IEIAuto/autodrrt_comm) | `@IEIAuto/maintainers` | High-performance communication (zero-copy IPC, multi-middleware benchmarks) |
| **Accel · Sched** | [`IEIAuto/autodrrt_sched`](https://github.com/IEIAuto/autodrrt_sched) | `@IEIAuto/maintainers` | Two-level asynchronous inference scheduler (`pi05_async`; V3.0 scheduling preserved on `release/3.0`) |
| **Drivers** | [`IEIAuto/autodrrt_driver`](https://github.com/IEIAuto/autodrrt_driver) | `@IEIAuto/maintainers` | Camera, LiDAR, Radar, IMU, CAN, serial, and HIL drivers |
| **Dev Tools** | [`IEIAuto/autodrrt_tools`](https://github.com/IEIAuto/autodrrt_tools) | `@IEIAuto/maintainers` | Calibration, auto/manual annotation, map conversion, V2X, edge deploy, process-bond perf tools |
| **J6 Platform** | [`IEIAuto/autodrrt_j6`](https://github.com/IEIAuto/autodrrt_j6) | `@IEIAuto/maintainers` | Horizon Journey 6 (J6) platform adaptation, drivers, and BPU runtime samples |

### Quick Start (v4.0)

```bash
# 1. Clone the meta-repository
git clone https://github.com/IEIAuto/AutoDRRT.git
cd AutoDRRT

# 2. Install vcs2l, Ansible, and platform dependencies (orin_thor | j6, board | x86)
./setup-dev-env.sh --platform orin_thor --target board

# 3. Import module repositories into src/ via vcs2l
./scripts/import_repos.sh --platform orin_thor --target board
# Add --with-third-party if you also need upstream third-party repositories (autoware_launch, nebula, etc.)

# 4. Build workspace
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=Off
```

Daily sync across all imported repositories:
```bash
git pull
vcs pull src
vcs status src
```

## Key Updates(v3.0)

- Latency optimization module and tools based on vision-language-action models, significantly reducing the end-to-end computation latency of VLA models.
- Unified heterogeneous scheduling framework for multi-compute units, achieving a dual breakthrough in task determinism and resource utilization through fine-grained orchestration of CPU, and AI accelerators.
- Reconfigured high-performance communication middleware covering all-scenario data paths, eliminating transmission bottlenecks to fully unleash the real-time response potential of VLA models.

## Other Features
- Seamlessly transform single-node applications into distributed ones with zero code changes.
- Significant Reduction in End-to-End Latency Achieved Through Multi-Faceted Optimization Strategies and Hardware-Software Co-design.
- High Availability with Millisecond Failover: Supports concurrent algorithm nodes and seamless data takeover during primary node faults.
- Integrating multiple BEV + Transformer perception algorithm libraries.
- Integrating various latency optimization functions for computation, communication, and I/O.
- Integrating multiple development tools and low-level drivers.
- Closed-loop End-to-End Development Based on Simulation Data: Data Collection → Data Processing → Model Training → Simulation Testing → On-vehicle Validation.
- Support for Various Scenarios and Real-time Data Simulation: Corner Cases → Complex Traffic Flows → Extreme Weather → Multi-modal Real-time Sensor Data.
- Support for Simulation Testing of Diverse Algorithm Models: 2D + CNN Lightweight Models → BEV + Transformer Large Models

## Version Introduction

### AutoDRRT V1.0
<p style="text-align: center;">
  <img src="./docs/imgs/1.0.png" alt="avatar">
  </p>

### AutoDRRT V2.0
<p style="text-align: center;">
  <img src="./docs/imgs/2.0.png" alt="avatar">
  </p>

### AutoDRRT V3.0
<p style="text-align: center;">
  <img src="./docs/imgs/3.0.png" alt="avatar">
  </p>

## Features


- Comparison of AutoDRRT computational optimization technology's effect on reducing inference latency for large VLA models
  <p align="center">
    <img src="./docs/imgs/vla_e2e_latency.png" alt="avatar" width="500">
  </p>

- Latency comparison under heterogeneous computing power scheduling framework
  <p style="text-align: center;">
  <img src="./docs/imgs/schedule.png" alt="avatar" width="700">
  </p>

- Latency comparison under high-performance communication framework
  <p style="text-align: center;">
  <img src="./docs/imgs/comunication.png" alt="avatar" width="700">
  </p>

AutoDRRT has achieved deep native support for the domestic Horizon Robotics Journey 6 (J6) platform, establishing a complete link from the heterogeneous computing power of the underlying chip to the upper-layer general software stack for autonomous vehicle scenarios. It has completed full-stack native adaptation of ROS + Autoware.ai and ROS2 + Autoware.universe, becoming the industry's first open-source autonomous driving framework adapted to this platform. Based on the J6 domain controller + AutoDRRT, customers can directly implement "out-of-the-box" solutions and quickly verify them on the J6 domain controller. For more information, please contact us via email.

## Installation

### Target Platforms

The target platforms for AutoDRRT are as follows.

The AutoDRRT provides support only for the platforms listed below. Other platforms are not supported.

### Minimum System Requirements

- 6-core CPU

- 12GB RAM

- GPU (4GB RAM)

### Installation Instructions

 Docker ensures that all developers in the project have a consistent development environment. It is recommended for beginners, temporary users, and those unfamiliar with Ubuntu.

- [Installation Method](./docs/en/docker_Installation.md)


### Usage Instructions

[Usage Instructions](./docs/en/tutorials.md)

### Contact Us
[AutoDRRT@ieisystem.com](AutoDRRT@ieisystem.com)
