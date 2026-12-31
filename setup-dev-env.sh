#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PLATFORM="orin_thor"   # orin_thor | j6
TARGET="board"         # board | x86
RMW_TYPE=""            # fastdds | cyclonedds | cyberrt (override env default)
ROS_DISTRO_OVERRIDE="" # humble | jazzy (override auto-detection)
DRY_RUN=0
SKIP_APT=0
EXTRA_ANSIBLE_ARGS=()

usage() {
  cat << 'EOF'
AutoDRRT 4.0 Development & Board Environment Setup (Ansible + vcs2l)

Usage:
  ./setup-dev-env.sh [options] [-- <extra ansible-playbook args>]

Options:
  --platform <orin_thor|j6>           Target hardware platform (default: orin_thor)
  --target <board|x86>                Target runtime environment (default: board)
  --ros-distro <humble|jazzy>         Override ROS 2 distro (default: auto-detect from /opt/ros or Ubuntu codename)
  --rmw <fastdds|cyclonedds|cyberrt>  Override default communication middleware
  --skip-apt                          Skip apt bootstrap of ansible/python3-pip
  --check, --dry-run                  Run Ansible in dry-run (--check --diff) mode
  -h, --help                          Show this help message

Examples:
  ./setup-dev-env.sh --platform orin_thor --target board
  ./setup-dev-env.sh --platform orin_thor --target x86 --dry-run
  ./setup-dev-env.sh --platform j6 --target board
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform)
      PLATFORM="${2:?Missing value for --platform}"
      shift 2
      ;;
    --target)
      TARGET="${2:?Missing value for --target}"
      shift 2
      ;;
    --ros-distro)
      ROS_DISTRO_OVERRIDE="${2:?Missing value for --ros-distro}"
      shift 2
      ;;
    --rmw)
      RMW_TYPE="${2:?Missing value for --rmw}"
      shift 2
      ;;
    --skip-apt)
      SKIP_APT=1
      shift
      ;;
    --check|--dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_ANSIBLE_ARGS+=("$@")
      break
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

case "${PLATFORM}" in
  orin_thor|j6) ;;
  *) echo "Unsupported --platform: ${PLATFORM} (expected: orin_thor | j6)" >&2; exit 1 ;;
esac

case "${TARGET}" in
  board|x86) ;;
  *) echo "Unsupported --target: ${TARGET} (expected: board | x86)" >&2; exit 1 ;;
esac

# Load version variables
# shellcheck source=env/common.env
source "${SCRIPT_DIR}/env/common.env"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/env/${PLATFORM}.env"

# Resolve ROS 2 distro: explicit CLI flag > installed /opt/ros > OS codename > env default
if [[ -n "${ROS_DISTRO_OVERRIDE}" ]]; then
  ROS_DISTRO_NAME="${ROS_DISTRO_OVERRIDE}"
elif [[ -d /opt/ros/jazzy && ! -d /opt/ros/humble ]]; then
  ROS_DISTRO_NAME="jazzy"
elif [[ -d /opt/ros/humble && ! -d /opt/ros/jazzy ]]; then
  ROS_DISTRO_NAME="humble"
elif [[ -r /etc/os-release ]]; then
  # shellcheck source=/dev/null
  OS_CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME:-}")"
  case "${OS_CODENAME}" in
    noble) ROS_DISTRO_NAME="jazzy" ;;
    jammy) ROS_DISTRO_NAME="humble" ;;
  esac
fi

if [[ -n "${RMW_TYPE}" ]]; then
  AUTODRRT_RMW="${RMW_TYPE}"
fi

# Bootstrap ansible (and python3-apt for --check/--dry-run in minimal containers) if missing
SUDO=""
if [[ "${EUID}" -ne 0 ]]; then
  SUDO="sudo"
fi

if ! command -v ansible-playbook >/dev/null 2>&1; then
  if [[ "${SKIP_APT}" -eq 1 ]]; then
    echo "ansible-playbook not found and --skip-apt was specified." >&2
    exit 1
  fi
  echo "[setup-dev-env] Installing Ansible and python3-apt..."
  ${SUDO} apt-get update
  ${SUDO} apt-get install -y python3-pip python3-apt ansible
elif [[ "${DRY_RUN}" -eq 1 && "${SKIP_APT}" -eq 0 ]] && ! python3 -c "import apt" >/dev/null 2>&1; then
  echo "[setup-dev-env] Installing python3-apt required for --check/--dry-run mode..."
  ${SUDO} apt-get update
  ${SUDO} apt-get install -y python3-apt
fi

PLAYBOOK="${SCRIPT_DIR}/ansible/playbooks/${PLATFORM}_${TARGET}.yaml"
if [[ ! -f "${PLAYBOOK}" ]]; then
  echo "Playbook not found: ${PLAYBOOK}" >&2
  exit 1
fi

ANSIBLE_CMD=(
  ansible-playbook
  -i "${SCRIPT_DIR}/ansible/inventory/localhost.ini"
  "${PLAYBOOK}"
  -e "autodrrt_platform=${PLATFORM}"
  -e "autodrrt_target=${TARGET}"
  -e "ros_distro=${ROS_DISTRO_NAME}"
  -e "autodrrt_rmw=${AUTODRRT_RMW}"
  -e "cuda_version=${CUDA_VERSION:-}"
  -e "tensorrt_version=${TENSORRT_VERSION:-}"
  -e "j6_sdk_version=${J6_SDK_VERSION:-}"
)

if [[ "${DRY_RUN}" -eq 1 ]]; then
  ANSIBLE_CMD+=(--check --diff)
fi

# Automatically prompt for sudo password on interactive TTYs when sudo is not passwordless
HAS_BECOME_ARG=0
for arg in "${EXTRA_ANSIBLE_ARGS[@]}"; do
  case "${arg}" in
    -K|--ask-become-pass|--become-password-file*|*ansible_become_pass*)
      HAS_BECOME_ARG=1
      ;;
  esac
done

if [[ "${HAS_BECOME_ARG}" -eq 0 && "${EUID}" -ne 0 && -t 0 ]]; then
  if ! sudo -n true 2>/dev/null; then
    ANSIBLE_CMD+=(-K)
  fi
fi

if [[ "${#EXTRA_ANSIBLE_ARGS[@]}" -gt 0 ]]; then
  ANSIBLE_CMD+=("${EXTRA_ANSIBLE_ARGS[@]}")
fi

echo "[setup-dev-env] Running (${PLATFORM}/${TARGET}, ros_distro=${ROS_DISTRO_NAME}, rmw=${AUTODRRT_RMW})..."
ANSIBLE_CONFIG="${SCRIPT_DIR}/ansible/ansible.cfg" "${ANSIBLE_CMD[@]}"
echo "[setup-dev-env] Environment setup finished (${PLATFORM}/${TARGET})."
