#!/usr/bin/env bash
set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PLATFORM="orin_thor"     # orin_thor | j6
TARGET="board"           # board | x86
SRC_DIR="${REPO_ROOT}/src"
WITH_THIRD_PARTY=0
FORCE_IMPORT=0
EXPORT_EXACT=""

usage() {
  cat << 'EOF'
AutoDRRT 4.0 Multi-Repository Importer (vcs2l)

Usage:
  ./scripts/import_repos.sh [options]

Options:
  --platform <orin_thor|j6>    Target platform (default: orin_thor)
  --target <board|x86>         Target environment (default: board)
  --src <dir>                  Target workspace src directory (default: ./src)
  --with-third-party           Also import repos/third_party.repos
  --force                      Pass --force to vcs import (overwrite existing dirs)
  --export-exact <out.repos>   Export locked exact commit SHAs from <src> instead of importing
  -h, --help                   Show this help message

Examples:
  ./scripts/import_repos.sh --platform orin_thor --target board
  ./scripts/import_repos.sh --platform orin_thor --target x86 --with-third-party
  ./scripts/import_repos.sh --platform j6 --target board
  ./scripts/import_repos.sh --export-exact repos/release/v4.0.0-orin_thor-board.repos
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
    --src)
      SRC_DIR="${2:?Missing value for --src}"
      shift 2
      ;;
    --with-third-party)
      WITH_THIRD_PARTY=1
      shift
      ;;
    --force)
      FORCE_IMPORT=1
      shift
      ;;
    --export-exact)
      EXPORT_EXACT="${2:?Missing output path for --export-exact}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if ! command -v vcs >/dev/null 2>&1; then
  echo "Error: 'vcs' (vcs2l) not found. Install via: pip install vcs2l (or run ./setup-dev-env.sh)" >&2
  exit 1
fi

if [[ -n "${EXPORT_EXACT}" ]]; then
  mkdir -p "$(dirname "${EXPORT_EXACT}")"
  vcs export --exact "${SRC_DIR}" > "${EXPORT_EXACT}"
  echo "[import_repos] Exported exact SHAs from ${SRC_DIR} -> ${EXPORT_EXACT}"
  exit 0
fi

case "${PLATFORM}" in
  orin_thor|j6) ;;
  *) echo "Unsupported --platform: ${PLATFORM}" >&2; exit 1 ;;
esac

case "${TARGET}" in
  board|x86) ;;
  *) echo "Unsupported --target: ${TARGET}" >&2; exit 1 ;;
esac

REPOS_LIST=("${REPO_ROOT}/repos/common.repos")

if [[ "${PLATFORM}" == "orin_thor" ]]; then
  REPOS_LIST+=("${REPO_ROOT}/repos/orin_thor_x86.repos")
  if [[ "${TARGET}" == "board" ]]; then
    REPOS_LIST+=("${REPO_ROOT}/repos/orin_thor_board.repos")
  fi
elif [[ "${PLATFORM}" == "j6" ]]; then
  REPOS_LIST+=("${REPO_ROOT}/repos/j6_x86.repos")
  if [[ "${TARGET}" == "board" ]]; then
    REPOS_LIST+=("${REPO_ROOT}/repos/j6_board.repos")
  fi
fi

if [[ "${WITH_THIRD_PARTY}" -eq 1 ]]; then
  REPOS_LIST+=("${REPO_ROOT}/repos/third_party.repos")
fi

mkdir -p "${SRC_DIR}"

VCS_ARGS=(import "${SRC_DIR}")
if [[ "${FORCE_IMPORT}" -eq 1 ]]; then
  VCS_ARGS+=(--force)
fi

for rfile in "${REPOS_LIST[@]}"; do
  if [[ ! -f "${rfile}" ]]; then
    echo "Warning: repos file not found, skipping: ${rfile}" >&2
    continue
  fi
  echo "[import_repos] Importing ${rfile} -> ${SRC_DIR}"
  vcs "${VCS_ARGS[@]}" < "${rfile}"
done

echo "[import_repos] Done. Current workspace status:"
vcs status "${SRC_DIR}" || true
