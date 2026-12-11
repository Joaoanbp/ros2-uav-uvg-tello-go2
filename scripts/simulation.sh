#!/usr/bin/env bash
# Combined-world simulation commands, locally or through Docker Compose.
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: ./scripts/simulation.sh {run [--headless]|check|demo [combined|go2 --distance METERS]}

run    Start the combined Tello / Go2 Gazebo world.
check  Verify both models and ArduPilot UDP port 9002.
demo   Run a kinematic demonstration (default: combined).
HELP
}

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
action="${1:---help}"
if (($#)); then shift; fi
case "${action}" in
  -h|--help) usage; exit 0 ;;
  run|check|demo) ;;
  *) usage >&2; exit 2 ;;
esac
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  usage
  exit 0
fi

local_runtime=false
runtime_root=/workspace
if [[ -f /.dockerenv ]] && command -v gz >/dev/null 2>&1; then
  local_runtime=true
  runtime_root="${repo_dir}"
fi
interactive=false
case "${action}" in
  run)
    sim_args=(-r -v 4)
    if [[ "${1:-}" == --headless ]]; then
      sim_args=(-s "${sim_args[@]}")
      shift
    fi
    if (($#)); then usage >&2; exit 2; fi
    command_args=(gz sim "${sim_args[@]}" "${runtime_root}/simulation/worlds/uav_ugv.sdf")
    interactive=true
    ;;
  check)
    if (($#)); then usage >&2; exit 2; fi
    check_cmd='models="$(gz model --list 2>/dev/null || true)"
printf "%s\n" "$models"
printf "%s\n" "$models" | grep -Eq "^[[:space:]]*-[[:space:]]+tello$" || { echo "ERROR: tello is not spawned" >&2; exit 1; }
printf "%s\n" "$models" | grep -Eq "^[[:space:]]*-[[:space:]]+go2_edu$" || { echo "ERROR: go2_edu is not spawned" >&2; exit 1; }
ss -lun | grep -qE ":9002[[:space:]]" || { echo "ERROR: ArduPilot UDP 9002 is not bound" >&2; exit 1; }
echo "OK: tello and go2_edu are in Gazebo; UDP 9002 is bound."'
    command_args=(bash -lc "${check_cmd}")
    ;;
  demo)
    if (($# == 0)); then set -- combined; fi
    command_args=(python3 "${runtime_root}/scripts/demo_mission.py" "$@")
    ;;
esac

if "${local_runtime}"; then
  exec "${command_args[@]}"
fi
compose_args=(docker compose -f "${repo_dir}/docker/compose.yaml" exec)
if ! "${interactive}"; then compose_args+=(-T); fi
exec "${compose_args[@]}" robotics "${command_args[@]}"
