#!/usr/bin/env bash
# scripts/launch.sh — start a long run that outlives the session (LESSONS 2, 3, 4).
#
#   scripts/launch.sh RUN_DIR [--cpu] [--dirty] [--foreground] -- 'stage one' 'stage two' ...
#
# Each stage is a shell command, run in order from the repo root; a failed stage stops the chain
# (so put the gate or smoke test first). A stage written '-cmd' may fail without stopping it.
# What it does for every run:
#   - detaches (setsid nohup), so the session ending does not end the run;
#   - holds the GPU lock while it runs, so two launched jobs queue instead of running out of
#     memory together (--cpu skips it). Jobs started by other means are not seen by the lock;
#   - refuses if a .py file is uncommitted or untracked (--dirty overrides), and records HEAD;
#   - writes RUN_DIR/N.log per stage and one line per stage end to RUN_DIR/exit.log.
# Do not switch branches or edit the run's code while it runs: later stages import it afresh.
set -u
usage() { sed -n '2,15p' "$0" >&2; exit 2; }
[ $# -ge 3 ] || usage
run=$1; shift
gpu=1 dirty=0 fg=0
while [ $# -gt 0 ]; do
  case $1 in
    --cpu) gpu=0 ;;
    --dirty) dirty=1 ;;
    --foreground) fg=1 ;;
    --) shift; break ;;
    *) usage ;;
  esac
  shift
done
[ $# -ge 1 ] || usage
root=$(cd "$(dirname "$0")/.." && pwd) || exit 1
cd "$root" || exit 1
mkdir -p "$run" || exit 1

if [ -z "${METS_LAUNCHED:-}" ]; then
  if [ "$dirty" = 0 ] && [ -n "$(git status --porcelain --untracked-files=all -- '*.py' ':!data' 2>/dev/null)" ]; then
    echo "launch: .py files are uncommitted or untracked, so HEAD cannot rebuild the run; commit, or pass --dirty" >&2; exit 1
  fi
fi

if [ "$fg" = 0 ] && [ -z "${METS_LAUNCHED:-}" ]; then
  flags=()
  [ "$gpu" = 0 ] && flags+=(--cpu)
  [ "$dirty" = 1 ] && flags+=(--dirty)
  METS_LAUNCHED=1 setsid nohup bash "$root/scripts/launch.sh" "$run" ${flags[@]+"${flags[@]}"} -- "$@" > "$run/launch.out" 2>&1 < /dev/null &
  echo "launch: detached, logs in $run/ (pid in $run/launcher.pid)"
  exit 0
fi

unset METS_LAUNCHED   # a stage that launches again gets its own check and detach
note() { echo "$(date '+%F %T') $*" >> "$run/exit.log"; }
echo "$$" > "$run/launcher.pid"   # the chain's own pid (setsid may fork, so the parent's $! can be wrong)
note "start HEAD $(git rev-parse --short HEAD 2>/dev/null || echo '?') stages $#"

if [ "$gpu" = 1 ]; then
  lock=${METS_GPU_LOCK:-$root/data/.gpu.lock}
  mkdir -p "$(dirname "$lock")"
  exec 9> "$lock" || exit 1
  if ! flock -n 9; then note "waiting for the GPU lock ($lock)"; flock 9 || exit 1; fi
fi

n=0
for stage in "$@"; do
  n=$((n + 1))
  soft=0
  case $stage in -*) soft=1; stage=${stage#-} ;; esac
  echo "\$ $stage" >> "$run/$n.log"
  # the lock's descriptor is closed for the stage, so a stray child cannot keep the GPU "busy"
  bash -c "$stage" >> "$run/$n.log" 2>&1 9>&-
  rc=$?
  note "stage $n exit $rc: $stage"
  if [ "$rc" != 0 ] && [ "$soft" = 0 ]; then note "stopped at stage $n"; exit "$rc"; fi
done
note "done"
