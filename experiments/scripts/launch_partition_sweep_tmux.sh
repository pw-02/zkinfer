#!/usr/bin/env bash
# Sequential partition experiments using the normal persistent artifact cache.
# The initial run may hit existing artifacts; never clear or isolate the cache.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
SESSION="${TMUX_SESSION:-zk-partition-sweep}"
CONDA_ENV="${CONDA_ENV:-zk}"
BASE_CONFIG="${BASE_CONFIG:-experiments/config/config.yaml}"
PK_PAGE_CACHE_EVICT="${PK_PAGE_CACHE_EVICT:-true}"
WARM_REPEATS="${WARM_REPEATS:-3}"
[[ "$WARM_REPEATS" =~ ^[1-9][0-9]*$ ]] || { echo "WARM_REPEATS must be a positive integer"; exit 2; }

if [[ "${1:-}" == "--run" ]]; then
    shift
    WORKLOAD="$1"
    shift
    TEMP_DIR="$(mktemp -d)"
    trap 'rm -rf -- "$TEMP_DIR"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    cp "$BASE_CONFIG" "$TEMP_DIR/base.yaml"
    BASE_CONFIG="$TEMP_DIR/base.yaml"
    SWEEP_ID="$(python -c 'import uuid; print(uuid.uuid4().hex)')"
    failures=0
    cache="$(python - "$BASE_CONFIG" "$WORKLOAD" <<'PY'
import sys
from pathlib import Path
from experiments.scripts.launcher_config import load_config

_, cfg = load_config(sys.argv[1], workload=sys.argv[2])
print(Path(str(cfg.cache.path)).resolve())
PY
)"
    echo "Shared artifact cache: $cache"
    for partition in "$@"; do
        for (( rep=0; rep<=WARM_REPEATS; rep++ )); do
            if (( rep == 0 )); then
                phase=initial
                repetition=1
                label=initial
            else
                phase=warm
                repetition="$rep"
                label="warm_$rep"
            fi
            config="$TEMP_DIR/run.yaml"
            python - "$BASE_CONFIG" "$config" "$WORKLOAD" "$partition" "$cache" "$PK_PAGE_CACHE_EVICT" "$phase" "$repetition" "$SWEEP_ID" <<'PY'
import sys
from omegaconf import OmegaConf

base, output, workload, partition, cache, evict, phase, repetition, sweep_id = sys.argv[1:]
if evict not in ("true", "false"):
    raise ValueError("PK_PAGE_CACHE_EVICT must be true or false")
cfg = OmegaConf.load(base)
cfg.workload = workload
cfg.partitioning.enabled = partition != "mono"
cfg.partitioning.size = 1 if partition == "mono" else int(partition)
cfg.cache.circuits = True
cfg.cache.keys = True
cfg.cache.path = cache
cfg.proving.evict_pk_page_cache = evict == "true"
cfg.scheduling.policy = "fifo"
cfg.scheduling.max_concurrent_jobs = 1
cfg.scheduling.memory_admission = "disabled"
cfg.resource_model.use_history = False
cfg.resource_model.update_history = False
cfg.experiment = {"sweep_id": sweep_id, "cache_phase": phase, "repetition": int(repetition)}
OmegaConf.save(cfg, output, resolve=True)
PY
            echo "=== $(date -Is) | $WORKLOAD | $partition | $label ==="
            if python -u -m experiments.run_local_exp --config "$config"; then
                status=completed
            else
                code=$?
                if (( code == 130 || code == 143 )); then exit "$code"; fi
                status=failed
                failures=$((failures + 1))
            fi
            echo "=== $WORKLOAD | $partition | $label | $status ==="
            if [[ "$phase" == initial && "$status" == failed ]]; then
                echo "Initial run failed; skipping warm repetitions for $partition."
                break
            fi
        done
    done
    echo "Sweep $SWEEP_ID finished. Failed runs: $failures. Results: experiments/runs/"
    (( failures == 0 ))
    exit
fi

# With no workload argument, use the workload from the base configuration.
# Preserve explicit workload overrides for existing invocations.
[[ -f "$BASE_CONFIG" ]] || { echo "Missing config: $BASE_CONFIG"; exit 2; }
if (( $# > 0 )) && [[ "$1" != mono && ! "$1" =~ ^[1-9][0-9]*$ ]]; then
    WORKLOAD="$1"
    shift
else
    WORKLOAD="$(conda run -n "$CONDA_ENV" python -c 'import sys; from omegaconf import OmegaConf; print(OmegaConf.load(sys.argv[1]).workload)' "$BASE_CONFIG")"
fi
echo "Workload: $WORKLOAD"
[[ "$WORKLOAD" =~ ^[A-Za-z0-9_-]+$ && -f "experiments/config/workload/$WORKLOAD.yaml" ]] || { echo "Unknown workload: $WORKLOAD"; exit 2; }
if (( $# == 0 )); then set -- mono 1 4 8 12 16; fi
declare -A seen=()
for partition in "$@"; do
    [[ "$partition" == mono || "$partition" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid partition size: $partition"; exit 2; }
    [[ ! -v "seen[$partition]" ]] || { echo "Duplicate partition: $partition"; exit 2; }
    seen[$partition]=1
done
[[ "$PK_PAGE_CACHE_EVICT" == true || "$PK_PAGE_CACHE_EVICT" == false ]] || { echo "PK_PAGE_CACHE_EVICT must be true or false"; exit 2; }
[[ -f "$BASE_CONFIG" ]] || { echo "Missing config: $BASE_CONFIG"; exit 2; }
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session $SESSION already exists; attach or close it first."
    exit 1
fi
printf -v COMMAND '%q ' env "BASE_CONFIG=$BASE_CONFIG" "PK_PAGE_CACHE_EVICT=$PK_PAGE_CACHE_EVICT" "WARM_REPEATS=$WARM_REPEATS" bash "$ROOT_DIR/experiments/scripts/launch_partition_sweep_tmux.sh" --run "$WORKLOAD" "$@"
printf -v ROOT_Q '%q' "$ROOT_DIR"
printf -v ENV_Q '%q' "$CONDA_ENV"
tmux new-session -d -s "$SESSION" -n experiment bash
tmux set-option -t "$SESSION" remain-on-exit on
tmux send-keys -t "$SESSION:experiment" "cd $ROOT_Q && source \"\$(conda info --base)/etc/profile.d/conda.sh\" && conda activate $ENV_Q && $COMMAND" C-m
tmux attach -t "$SESSION"
