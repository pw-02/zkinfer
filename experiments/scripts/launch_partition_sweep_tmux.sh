#!/usr/bin/env bash
# Sequential cold/warm artifact-cache experiments. Never clears existing caches.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
SESSION="${TMUX_SESSION:-zk-partition-sweep}"
CONDA_ENV="${CONDA_ENV:-zk}"
BASE_CONFIG="${BASE_CONFIG:-experiments/config/config.yaml}"
PK_PAGE_CACHE_EVICT="${PK_PAGE_CACHE_EVICT:-true}"

if [[ "${1:-}" == "--run" ]]; then
    shift
    WORKLOAD="$1"
    shift
    SWEEP_DIR="$1"
    shift
    mkdir -p "$SWEEP_DIR"
    exec > >(tee -a "$SWEEP_DIR/sweep.log") 2>&1
    printf 'partition,phase,status,run_dir,cache_path\n' > "$SWEEP_DIR/manifest.csv"
    failures=0
    for partition in "$@"; do
        pair="$SWEEP_DIR/$partition"
        cache="$ROOT_DIR/storage/cache/partition_sweeps/$(basename "$SWEEP_DIR")/$partition"
        mkdir -p "$pair"
        if [[ -e "$cache" ]]; then
            echo "Refusing to reuse an existing sweep cache: $cache" >&2
            exit 1
        fi
        mkdir -p "$cache"
        for phase in cold warm; do
            config="$pair/$phase.yaml"
            python - "$BASE_CONFIG" "$config" "$WORKLOAD" "$partition" "$cache" "$PK_PAGE_CACHE_EVICT" <<'PY'
import sys
from omegaconf import OmegaConf

base, output, workload, partition, cache, evict = sys.argv[1:]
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
OmegaConf.save(cfg, output, resolve=True)
PY
            echo "=== $(date -Is) | $WORKLOAD | $partition | $phase ==="
            log="$pair/$phase.log"
            if python -u -m experiments.run_local_exp --config "$config" 2>&1 | tee "$log"; then
                status=completed
            else
                status=failed
                failures=$((failures + 1))
            fi
            run_dir="$(sed -n 's/^Run directory: //p' "$log" | head -n 1)"
            printf '%s,%s,%s,%s,%s\n' "$partition" "$phase" "$status" "$run_dir" "$cache" >> "$SWEEP_DIR/manifest.csv"
            if [[ "$phase" == cold && "$status" == failed ]]; then
                echo "Cold run failed; skipping warm run for $partition."
                printf '%s,warm,skipped,,%s\n' "$partition" "$cache" >> "$SWEEP_DIR/manifest.csv"
                break
            fi
        done
    done
    echo "Sweep finished. Manifest: $SWEEP_DIR/manifest.csv"
    (( failures == 0 ))
    exit
fi

if (( $# < 1 )); then
    echo "Usage: $0 WORKLOAD [mono 1 4 8 12 16]"
    exit 2
fi
WORKLOAD="$1"
shift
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
SWEEP_DIR="$ROOT_DIR/experiments/sweeps/$(date +%Y%m%d_%H%M%S)_${WORKLOAD}_$$"
mkdir -p "$SWEEP_DIR"
cp "$BASE_CONFIG" "$SWEEP_DIR/base.yaml"
printf -v COMMAND '%q ' env "BASE_CONFIG=$SWEEP_DIR/base.yaml" "PK_PAGE_CACHE_EVICT=$PK_PAGE_CACHE_EVICT" bash "$ROOT_DIR/experiments/scripts/launch_partition_sweep_tmux.sh" --run "$WORKLOAD" "$SWEEP_DIR" "$@"
printf -v ROOT_Q '%q' "$ROOT_DIR"
printf -v ENV_Q '%q' "$CONDA_ENV"
tmux new-session -d -s "$SESSION" -n experiment bash
tmux set-option -t "$SESSION" remain-on-exit on
tmux send-keys -t "$SESSION:experiment" "cd $ROOT_Q && source \"\$(conda info --base)/etc/profile.d/conda.sh\" && conda activate $ENV_Q && $COMMAND" C-m
tmux attach -t "$SESSION"
