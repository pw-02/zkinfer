#!/usr/bin/env bash
# Local experiment launcher.
set -euo pipefail

# GPU configuration
# GPU configuration
USE_GPU=false

ICICLE_BACKEND_DIR="$HOME/.cargo/git/checkouts/halo2-ba94277b77a11c86/ac7fee4/icicle/backend"



ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SESSION="${TMUX_SESSION:-zkexp}"
CONDA_ENV="${CONDA_ENV:-zk}"

if (( $# > 1 )); then
    echo "Usage: $0 [workload]; edit experiments/config/config.yaml for other settings."
    exit 2
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session $SESSION already exists. Attach to it or close it explicitly first."
    exit 1
fi

ARGS=()

if (( $# == 1 )); then
    ARGS+=(--workload "$1")
fi

printf -v COMMAND '%q ' python -m experiments.run_local_exp "${ARGS[@]}"
printf -v ROOT_Q '%q' "$ROOT_DIR"
printf -v ENV_Q '%q' "$CONDA_ENV"

# Configure GPU acceleration.
if [[ "$USE_GPU" == "true" ]]; then
    GPU_COMMAND="export ENABLE_ICICLE_GPU=true && \
        export ICICLE_BACKEND_INSTALL_DIR='$ICICLE_BACKEND_DIR'"

    echo "GPU acceleration: enabled"
else
    GPU_COMMAND="unset ENABLE_ICICLE_GPU ICICLE_BACKEND_INSTALL_DIR"

    echo "GPU acceleration: disabled"
fi

# Keep the completed window available for inspection.
tmux new-session -d -s "$SESSION" -n experiment "bash"
tmux set-option -t "$SESSION" remain-on-exit on

tmux send-keys -t "$SESSION:experiment" \
    "cd $ROOT_Q && \
    source \$(conda info --base)/etc/profile.d/conda.sh && \
    conda activate $ENV_Q && \
    $GPU_COMMAND && \
    echo \"ENABLE_ICICLE_GPU=\${ENABLE_ICICLE_GPU:-unset}\" && \
    $COMMAND" C-m

tmux attach -t "$SESSION"