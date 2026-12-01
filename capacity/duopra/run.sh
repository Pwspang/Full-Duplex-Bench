#!/usr/bin/env bash
# Execute inside the single owned Slurm allocation. No resubmission.
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8
model_name=${1:?duopra or venus}
capture=${2:?native, profile, or control}
shift 2
run_root="$HOME/fdb/capacity_runs/duopra"
model_cache="$HOME/.cache/huggingface/hub"
model_args=()
if [[ "$model_name" == duopra ]]; then
    model_path="$model_cache/models--Chechen123--Duopra/snapshots/4fa4bdd10242b3d1ae2ac99875547e24a5847efc"
    model_args+=(--preserve-fp32)
elif [[ "$model_name" == venus ]]; then
    model_path="$model_cache/models--inclusionAI--Realtime-Venus/snapshots/a1d95d3ac61416c8db34736b152241396850a6ed/Realtime-Venus-Audio"
else
    exit 2
fi
if [[ "$capture" == profile ]]; then model_args+=(--profile); fi
if [[ "$capture" == control ]]; then model_args+=(--timers-off); fi
exec "$HOME/fdb/duopra/venv/bin/python" -u "$HOME/fdb/duopra/scripts/trace.py" \
    --model "$model_path" --audio "$run_root/input/workload.wav" \
    --out "$run_root/$model_name-$capture" "${model_args[@]}" "$@"
