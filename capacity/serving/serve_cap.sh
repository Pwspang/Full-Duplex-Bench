#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
HERE=$(cd "$(dirname "$0")" && pwd)
: "${MODEL:=nemotron}" "${MAX_SESSIONS:=4}" "${PORT:=8091}" "${MPS_PCT:=100}"
: "${CAP_SOURCE:=$HOME/fdb/vllm-omni-cap}" "${CAP_VENV:=$HOME/fdb/omni-venv}"
: "${RUN_DIR:=$HOME/fdb/capacity_runs/phase1/run-$(date +%s)}"
mkdir -p "$RUN_DIR"
export MODEL MAX_SESSIONS PORT MPS_PCT CAP_SOURCE CAP_VENV RUN_DIR
source "$CAP_VENV/bin/activate"
export PYTHONPATH="$CAP_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_MPS_PIPE_DIRECTORY="$HOME/fdb/capacity_runs/phase1/mps-${SLURM_JOB_ID:-$$}/p"
export CUDA_MPS_LOG_DIRECTORY="$HOME/fdb/capacity_runs/phase1/mps-${SLURM_JOB_ID:-$$}/l"
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$MPS_PCT"
# Keep compiler/driver outputs in the isolated copy and separate SM shares.
export CAP_CACHE_ROOT=${CAP_CACHE_ROOT:-$CAP_SOURCE/.cache/mps-$MPS_PCT}
export VLLM_CACHE_ROOT="$CAP_CACHE_ROOT/vllm"
export TRITON_CACHE_DIR="$CAP_CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CAP_CACHE_ROOT/inductor"
export CUDA_CACHE_PATH="$CAP_CACHE_ROOT/cuda"
export TORCH_EXTENSIONS_DIR="$CAP_CACHE_ROOT/extensions"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if [[ -n ${CAP_TRACE_DIR:-} ]]; then mkdir -p "$CAP_TRACE_DIR"; export CAP_TRACE_DIR; fi
samplers=(); server_pid=''; own_mps=0
cleanup() {
    trap - EXIT TERM INT HUP
    for pid in "${samplers[@]}"; do kill "$pid" 2>/dev/null || true; done
    for pid in "${samplers[@]}"; do wait "$pid" 2>/dev/null || true; done
    if [[ -n $server_pid ]]; then python "$HERE/stop_tree.py" "$server_pid"; wait "$server_pid" 2>/dev/null || true; fi
    if (( own_mps )); then echo quit | nvidia-cuda-mps-control || true; fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP
if [[ ${MPS_EXTERNAL:-0} != 1 ]]; then nvidia-cuda-mps-control -d; own_mps=1; fi
python -c 'import json,os,time,torch; p=torch.cuda.get_device_properties(0); print(json.dumps(dict(ts=time.monotonic_ns(),wall_ns=time.time_ns(),mps_pct=os.getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),name=p.name,uuid=str(getattr(p,"uuid","")),visible_multiprocessors=p.multi_processor_count,total_memory=p.total_memory)))' > "$RUN_DIR/gpu_capacity.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ $MODEL == nemotron ]]; then
    export NEMOTRON_VOICECHAT_LLM_PATH
    NEMOTRON_VOICECHAT_LLM_PATH=$(find "$HOME/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2/snapshots" -mindepth 1 -maxdepth 1 -type d | head -1)
    export NEMOTRON_VOICECHAT_MAX_TOOLS=12
    model_path=${MODEL_PATH:-$(find "$HOME/.cache/huggingface/hub/models--nvidia--NVIDIA-NemotronLabs-VoiceChat-11B/snapshots" -mindepth 1 -maxdepth 1 -type d | head -1)}
    served_name=nvidia/NVIDIA-NemotronLabs-VoiceChat-11B
    deploy=${DEPLOY_CONFIG:-$HERE/deploy/nemotron_duplex_${MAX_SESSIONS}.yaml}
elif [[ $MODEL == haru ]]; then
    model_path=${MODEL_PATH:-$HOME/fdb/capacity_runs/phase1/models/Haru-4B}
    served_name=higurashi-ai/Haru-4B
    deploy=${DEPLOY_CONFIG:-$HERE/deploy/haru_${MAX_SESSIONS}.yaml}
elif [[ $MODEL == personaplex ]]; then
    model_path=${MODEL_PATH:-nvidia/personaplex-7b-v1}; served_name=nvidia/personaplex-7b-v1
    deploy=${DEPLOY_CONFIG:-$HERE/deploy/personaplex_${MAX_SESSIONS}.yaml}
else echo "Unknown MODEL=$MODEL" >&2; exit 2; fi
pin=(); if [[ -n ${SERVER_CPUS:-} ]]; then pin=(taskset -c "$SERVER_CPUS"); fi
python -c 'import json,time,os; print(json.dumps(dict(ts=time.monotonic_ns(),wall_ns=time.time_ns(),hostname=os.uname().nodename,env={k:os.getenv(k) for k in ["MODEL","MAX_SESSIONS","SERVER_CPUS","MPS_PCT","PORT","CAP_TRACE_DIR","CUDA_VISIBLE_DEVICES"]})))' > "$RUN_DIR/server_anchor.json"
cd "$CAP_SOURCE"
"${pin[@]}" python -m vllm_omni.entrypoints.cli.main serve "$model_path" --omni --served-model-name "$served_name" --deploy-config "$deploy" --host 127.0.0.1 --port "$PORT" > "$RUN_DIR/server.log" 2>&1 &
server_pid=$!; echo "$server_pid" > "$RUN_DIR/server.pid"
python "$HERE/sample.py" host --pid "$server_pid" --port "$PORT" --out "$RUN_DIR/host.jsonl" & samplers+=("$!")
python "$HERE/sample.py" metrics --pid "$server_pid" --port "$PORT" --out "$RUN_DIR/metrics.jsonl" & samplers+=("$!")
# nvidia-smi timestamps are wall clock; gpu_anchor supplies the monotonic pair.
python -c 'import json,time; print(json.dumps(dict(ts=time.monotonic_ns(),wall_ns=time.time_ns(),local_utc_offset_s=-time.timezone,tzname=time.tzname)))' > "$RUN_DIR/gpu_anchor.json"
nvidia-smi -i "${GPU_SAMPLE_INDEX:-${CUDA_VISIBLE_DEVICES:-0}}" --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm --format=csv -lms 100 > "$RUN_DIR/gpu.csv" 2>&1 & samplers+=("$!")
if [[ -n ${GPU_CONTENDER_DUTY:-} ]]; then
    : "${GPU_CONTENDER_CPU:?Set one allocated CPU outside SERVER_CPUS for the contender}"
    CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=${GPU_CONTENDER_MPS_PCT:-100} python "$HERE/gpu_contender.py" --duty "$GPU_CONTENDER_DUTY" --cpu "$GPU_CONTENDER_CPU" --out "$RUN_DIR/contender.jsonl" --ready-url "http://127.0.0.1:$PORT/health" & samplers+=("$!")
fi
wait "$server_pid"
