#!/usr/bin/env bash
#SBATCH --partition=4RTXq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=160
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --job-name=duplex-cap
set -euo pipefail
: "${SERVING_DIR:=$HOME/fdb/vllm-omni-cap/capacity/serving}"
: "${RUN_DIR:=$HOME/fdb/capacity_runs/phase1/job-$SLURM_JOB_ID}"
export RUN_DIR
mkdir -p "$RUN_DIR"
# Select actual allocated cores rather than assuming global CPU IDs 0..31.
mapfile -t cpu_sets < <("$HOME/fdb/omni-venv/bin/python" - <<'PYCPU'
import os
from pathlib import Path
def expand(text):
    result=[]
    for part in text.split(','):
        ends=part.split('-');result.extend(range(int(ends[0]),int(ends[-1])+1))
    return result
allowed=set(os.sched_getaffinity(0));keys={};cores=[];seen=set()
for cpu in sorted(allowed):
    p=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    key=((p/'physical_package_id').read_text(),(p/'core_id').read_text());keys[cpu]=key
    if key not in seen:seen.add(key);cores.append(cpu)
server=expand(os.environ['SERVER_CPUS']) if os.getenv('SERVER_CPUS') else cores[:16]
assert set(server)<=allowed, 'SERVER_CPUS is outside the Slurm allocation'
server_keys={keys[c] for c in server}
contender=None
if os.getenv('GPU_CONTENDER_DUTY') is not None:
    contender=int(os.environ['GPU_CONTENDER_CPU']) if os.getenv('GPU_CONTENDER_CPU') else next(c for c in cores if keys[c] not in server_keys)
    assert contender in allowed and keys[contender] not in server_keys, 'Reserve a physical core outside SERVER_CPUS for the contender'
reserved=server_keys | ({keys[contender]} if contender is not None else set())
client=expand(os.environ['CLIENT_CPUS']) if os.getenv('CLIENT_CPUS') else [c for c in cores if keys[c] not in reserved]
assert client and set(client)<=allowed, 'Allocate client cores inside the Slurm allocation'
assert not reserved & {keys[c] for c in client}, 'Server/client physical cores overlap'
print(','.join(map(str,server)))
print(','.join(map(str,client)))
print(contender if contender is not None else '')
PYCPU
)
export SERVER_CPUS=${cpu_sets[0]}
client_cpus=${cpu_sets[1]}
export GPU_CONTENDER_CPU=${cpu_sets[2]:-}
export CAP_BENCH_DIR=${CAP_BENCH_DIR:-$RUN_DIR/bench}
"$SERVING_DIR/serve_cap.sh" & launcher=$!
cleanup() { kill "$launcher" 2>/dev/null || true; wait "$launcher" 2>/dev/null || true; }
trap cleanup EXIT
trap 'exit 143' TERM INT
for ((i=0;i<1200;i++)); do
    kill -0 "$launcher" || { tail -100 "$RUN_DIR/server.log"; exit 1; }
    if grep -q 'Duplex warmup finished' "$RUN_DIR/server.log" 2>/dev/null || curl -fsS "http://127.0.0.1:${PORT:-8091}/health" >/dev/null 2>&1; then break; fi
    sleep 1
done
curl -fsS "http://127.0.0.1:${PORT:-8091}/health" >/dev/null
if [[ -n ${WARMUP_CMD:-} ]]; then
    taskset -c "$client_cpus" bash -c "$WARMUP_CMD"
else
    warm_args=(--model "${MODEL:-nemotron}" --max-sessions "${MAX_SESSIONS:-4}" --ns "${MAX_SESSIONS:-4}" --tag "job-warm-$SLURM_JOB_ID" --attach-run-dir "$RUN_DIR" --only-warm --client-cpu-list "$client_cpus")
    if [[ -z ${CAP_TRACE_DIR:-} ]]; then warm_args+=(--no-trace); fi
    "$HOME/fdb/omni-venv/bin/python" "$SERVING_DIR/run_warm_matrix.py" "${warm_args[@]}"
fi
: "${CLIENT_CMD:?Set CLIENT_CMD to a same-node client command}"
taskset -c "$client_cpus" bash -c "$CLIENT_CMD"

# Persist aggregate-only timing samples after the client finishes.
"$HOME/fdb/omni-venv/bin/python" - "$RUN_DIR/server.pid" <<'PYBENCH'
import psutil,signal,sys,time
try:
    for process in psutil.Process(int(open(sys.argv[1]).read())).children(recursive=True):
        if 'StageEngineCore' in process.name():process.send_signal(signal.SIGUSR1)
    time.sleep(1)
except psutil.NoSuchProcess:pass
PYBENCH
