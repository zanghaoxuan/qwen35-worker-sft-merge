#!/usr/bin/env bash
set -euo pipefail

# Qwen3.5 High-Throughput Fast-SFT Launcher (Local 8xH100 & Multi-Node 16/32xH100 MLP RDMA)
# Stack: PyTorch FSDP2 (2D HSDP) + Built-in Varlen FlashAttention-2 + FLA GatedDeltaNet Varlen Packing
#        + Liger-Kernel (RMSNorm/SwiGLU/RoPE) + Fused AdamW + Multi-Worker Async Fast Video Decode
#        + Length-Balanced Rank-Synchronized Packing.
#
# Never modifies /share/train/SFT_pipeline; applies v2 + fast-decode overrides onto an ephemeral /tmp copy.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SHARED="${SHARED_PIPELINE:-/share/train/SFT_pipeline}"
V2_SCRIPT_DIR="${V2_SCRIPT_DIR:-/all-flash/code/sft-pipeline-understanding}"
RUNTIME_TAR="${SFT_RUNTIME_TAR:-$SHARED/runtimes/sft-ovo-8c97c40654d9/runtime.tar}"
RUNTIME_SHA256="${SFT_RUNTIME_SHA256:-8c97c40654d9d9af4acb6189bee33956a4aacea613dda08430c6c838aeaef8c3}"
KERNELS_DIR="${SFT_KERNELS_DIR:-$SHARED/releases/SFT-pipeline-v11/kernels}"
DEPS_DIR="$SCRIPT_DIR/deps"
TRAIN_PY="$SHARED/.venv/bin/python"
SWANLAB_PY="${SWANLAB_PYTHON:-/all-flash/code/SFT-Qwen3.5-9B/runtime/sft-venv/bin/python}"

MODEL="${MODEL:-/share/models/Qwen3.5-9B}"
DATA="${DATA:-$SHARED/data/mix-data-20261214}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
OUTPUT_DIR="${OUTPUT_DIR:-/share/result/ban/$RUN_NAME}"
WORK_DIR="${WORK_DIR:-/all-flash/tmp/fast-sft-runs/$RUN_NAME}"
NNODES="${NNODES:-1}"
GPUS="${GPUS:-8}"
SHARD_SIZE="${SHARD_SIZE:-$GPUS}"
GLOBAL_BATCH="${GLOBAL_BATCH:-64}"
PACK_MAX_TOKENS="${PACK_MAX_TOKENS:-16384}"
MAX_SAMPLES_PER_PACK="${MAX_SAMPLES_PER_PACK:-16}"
STEPS="${STEPS:-0}"
EPOCHS="${EPOCHS:-2.0}"
LR="${LR:-1e-5}"
VISION_LR="${VISION_LR:-}"
HEAD_LR_SCALE="${HEAD_LR_SCALE:-1.0}"
EXPORT_STEPS="${EXPORT_STEPS:-}"
WORKER_MIX_INDEX="${WORKER_MIX_INDEX:-}"
WORKER_PLAN="${WORKER_PLAN:-joint_13bench}"
MAX_FRAMES="${MAX_FRAMES:-64}"
TRAIN_VISION="${TRAIN_VISION:-0}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
LR_SCHEDULER="${LR_SCHEDULER:-cosine}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
SEED="${SEED:-42}"
SAVE_EVERY="${SAVE_EVERY:-250}"
KEEP_LATEST_CHECKPOINT="${KEEP_LATEST_CHECKPOINT:-1}"
SAMPLING="${SAMPLING:-benchmark}"
IMAGE_SIZE="${IMAGE_SIZE:-448}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-66000}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
# Force AV_THREADS=1 unless explicitly allowed: FFmpeg thread_type='AUTO' deadlocks on early-exit
# pick_video() in StreamingBench; process-level parallelism comes from NUM_WORKERS=4 (32/node).
if [[ "${SFT_ALLOW_MULTI_AV_THREADS:-0}" == "1" ]]; then
    AV_THREADS="${AV_THREADS:-1}"
else
    AV_THREADS="1"
fi
USE_LIGER="${USE_LIGER:-1}"
USE_VARLEN_FLASH="${USE_VARLEN_FLASH:-1}"
ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-1}"
OFFLOAD_MIN_TOKENS="${OFFLOAD_MIN_TOKENS:-40960}"
SKIP_EXPORT="${SKIP_EXPORT:-0}"
RESUME="${RESUME:-}"

# v2 & fast-decode overrides
export SFT_UNIFY_PROMPT="${SFT_UNIFY_PROMPT:-1}"
export SFT_UNIFY_EOS="${SFT_UNIFY_EOS:-1}"
export SFT_LOSS_AVERAGE="${SFT_LOSS_AVERAGE:-sample}"
export SFT_LABEL_SMOOTHING="${SFT_LABEL_SMOOTHING:-0.05}"
export SFT_PURE_TEXT="${SFT_PURE_TEXT:-1}"
export SFT_SKIP_MEDIA_SHA="${SFT_SKIP_MEDIA_SHA:-1}"
export SFT_FAST_MME_SEEK="${SFT_FAST_MME_SEEK:-0}"
export SFT_AV_THREADS="$AV_THREADS"

# SwanLab tracking (mirrors run_hsdp32_understanding_v2.sh)
SFT_SWANLAB_PROJECT="${SFT_SWANLAB_PROJECT:-${SWANLAB_PROJECT:-understanding-heban}}"
SFT_SWANLAB_EXPERIMENT_NAME="${SFT_SWANLAB_EXPERIMENT_NAME:-${SWANLAB_EXPERIMENT_NAME:-$RUN_NAME}}"
SFT_SWANLAB_DESCRIPTION="${SFT_SWANLAB_DESCRIPTION:-${SWANLAB_DESCRIPTION:-Qwen3.5 Fast-SFT (FSDP2+HSDP+VarlenPacking+Liger+FA2+AsyncDecode)}}"
SFT_SWANLAB_MODE="${SFT_SWANLAB_MODE:-${SWANLAB_MODE:-online}}"
unset SWANLAB_PROJECT SWANLAB_EXPERIMENT_NAME SWANLAB_DESCRIPTION SWANLAB_MODE

case "$RUN_NAME" in .|..|*/*) echo "Invalid RUN_NAME: $RUN_NAME" >&2; exit 2 ;; esac

HOST="$(hostname -s)"
mkdir -p "$WORK_DIR" "$OUTPUT_DIR"

if [[ "$NNODES" == "1" ]]; then
    node_rank=0
    master_addr="127.0.0.1"
    master_port="${MASTER_PORT:-29510}"
    rendezvous_mode="standalone"
elif [[ -n "${MASTER_ADDR:-}" ]]; then
    node_rank="${NODE_RANK:-${RANK:-0}}"
    master_addr="$MASTER_ADDR"
    master_port="${MASTER_PORT:-29500}"
    rendezvous_mode="platform"
else
    if [[ -n "${NODE_RANK:-}" ]]; then
        node_rank="$NODE_RANK"
    elif [[ -n "${MLP_REPLICA_INDEX:-}" ]]; then
        node_rank="$MLP_REPLICA_INDEX"
    elif [[ "$HOST" =~ -([0-9]+)$ ]]; then
        node_rank="${BASH_REMATCH[1]}"
    else
        echo "Cannot determine node rank from env or hostname '$HOST'" >&2
        exit 2
    fi
    master_port="${MASTER_PORT:-29500}"
    rendezvous_mode="file"
fi

echo "[node=$node_rank host=$HOST] Fast-SFT setup (mode=$rendezvous_mode nnodes=$NNODES gpus=$GPUS gb=$GLOBAL_BATCH pack_tok=$PACK_MAX_TOKENS workers=$NUM_WORKERS)"

req_list=("$RUNTIME_TAR" "$TRAIN_PY" "$MODEL/config.json" "$DEPS_DIR/liger_kernel")
if [[ -n "$WORKER_MIX_INDEX" ]]; then
    req_list+=("$WORKER_MIX_INDEX/mix_index.sqlite" "$WORKER_MIX_INDEX/plans.json")
else
    req_list+=("$DATA/index.sqlite" "$DATA/manifest.json")
fi
for req in "${req_list[@]}"; do
    if [[ ! -e "$req" ]]; then
        echo "[node=$node_rank] Missing required path: $req" >&2
        exit 2
    fi
done

# Unpack official runtime locally and apply v2 + fast-decode overrides (immutable /share untouched)
printf '%s  %s\n' "$RUNTIME_SHA256" "$RUNTIME_TAR" | sha256sum --check --status
runtime="$(mktemp -d /tmp/qwen35-fast-sft-rt.XXXXXX)"
cleanup() {
    if [[ "${node_rank:-1}" == "0" && -d "${LOCAL_TRITON_BASE:-}/rank-0" && -d "${SHARED_TRITON_CACHE:-}" ]]; then
        cp -rn "$LOCAL_TRITON_BASE/rank-0"/. "$SHARED_TRITON_CACHE"/ 2>/dev/null || true
    fi
    rm -rf -- "$runtime"
}
trap cleanup EXIT
tar -xf "$RUNTIME_TAR" -C "$runtime"
"$TRAIN_PY" "$V2_SCRIPT_DIR/apply_v2_overrides.py" "$runtime"
"$TRAIN_PY" - "$runtime" "$AV_THREADS" "$SFT_SKIP_MEDIA_SHA" "$SFT_FAST_MME_SEEK" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "/all-flash/code/qwen35-fast-sft")
from fast_dataset import apply_fast_decode_overrides
applied = apply_fast_decode_overrides(
    Path(sys.argv[1]),
    av_threads=int(sys.argv[2]),
    skip_media_sha=(sys.argv[3] == "1"),
    fast_mme_seek=(sys.argv[4] == "1"),
)
print(f"[fast_decode_overrides] applied={applied}", flush=True)
PY

# Pre-warmed Triton cache staged once per node onto local /tmp (fast local I/O + zero NFS storm!)
SHARED_TRITON_CACHE="${SHARED_TRITON_CACHE:-/all-flash/tmp/triton-fast-sft-cache}"
SHARED_TRITON_TAR="${SHARED_TRITON_TAR:-${SHARED_TRITON_CACHE}.tar}"
LOCAL_TRITON_BASE="$runtime/triton-cache"
LOCAL_TRITON_SEED="$LOCAL_TRITON_BASE/seed"
mkdir -p -- "$LOCAL_TRITON_BASE"
if [[ -f "$SHARED_TRITON_TAR" ]]; then
    mkdir -p -- "$LOCAL_TRITON_SEED"
    tar -xf "$SHARED_TRITON_TAR" -C "$LOCAL_TRITON_SEED" 2>/dev/null || true
elif [[ -d "$SHARED_TRITON_CACHE" ]]; then
    mkdir -p -- "$LOCAL_TRITON_SEED"
    cp -rn "$SHARED_TRITON_CACHE"/. "$LOCAL_TRITON_SEED"/ 2>/dev/null || true
fi
export SHARED_TRITON_CACHE LOCAL_TRITON_BASE LOCAL_TRITON_SEED
export PYTORCH_KERNEL_CACHE_PATH="$LOCAL_TRITON_BASE/torch-kernels-main"
mkdir -p -- "$PYTORCH_KERNEL_CACHE_PATH"

export TMPDIR=/tmp
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$SCRIPT_DIR:$DEPS_DIR:$KERNELS_DIR:$runtime:$SHARED/.venv/lib/python3.11/site-packages:$SHARED/deps/arrow"

if [[ "$NNODES" != "1" ]]; then
    if [[ -d /dev/infiniband && ! -e /usr/lib/x86_64-linux-gnu/libibverbs.so.1 && -d "$DEPS_DIR/rdma-libs" ]]; then
        cp -rn "$DEPS_DIR/rdma-libs/etc/libibverbs.d" /etc/ 2>/dev/null || true
        cp -rn "$DEPS_DIR/rdma-libs/usr/lib/x86_64-linux-gnu/"* /usr/lib/x86_64-linux-gnu/ 2>/dev/null || true
        cp -rn "$DEPS_DIR/rdma-libs/lib/x86_64-linux-gnu/"* /lib/x86_64-linux-gnu/ 2>/dev/null || true
        cp -rn "$DEPS_DIR/rdma-libs/usr/bin/"* /usr/bin/ 2>/dev/null || true
        ldconfig 2>/dev/null || true
        echo "[node=$node_rank] Enabled user-space rdma-core/libibverbs for InfiniBand RDMA"
    fi
    if [[ -z "${NCCL_SOCKET_IFNAME:-}" ]] && ip link show eth0 >/dev/null 2>&1; then
        export NCCL_SOCKET_IFNAME=eth0
        export NCCL_SOCKET_FAMILY=AF_INET
    fi
    if [[ -z "${GLOO_SOCKET_IFNAME:-}" ]] && ip link show eth0 >/dev/null 2>&1; then
        export GLOO_SOCKET_IFNAME=eth0
    fi
fi

# File-based rendezvous fallback for MLP multi-node jobs without MASTER_ADDR
rdv_dir=""
if [[ "$rendezvous_mode" == "file" ]]; then
    job_tag="${MLP_JOB_ID:-${HOST%-worker-[0-9]*}}"
    rdv_dir="$WORK_DIR/rendezvous/$job_tag"
    mkdir -p -- "$rdv_dir"
    master_addr_file="$rdv_dir/.master_addr"
    if [[ "$node_rank" == "0" ]]; then
        master_addr="$(hostname -I | tr ' ' '\n' | awk '/^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$/ && $1 !~ /^127\./ {print; exit}')"
        if [[ -z "$master_addr" ]]; then
            echo "[node=0] Failed to determine non-loopback IPv4 address" >&2
            touch "$rdv_dir/TRAINING_FAILED"
            exit 2
        fi
        printf '%s\n' "$master_addr" > "$master_addr_file.tmp.$$"
        mv "$master_addr_file.tmp.$$" "$master_addr_file"
    else
        deadline=$((SECONDS + ${MASTER_ADDR_WAIT_SECONDS:-300}))
        while [[ ! -s "$master_addr_file" ]] && (( SECONDS < deadline )); do
            [[ -f "$rdv_dir/TRAINING_FAILED" ]] && exit 3
            sleep 1
        done
        if [[ ! -s "$master_addr_file" ]]; then
            echo "[node=$node_rank] Timed out waiting for $master_addr_file" >&2
            exit 2
        fi
        master_addr="$(head -n 1 "$master_addr_file")"
    fi
fi

# Preflight GPU + kernel check (with retries matching v2 launcher)
preflight_ok=0
for attempt in 1 2 3 4 5 6; do
    if "$TRAIN_PY" -c '
import sys, torch, transformers, av, fla, causal_conv1d, liger_kernel
exp = int(sys.argv[1])
cnt = torch.cuda.device_count()
assert torch.cuda.is_available() and cnt >= exp and torch.cuda.is_bf16_supported(), f"GPU preflight failed: cnt={cnt} exp={exp}"
print(f"[preflight OK] gpus={cnt}/{exp} torch={torch.__version__} tf={transformers.__version__} dev={torch.cuda.get_device_name(0)}", flush=True)
' "$GPUS"; then
        preflight_ok=1
        break
    fi
    echo "[node=$node_rank] GPU/BF16 preflight attempt $attempt/6 failed; retrying in 10s" >&2
    sleep 10
done
if (( ! preflight_ok )); then
    echo "[node=$node_rank] GPU/BF16 preflight failed" >&2
    [[ -n "$rdv_dir" ]] && touch "$rdv_dir/TRAINING_FAILED"
    exit 3
fi

if [[ "$rendezvous_mode" == "file" ]]; then
    touch "$rdv_dir/.worker_${node_rank}.ready"
    deadline=$((SECONDS + ${WORKER_READY_WAIT_SECONDS:-600}))
    ready=0
    while (( SECONDS < deadline )); do
        [[ -f "$rdv_dir/TRAINING_FAILED" ]] && { echo "[node=$node_rank] Another worker failed preflight" >&2; exit 3; }
        ready=0
        for ((i = 0; i < NNODES; i++)); do
            [[ -f "$rdv_dir/.worker_${i}.ready" ]] && ((ready += 1))
        done
        (( ready == NNODES )) && break
        sleep 2
    done
    if (( ready != NNODES )); then
        echo "[node=$node_rank] Timed out waiting for workers ($ready/$NNODES ready)" >&2
        touch "$rdv_dir/TRAINING_FAILED"
        exit 3
    fi
fi

# Optional SwanLab credential file
if [[ "$node_rank" == "0" && -z "${SWANLAB_API_KEY:-}" ]]; then
    swanlab_key_file="${SWANLAB_CREDENTIAL_FILE:-$WORK_DIR/.swanlab_api_key}"
    if [[ -s "$swanlab_key_file" ]]; then
        IFS= read -r SWANLAB_API_KEY < "$swanlab_key_file"
        export SWANLAB_API_KEY
        rm -f -- "$swanlab_key_file"
    fi
fi

if [[ "$NNODES" == "1" ]]; then
    launch=(--standalone --nproc_per_node="$GPUS")
else
    launch=(--nnodes="$NNODES" --nproc_per_node="$GPUS" --node_rank="$node_rank" --master_addr="$master_addr" --master_port="$master_port")
fi

train_args=(
    --model "$MODEL"
    --output "$OUTPUT_DIR"
    --work-dir "$WORK_DIR"
    --sampling "$SAMPLING"
    --image-size "$IMAGE_SIZE"
    --max-frames "$MAX_FRAMES"
    --max-seq-length "$MAX_SEQ_LENGTH"
    --global-batch "$GLOBAL_BATCH"
    --pack-max-tokens "$PACK_MAX_TOKENS"
    --max-samples-per-pack "$MAX_SAMPLES_PER_PACK"
    --steps "$STEPS"
    --epochs "$EPOCHS"
    --lr "$LR"
    --head-lr-scale "$HEAD_LR_SCALE"
    --weight-decay "$WEIGHT_DECAY"
    --warmup-ratio "$WARMUP_RATIO"
    --lr-scheduler "$LR_SCHEDULER"
    --max-grad-norm "$MAX_GRAD_NORM"
    --loss-average "$SFT_LOSS_AVERAGE"
    --label-smoothing "$SFT_LABEL_SMOOTHING"
    --shard-size "$SHARD_SIZE"
    --num-workers "$NUM_WORKERS"
    --prefetch-factor "$PREFETCH_FACTOR"
    --use-liger "$USE_LIGER"
    --use-varlen-flash "$USE_VARLEN_FLASH"
    --activation-checkpointing "$ACTIVATION_CHECKPOINTING"
    --offload-min-tokens "$OFFLOAD_MIN_TOKENS"
    --pure-text-sync "$SFT_PURE_TEXT"
    --seed "$SEED"
    --save-every "$SAVE_EVERY"
    --keep-latest-checkpoint "$KEEP_LATEST_CHECKPOINT"
)
if [[ -n "$WORKER_MIX_INDEX" ]]; then
    train_args+=(--worker-mix-index "$WORKER_MIX_INDEX" --worker-plan "$WORKER_PLAN")
else
    train_args+=(--release "$DATA")
fi
[[ -n "$EXPORT_STEPS" ]] && train_args+=(--export-steps "$EXPORT_STEPS")
[[ "$TRAIN_VISION" == "1" ]] && train_args+=(--train-vision)
[[ -n "$VISION_LR" ]] && train_args+=(--vision-lr "$VISION_LR")
[[ "$SKIP_EXPORT" == "1" ]] && train_args+=(--skip-export)
[[ -n "$RESUME" ]] && train_args+=(--resume "$RESUME")
if [[ -n "${DATASETS:-}" ]]; then
    read -r -a ds_arr <<< "$DATASETS"
    train_args+=(--datasets "${ds_arr[@]}")
fi
if [[ -n "${TASKS:-}" ]]; then
    read -r -a task_arr <<< "$TASKS"
    train_args+=(--tasks "${task_arr[@]}")
fi

unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE

if [[ "$node_rank" == "0" ]]; then
    if command -v ibv_devinfo >/dev/null 2>&1; then
        echo "[node=0] RDMA devices: $(ibv_devinfo -l 2>/dev/null | tr '\n' ' ' || true)"
    elif [[ -d /sys/class/infiniband ]]; then
        echo "[node=0] IB sysfs: $(ls /sys/class/infiniband 2>/dev/null | tr '\n' ' ' || true)"
    fi
fi

cmd=(
    "$TRAIN_PY" -m torch.distributed.run "${launch[@]}" --max-restarts=0
    --no-python bash -c '
        export TRITON_CACHE_DIR="$LOCAL_TRITON_BASE/rank-${LOCAL_RANK:?}"
        export PYTORCH_KERNEL_CACHE_PATH="$LOCAL_TRITON_BASE/torch-kernels-rank-${LOCAL_RANK:?}"
        mkdir -p "$TRITON_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH"
        if [[ -d "$LOCAL_TRITON_SEED" ]]; then
            cp -rn "$LOCAL_TRITON_SEED"/. "$TRITON_CACHE_DIR"/ 2>/dev/null || true
        fi
        if [[ "${RANK:-1}" == "0" ]]; then
            export NCCL_DEBUG=INFO
            export NCCL_DEBUG_SUBSYS=INIT,NET
        fi
        exec "$@"
    ' worker
    "$TRAIN_PY" -u "$SCRIPT_DIR/train_fast_sft.py" "${train_args[@]}"
)

swanlab_steps="$STEPS"
if [[ -z "$swanlab_steps" || "$swanlab_steps" == "0" ]]; then
    swanlab_steps="$("$TRAIN_PY" -c 'import sys; print(max(1, int(round((int(sys.argv[1]) // int(sys.argv[2])) * float(sys.argv[3])))))' "${TOTAL_SAMPLES:-143595}" "$GLOBAL_BATCH" "$EPOCHS")"
fi

echo "[node=$node_rank] Launching Qwen3.5 Fast-SFT -> master=$master_addr:$master_port output=$OUTPUT_DIR steps=$swanlab_steps"
set +e
if [[ "$node_rank" == "0" && "$SFT_SWANLAB_MODE" != "disabled" && -x "$SWANLAB_PY" && -f "$V2_SCRIPT_DIR/swanlab_bridge.py" ]]; then
    "${cmd[@]}" 2>&1 | env -u PYTHONPATH -u SWANLAB_PROJECT -u SWANLAB_EXPERIMENT_NAME -u SWANLAB_DESCRIPTION -u SWANLAB_MODE \
        "$SWANLAB_PY" -u "$V2_SCRIPT_DIR/swanlab_bridge.py" \
        --project "$SFT_SWANLAB_PROJECT" \
        --experiment-name "$SFT_SWANLAB_EXPERIMENT_NAME" \
        --description "$SFT_SWANLAB_DESCRIPTION" \
        --mode "$SFT_SWANLAB_MODE" \
        --work-dir "$WORK_DIR" \
        --output-dir "$OUTPUT_DIR" \
        --log-file "$WORK_DIR/train-node0.log" \
        --total-steps "$swanlab_steps" \
        --global-batch "$GLOBAL_BATCH" \
        --total-samples "${TOTAL_SAMPLES:-143595}" \
        --epochs "$EPOCHS"
    rc=${PIPESTATUS[0]}
else
    "${cmd[@]}" 2>&1 | tee -a "$WORK_DIR/train-node${node_rank}.log"
    rc=${PIPESTATUS[0]}
fi
set -e

if (( rc != 0 )); then
    echo "[node=$node_rank] Fast-SFT exited with status $rc" >&2
    touch "$WORK_DIR/TRAINING_FAILED"
fi
exit "$rc"
