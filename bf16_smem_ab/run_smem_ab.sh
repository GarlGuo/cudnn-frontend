#!/bin/bash
# run_smem_ab.sh: lock-step A/B of the BF16 grouped GEMMs at sm_100's shared memory (old, 6 A/B stages) vs the compile
# target's (new; 9 stages on sm_107a), every GPU of this node running the same cell list, one torchrun per claim.
# Any number of jobs can write into the same OUT dir (per-job tags); agg_smem.py merges them.
# Env: FE_PYTHON  cuDNN-FE python/ root of the branch (required)
#      PY         python with torch + a nvidia-cutlass-dsl that targets this GPU (default python3)
#      OUT        output dir (default ./smem_out); files OUT/<set>.<claim>.<JOB_TAG>.jsonl.r<rank> (+ .log)
#      JOB_TAG    unique per job (default <host>_<epoch>_<pid>)
#      SET        fwd | dgrad | wgrad (default fwd): its two kernels x MODELS x EPS
#      KERNELS / MODELS / EPS   override the set's lists (comma-separated), or CELLS=kernel:model:ep,... directly
#      CLAIMS     default,dynamic (default; use dynamic,default for the mirrored job)
#      REVERSE    1 = run the cell list in reverse order (the mirrored job)
#      BUDGET     timing seconds per claim, after the compiles and byte checks (default 540)
#      REPS       samples per arm per direction per pass (default 2)
#      NPROC      ranks = GPUs (default: nvidia-smi count)   GATE_MS  idle gate (default 20)
set -u
K=$(cd "$(dirname "$0")" && pwd)
: "${FE_PYTHON:?set FE_PYTHON to <cudnn-frontend checkout>/python}"
PY=${PY:-python3}; OUT=${OUT:-$PWD/smem_out}; CLAIMS=${CLAIMS:-default,dynamic}; BUDGET=${BUDGET:-540}; REPS=${REPS:-2}
JOB_TAG=${JOB_TAG:-$(hostname -s)_$(date +%s)_$$}; NPROC=${NPROC:-$(nvidia-smi -L | wc -l)}; SET=${SET:-fwd}
case $SET in
  fwd) DEF_KERNELS=fc1_glu,fc2_fwd ;;
  dgrad) DEF_KERNELS=fc2_dglu,fc1_dgrad ;;
  wgrad) DEF_KERNELS=dw1,dw2 ;;
  *) echo "unknown SET $SET"; exit 2 ;;
esac
KERNELS=${KERNELS:-$DEF_KERNELS}
MODELS=${MODELS:-deepseek_v3,qwen35_122b,qwen38_2p4t,qwen35_397b,glm53_flash}
EPS=${EPS:-4,8}
if [ -z "${CELLS:-}" ]; then
  CELLS=""
  for ep in ${EPS//,/ }; do for m in ${MODELS//,/ }; do for k in ${KERNELS//,/ }; do CELLS+="$k:$m:$ep,"; done; done; done
fi
mkdir -p "$OUT"
FE_SHA=$(git -C "$FE_PYTHON" rev-parse --short=9 HEAD 2>/dev/null || echo unknown)
export FE_PYTHON FE_SHA CUDA_MODULE_LOADING=EAGER PYTHONUNBUFFERED=1 GATE_MS=${GATE_MS:-20} CUDNN_FRONTEND_DISABLE_COMPILED_CACHE=1
echo "RUN_SMEM_AB job $JOB_TAG set $SET claims $CLAIMS reverse ${REVERSE:-0} nproc $NPROC budget ${BUDGET}s reps $REPS sha $FE_SHA host $(hostname)"
echo "CELLS $CELLS"
nvidia-smi --query-gpu=index,name,driver_version,clocks.sm,clocks.max.sm,power.draw,power.limit --format=csv,noheader
T0=$SECONDS
IFS=, read -r -a CV <<< "$CLAIMS"
for c in "${CV[@]}"; do
  port=$($PY -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1])")
  base="$OUT/$SET.$c.$JOB_TAG"
  timeout --kill-after=20 $(( BUDGET + 1500 )) $PY -m torch.distributed.run --nnodes 1 --nproc-per-node $NPROC \
    --master-addr 127.0.0.1 --master-port $port "$K/smem_ls.py" --cells "$CELLS" --out "$base.jsonl" \
    --budget $BUDGET --reps $REPS --claim $c $([ "${REVERSE:-0}" = 1 ] && echo --reverse) > "$base.log" 2>&1
  echo "UNIT $SET $c rc $? at $((SECONDS - T0))s"
done
$PY "$K/agg_smem.py" "$OUT" | tee "$OUT/table.$JOB_TAG.md" | head -60
