#!/bin/bash
# run_tests.sh [extra pytest args]: the BF16 grouped GEMM L0 tests (plain, GLU, dGLU, wgrad) on this node's GPUs 0-3,
# four shards in parallel, so the branch's kernels (9 A/B stages on sm_107a) are checked for correctness on this GPU.
# Env: FE   the cuDNN-FE checkout of the branch (required); its python/cudnn must import (the compiled module
#           _compiled_module*.so copied in, or the branch installed)
#      PY   python (default python3)   MARK (default L0)   OUT (default ./tests_out)
set -u
MARK=${MARK:-L0}; PY=${PY:-python3}; OUT=${OUT:-$PWD/tests_out}; mkdir -p "$OUT"
: "${FE:?set FE to the cuDNN-FE checkout}"
D=gemm/cutedsl
cd "$FE/test/python"
export PYTHONPATH="$FE/python:$FE/test/python${PYTHONPATH:+:$PYTHONPATH}"
shard() {
  local gpu=$1 name=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu $PY -m pytest -p no:cacheprovider -q -rfEs -m "$MARK" "$@" > "$OUT/tests_$name.log" 2>&1
  echo "SHARD $name rc $? : $(tail -n 1 "$OUT/tests_$name.log")"
}
# -k bf16 selects the BF16 cases of the mixed-precision files; it is passed only to those files' runs
shard 0 glu $D/test_grouped_gemm_glu.py -k bf16 "$@" &
shard 1 dglu $D/test_grouped_gemm_dglu.py -k bf16 "$@" &
( shard 2 wgrad $D/test_grouped_gemm_wgrad.py -k bf16 "$@"; shard 2 wgrad_empty $D/test_grouped_gemm_wgrad_empty.py "$@" ) &
shard 3 bf16 $D/test_grouped_gemm_bf16.py $D/test_grouped_gemm_bf16_canonical.py $D/test_grouped_gemm_dglu_activation.py \
  $D/test_grouped_gemm_dglu_bf16_determinism.py $D/test_grouped_dgeglu_autograd.py "$@" &
wait
grep -h "^FAILED\|^ERROR" "$OUT"/tests_*.log | head -40
