# BF16 grouped GEMM shared memory on SM107: lock-step kernel A/B (9 vs 6 A/B stages)

## What is being tested

Library: branch `wip/sm107-bf16-smem` on github.com/GarlGuo/cudnn-frontend @ d92778f0e. The branch
`wip/sm107-bf16-smem-ab` is that commit plus this directory (`bf16_smem_ab/`) and nothing else.

The branch sizes the four BF16 grouped GEMM kernels (plain `MoEGroupedGemmBf16Kernel`, GLU
`MoEGroupedGemmGluBiasBf16Kernel`, dGLU `MoEGroupedGemmDgluDbiasBf16Kernel`, wgrad `MoEGroupedGemmWgradBF16Kernel`)
for the compile target's shared memory, `get_smem_capacity_in_bytes()`, instead of the fixed
`get_smem_capacity_in_bytes("sm_100")`. On sm_107a that is 334848 B instead of 232448 B, i.e. **9 A/B stages instead of
6** at the default 256x256 tile. Question: per kernel, how much faster is 9 stages than 6 on VR200?

Arms, all from the same tree, in the same process, timed in lock-step:

- `old`: the kernel object's capacity attribute (`num_smem_capacity`, wgrad: `smem_capacity`) set to
  `get_smem_capacity_in_bytes("sm_100")` = 232448 right after the API builds it, before compile (a benchmark-only hook
  in `smem_ls.py`, no library change): the behaviour before the branch;
- `new`: the branch default (334848 B on sm_107a);
- `old2`: the `old` compiled API again on its own output buffers (A/A control).

Kernels, through the public BF16 API classes with the library's default config (256x256 tile, cluster (2, 1)), the
5 MoE layers at EP4 and EP8 (8192 tokens per rank, routed evenly over the rank's experts, each expert padded to 256 rows):

| name | GEMM | API |
| --- | --- | --- |
| `fc1_glu` | FC1 forward + SwiGLU: x (M, H) x W1 (E, 2I, H) -> C (M, 2I), D (M, I) | `GroupedGemmGluSm100`, generate_c=True |
| `fc2_fwd` | FC2 forward: h (M, I) x W2 (E, H, I) -> (M, H) | `GroupedGemmSm100` |
| `fc2_dglu` | FC2 dgrad fused with dSwiGLU: dY (M, H) x W2 -> dC (M, 2I) | `GroupedGemmDgluSm100`, b_major n |
| `fc1_dgrad` | FC1 dgrad: dC (M, 2I) x W1 -> dX (M, H) | `GroupedGemmSm100`, b_major n |
| `dw1` | wgrad dW1 (E, 2I, H) = dC^T x | `GroupedGemmWgradSm100` |
| `dw2` | wgrad dW2 (E, H, I) = dY^T h | `GroupedGemmWgradSm100` |

Claims: `default` = the API's default scheduler; `dynamic` = `use_dynamic_sched=True` (fc1_glu, fc2_fwd, fc2_dglu,
fc1_dgrad) or `atomic_counter_claim=True` (dw1, dw2).

Before timing, every cell checks every arm's outputs against `old` bit for bit (C and D, dC, dX, dW; the dGLU `dprob`
is accumulated with float atomics, so it gets a max-abs-diff instead). Stages do not change the math: expect 0 bytes.

**Expected `compiled` lines on sm_107a: `old` 232448 / 6 stages and `new` 334848 / 9 stages for all six kernels.** If
`new` shows 232448 / 6, the DSL is not targeting sm_107a and the run is void.

Timing (same method as the previous wgrad A/Bs, `lockstep.py`): all GPUs of the node fire the same arm together after a
drain, a gloo barrier and a 20 ms idle (the GPUs of a tray share power); a 512 MB L2 flush; a ~200 us GPU spin so the
host has enqueued the `execute()` call; one launch timed with events. Every GPU runs the same cell list, so each process
is a complete paired comparison on one physical GPU. Per pass all arms of all cells run forward then backward from a
rotating start, REPS samples each way.

## 0. Setup

```bash
git clone https://github.com/GarlGuo/cudnn-frontend.git fe && cd fe
git checkout wip/sm107-bf16-smem-ab
git diff --stat d92778f0e HEAD -- python test     # must be empty
export FE=$PWD KIT=$PWD/bf16_smem_ab PY=python3   # PY: torch + apache-tvm-ffi + a nvidia-cutlass-dsl that targets sm_107a
# For the tests (step 1) make $FE/python importable as `cudnn` as before (copy _compiled_module*.so into
# $FE/python/cudnn/, or build). The A/B harness itself stubs the compiled module.
```

## 1. Tests (optional, one node, GPUs 0-3, a few minutes)

```bash
OUT=$PWD/tests_out $KIT/run_tests.sh
```

The BF16 L0 tests of the four kernels (`test_grouped_gemm_glu.py -k bf16`, `test_grouped_gemm_dglu.py -k bf16`,
`test_grouped_gemm_wgrad.py -k bf16`, `test_grouped_gemm_wgrad_empty.py`, `test_grouped_gemm_bf16.py`,
`test_grouped_gemm_bf16_canonical.py`, `test_grouped_gemm_dglu_activation.py`,
`test_grouped_gemm_dglu_bf16_determinism.py`, `test_grouped_dgeglu_autograd.py`): the 9-stage kernels and the
gate_then_up BF16 GLU/dGLU on SM107 had not run on a VR200 before.

## 2. Lock-step A/B: 6 jobs

Three sets of two kernels each, 20 cells per set (2 kernels x 5 models x EP4/EP8), both claims in every job, one torchrun
per claim. Each job is about 20 minutes (per claim: ~30-40 s of compiles and byte checks, then BUDGET=540 s of timing,
~100 passes of 240 lock-step samples). GPU memory: ~105 GB (fwd, dgrad) / ~140 GB (wgrad) per GPU; host RSS ~6 GB
per rank.

```bash
cd $WORKDIR
for SET in fwd dgrad wgrad; do
  FE_PYTHON=$FE/python OUT=$PWD/smem_out SET=$SET                               $KIT/run_smem_ab.sh   # job A, node 1
  FE_PYTHON=$FE/python OUT=$PWD/smem_out SET=$SET CLAIMS=dynamic,default REVERSE=1 $KIT/run_smem_ab.sh  # job B, node 2
done
# 6 jobs of ~20 min; any order, any split over jobs/nodes. Merge everything at the end:
$PY $KIT/agg_smem.py $PWD/smem_out > all.md
$PY $KIT/agg_smem.py $PWD/smem_out --fast <host:gpu,host:gpu,...> > fast.md   # the fast GPUs
```

Please run job A on one node and job B (mirrored: claims swapped, cell list reversed) on another, all 4 GPUs of each.
The `--fast` list uses `<hostname>:<GPU index>` exactly as the first table of all.md prints them (each GPU's speed index
for the old and the new arm, 1.00 = median GPU); use the GPUs within ~3% of the fastest and say which.

## 3. What to report back

1. all.md and fast.md in full: the per-GPU speed table (old and new arm), the meta line, the `compiled (kernel, arm,
   smem, stages)` lines, the host enqueue line, any ERROR lines, the per-claim per-cell tables and the summary table, the
   byte-check line.
2. The answer: per kernel and claim the summary row (`new/old` geomean over the 10 cells, median-based and min-based, and
   "faster" = old/new - 1), and the all-kernels rows; from fast.md and from all.md.
3. Anything odd in the spreads: the per-cell `old spread` / `new spread` columns (max/min - 1 of the per-process times
   over processes). The previous VR200 study saw a per-GPU slow mode on the 9-stage BF16 wgrad (much slower on some
   GPUs than on others, a fixed property of the physical GPU, cause unknown). The first table of all.md gives each GPU's speed index for
   `old` and for `new` separately: if one arm is slow on some GPUs and the other is not, say which GPUs and by how much;
   the min-based ratio compares the fastest processes of each arm.
4. Tests (if run): passed / failed / skipped per shard, the first lines of any failure.
5. GPU name, cc, DSL version, driver, node names, and which job ran on which node.

## GB200 smoke (plumbing only)

On sm_100a both arms compile to 232448 B / 6 stages, so new/old must be 1.000: one GB200 tray, 4 GPUs, BUDGET=150 s.
Mixed list (all six kernels, deepseek_v3 + qwen35_122b, EP4/EP8, job A + mirrored job B, 4 processes x 24 passes per
cell): new/old geomean 0.9997 (per kernel and claim 0.998-1.001), A/A 0.9999, 0 differing bytes in 192 checks. wgrad set
(20 cells): new/old 1.0004, A/A 1.0000, 0 bytes. With `OLD_SMEM=163840` (old forced to 3-4 stages) the hook visibly
works: compiled old 163840 / 4 (dGLU 3) vs new 232448 / 6, new/old 0.86 (dGLU) to 0.99, still 0 differing bytes. The 4
GB200 GPUs differ by up to ~6% in speed (per-GPU index 0.96-1.02), identically for both arms: that is what the `old/new
spread` columns show on GB200.

## Reading the tables

- `new/old med`: per process, the median over passes of the per-pass ratio new/old; then the median over processes,
  with the min-max over processes in brackets.
- `new/old min-based`: the fastest process's new time / the fastest process's old time.
- `old2/old A/A`: should be 1.000 +- ~0.002; a larger A/A means the cell's ratios are not trustworthy.
- Summary: geomean over the cells. "faster" = old/new - 1 (+10% = new takes 1/1.1 of old's time).

## Files

| File | Purpose |
| --- | --- |
| `smem_ls.py` | per-rank A/B over a cell list: builds the arms through the public APIs, byte checks, then lockstep |
| `lockstep.py` | the lock-step timer (the previous A/B's, with the pre-launch spin configurable) |
| `run_smem_ab.sh` | one torchrun per claim over a cell set, then agg_smem.py |
| `agg_smem.py` | per-GPU speed table, per-cell tables, per-kernel summary (`--fast`, `--csv`) |
| `run_tests.sh` | the BF16 L0 tests of the four kernels, 4 shards on GPUs 0-3 |
