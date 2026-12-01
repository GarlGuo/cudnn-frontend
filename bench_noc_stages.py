"""bench_noc_stages.py: kernel-alone A/B on SM107 (VR200) of cuDNN-FE's Rubin kernels without a C store, new
(wip/2889-rubin-noc-stages) vs old (f32cf8129): the C stages' shared memory goes to the A/B stages only where that adds
a whole A/B stage and keeps at least 2 D stages (the MXFP8 quant kernel with E4M3 D + SFD).

By default it times only the quant kernel: MXFP8 (the changed config) and NVFP4 with FP32 D (unchanged since the
revision: a null A/B that shows the harness noise).

Arms (same process, same helpers; only the kernel file differs):
  new  the kernel module imported from the checkout (cudnn on PYTHONPATH)
  old  the same module's file at --old-ref (git show), loaded as a sibling module of the new one

Kernels (--kernels, default quant):
  quant  the Rubin quant kernel (FC2) as the API builds it: generate_c=False, C = D, dynamic scheduler, 256x256,
         cluster (2, 1).  A [rows, I] x W2 [E, H, I] -> D [rows, H].
           MXFP8 (sf_vec 32, E8M0): E4M3 D + D_col + row / column SFD (norm const 1).  A/B 8 -> 9, D 6 -> 2.
           NVFP4 (sf_vec 16, E4M3 scales): D per --nvfp4-d.  fp32 (A/B 7, D 2) and bf16 (with amax; A/B 8, D 1):
           byte-identical code, null A/Bs.
  glu    the stock Rubin GLU (FC1), NVFP4 only, on SF atoms, generate_c=False, dynamic scheduler, 256x256,
         cluster (2, 1).  A [rows, H] x W1 [E, 2I, H] -> BF16 D [rows, I].  A/B 7, byte-identical code (reverted).
Every cell first runs both arms once on 0xFF-filled outputs and compares all outputs byte for byte (fails loudly
otherwise), and checks the stage counts above (fails if the import is not the new tree).

Shapes: hidden H, experts E, top_k, intermediate I per model; T tokens per GPU (default 8192); the rank holds E / EP
experts with T * top_k * EP / E rows each (uniform routing), padded to 256.

Timing: L2 flushed (512 MB memset) before every launch; per sample, the arms alternate in mirrored order (new old ...
old new, the order flipped every sample); the median over --samples of each sample's median launch time, in us.

Usage (one GPU, nothing else running; from a checkout of wip/2889-rubin-noc-stages, nothing else on PYTHONPATH):
  PYTHONPATH=<checkout>/python python bench_noc_stages.py [--models ...] [--ep 4,8] [--recipes mxfp8,nvfp4] \
      [--kernels quant] [--nvfp4-d fp32] [--tokens 8192] [--samples 10] [--reps 20] [--out results.jsonl]
CPU compile-only check (no GPU): CUDA_VISIBLE_DEVICES= CUTE_DSL_ARCH=sm_107a ... --compile-only --device cpu --tokens 256
"""

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import torch

MODEL_SHAPES = {
    "deepseek_v3": dict(hidden=7168, experts=256, top_k=8, intermediate=2048),
    "qwen35_122b": dict(hidden=3072, experts=256, top_k=8, intermediate=1024),
    "qwen35_397b": dict(hidden=4096, experts=512, top_k=10, intermediate=1024),
    "glm53_flash": dict(hidden=4096, experts=288, top_k=8, intermediate=2048),
    "qwen38_2p4t": dict(hidden=8192, experts=512, top_k=10, intermediate=2048),
}
SF_VEC = {"mxfp8": 32, "nvfp4": 16}
ROWS_ALIGNMENT = 256
MODULES = {
    "quant": ("cudnn.gemm.cutedsl.grouped.quant.moe_blockscaled_grouped_gemm_quant_rubin", "BlockScaledMoEGroupedGemmQuantKernel"),
    "glu": ("cudnn.gemm.cutedsl.grouped.glu.moe_blockscaled_grouped_gemm_glu_rubin", "BlockScaledMoEGroupedGemmGluKernel"),
}
# (kernel, recipe, D) -> A/B stages (old, new).
EXPECTED_STAGES = {("quant", "mxfp8", "e4m3"): (8, 9), ("quant", "nvfp4", "fp32"): (7, 7), ("quant", "nvfp4", "bf16"): (8, 8), ("glu", "nvfp4", "bf16"): (7, 7)}


def load_kernel_classes(kernel, old_ref, tmpdir):
    """{"new": class, "old": class}: the new from the import path, the old from ``git show old_ref:<file>``."""
    name, cls = MODULES[kernel]
    new_module = importlib.import_module(name)
    path = os.path.realpath(new_module.__file__)
    repo = subprocess.check_output(["git", "-C", os.path.dirname(path), "rev-parse", "--show-toplevel"], text=True).strip()
    rel = os.path.relpath(path, repo)
    source = subprocess.check_output(["git", "-C", repo, "show", f"{old_ref}:{rel}"])
    old_name = f"{name}_old_{old_ref[:9]}"
    old_path = os.path.join(tmpdir, old_name.rsplit(".", 1)[1] + ".py")
    with open(old_path, "wb") as f:
        f.write(source)
    spec = importlib.util.spec_from_file_location(old_name, old_path)
    old_module = importlib.util.module_from_spec(spec)
    sys.modules[old_name] = old_module
    spec.loader.exec_module(old_module)
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.run(["git", "-C", repo, "diff", "--quiet", "HEAD", "--", rel]).returncode != 0
    print(f"# {kernel}: new = {path} (HEAD {head}{', MODIFIED' if dirty else ''}), old = {old_ref}:{rel}", flush=True)
    return {"new": getattr(new_module, cls), "old": getattr(old_module, cls)}


def aligned_empty(device, *shape, dtype=torch.uint8):
    """A tensor whose address is 256-byte aligned."""
    numel = 1
    for extent in shape:
        numel *= extent
    nbytes = torch.empty(0, dtype=dtype).element_size() * numel
    raw = torch.zeros(nbytes + 512, dtype=torch.uint8, device=device)
    offset = (-raw.data_ptr()) % 256
    return raw[offset : offset + nbytes].view(dtype).view(*shape)


def make_cell(kernel, model, ep, recipe, tokens, device, seed=0):
    shape = MODEL_SHAPES[model]
    experts = shape["experts"] // ep
    if kernel == "quant":
        k, n = shape["intermediate"], shape["hidden"]
    else:
        k, n = shape["hidden"], 2 * shape["intermediate"]
    per_expert = tokens * shape["top_k"] * ep // shape["experts"]
    per_expert = max(-(-per_expert // ROWS_ALIGNMENT) * ROWS_ALIGNMENT, ROWS_ALIGNMENT)
    rows = per_expert * experts
    sf_vec = SF_VEC[recipe]
    g = torch.Generator(device=device).manual_seed(seed)

    def codes(r, c):
        if recipe == "nvfp4":
            out = aligned_empty(device, r, c // 2)
            out.copy_(torch.randint(0, 256, (r, c // 2), generator=g, device=device, dtype=torch.uint8))
            return out.view(torch.float4_e2m1fn_x2)
        out = aligned_empty(device, r, c).view(torch.float8_e4m3fn)
        out.copy_((torch.randn(r, c, generator=g, device=device) * 2).to(torch.float8_e4m3fn))
        return out

    def sf_atoms(r, c):
        """Scale bytes as the swizzled SF atoms the kernels read: E8M0 2^-3..2^3 (MXFP8) or E4M3 2^-3..2^3 (NVFP4).
        Random bytes, so the atom order does not matter."""
        out = aligned_empty(device, r * (c // sf_vec))
        if recipe == "nvfp4":
            out.copy_(torch.randint(4, 11, (out.numel(),), generator=g, device=device, dtype=torch.uint8) << 3)
        else:
            out.copy_(torch.randint(124, 131, (out.numel(),), generator=g, device=device, dtype=torch.uint8))
        return out

    offsets = aligned_empty(device, experts, dtype=torch.int32)
    offsets.copy_(torch.arange(1, experts + 1, device=device, dtype=torch.int32) * per_expert)
    prob = aligned_empty(device, rows, 1, 1, dtype=torch.float32)
    prob.copy_(torch.rand(rows, 1, 1, generator=g, device=device))
    alpha = aligned_empty(device, experts, dtype=torch.float32)
    alpha.copy_(torch.rand(experts, generator=g, device=device) + 0.5)
    return dict(model=model, ep=ep, recipe=recipe, experts=experts, rows=rows, n=n, k=k, per_expert=per_expert, sf_vec=sf_vec,
                a=codes(rows, k), b=codes(experts * n, k).view(experts, n, -1), sfa=sf_atoms(rows, k), sfb=sf_atoms(experts * n, k),
                offsets=offsets, alpha=alpha, prob=prob)


def make_kernel(cls, kernel, cell, d_form):
    import cutlass
    from cudnn.gemm.cutedsl.grouped.moe_utils import MoEWeightMode

    common = dict(sf_vec_size=cell["sf_vec"], acc_dtype=cutlass.Float32, use_2cta_instrs=True, mma_tiler_mn=(256, 256), cluster_shape_mn=(2, 1),
                  vectorized_f32=True, generate_sfd=d_form == "e4m3", discrete_col_sfd=False, expert_cnt=cell["experts"],
                  weight_mode=MoEWeightMode.DENSE, use_dynamic_sched=True, generate_c=False)
    if kernel == "quant":
        return cls(enable_bias=False, **common)
    return cls(act_func="swiglu", **common)


def new_outputs(kernel, cell, d_form, device):
    """MXFP8 quant: E4M3 D, D_col, row / column SFD, norm const 1.  Otherwise D only (BF16 also an amax per expert for
    the quant kernel), FP32 or BF16."""
    rows, n = cell["rows"], cell["n"] if kernel == "quant" else cell["n"] // 2
    if d_form == "e4m3":
        sfd_bytes = rows * (-(-n // (cell["sf_vec"] * 4)) * 4)
        return dict(d=aligned_empty(device, rows, n).view(torch.float8_e4m3fn), d_col=aligned_empty(device, rows, n).view(torch.float8_e4m3fn),
                    sfd_row=aligned_empty(device, sfd_bytes), sfd_col=aligned_empty(device, 4 * sfd_bytes),
                    norm_const=aligned_empty(device, 1, dtype=torch.float32).fill_(1.0))
    out = dict(d=aligned_empty(device, rows, n, dtype=torch.float32 if d_form == "fp32" else torch.bfloat16))
    if kernel == "quant" and d_form == "bf16":
        out["amax"] = aligned_empty(device, cell["experts"], 1, dtype=torch.float32)
    return out


def kernel_args(kernel, cell, out, workspace):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import OperandMajorMode
    from cutlass.cute.runtime import from_dlpack

    def t(x):
        return from_dlpack(x, assumed_align=16)

    sf_type = torch.float8_e4m3fn if cell["recipe"] == "nvfp4" else torch.float8_e8m0fnu
    sf = lambda x: t(x.view(sf_type))  # noqa: E731
    ws = cute.runtime.make_ptr(cutlass.Uint8, workspace.data_ptr(), cute.AddressSpace.gmem, assumed_align=128)
    head = [t(cell["a"]), t(cell["b"]), sf(cell["sfb"]), cutlass.Int32(cell["n"]), cutlass.Int32(cell["k"]), cutlass.Int64(cell["k"]), OperandMajorMode.K, ws]
    d = t(out["d"])
    if "sfd_row" in out:
        mid = [d, d, t(out["d_col"]), sf(cell["sfa"]), sf(out["sfd_row"]), sf(out["sfd_col"]), None, t(out["norm_const"])]
    else:
        mid = [d, d, d, sf(cell["sfa"]), None, None, t(out["amax"]) if "amax" in out else None, None]
    tail = [from_dlpack(cell["offsets"], assumed_align=4), t(cell["alpha"])]
    if kernel == "quant":
        # (c, d, d_col, sfa, sfd_row, sfd_col, amax, norm_const, padded_offsets, alpha, bias, prob); C = D: no C store
        return head + mid + tail + [None, t(cell["prob"])]
    # (c, d, d_col, sfa, sfd_row, sfd_col, amax, norm_const, padded_offsets, alpha, prob, bias)
    return head + mid + tail + [t(cell["prob"]), None]


class Arm:
    def __init__(self, cls, kernel, cell, d_form, device, max_active_clusters):
        import cutlass.cute as cute
        import cuda.bindings.driver as cuda

        self.kernel = make_kernel(cls, kernel, cell, d_form)
        self.out = new_outputs(kernel, cell, d_form, device)
        self.workspace = aligned_empty(device, max(self.kernel.get_workspace_bytes(), 1))
        args = kernel_args(kernel, cell, self.out, self.workspace)
        t0 = time.time()
        self.compiled = cute.compile(self.kernel, *args, max_active_clusters, cuda.CUstream(0))
        self.compile_s = time.time() - t0
        self.launch_args = [x for i, x in enumerate(args) if i != 6]  # b_major_mode is a compile-time constant
        k = self.kernel
        self.stages = dict(ab=k.num_ab_stage, c=k.num_c_stage, d=k.num_d_stage, smem=k.shared_storage.size_in_bytes())

    def launch(self, stream):
        import cuda.bindings.driver as cuda

        self.compiled(*self.launch_args, cuda.CUstream(stream.cuda_stream))


def check_bytes(label, arms):
    """Both arms on 0xFF-filled outputs (amax: -inf): every output equal byte for byte."""
    for arm in arms.values():
        for name, value in arm.out.items():
            if name == "amax":
                value.fill_(float("-inf"))
            elif name != "norm_const":
                value.view(torch.uint8).fill_(0xFF)
        arm.launch(torch.cuda.current_stream())
    torch.cuda.synchronize()
    new, old = arms["new"].out, arms["old"].out
    for name in new:
        assert torch.equal(new[name].view(torch.uint8), old[name].view(torch.uint8)), f"{label}: {name} differs between new and old"
    assert not torch.isnan(new["d"].float()).any(), f"{label}: D holds NaN (an unwritten tile)"


def time_arms(arms, samples, reps):
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.current_stream()
    names = list(arms)
    times = {name: [] for name in names}

    def one(name):
        flush.zero_()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        arms[name].launch(stream)
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000.0

    for name in names:  # warm up
        for _ in range(3):
            one(name)
    for sample in range(samples):
        order = names if sample % 2 == 0 else names[::-1]
        per = {name: [] for name in names}
        for _ in range(reps):
            for name in order + order[::-1]:  # mirrored: A B B A
                per[name].append(one(name))
        for name in names:
            times[name].append(statistics.median(per[name]))
    return {name: statistics.median(v) for name, v in times.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(MODEL_SHAPES))
    parser.add_argument("--ep", default="4,8")
    parser.add_argument("--recipes", default="mxfp8,nvfp4")
    parser.add_argument("--kernels", default="quant")
    parser.add_argument("--nvfp4-d", default="fp32", help="the NVFP4 quant kernel's D: fp32 or bf16 (both unchanged: null A/Bs)")
    parser.add_argument("--old-ref", default="f32cf8129")
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--out", default=None)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    max_active_clusters = 64
    if not args.compile_only:
        # A current CUDA context first: HardwareInfo's driver queries need one.
        torch.cuda.init()
        torch.cuda.set_device(torch.cuda.current_device())
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        from cutlass.utils import HardwareInfo

        max_active_clusters = HardwareInfo().get_max_active_clusters(2)
        print(f"# device {torch.cuda.get_device_name()} cc {torch.cuda.get_device_capability()} max_active_clusters {max_active_clusters}", flush=True)
    tmpdir = tempfile.mkdtemp(prefix="noc_old_")
    classes = {kernel: load_kernel_classes(kernel, args.old_ref, tmpdir) for kernel in args.kernels.split(",")}
    for kernel in args.kernels.split(","):
        for model in args.models.split(","):
            for ep in map(int, args.ep.split(",")):
                for recipe in args.recipes.split(","):
                    if kernel == "glu" and recipe != "nvfp4":
                        continue  # the MXFP8 GLU gains no stage: byte-identical
                    d_form = ("e4m3" if recipe == "mxfp8" else args.nvfp4_d) if kernel == "quant" else "bf16"
                    cell = make_cell(kernel, model, ep, recipe, args.tokens, args.device)
                    arms = {arm: Arm(cls, kernel, cell, d_form, args.device, max_active_clusters) for arm, cls in classes[kernel].items()}
                    label = f"{kernel} {model} EP{ep} {recipe} D={d_form}"
                    info = dict(kernel=kernel, model=model, ep=ep, recipe=recipe, d=d_form, experts=cell["experts"], rows=cell["rows"], n=cell["n"],
                                k=cell["k"], stages={arm: a.stages for arm, a in arms.items()})
                    want = EXPECTED_STAGES.get((kernel, recipe, d_form))
                    got = (arms["old"].stages["ab"], arms["new"].stages["ab"])
                    assert want is None or got == want, f"{label}: A/B stages (old, new) {got}, expected {want}: is the new tree on the import path?"
                    if args.compile_only:
                        print(json.dumps(dict(info, compiled={arm: round(a.compile_s, 1) for arm, a in arms.items()})), flush=True)
                        continue
                    check_bytes(label, arms)
                    us = time_arms(arms, args.samples, args.reps)
                    result = dict(info, us={name: round(v, 1) for name, v in us.items()}, new_over_old=round(us["new"] / us["old"], 4))
                    print(json.dumps(result), flush=True)
                    if args.out:
                        with open(args.out, "a") as f:
                            f.write(json.dumps(result) + "\n")
                    del arms, cell
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
