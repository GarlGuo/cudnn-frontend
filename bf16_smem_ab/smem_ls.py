#!/usr/bin/env python3
"""Lock-step A/B of the BF16 grouped GEMM kernels at two shared-memory sizes: the branch's default (the compile target's
capacity, get_smem_capacity_in_bytes(); 334848 B = 9 A/B stages at 256x256 on sm_107a) vs the previous fixed
get_smem_capacity_in_bytes("sm_100") (232448 B = 6 stages). Same tree, same process, same GEMM list on every rank.

torchrun --nproc-per-node N smem_ls.py --cells kernel:model:ep,... --out FILE [--budget S] [--reps R]
         [--claim default|dynamic] [--reverse] [--tokens T]
Env: FE_PYTHON = the cuDNN-FE python/ root; GATE_MS (idle gate, default 20); SPIN_CYCLES (pre-launch spin, lockstep.py);
     LS_NO_TIME=1 stops after the compiles and byte checks; OLD_SMEM = the old arm's capacity (default
     get_smem_capacity_in_bytes("sm_100"); set it only to check the plumbing, e.g. a smaller value on SM100).

Kernels (the public BF16 API classes, library defaults: 256x256 tiles, cluster (2, 1); per MoE layer, 8192 tokens per
rank routed evenly over the rank's experts, each expert's rows padded to 256):
  fc1_glu   FC1 forward, GroupedGemmGluSm100 (swiglu, generate_c=True): x (M, H) @ W1 (E, 2I, H) -> C (M, 2I), D (M, I)
  fc2_fwd   FC2 forward, GroupedGemmSm100: h (M, I) @ W2 (E, H, I) -> (M, H)
  fc2_dglu  FC2 dgrad + dGLU, GroupedGemmDgluSm100 (dswiglu): dY (M, H) @ W2 (stored (E, H, I), b_major n), C -> dC (M, 2I)
  fc1_dgrad FC1 dgrad, GroupedGemmSm100: dC (M, 2I) @ W1 (stored (E, 2I, H), b_major n) -> dX (M, H)
  dw1       GroupedGemmWgradSm100: dC^T (2I x tokens, M-major) x (tokens, H) -> dW1 (E, 2I, H)
  dw2       GroupedGemmWgradSm100: dY^T (H x tokens, M-major) h (tokens, I) -> dW2 (E, H, I)
--claim: default = the API's default scheduler; dynamic = use_dynamic_sched=True (fc1_glu, fc2_fwd, fc2_dglu, fc1_dgrad)
or atomic_counter_claim=True (dw1, dw2).

Arms per kernel cell:
  old  : the kernel's shared-memory capacity attribute (num_smem_capacity / smem_capacity) set to
         get_smem_capacity_in_bytes("sm_100") right after the kernel object is built, before compile
  new  : the branch default (no change)
  old2 : old's compiled API again on its own output buffers (A/A timing control)
Each arm's compiled (smem, A/B stages) is emitted (kind=compile). Byte checks before timing (kind=check): every arm's
outputs vs old's, bit for bit (dGLU's dprob is accumulated with float atomics, so it gets a max-abs-diff instead).
Timing: lockstep.run: per sample every rank drains, barriers, sleeps GATE_MS, then times one execute() of the same arm
with events; a 512 MB L2 flush before each sample. One JSON line per pass with per-arm medians and new/old, old2/old.
"""
import argparse
import json
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lockstep  # noqa: E402

lockstep.pin_rank_gpu()

MODELS = {
    "deepseek_v3": dict(hidden=7168, experts=256, top_k=8, intermediate=2048),
    "qwen35_122b": dict(hidden=3072, experts=256, top_k=8, intermediate=1024),
    "qwen38_2p4t": dict(hidden=8192, experts=512, top_k=10, intermediate=2048),
    "qwen35_397b": dict(hidden=4096, experts=512, top_k=10, intermediate=1024),
    "glm53_flash": dict(hidden=4096, experts=288, top_k=8, intermediate=2048),
}
KERNELS = ("fc1_glu", "fc2_fwd", "fc2_dglu", "fc1_dgrad", "dw1", "dw2")


def install_cudnn(python_root):
    """Import cudnn from python_root without its compiled module (the CuTe DSL kernels do not need it)."""

    class _AnyMeta(type):
        def __getattr__(cls, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return f"{cls.__name__}.{name}"

    class _Anything(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return _AnyMeta(name, (), {})

    package = types.ModuleType("cudnn")
    package.__path__ = [os.path.join(python_root, "cudnn")]
    sys.modules["cudnn"] = package
    for name in ("_compiled_module", "_pybind_module"):
        stub = _Anything("cudnn." + name)
        sys.modules["cudnn." + name] = stub
        setattr(package, name, stub)


def layer_dims(model, ep, tokens):
    md = MODELS[model]
    H, E, topk, I = md["hidden"], md["experts"], md["top_k"], md["intermediate"]
    el = E // ep
    per = -(-(tokens * topk * ep // E) // 256) * 256
    return H, I, el, per, el * per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=540, help="timing seconds after the compiles and checks")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--claim", choices=("default", "dynamic"), default="default")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--tokens", type=int, default=8192)
    args = ap.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    cells = []
    for c in args.cells.split(","):
        if c:
            kernel, model, ep = c.split(":")
            assert kernel in KERNELS and model in MODELS, c
            cells.append((kernel, model, int(ep)))
    if args.reverse:
        cells = cells[::-1]
    t_start = time.time()
    install_cudnn(os.environ["FE_PYTHON"])
    import warnings

    warnings.filterwarnings("ignore")
    import torch
    from cutlass.utils import HardwareInfo
    from cudnn._cutlass_compat import get_smem_capacity_in_bytes
    from cudnn.gemm.cutedsl.grouped.unfused.api import GroupedGemmSm100
    from cudnn.gemm.cutedsl.grouped.glu.api import GroupedGemmGluSm100
    from cudnn.gemm.cutedsl.grouped.dglu.api import GroupedGemmDgluSm100
    from cudnn.gemm.cutedsl.grouped.wgrad.api import GroupedGemmWgradSm100
    from cudnn.gemm.cutedsl.grouped.unfused.moe_grouped_gemm import MoEGroupedGemmBf16Kernel
    from cudnn.gemm.cutedsl.grouped.glu.moe_grouped_gemm_glu_bias import MoEGroupedGemmGluBiasBf16Kernel
    from cudnn.gemm.cutedsl.grouped.dglu.moe_grouped_gemm_dglu_dbias import MoEGroupedGemmDgluDbiasBf16Kernel
    from cudnn.gemm.cutedsl.grouped.wgrad.moe_grouped_gemm_wgrad import MoEGroupedGemmWgradBF16Kernel

    # Benchmark-only hook: record every kernel object the APIs build and, for the old arm, overwrite its capacity
    # attribute right after __init__ (the stage count is derived from it at compile time). No library change.
    force = {"smem": None}
    built = []

    def instrument(cls, attr):
        original = cls.__init__

        def __init__(self, *a, **k):
            original(self, *a, **k)
            if force["smem"] is not None:
                setattr(self, attr, force["smem"])
            built.append((self, attr))

        cls.__init__ = __init__

    for cls, attr in ((MoEGroupedGemmBf16Kernel, "num_smem_capacity"), (MoEGroupedGemmGluBiasBf16Kernel, "num_smem_capacity"),
                      (MoEGroupedGemmDgluDbiasBf16Kernel, "num_smem_capacity"), (MoEGroupedGemmWgradBF16Kernel, "smem_capacity")):
        instrument(cls, attr)

    out = open(f"{args.out}.r{rank}", "a")
    host = os.uname().nodename
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "?")

    def emit(rec):
        rec.update(claim=args.claim, rank=rank, host=host, gpu=gpu, pid=os.getpid())
        out.write(json.dumps(rec) + "\n")
        out.flush()

    old_smem = int(os.environ.get("OLD_SMEM") or get_smem_capacity_in_bytes("sm_100"))  # OLD_SMEM: plumbing checks only
    try:
        target_smem = get_smem_capacity_in_bytes()
    except Exception as ex:  # noqa: BLE001
        target_smem = repr(ex)
    try:
        from importlib.metadata import version

        dsl = version("nvidia-cutlass-dsl")
    except Exception:  # noqa: BLE001
        dsl = "?"
    dev = "cuda"
    flush = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device=dev)  # also creates the CUDA context HardwareInfo needs
    props = torch.cuda.get_device_properties(0)
    emit(dict(kind="meta", clusters=HardwareInfo().get_max_active_clusters(2), sms=props.multi_processor_count,
              cc=list(torch.cuda.get_device_capability()), gpu_name=torch.cuda.get_device_name(), target_smem=target_smem,
              old_smem=old_smem, sha=os.environ.get("FE_SHA"), dsl=dsl, torch=torch.__version__,
              cells=[list(c) for c in cells]))

    g = torch.Generator(device=dev).manual_seed(1)
    dynamic = args.claim == "dynamic"
    cache = {}

    def operand(model, ep, name):
        """Inputs shared by every kernel and arm of one (model, EP) layer, built on first use."""
        key = (model, ep, name)
        if key not in cache:
            H, I, el, per, rows = layer_dims(model, ep, args.tokens)
            shapes = {"x": (rows, H), "h": (rows, I), "dY": (rows, H), "dC": (rows, 2 * I), "C": (rows, 2 * I),
                      "W1": (el, 2 * I, H), "W2": (el, H, I)}
            if name == "offsets":
                v = (torch.arange(1, el + 1, device=dev, dtype=torch.int32) * per).contiguous()
            elif name == "ones_e":
                v = torch.ones(el, device=dev, dtype=torch.float32)
            elif name == "ones_m":
                v = torch.ones(rows, device=dev, dtype=torch.float32)
            elif name == "prob":
                v = torch.rand(rows, generator=g, device=dev, dtype=torch.float32)
            elif name == "C":
                v = (torch.randn(shapes[name], generator=g, device=dev, dtype=torch.float32) * 2).to(torch.bfloat16)
            else:
                v = (torch.randn(shapes[name], generator=g, device=dev, dtype=torch.float32) * 0.125).to(torch.bfloat16)
            cache[key] = v
        return cache[key]

    def build(kernel, model, ep):
        """Returns (make_api(outputs) -> api, new_outputs() -> dict, launch(api, outputs), prep(outputs) or None, exact keys)."""
        H, I, el, per, rows = layer_dims(model, ep, args.tokens)
        op = lambda name: operand(model, ep, name)  # noqa: E731
        bf = torch.bfloat16
        if kernel == "fc1_glu":
            x, W1, offs, alpha, prob = op("x"), op("W1"), op("offsets"), op("ones_e"), op("prob")

            def outs():
                return dict(c=torch.empty(rows, 2 * I, device=dev, dtype=bf), d=torch.empty(rows, I, device=dev, dtype=bf))

            def make(o):
                return GroupedGemmGluSm100(sample_a=x, sample_c=o["c"], sample_d=o["d"], sample_sfa=None, sample_padded_offsets=offs,
                                           sample_alpha=alpha, sample_d_col=None, sample_b=W1, sample_prob=prob, generate_c=True,
                                           use_dynamic_sched=dynamic)

            def launch(api, o):
                api.execute(a_tensor=x, c_tensor=o["c"], d_tensor=o["d"], sfa_tensor=None, padded_offsets=offs, alpha_tensor=alpha,
                            b_tensor=W1, prob_tensor=prob)

            return make, outs, launch, None, ("c", "d"), (rows, 2 * I, H, el)
        if kernel in ("fc2_fwd", "fc1_dgrad"):
            if kernel == "fc2_fwd":
                a, w, n, k, b_major = op("h"), op("W2"), H, I, "k"
            else:
                a, w, n, k, b_major = op("dC"), op("W1"), H, 2 * I, "n"
            offs, alpha, prob = op("offsets"), op("ones_e"), op("ones_m")
            key = (model, ep, "c_unused", n)
            if key not in cache:
                cache[key] = torch.empty(rows, n, device=dev, dtype=bf)  # generate_c=False: C is not written
            c_unused = cache[key]

            def outs():
                return dict(d=torch.empty(rows, n, device=dev, dtype=bf))

            def make(o):
                return GroupedGemmSm100(sample_a=a, sample_c=c_unused, sample_d=o["d"], sample_padded_offsets=offs, sample_alpha=alpha,
                                        sample_b=w, sample_prob=prob, b_major=b_major, use_dynamic_sched=dynamic)

            def launch(api, o):
                api.execute(a_tensor=a, c_tensor=c_unused, d_tensor=o["d"], padded_offsets=offs, alpha_tensor=alpha, b_tensor=w,
                            prob_tensor=prob)

            return make, outs, launch, None, ("d",), (rows, n, k, el)
        if kernel == "fc2_dglu":
            dY, C, W2, offs, alpha, prob = op("dY"), op("C"), op("W2"), op("offsets"), op("ones_e"), op("prob")

            def outs():
                return dict(d=torch.empty(rows, 2 * I, device=dev, dtype=bf), dprob=torch.zeros(rows, device=dev, dtype=torch.float32))

            def make(o):
                return GroupedGemmDgluSm100(sample_a=dY, sample_c=C, sample_d_row=o["d"], sample_d_col=None, sample_sfa=None,
                                            sample_padded_offsets=offs, sample_alpha=alpha, sample_beta=alpha, sample_prob=prob,
                                            sample_dprob=o["dprob"], sample_b=W2, b_major="n", use_dynamic_sched=dynamic)

            def launch(api, o):
                if "ws" not in o:  # caller-owned scratch, as the wrapper allocates it
                    o["ws"] = torch.empty(max(api.scratch_workspace_bytes(), 128), device=dev, dtype=torch.uint8)
                api.execute(a_tensor=dY, c_tensor=C, d_row_tensor=o["d"], d_col_tensor=None, sfa_tensor=None, padded_offsets=offs,
                            alpha_tensor=alpha, beta_tensor=alpha, prob_tensor=prob, dprob_tensor=o["dprob"], b_tensor=W2,
                            workspace=o["ws"])

            def prep(o):
                o["dprob"].zero_()  # dprob accumulates

            return make, outs, launch, prep, ("d",), (rows, I, H, el)
        # wgrad: dW = A^T B per expert over its tokens; A M-major (m x tokens), B N-major (tokens x n)
        if kernel == "dw1":
            a, b, m, n = op("dC").t(), op("x"), 2 * I, H
        else:
            a, b, m, n = op("dY").t(), op("h"), H, I
        offs = op("offsets")

        def outs():
            return dict(w=torch.empty(el, m, n, device=dev, dtype=bf))

        def make(o):
            return GroupedGemmWgradSm100(sample_a=a, sample_b=b, sample_sfa=None, sample_sfb=None, sample_offsets=offs,
                                         sample_wgrad=o["w"], atomic_counter_claim=dynamic)

        def launch(api, o):
            api.execute(a_tensor=a, b_tensor=b, sfa_tensor=None, sfb_tensor=None, offsets_tensor=offs, wgrad_tensor=o["w"])

        return make, outs, launch, None, ("w",), (m, n, per, el)

    arms, pairs, todo = {}, [], []
    for kernel, model, ep in cells:
        cell = f"{kernel}.{model}.ep{ep}"
        make, new_outs, launch, prep, exact, mnk = build(kernel, model, ep)
        apis, outputs = {}, {}
        for arm in ("old", "new", "old2"):
            outputs[arm] = new_outs()
            if arm == "old2":
                apis[arm] = apis["old"]
                continue
            force["smem"] = old_smem if arm == "old" else None
            del built[:]
            t0 = time.time()
            try:
                api = make(outputs[arm])
                assert api.check_support(), f"{cell} {arm}: check_support() is False"
                api.compile()
            except Exception:  # noqa: BLE001
                import traceback

                emit(dict(kind="build_error", cell=cell, arm=arm, error=traceback.format_exc()[-1500:]))
                raise
            finally:
                force["smem"] = None
            kobj, attr = built[-1]
            apis[arm] = api
            emit(dict(kind="compile", cell=cell, kernel=kernel, arm=arm, s=round(time.time() - t0, 1), kernel_class=type(kobj).__name__,
                      smem_capacity=getattr(kobj, attr), num_ab_stage=getattr(kobj, "num_ab_stage", None), kernels_built=len(built)))
        for arm in ("old", "new", "old2"):
            o = outputs[arm]

            # bind this cell's launch/prep now: the names are rebound for the next cell
            def fn(api=apis[arm], o=o, launch=launch):
                launch(api, o)

            arms[f"{cell}|{arm}"] = ((lambda o=o, prep=prep: prep(o)) if prep else (lambda: None), [fn])

        todo.append((cell, kernel, model, ep, mnk, outputs, exact))
        pairs += [(f"{cell}|new", f"{cell}|old"), (f"{cell}|old2", f"{cell}|old")]

    def count(pred, *tensors, chunk=1 << 28):
        """Elements where pred holds, in chunks (the outputs are up to ~9 GB; no full-size temporaries)."""
        flat = [t.reshape(-1) for t in tensors]
        return sum(int(torch.count_nonzero(pred(*(f[i : i + chunk] for f in flat))).item()) for i in range(0, flat[0].numel(), chunk))

    # byte checks, after every cell is built and through the very closures the timing calls: every output of every
    # arm vs old's
    for cell, kernel, model, ep, mnk, outputs, exact in todo:
        for arm in outputs:
            for name, t in list(outputs[arm].items()):
                if name == "ws":
                    continue
                if t.dtype == torch.float32:
                    t.zero_()
                else:
                    t.view(torch.int16).fill_(-1)  # 0xffff = NaN in BF16
        for arm in outputs:
            arms[f"{cell}|{arm}"][1][0]()
        torch.cuda.synchronize()
        rec = dict(kind="check", cell=cell, kernel=kernel, model=model, ep=ep, mnkE=list(mnk))
        for name in exact:
            rec[f"old_nan_{name}"] = count(lambda x: torch.isnan(x), outputs["old"][name])
        for arm in ("new", "old2"):
            rec[f"{arm}_diff_bytes"] = sum(count(lambda x, y: x != y, outputs[arm][name].view(torch.uint8), outputs["old"][name].view(torch.uint8))
                                           for name in exact)
            if "dprob" in outputs[arm]:
                rec[f"{arm}_dprob_maxabs"] = float((outputs[arm]["dprob"] - outputs["old"]["dprob"]).abs().max().item())
        # host enqueue time of one execute() (must stay below the pre-launch spin)
        host_us = {}
        for arm in ("old", "new"):
            arms[f"{cell}|{arm}"][1][0]()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                arms[f"{cell}|{arm}"][1][0]()
            host_us[arm] = round((time.perf_counter() - t0) / 5 * 1e6, 1)
            torch.cuda.synchronize()
        rec["host_us"] = host_us
        emit(rec)

    emit(dict(kind="setup_done", s=round(time.time() - t_start, 1), mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1)))
    if os.environ.get("LS_NO_TIME") == "1":
        emit(dict(kind="done", passes=0, s=round(time.time() - t_start, 1)))
        return
    lockstep.run(arms, pairs, emit, args.budget, args.reps, flush, time.time())


if __name__ == "__main__":
    main()
