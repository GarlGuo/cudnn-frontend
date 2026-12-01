#!/usr/bin/env python3
"""agg_smem.py <files or dirs>... [--fast host:gpu,...|FILE] [--csv FILE]: tables of smem_ls.py output.

Ratios are kernel time new/old (< 1 = new faster); "faster" = old/new - 1. Per process (one GPU, one torchrun) and cell:
the median over passes of the per-pass ratio, and the median over passes of each arm's time. Per cell, over processes:
  med      median of the per-process ratios (min-max in brackets)
  min      min-based: (fastest process's new time) / (fastest process's old time)
  A/A      old2/old, median over processes (min-max)
  spread   per-process time spread of old and of new: max/min - 1 over processes (the per-chip / per-process slow mode)
Summary per kernel and claim: geomean over the cells (5 models x EP4/EP8) of med and of min, the A/A geomean, the largest
spreads; then all kernels together. --fast keeps only those GPUs' processes for the cell and summary tables. Always
printed first: per physical GPU (host:gpu), its old-arm speed index (geomean over cells of its old time / the median old
time of all GPUs; 1.00 = typical, larger = slower) and its new/old geomean.
"""
import collections
import glob
import json
import math
import os
import statistics
import sys

KERNEL_NAMES = {"fc1_glu": "FC1 fwd (GLU)", "fc2_fwd": "FC2 fwd", "fc2_dglu": "FC2 dgrad + dGLU", "fc1_dgrad": "FC1 dgrad",
                "dw1": "wgrad dW1", "dw2": "wgrad dW2"}
ORDER = list(KERNEL_NAMES)
MODEL_ORDER = ["deepseek_v3", "qwen35_122b", "qwen38_2p4t", "qwen35_397b", "glm53_flash"]

args = [x for x in sys.argv[1:] if not x.startswith("--")]
csv_out = fast = None
if "--csv" in sys.argv:
    csv_out = sys.argv[sys.argv.index("--csv") + 1]
    args.remove(csv_out)
if "--fast" in sys.argv:
    spec = sys.argv[sys.argv.index("--fast") + 1]
    args.remove(spec)
    items = open(spec).read().split() if os.path.isfile(spec) else spec.split(",")
    fast = {tuple(x.rsplit(":", 1)) for x in items if x}


def gm(v):
    return math.exp(statistics.mean(math.log(x) for x in v)) if v else float("nan")


files = []
for x in args:
    files += sorted(glob.glob(os.path.join(x, "**", "*"), recursive=True)) if os.path.isdir(x) else [x]
meta, compiles, errors = collections.Counter(), collections.Counter(), []
checks = collections.defaultdict(list)  # (cell, claim) -> check records
host_us = collections.defaultdict(list)
spins = set()
# (cell, claim) -> proc -> {"r": [...], "aa": [...], "old": [...], "new": [...]}
per = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
for f in files:
    if not os.path.isfile(f):
        continue
    for line in open(f, errors="replace"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        k, claim = r.get("kind"), r.get("claim")
        proc = (r.get("host"), r.get("gpu"), r.get("pid"))
        if k == "meta":
            meta[(r.get("gpu_name"), tuple(r.get("cc") or ()), r.get("sms"), r.get("clusters"), r.get("target_smem"), r.get("old_smem"),
                  r.get("dsl"), r.get("sha"))] += 1
        elif k == "compile":
            compiles[(r["kernel"], r["arm"], r.get("smem_capacity"), r.get("num_ab_stage"))] += 1
        elif k == "check":
            checks[(r["cell"], claim)].append(r)
            for arm, v in (r.get("host_us") or {}).items():
                host_us[arm].append(v)
        elif k == "arms":
            spins.add(r.get("spin_cycles"))
        elif k and k.endswith("error"):
            errors.append((r.get("cell"), r.get("arm"), r["error"].strip().splitlines()[-1][:300]))
        elif k == "pass":
            for pair, v in r["ratios"].items():
                x, _ = pair.split("/")
                cell, arm = x.split("|")
                per[(cell, claim)][proc]["r" if arm == "new" else "aa"].append(v)
            for name, us in r["us"].items():
                cell, arm = name.split("|")
                if arm in ("old", "new"):
                    per[(cell, claim)][proc][arm].append(us)

# per physical GPU speed index (old arm, new arm) and new/old
gpu_us = {arm: collections.defaultdict(dict) for arm in ("old", "new")}
gpu_ratio = collections.defaultdict(list)
for key, procs in per.items():
    for proc, d in procs.items():
        for arm in ("old", "new"):
            if d[arm]:
                gpu_us[arm][key].setdefault((proc[0], proc[1]), []).append(statistics.median(d[arm]))
        if d["r"]:
            gpu_ratio[(proc[0], proc[1])].append(statistics.median(d["r"]))
speed = {arm: collections.defaultdict(list) for arm in ("old", "new")}
for arm in ("old", "new"):
    for key, gpus in gpu_us[arm].items():
        med = statistics.median([statistics.median(v) for v in gpus.values()])
        for gk, v in gpus.items():
            speed[arm][gk].append(statistics.median(v) / med)
print("per GPU (host:gpu): old-arm and new-arm speed index (geomean over cells of this GPU's time / the median GPU's; 1.00 = "
      "median GPU, larger = slower), new/old geomean, cells" + ("; * = in --fast" if fast is not None else ""))
for gk in sorted(speed["old"], key=lambda gk: gm(speed["old"][gk])):
    print(f"  {gk[0]}:{gk[1]} old {gm(speed['old'][gk]):.3f} new {gm(speed['new'][gk]):.3f} new/old {gm(gpu_ratio[gk]):.3f} {len(speed['old'][gk])}"
          + (" *" if fast is not None and gk in fast else ""))
print("meta (gpu, cc, sms, clusters, target smem, old smem, dsl, sha): count")
for k, v in sorted(meta.items(), key=str):
    print("  ", k, v)
print("compiled (kernel, arm, smem, stages): count")
for k, v in sorted(compiles.items(), key=lambda kv: (ORDER.index(kv[0][0]) if kv[0][0] in ORDER else 99, str(kv[0]))):
    print("  ", k, v)
if host_us:
    print("host enqueue us per execute (median / max over cells, mean of 5 calls): "
          + ", ".join(f"{a} {statistics.median(v):.0f} / {max(v):.0f}" for a, v in sorted(host_us.items()))
          + f"; pre-launch spin cycles {sorted(x for x in spins if x is not None)}")
for e, c in collections.Counter(errors).items():
    print("ERROR", c, e)


def fmt(v):
    return f"{statistics.median(v):.4f} ({min(v):.4f}-{max(v):.4f})" if v else "-"


def parse(cell):
    kernel, model, ep = cell.split(".")
    return kernel, model, int(ep[2:])


cellstats = {}
for (cell, claim), procs in per.items():
    use = {p: d for p, d in procs.items() if fast is None or (p[0], p[1]) in fast}
    r = [statistics.median(d["r"]) for d in use.values() if d["r"]]
    aa = [statistics.median(d["aa"]) for d in use.values() if d["aa"]]
    old = [statistics.median(d["old"]) for d in use.values() if d["old"]]
    new = [statistics.median(d["new"]) for d in use.values() if d["new"]]
    if not r:
        continue
    ch = checks.get((cell, claim), [])
    diff = sum(c.get("new_diff_bytes", 0) + c.get("old2_diff_bytes", 0) for c in ch)
    nan = sum(v for c in ch for kk, v in c.items() if kk.startswith("old_nan_"))
    dprob = max([c.get(f"{a}_dprob_maxabs", 0.0) for c in ch for a in ("new", "old2")] or [0.0])
    cellstats[(cell, claim)] = dict(
        r=r, aa=aa, old=old, new=new, med=statistics.median(r), min=min(new) / min(old), aa_med=statistics.median(aa) if aa else float("nan"),
        old_spread=max(old) / min(old) - 1, new_spread=max(new) / min(new) - 1, procs=len(r),
        passes=sum(len(d["r"]) for d in use.values()), diff=diff, nan=nan, dprob=dprob, checks=len(ch),
        mnkE=ch[0]["mnkE"] if ch else None)

claims = sorted({c for _, c in cellstats})
summary = {}
for claim in claims:
    print(f"\n#### claim: {claim}\n")
    print("| kernel | model | EP | M x N x K, E | old us | new/old med (min-max over procs) | new/old min-based | old2/old A/A | "
          "old spread | new spread | procs | passes | diff bytes | old NaN |")
    print("|" + " --- |" * 14)
    for kernel in ORDER:
        rows = [(c, s) for (c, cl), s in cellstats.items() if cl == claim and parse(c)[0] == kernel]
        rows.sort(key=lambda cs: (parse(cs[0])[2], MODEL_ORDER.index(parse(cs[0])[1]) if parse(cs[0])[1] in MODEL_ORDER else 99))
        for c, s in rows:
            _, model, ep = parse(c)
            mnk = s["mnkE"]
            shape = f"{mnk[0]} x {mnk[1]} x {mnk[2]}, {mnk[3]}" if mnk else "?"
            if kernel in ("dw1", "dw2") and mnk:
                shape = f"{mnk[0]} x {mnk[1]}, K/expert {mnk[2]}, {mnk[3]}"
            extra = f" (dprob max abs diff {s['dprob']:.2g})" if kernel == "fc2_dglu" else ""
            print(f"| {kernel} | {model} | {ep} | {shape} | {statistics.median(s['old']):.0f} | {fmt(s['r'])} | {s['min']:.4f} | {fmt(s['aa'])} | "
                  f"{100 * s['old_spread']:.1f}% | {100 * s['new_spread']:.1f}% | {s['procs']} | {s['passes']} | {s['diff']}{extra} | {s['nan']} |")
        if rows:
            summary[(kernel, claim)] = rows

print("\n#### summary: geomean over cells of new/old (< 1 = new faster); faster = old/new - 1\n")
print("| kernel | claim | cells | new/old med | faster (med) | new/old min-based | faster (min) | A/A | max old spread | max new spread | min procs |")
print("|" + " --- |" * 11)
allc = collections.defaultdict(list)
for kernel in ORDER:
    for claim in claims:
        rows = summary.get((kernel, claim))
        if not rows:
            continue
        med = gm([s["med"] for _, s in rows])
        mn = gm([s["min"] for _, s in rows])
        aa = gm([s["aa_med"] for _, s in rows if not math.isnan(s["aa_med"])])
        for _, s in rows:
            allc[claim].append(s)
            allc["all"].append(s)
        print(f"| {KERNEL_NAMES[kernel]} | {claim} | {len(rows)} | {med:.4f} | {100 * (1 / med - 1):+.1f}% | {mn:.4f} | {100 * (1 / mn - 1):+.1f}% | "
              f"{aa:.4f} | {100 * max(s['old_spread'] for _, s in rows):.1f}% | {100 * max(s['new_spread'] for _, s in rows):.1f}% | "
              f"{min(s['procs'] for _, s in rows)} |")
for claim in claims + ["all"]:
    v = allc.get(claim)
    if v:
        med, mn, aa = gm([s["med"] for s in v]), gm([s["min"] for s in v]), gm([s["aa_med"] for s in v if not math.isnan(s["aa_med"])])
        print(f"| **all kernels** | {claim} | {len(v)} | {med:.4f} | {100 * (1 / med - 1):+.1f}% | {mn:.4f} | {100 * (1 / mn - 1):+.1f}% | "
              f"{aa:.4f} | {100 * max(s['old_spread'] for s in v):.1f}% | {100 * max(s['new_spread'] for s in v):.1f}% | {min(s['procs'] for s in v)} |")
allchecks = [c for v in checks.values() for c in v]
print(f"\nbyte checks: {len(allchecks)} records ({len(checks)} cell x claim), differing output bytes vs old: "
      f"new {sum(c.get('new_diff_bytes', 0) for c in allchecks)}, old2 {sum(c.get('old2_diff_bytes', 0) for c in allchecks)}; "
      f"old outputs left unwritten (NaN): {sum(v for c in allchecks for kk, v in c.items() if kk.startswith('old_nan_'))}; "
      f"dGLU dprob max abs diff (float atomics): {max([c.get(k, 0.0) for c in allchecks for k in ('new_dprob_maxabs', 'old2_dprob_maxabs')] or [0.0]):.3g}")
if csv_out:
    with open(csv_out, "w") as f:
        f.write("kernel,model,ep,claim,old_us,new_old_med,new_old_lo,new_old_hi,new_old_min_based,aa_med,old_spread,new_spread,procs,passes,diff_bytes\n")
        for (cell, claim), s in sorted(cellstats.items()):
            kernel, model, ep = parse(cell)
            f.write(",".join(str(x) for x in (kernel, model, ep, claim, round(statistics.median(s["old"]), 1), round(s["med"], 5), round(min(s["r"]), 5),
                                                round(max(s["r"]), 5), round(s["min"], 5), round(s["aa_med"], 5), round(s["old_spread"], 5),
                                                round(s["new_spread"], 5), s["procs"], s["passes"], s["diff"])) + "\n")
