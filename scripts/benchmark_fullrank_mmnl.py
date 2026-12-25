#!/usr/bin/env python3
"""
Full-rank MMNL solver benchmark (C++20 Multi-Start Incremental O(m) ILS)
1) Cross-checks exact agreement on 30 sampled rank-2 upstream MMNL instances.
2) Benchmarks 60 deterministic full-rank sparse & dense MMNL instances
   (using upstream's mmnl_data_hard and mmnl_data_random generators).
"""

import json
import math
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, "upstream")
MMNL_GEN_BIN = os.path.join(ROOT, "cpp", "solve_mmnl_general")
EXACT_RES = os.path.join(ROOT, "results", "mmnl_exact_results.json")
OUT_JSON = os.path.join(ROOT, "results", "fullrank_mmnl_benchmark.json")

sys.path.insert(0, UPSTREAM)
from generator.mmnl_data_generator import mmnl_data_hard, mmnl_data_random
from models.mmnl_functions import expected_revenue_mmnl_cpu


def encode_problem(u, p, v0, om, cap, restarts=32, seed=42):
    m, n = u.shape
    lines = [f"{m} {n} {cap} {restarts} {seed}"]
    for r in range(m):
        lines.append(" ".join(f"{x:.17g}" for x in u[r]))
    lines.append(" ".join(f"{x:.17g}" for x in p.reshape(-1)))
    lines.append(" ".join(f"{x:.17g}" for x in v0.reshape(-1)))
    lines.append(" ".join(f"{x:.17g}" for x in om.reshape(-1)))
    return "\n".join(lines)


def crosscheck_rank2():
    with open(EXACT_RES, "r", encoding="utf-8") as f:
        exact_recs = json.load(f)
    # Pick 30 diverse instances across all 4 files including n=200, m=25
    picks = []
    for fn in [
        "mmnl_unconstrained_RS2_data.json",
        "mmnl_unconstrained_RS4_data.json",
        "mmnl_card_RS2_data.json",
        "mmnl_card_RS4_data.json",
    ]:
        sub = [r for r in exact_recs if r["file"] == fn]
        picks.extend(sub[:: max(1, len(sub) // 8)][:8])
    picks = picks[:30]

    raw_cache = {}
    chunks = []
    for idx, rec in enumerate(picks):
        fn = rec["file"]
        if fn not in raw_cache:
            raw_cache[fn] = json.load(open(os.path.join(UPSTREAM, "hard_data", fn)))
        g = raw_cache[fn][rec["key"]]
        d = g["data"][rec["index"]]
        u = np.asarray(d["u"], dtype=np.float64)
        p = np.asarray(d["price"], dtype=np.float64).reshape(-1)
        v0 = np.asarray(d["v0"], dtype=np.float64).reshape(-1)
        om = np.asarray(d["omega"], dtype=np.float64).reshape(-1)
        chunks.append(encode_problem(u, p, v0, om, rec["cap"], restarts=40, seed=100 + idx))

    payload = f"{len(chunks)}\n" + "\n".join(chunks) + "\n"
    proc = subprocess.run([MMNL_GEN_BIN], input=payload, text=True, capture_output=True, check=True)
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]

    max_gap_pct = 0.0
    exact_hits = 0
    for ln, rec in zip(out_lines, picks):
        toks = ln.split()
        ils_rev = float(toks[3])
        gap_pct = max(0.0, (rec["exact_rev"] - ils_rev) / rec["exact_rev"] * 100.0)
        max_gap_pct = max(max_gap_pct, gap_pct)
        if gap_pct <= 1e-6:
            exact_hits += 1
    print(f"[MMNL GENERAL vs EXACT RANK-2] {exact_hits}/{len(picks)} exact hits | max_gap={max_gap_pct:.6f}%")
    return {"checked": len(picks), "exact_hits": exact_hits, "max_gap_pct": max_gap_pct}


def benchmark_fullrank():
    t0 = time.time()
    configs = []
    # 30 sparse hard instances (m=n, rank ~ n)
    for n in (50, 100, 150):
        for cap_rate in (0.2, 0.5):
            cap = int(math.ceil(cap_rate * n))
            for seed in range(1, 6):
                d = mmnl_data_hard(num_prod=n, max_nonzero=11, seed=seed)
                configs.append(("sparse_hard", n, n, cap_rate, cap, seed, d))
    # 30 dense random instances (m in {25, 50}, full rank)
    for n, m in ((50, 25), (100, 25), (200, 50)):
        for cap_rate in (0.2, 0.5):
            cap = int(math.ceil(cap_rate * n))
            for seed in range(1, 6):
                d = mmnl_data_random(num_prod=n, m=m, seed=seed)
                configs.append(("dense_random", n, m, cap_rate, cap, seed, d))

    chunks = [
        encode_problem(d.u, d.price, d.v0, d.omega, cap, restarts=32, seed=42 + idx)
        for idx, (_, _, _, _, cap, _, d) in enumerate(configs)
    ]
    payload = f"{len(chunks)}\n" + "\n".join(chunks) + "\n"
    proc = subprocess.run([MMNL_GEN_BIN], input=payload, text=True, capture_output=True, check=True)
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == len(configs)

    max_eval_err = 0.0
    groups = {}
    for ln, (fam, n, m, cap_rate, cap, seed, d) in zip(out_lines, configs):
        toks = ln.split()
        ro_rev = float(toks[1])
        ls1_rev = float(toks[2])
        ils_rev = float(toks[3])
        ro_ms, ls1_ms, ils_ms = float(toks[4]), float(toks[5]), float(toks[6])
        x = np.array([int(c) for c in toks[7]], dtype=int)
        assert x.shape == (n,) and int(x.sum()) <= cap
        ev = float(expected_revenue_mmnl_cpu(x, d.u, d.price, d.v0, d.omega)[0])
        err = abs(ev - ils_rev)
        max_eval_err = max(max_eval_err, err)
        assert err < 1e-10, f"Eval err {err}"
        lift_vs_ro = (ils_rev - ro_rev) / ro_rev * 100.0
        lift_vs_ls1 = (ils_rev - ls1_rev) / ls1_rev * 100.0
        gk = f"{fam}_n{n}_m{m}_cap{cap_rate}"
        g = groups.setdefault(gk, {"count": 0, "lift_ro": [], "lift_ls1": [], "ro_ms": [], "ls1_ms": [], "ils_ms": [], "beat_ls1": 0})
        g["count"] += 1
        g["lift_ro"].append(lift_vs_ro)
        g["lift_ls1"].append(lift_vs_ls1)
        g["ro_ms"].append(ro_ms)
        g["ls1_ms"].append(ls1_ms)
        g["ils_ms"].append(ils_ms)
        if ils_rev - ls1_rev > 1e-6:
            g["beat_ls1"] += 1

    print(f"[FULL-RANK MMNL] N={len(configs)} | max_eval_err={max_eval_err:.2e} | wall={time.time()-t0:.2f}s")
    summary_groups = {}
    for gk, g in sorted(groups.items()):
        s = {
            "count": g["count"],
            "mean_lift_vs_ro_pct": float(np.mean(g["lift_ro"])),
            "max_lift_vs_ro_pct": float(np.max(g["lift_ro"])),
            "mean_lift_vs_ls1_pct": float(np.mean(g["lift_ls1"])),
            "max_lift_vs_ls1_pct": float(np.max(g["lift_ls1"])),
            "beat_ls1_count": g["beat_ls1"],
            "mean_ils_ms": float(np.mean(g["ils_ms"])),
        }
        summary_groups[gk] = s
        print(
            f"  {gk:28s}: lift_vs_RO=+{s['mean_lift_vs_ro_pct']:.2f}% (max +{s['max_lift_vs_ro_pct']:.2f}%) "
            f"| beat_1flip={s['beat_ls1_count']}/{s['count']} (max +{s['max_lift_vs_ls1_pct']:.2f}%) "
            f"| mean_ms={s['mean_ils_ms']:.2f}"
        )
    return {"total_instances": len(configs), "max_eval_err": max_eval_err, "groups": summary_groups}


def main():
    cc = crosscheck_rank2()
    fr = benchmark_fullrank()
    out = {"rank2_crosscheck": cc, "fullrank_benchmark": fr}
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
