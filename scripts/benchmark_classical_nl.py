#!/usr/bin/env python3
"""
Classical RUM-consistent Nested Logit (gamma in [0.2, 0.8]) generality benchmark.
Generates 240 deterministic instances spanning m in {5, 10, 20}, n in {25, 50},
cap_rate in {0.1, 0.3, 0.5, 1.0}, vi0 in {U(0,1), U(3,4)}, seeds 1..5,
solves every instance to provable global optimality via C++20 solve_nl_exact,
and independently verifies every solution using upstream's expected_revenue_nl_cpu.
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
NL_BIN = os.path.join(ROOT, "cpp", "solve_nl_exact")
OUT_JSON = os.path.join(ROOT, "results", "classical_nl_generality.json")

sys.path.insert(0, UPSTREAM)
from generator.nl_data_generator import nl_data_vi0_uniform01, nl_data_vi0_uniform34
from models.nl_functions import expected_revenue_nl_cpu


def main():
    t0 = time.time()
    items = []
    lines = []
    for gen_name, gen_fn in [
        ("vi0_U01", nl_data_vi0_uniform01),
        ("vi0_U34", nl_data_vi0_uniform34),
    ]:
        for m in (5, 10, 20):
            for n in (25, 50):
                for cap_rate in (0.1, 0.3, 0.5, 1.0):
                    cap = int(math.ceil(cap_rate * n)) if cap_rate < 1.0 else n
                    for seed in range(1, 6):
                        d = gen_fn(m=m, n=n, gamma_range=[0.2, 0.8], full_capture=False, seed=seed)
                        vi0 = np.asarray(d.vi0, dtype=np.float64).reshape(-1)
                        if vi0.size == 1:
                            vi0 = np.full(m, vi0[0], dtype=np.float64)
                        items.append((gen_name, m, n, cap_rate, cap, seed, d, vi0))
                        lines.append(f"{m} {n} {cap} {float(d.v0):.17g}")
                        lines.append(" ".join(f"{x:.17g}" for x in vi0))
                        lines.append(" ".join(f"{x:.17g}" for x in d.gamma))
                        for r in range(m):
                            lines.append(" ".join(f"{x:.17g}" for x in d.v[r]))
                        for r in range(m):
                            lines.append(" ".join(f"{x:.17g}" for x in d.price[r]))

    payload = f"{len(items)}\n" + "\n".join(lines) + "\n"
    proc = subprocess.run([NL_BIN], input=payload, text=True, capture_output=True, check=True)
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == len(items)

    proven = 0
    max_eval_err = 0.0
    max_gap_pct = 0.0
    times_ms = []
    nodes = []
    beat_ro = 0
    ro_gaps_pct = []
    by_group = {}

    for ln, (gen_name, m, n, cap_rate, cap, seed, d, vi0) in zip(out_lines, items):
        toks = ln.split()
        ro_rev = float(toks[1])
        opt_rev = float(toks[2])
        exact_ub = float(toks[3])
        is_prov = bool(int(toks[4]))
        tot_nodes = int(toks[6])
        ems = float(toks[8])
        masks = [int(toks[9 + i]) for i in range(m)]
        x = np.array([[(masks[i] >> j) & 1 for j in range(n)] for i in range(m)], dtype=int)
        assert np.all(x.sum(axis=1) <= cap), f"Infeasible {gen_name} m={m} n={n} cap={cap}"

        ev = float(expected_revenue_nl_cpu(x.reshape(-1), d.v, d.price, d.v0, vi0, d.gamma)[0])
        err = abs(ev - opt_rev)
        max_eval_err = max(max_eval_err, err)
        assert err < 1e-10, f"Eval err {err}"

        gap_pct = (exact_ub - opt_rev) / exact_ub * 100.0 if is_prov else float("inf")
        if is_prov:
            proven += 1
            max_gap_pct = max(max_gap_pct, gap_pct)
        ro_gap = (opt_rev - ro_rev) / opt_rev * 100.0
        ro_gaps_pct.append(ro_gap)
        if opt_rev - ro_rev > 1e-6:
            beat_ro += 1
        times_ms.append(ems)
        nodes.append(tot_nodes)

        gk = f"{gen_name}_cap{cap_rate}"
        by_group.setdefault(gk, {"count": 0, "proven": 0, "beat_ro": 0, "times": [], "nodes": [], "ro_gaps": []})
        g = by_group[gk]
        g["count"] += 1
        g["proven"] += int(is_prov)
        g["beat_ro"] += int(opt_rev - ro_rev > 1e-6)
        g["times"].append(ems)
        g["nodes"].append(tot_nodes)
        g["ro_gaps"].append(ro_gap)

    summary = {
        "total_instances": len(items),
        "gamma_range": [0.2, 0.8],
        "proven_optimal": proven,
        "max_certified_gap_pct": max_gap_pct,
        "max_eval_error": max_eval_err,
        "mean_time_ms": float(np.mean(times_ms)),
        "median_time_ms": float(np.median(times_ms)),
        "max_time_ms": float(np.max(times_ms)),
        "mean_nodes": float(np.mean(nodes)),
        "max_nodes": int(np.max(nodes)),
        "non_ro_optimal_count": beat_ro,
        "mean_ro_gap_pct": float(np.mean(ro_gaps_pct)),
        "max_ro_gap_pct": float(np.max(ro_gaps_pct)),
        "wall_seconds": time.time() - t0,
        "by_group": {
            k: {
                "count": v["count"],
                "proven": v["proven"],
                "beat_ro": v["beat_ro"],
                "mean_time_ms": float(np.mean(v["times"])),
                "max_time_ms": float(np.max(v["times"])),
                "mean_nodes": float(np.mean(v["nodes"])),
                "mean_ro_gap_pct": float(np.mean(v["ro_gaps"])),
                "max_ro_gap_pct": float(np.max(v["ro_gaps"])),
            }
            for k, v in sorted(by_group.items())
        },
    }

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[CLASSICAL NL gamma in [0.2,0.8]] N={len(items)} | proven={proven}/{len(items)} "
        f"| max_gap={max_gap_pct:.2e}% | max_eval_err={max_eval_err:.2e}"
    )
    print(
        f"  time_ms mean={summary['mean_time_ms']:.3f} med={summary['median_time_ms']:.3f} max={summary['max_time_ms']:.3f} "
        f"| nodes mean={summary['mean_nodes']:.1f} max={summary['max_nodes']}"
    )
    print(
        f"  non-RO optimal={beat_ro}/{len(items)} ({beat_ro/len(items)*100:.1f}%) "
        f"| RO gap mean={summary['mean_ro_gap_pct']:.4f}% max={summary['max_ro_gap_pct']:.4f}%"
    )
    for k, v in summary["by_group"].items():
        print(
            f"    {k:16s}: {v['proven']:2d}/{v['count']:2d} prov | beat_RO={v['beat_ro']:2d} "
            f"| max_RO_gap={v['max_ro_gap_pct']:.4f}% | mean_ms={v['mean_time_ms']:.3f}"
        )


if __name__ == "__main__":
    main()
