#!/usr/bin/env python3
"""
Runs the compiled C++20 exact solvers across all 8 hard_data JSON files
in wch444/Assortment-Benchmark (628 MMNL + 971 NL = 1,599 instances).
Saves detailed per-instance results to results/{mmnl,nl}_exact_results.json.
"""

import concurrent.futures
import json
import math
import os
import subprocess
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARD_DATA = os.path.join(ROOT, "upstream", "hard_data")
RESULTS_DIR = os.path.join(ROOT, "results")
MMNL_BIN = os.path.join(ROOT, "cpp", "solve_mmnl_exact")
NL_BIN = os.path.join(ROOT, "cpp", "solve_nl_exact")

MMNL_FILES = [
    "mmnl_unconstrained_RS2_data.json",
    "mmnl_unconstrained_RS4_data.json",
    "mmnl_card_RS2_data.json",
    "mmnl_card_RS4_data.json",
]

NL_FILES = [
    "nl_unconstrained_01_data.json",
    "nl_unconstrained_34_data.json",
    "nl_card_01_data.json",
    "nl_card_34_data.json",
]


def run_mmnl():
    t0 = time.time()
    all_records = []
    for fname in MMNL_FILES:
        path = os.path.join(HARD_DATA, fname)
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        meta = []
        lines = []
        for key, g in cfg.items():
            parts = key.split("_")
            n, m = int(parts[0]), int(parts[1])
            cap_rate = float(g.get("cap_rate", 1.0))
            cap = int(math.ceil(cap_rate * n)) if cap_rate < 1.0 else n
            for i, seed in enumerate(g["seeds"]):
                d = g["data"][i]
                u = np.asarray(d["u"], dtype=np.float64)
                p = np.asarray(d["price"], dtype=np.float64).reshape(-1)
                v0 = np.asarray(d["v0"], dtype=np.float64).reshape(-1)
                om = np.asarray(d["omega"], dtype=np.float64).reshape(-1)
                meta.append({
                    "file": fname,
                    "key": key,
                    "index": i,
                    "m": m,
                    "n": n,
                    "cap_rate": cap_rate,
                    "cap": cap,
                    "seed": int(seed),
                    "upstream_max_rev": float(g["max_rev"][i]),
                })
                lines.append(f"{m} {n} {cap}")
                for r in range(m):
                    lines.append(" ".join(f"{val:.17g}" for val in u[r]))
                lines.append(" ".join(f"{val:.17g}" for val in p))
                lines.append(" ".join(f"{val:.17g}" for val in v0))
                lines.append(" ".join(f"{val:.17g}" for val in om))

        payload = f"{len(meta)}\n" + "\n".join(lines) + "\n"
        proc = subprocess.run(
            [MMNL_BIN], input=payload, text=True, capture_output=True, check=True
        )
        out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
        assert len(out_lines) == len(meta), f"{fname}: expected {len(meta)} lines, got {len(out_lines)}"

        beaten_1e6 = beaten_1e5 = beaten_1e4 = 0
        proven = 0
        times_ms = []
        for ln, rec in zip(out_lines, meta):
            toks = ln.split()
            inst_id = int(toks[0])
            best_rev = float(toks[1])
            is_prov = int(toks[2])
            k0, k1 = int(toks[3]), int(toks[4])
            ems = float(toks[5])
            bitstr = toks[6]
            assert inst_id == len(times_ms)
            rec.update({
                "exact_rev": best_rev,
                "exact_ub": best_rev,
                "proven": bool(is_prov),
                "k0": k0,
                "k1": k1,
                "elapsed_ms": ems,
                "assortment": [int(c) for c in bitstr],
                "gain": best_rev - rec["upstream_max_rev"],
            })
            if is_prov:
                proven += 1
            if rec["gain"] > 1e-6:
                beaten_1e6 += 1
            if rec["gain"] > 1e-5:
                beaten_1e5 += 1
            if rec["gain"] > 1e-4:
                beaten_1e4 += 1
            times_ms.append(ems)
            all_records.append(rec)

        t_arr = np.array(times_ms)
        print(
            f"[MMNL] {fname:35s} | N={len(meta):3d} | proven={proven:3d}/{len(meta):3d} "
            f"| beaten(>1e-6/1e-5/1e-4)={beaten_1e6}/{beaten_1e5}/{beaten_1e4} "
            f"| time_ms mean={t_arr.mean():.3f} max={t_arr.max():.3f}"
        )

    out_path = os.path.join(RESULTS_DIR, "mmnl_exact_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_records, f)
    print(f"[MMNL] Total: {len(all_records)} instances solved in {time.time() - t0:.2f}s -> {out_path}\n")
    return all_records


def _solve_nl_batch(batch_items):
    lines = []
    for item in batch_items:
        d = item["data"]
        m, n, cap = item["m"], item["n"], item["cap"]
        v = np.asarray(d["v"], dtype=np.float64)
        p = np.asarray(d["price"], dtype=np.float64)
        gam = np.asarray(d["gamma"], dtype=np.float64).reshape(-1)
        v0 = float(np.asarray(d["v0"]).reshape(-1)[0])
        vi0 = np.asarray(d["vi0"], dtype=np.float64).reshape(-1)
        if vi0.size == 1:
            vi0 = np.full(m, vi0[0], dtype=np.float64)
        lines.append(f"{m} {n} {cap} {v0:.17g}")
        lines.append(" ".join(f"{val:.17g}" for val in vi0))
        lines.append(" ".join(f"{val:.17g}" for val in gam))
        for r in range(m):
            lines.append(" ".join(f"{val:.17g}" for val in v[r]))
        for r in range(m):
            lines.append(" ".join(f"{val:.17g}" for val in p[r]))

    payload = f"{len(batch_items)}\n" + "\n".join(lines) + "\n"
    proc = subprocess.run(
        [NL_BIN], input=payload, text=True, capture_output=True, check=True
    )
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == len(batch_items), f"Expected {len(batch_items)}, got {len(out_lines)}"

    results = []
    for ln, item in zip(out_lines, batch_items):
        toks = ln.split()
        m, n = item["m"], item["n"]
        ro_rev = float(toks[1])
        best_rev = float(toks[2])
        exact_ub = float(toks[3])
        proven = bool(int(toks[4]))
        dink_iters = int(toks[5])
        total_nodes = int(toks[6])
        max_nest_nodes = int(toks[7])
        elapsed_ms = float(toks[8])
        masks = [int(toks[9 + i]) for i in range(m)]
        ass = []
        for i in range(m):
            mk = masks[i]
            row = [(mk >> j) & 1 for j in range(n)]
            ass.append(row)
        rec = {
            "file": item["file"],
            "key": item["key"],
            "index": item["index"],
            "m": m,
            "n": n,
            "cap_rate": item["cap_rate"],
            "cap": item["cap"],
            "seed": item["seed"],
            "upstream_best_rev": item["upstream_best_rev"],
            "upstream_ub": item["upstream_ub"],
            "ro_rev": ro_rev,
            "exact_rev": best_rev,
            "exact_ub": exact_ub if proven else None,
            "proven": proven,
            "opt_gap": (exact_ub - best_rev) if proven else None,
            "dink_iters": dink_iters,
            "total_nodes": total_nodes,
            "max_nest_nodes": max_nest_nodes,
            "elapsed_ms": elapsed_ms,
            "gain_vs_upstream": best_rev - item["upstream_best_rev"],
            "gain_pct": (best_rev - item["upstream_best_rev"]) / item["upstream_best_rev"] * 100.0,
            "gain_vs_ro": best_rev - ro_rev,
            "masks": masks,
            "assortment": ass,
        }
        results.append(rec)
    return results


def run_nl():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_records = []

    n_workers = min(8, os.cpu_count() or 4)
    for fname in NL_FILES:
        path = os.path.join(HARD_DATA, fname)
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        items = []
        for key, g in cfg.items():
            parts = key.split("_")
            n, m = int(parts[0]), int(parts[1])
            cap_rate = float(g.get("cap_rate", 1.0))
            cap = int(math.ceil(cap_rate * n)) if cap_rate < 1.0 else n
            for i, seed in enumerate(g["seeds"]):
                items.append({
                    "file": fname,
                    "key": key,
                    "index": i,
                    "m": m,
                    "n": n,
                    "cap_rate": cap_rate,
                    "cap": cap,
                    "seed": int(seed),
                    "upstream_best_rev": float(g["best_rev"][i]),
                    "upstream_ub": float(g["upper_bound"][i]),
                    "data": g["data"][i],
                })

        # Split into small batches for balanced parallelism
        batch_size = max(1, (len(items) + n_workers * 4 - 1) // (n_workers * 4))
        batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
        f_records = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            for res in ex.map(_solve_nl_batch, batches):
                f_records.extend(res)

        proven_cnt = sum(1 for r in f_records if r["proven"])
        tight_cnt = sum(1 for r in f_records if r["proven"] and (r["exact_ub"] - r["exact_rev"]) <= 1e-8)
        b_1e6 = sum(1 for r in f_records if r["gain_vs_upstream"] > 1e-6)
        b_1e5 = sum(1 for r in f_records if r["gain_vs_upstream"] > 1e-5)
        b_1e4 = sum(1 for r in f_records if r["gain_vs_upstream"] > 1e-4)
        b_ro = sum(1 for r in f_records if r["gain_vs_ro"] > 1e-5)
        max_gain_rec = max(f_records, key=lambda r: r["gain_pct"])
        times = np.array([r["elapsed_ms"] for r in f_records])
        nodes = np.array([r["total_nodes"] for r in f_records])
        up_gaps = sum(1 for r in f_records if (r["upstream_ub"] - r["upstream_best_rev"]) / r["upstream_ub"] > 1e-6)
        # Sum of upstream UB gaps vs closed gaps
        ub_tighten = [r["upstream_ub"] - r["exact_ub"] for r in f_records if r["proven"]]

        print(
            f"[NL]   {fname:35s} | N={len(f_records):3d} | proven={proven_cnt:3d}/{len(f_records):3d} "
            f"(gap<=1e-8: {tight_cnt:3d}) | up_gaps={up_gaps:3d}\n"
            f"       beaten(>1e-6/1e-5/1e-4)={b_1e6}/{b_1e5}/{b_1e4} | beat_RO(>1e-5)={b_ro} "
            f"| max_gain=+{max_gain_rec['gain_pct']:.4f}% ({max_gain_rec['key']} seed={max_gain_rec['seed']})\n"
            f"       time_ms mean={times.mean():.2f} med={np.median(times):.2f} max={times.max():.2f} "
            f"| nodes mean={nodes.mean():.1f} max={nodes.max()} "
            f"| avg_UB_tighten={np.mean(ub_tighten) if ub_tighten else 0:.6f}"
        )
        all_records.extend(f_records)

    out_path = os.path.join(RESULTS_DIR, "nl_exact_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_records, f)
    print(f"[NL]   Total: {len(all_records)} instances solved in {time.time() - t0:.2f}s -> {out_path}")
    return all_records


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    run_mmnl()
    run_nl()


if __name__ == "__main__":
    main()
