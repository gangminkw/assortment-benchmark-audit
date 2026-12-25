#!/usr/bin/env python3
"""
Independent verification of all 1,599 exact solutions (628 MMNL + 971 NL)
against the upstream wch444/Assortment-Benchmark evaluators and constraints.
"""

import itertools
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, "upstream")
RESULTS_DIR = os.path.join(ROOT, "results")

sys.path.insert(0, UPSTREAM)
from generator.utils import load_MMNL_instances, load_NL_instances
from models.mmnl_functions import get_revenue_function_mmnl
from models.nl_functions import get_revenue_function_nl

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


def load_upstream_map(files, loader):
    m = {}
    for fname in files:
        path = os.path.join(UPSTREAM, "hard_data", fname)
        insts = loader(path)
        for d in insts:
            # Build exact key matching JSON structure
            if d.cap_rate < 1.0:
                key = f"{d.n}_{d.m}_{d.cap_rate:g}"
                if key not in []:
                    pass
            m.setdefault(fname, []).append(d)
    return m


def verify_mmnl():
    res_path = os.path.join(RESULTS_DIR, "mmnl_exact_results.json")
    with open(res_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Index upstream raw JSON by (file, key, seed)
    up_map = {}
    for fname in MMNL_FILES:
        with open(os.path.join(UPSTREAM, "hard_data", fname), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        for key, g in cfg.items():
            for i, seed in enumerate(g["seeds"]):
                up_map[(fname, key, int(seed))] = (g, i)

    max_eval_err = 0.0
    infeasible = 0
    non_binary = 0
    worse_than_up = []
    beaten_1e6 = 0
    beaten_1e5 = 0
    proven = 0

    class Obj:
        pass

    for rec in records:
        g, i = up_map[(rec["file"], rec["key"], rec["seed"])]
        d = g["data"][i]
        o = Obj()
        o.u = np.asarray(d["u"], dtype=np.float64)
        o.price = np.asarray(d["price"], dtype=np.float64)
        o.v0 = np.asarray(d["v0"], dtype=np.float64)
        o.omega = np.asarray(d["omega"], dtype=np.float64)
        fn = get_revenue_function_mmnl(o)

        x = np.asarray(rec["assortment"], dtype=int)
        if x.shape != (rec["n"],):
            raise AssertionError(f"Bad shape {x.shape} != ({rec['n']},)")
        if not np.all((x == 0) | (x == 1)):
            non_binary += 1
        cap = int(math.ceil(rec["cap_rate"] * rec["n"])) if rec["cap_rate"] < 1.0 else rec["n"]
        if int(x.sum()) > cap:
            infeasible += 1

        ev = float(fn(x)[0])
        err = abs(ev - rec["exact_rev"])
        if err > max_eval_err:
            max_eval_err = err
        assert err < 1e-10, f"MMNL eval mismatch {err} on {rec['file']} {rec['key']} seed={rec['seed']}"

        up_rev = float(g["max_rev"][i])
        if ev < up_rev - 1e-6:
            worse_than_up.append((rec["file"], rec["key"], rec["seed"], ev, up_rev))
        if ev - up_rev > 1e-6:
            beaten_1e6 += 1
        if ev - up_rev > 1e-5:
            beaten_1e5 += 1
        if rec["proven"]:
            proven += 1

    print(
        f"[VERIFY MMNL] N={len(records)} | proven={proven}/{len(records)} "
        f"| max_eval_err={max_eval_err:.3e} | non_binary={non_binary} | infeasible={infeasible} "
        f"| worse_than_up={len(worse_than_up)} | beaten(>1e-6/1e-5)={beaten_1e6}/{beaten_1e5}"
    )
    assert non_binary == 0 and infeasible == 0 and len(worse_than_up) == 0


def independent_bf_nl_nest(v_row, p_row, vi0, gamma, cap, lam):
    n = len(v_row)
    best_g = (vi0 ** gamma) * (-lam)
    best_comb = ()
    for r in range(1, cap + 1):
        for comb in itertools.combinations(range(n), r):
            idx = list(comb)
            V = vi0 + float(np.sum(v_row[idx]))
            Y = float(np.sum(v_row[idx] * p_row[idx]))
            g = (V ** (gamma - 1.0)) * (Y - lam * V)
            if g > best_g:
                best_g = g
                best_comb = comb
    return best_g, best_comb


def verify_nl():
    res_path = os.path.join(RESULTS_DIR, "nl_exact_results.json")
    with open(res_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    up_map = {}
    for fname in NL_FILES:
        with open(os.path.join(UPSTREAM, "hard_data", fname), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        for key, g in cfg.items():
            for i, seed in enumerate(g["seeds"]):
                up_map[(fname, key, int(seed))] = (g, i)

    max_eval_err = 0.0
    infeasible = 0
    non_binary = 0
    worse_than_up = []
    above_up_ub = []
    beaten_1e6 = []
    beaten_1e5 = []
    beaten_1e4 = []
    proven = 0
    unproven = []
    tight_1e8 = 0
    bf_checked = 0
    bf_mismatches = 0

    class Obj:
        pass

    for rec in records:
        g, i = up_map[(rec["file"], rec["key"], rec["seed"])]
        d = g["data"][i]
        m, n = rec["m"], rec["n"]
        v = np.asarray(d["v"], dtype=np.float64)
        p = np.asarray(d["price"], dtype=np.float64)
        gam = np.asarray(d["gamma"], dtype=np.float64).reshape(-1)
        v0 = float(np.asarray(d["v0"]).reshape(-1)[0])
        vi0 = np.asarray(d["vi0"], dtype=np.float64).reshape(-1)
        if vi0.size == 1:
            vi0 = np.full(m, vi0[0], dtype=np.float64)

        o = Obj()
        o.v = v
        o.price = p
        o.gamma = gam
        o.v0 = v0
        o.vi0 = vi0
        fn = get_revenue_function_nl(o)

        x = np.asarray(rec["assortment"], dtype=int)
        if x.shape != (m, n):
            raise AssertionError(f"Bad shape {x.shape} != {(m, n)}")
        if not np.all((x == 0) | (x == 1)):
            non_binary += 1
        cap = int(math.ceil(rec["cap_rate"] * n)) if rec["cap_rate"] < 1.0 else n
        if np.any(x.sum(axis=1) > cap):
            infeasible += 1

        ev = float(fn(x.reshape(-1))[0])
        err = abs(ev - rec["exact_rev"])
        if err > max_eval_err:
            max_eval_err = err
        assert err < 1e-10, f"NL eval mismatch {err} on {rec['file']} {rec['key']} seed={rec['seed']}"

        up_br = float(g["best_rev"][i])
        up_ub = float(g["upper_bound"][i])
        if ev < up_br - 1e-6:
            worse_than_up.append((rec["file"], rec["key"], rec["seed"], ev, up_br))
        if ev > up_ub + 1e-5:
            above_up_ub.append((rec["file"], rec["key"], rec["seed"], ev, up_ub))

        diff = ev - up_br
        if diff > 1e-6:
            beaten_1e6.append((diff, diff / up_br * 100.0, rec, v, p, gam, v0, vi0))
        if diff > 1e-5:
            beaten_1e5.append((diff, diff / up_br * 100.0, rec))
        if diff > 1e-4:
            beaten_1e4.append((diff, diff / up_br * 100.0, rec))

        if rec["proven"]:
            proven += 1
            if rec["exact_ub"] - rec["exact_rev"] <= 1e-8:
                tight_1e8 += 1
        else:
            unproven.append((rec["file"], rec["key"], rec["seed"], rec["total_nodes"]))

        # Independent exact brute-force cross-check on ALL n=25, cap=3 instances
        if n == 25 and cap == 3:
            bf_checked += 1
            sum_g = 0.0
            for r_idx in range(m):
                bg, _ = independent_bf_nl_nest(v[r_idx], p[r_idx], vi0[r_idx], gam[r_idx], cap, ev)
                sum_g += bg
            # At exact optimum R*, max_S sum_i g_i(S_i; R*) - v0 * R* == 0
            residual = abs(sum_g - v0 * ev)
            if residual > 1e-9:
                bf_mismatches += 1
                print(f"  [BF MISMATCH] {rec['file']} {rec['key']} seed={rec['seed']} res={residual:.3e}")

    print(
        f"[VERIFY NL]   N={len(records)} | proven={proven}/{len(records)} (gap<=1e-8: {tight_1e8}) "
        f"| max_eval_err={max_eval_err:.3e} | non_binary={non_binary} | infeasible={infeasible}"
    )
    print(
        f"              worse_than_up={len(worse_than_up)} | above_up_ub={len(above_up_ub)} "
        f"| BF_checked(n=25,cap=3)={bf_checked} (mismatches={bf_mismatches})"
    )
    print(
        f"              NEW RECORDS beating upstream best_rev: >1e-6={len(beaten_1e6)} "
        f"| >1e-5={len(beaten_1e5)} | >1e-4={len(beaten_1e4)}"
    )
    if worse_than_up:
        print("  WORSE THAN UPSTREAM (first 10):", worse_than_up[:10])
    if above_up_ub:
        print("  ABOVE UPSTREAM UB (first 10):", above_up_ub[:10])
    if unproven:
        print(f"  UNPROVEN ({len(unproven)}):", unproven[:10])

    # Detailed breakdown of top 12 new world records & strategic non-RO mechanism
    beaten_1e6.sort(key=lambda t: -t[1])
    print("\n=== TOP 12 NEW WORLD RECORDS ON NL (sorted by % gain over upstream best_rev) ===")
    for rank, (diff, pct, rec, v, p, gam, v0, vi0) in enumerate(beaten_1e6[:12], 1):
        # Count how many nests are NON-revenue-ordered!
        x = np.asarray(rec["assortment"], dtype=int)
        non_ro_nests = 0
        details = []
        for r_idx in range(rec["m"]):
            sel = np.where(x[r_idx] == 1)[0]
            if sel.size == 0:
                continue
            unsel = np.where(x[r_idx] == 0)[0]
            if unsel.size > 0 and p[r_idx, sel].min() < p[r_idx, unsel].max() - 1e-12:
                non_ro_nests += 1
                # Identify the skipped higher-price item(s) vs included lower-price item(s)
                min_sel_p = p[r_idx, sel].min()
                max_unsel_p = p[r_idx, unsel].max()
                skipped = [int(j) for j in unsel if p[r_idx, j] > min_sel_p + 1e-12]
                included_low = [int(j) for j in sel if p[r_idx, j] < max_unsel_p - 1e-12]
                details.append(
                    f"nest {r_idx}(g={gam[r_idx]:.2f},vi0={vi0[r_idx]:.2f}): "
                    f"skip {skipped[:2]}(p={np.round(p[r_idx, skipped[:2]], 2).tolist()},v={np.round(v[r_idx, skipped[:2]], 2).tolist()}) "
                    f"vs add {included_low[:2]}(p={np.round(p[r_idx, included_low[:2]], 2).tolist()},v={np.round(v[r_idx, included_low[:2]], 2).tolist()})"
                )
        gap_closed = (diff) / max(rec["upstream_ub"] - rec["upstream_best_rev"], 1e-15) * 100.0
        print(
            f"{rank:2d}. {rec['file']:30s} {rec['key']:11s} seed={rec['seed']:3d} | "
            f"old={rec['upstream_best_rev']:.6f} -> OPT={rec['exact_rev']:.8f} (+{pct:.4f}%) | "
            f"UB={rec['upstream_ub']:.6f} (closed {gap_closed:.1f}% of UB gap) | non_RO_nests={non_ro_nests}"
        )
        if rank <= 5 and details:
            for dt in details[:2]:
                print(f"      {dt}")

    # Count non-RO optimal solutions across ALL 971 NL instances
    non_ro_insts = 0
    for rec in records:
        if rec["gain_vs_ro"] > 1e-6:
            non_ro_insts += 1
    print(f"\nNon-revenue-ordered strictly optimal NL instances (exact_rev - ro_rev > 1e-6): {non_ro_insts}/{len(records)} ({non_ro_insts/len(records)*100:.1f}%)")

    # Independent spot check of global optimality certificate on top 5 beaten instances
    # Verify exact sum_i g_i(x_i; exact_rev) == v0 * exact_rev
    print("\n=== CERTIFICATE SANITY CHECK (top 5 beaten instances) ===")
    for diff, pct, rec, v, p, gam, v0, vi0 in beaten_1e6[:5]:
        x = np.asarray(rec["assortment"], dtype=int)
        lam = rec["exact_rev"]
        V = np.sum(x * v, axis=1) + vi0
        Y = np.sum(x * v * p, axis=1)
        lhs = float(np.sum((V ** (gam - 1.0)) * (Y - lam * V))) - v0 * lam
        print(
            f"  {rec['file']} {rec['key']} seed={rec['seed']}: "
            f"f(x*;R*)={lhs:.3e} | proven={rec['proven']} | exact_ub-exact_rev={rec['opt_gap']:.3e} | nodes={rec['total_nodes']}"
        )

    assert non_binary == 0 and infeasible == 0 and len(worse_than_up) == 0 and len(above_up_ub) == 0 and bf_mismatches == 0


def main():
    verify_mmnl()
    print()
    verify_nl()
    print("\nALL INDEPENDENT VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
