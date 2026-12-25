#!/usr/bin/env python3
"""
Verifies the exact root causes of the structural/serialization findings
in upstream wch444/Assortment-Benchmark (commit 06107bf):
  1) NL best_ass ordering mismatch: v and price are stored sorted ascending by v,
     while best_ass is in the generator's original unsorted order.
     Regenerating from seeds and applying np.argsort(G.v, axis=1, kind='stable')
     recovers stored best_rev on 971/971 instances.
  2) NL gamma/vi0 seed-reuse coupling:
     - nl_*_01 (484 instances): gamma == 2 + vi0
     - nl_*_34 (487 instances): gamma == vi0 - 1
  3) Exact upstream gap counts (relative vs absolute > 1e-6) and MMNL 2-block deviation.
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, "upstream")
sys.path.insert(0, UPSTREAM)

from generator.nl_data_generator import nl_data_vi0_uniform01, nl_data_vi0_uniform34
from models.nl_functions import expected_revenue_nl_cpu

NL_FILES = [
    ("nl_unconstrained_01_data.json", "01"),
    ("nl_unconstrained_34_data.json", "34"),
    ("nl_card_01_data.json", "01"),
    ("nl_card_34_data.json", "34"),
]

MMNL_FILES = [
    "mmnl_unconstrained_RS2_data.json",
    "mmnl_unconstrained_RS4_data.json",
    "mmnl_card_RS2_data.json",
    "mmnl_card_RS4_data.json",
]


def main():
    total_nl = 0
    recovered = 0
    raw_diffs = []
    max_fixed_diff = 0.0
    max_gen_diff = 0.0
    max_corr_01 = 0.0
    max_corr_34 = 0.0
    cnt_01 = cnt_34 = 0
    rel_open = abs_open = 0

    for fname, tag in NL_FILES:
        cfg = json.load(open(os.path.join(UPSTREAM, "hard_data", fname)))
        gen_fn = nl_data_vi0_uniform01 if tag == "01" else nl_data_vi0_uniform34
        for key, g in cfg.items():
            parts = key.split("_")
            n, m = int(parts[0]), int(parts[1])
            for i, seed in enumerate(g["seeds"]):
                total_nl += 1
                d = g["data"][i]
                v = np.asarray(d["v"], dtype=np.float64)
                p = np.asarray(d["price"], dtype=np.float64)
                gam = np.asarray(d["gamma"], dtype=np.float64).reshape(-1)
                v0 = float(d["v0"])
                vi0 = np.asarray(d["vi0"], dtype=np.float64).reshape(-1)
                br = float(g["best_rev"][i])
                ub = float(g["upper_bound"][i])
                if (ub - br) / ub > 1e-6:
                    rel_open += 1
                if (ub - br) > 1e-6:
                    abs_open += 1

                # Seed-reuse correlation check
                if tag == "01":
                    cnt_01 += 1
                    max_corr_01 = max(max_corr_01, float(np.max(np.abs(gam - (2.0 + vi0)))))
                else:
                    cnt_34 += 1
                    max_corr_34 = max(max_corr_34, float(np.max(np.abs(gam - (vi0 - 1.0)))))

                # Raw stored best_ass evaluation
                raw_ass = np.asarray(json.loads(g["best_ass"][i]), dtype=int)
                raw_rev = float(expected_revenue_nl_cpu(raw_ass.reshape(-1), v, p, v0, vi0, gam)[0])
                raw_diffs.append(abs(br - raw_rev))

                # Regenerate from seed and verify exact sorting root cause
                G = gen_fn(m, n, [2, 3], full_capture=False, seed=int(seed))
                order = np.argsort(G.v, axis=1, kind="stable")
                v_sorted = np.take_along_axis(G.v, order, axis=1)
                p_sorted = np.take_along_axis(G.price, order, axis=1)
                max_gen_diff = max(
                    max_gen_diff,
                    float(np.max(np.abs(v_sorted - v))),
                    float(np.max(np.abs(p_sorted - p))),
                )
                fixed_ass = np.take_along_axis(raw_ass, order, axis=1)
                fixed_rev = float(expected_revenue_nl_cpu(fixed_ass.reshape(-1), v, p, v0, vi0, gam)[0])
                fd = abs(br - fixed_rev)
                max_fixed_diff = max(max_fixed_diff, fd)
                if fd < 1e-5:
                    recovered += 1

    print(f"[NL best_ass ORDERING] recovered={recovered}/{total_nl} | max|fixed_rev - best_rev|={max_fixed_diff:.3e}")
    print(f"  generator sorted match: max|gen_sorted - json|={max_gen_diff:.3e}")
    print(f"  raw stored best_ass |best_rev - eval| range: [{min(raw_diffs):.4f}, {max(raw_diffs):.4f}]")
    print(f"[NL SEED-REUSE COUPLING]")
    print(f"  01 files (N={cnt_01}): max|gamma - (2 + vi0)| = {max_corr_01:.3e}")
    print(f"  34 files (N={cnt_34}): max|gamma - (vi0 - 1)| = {max_corr_34:.3e}")
    print(f"[NL UPSTREAM OPEN GAPS] relative>1e-6: {rel_open}/{total_nl} | absolute>1e-6: {abs_open}/{total_nl}")

    # MMNL exact 2-unique-column deviation check
    total_mm = 0
    max_mm_dev = 0.0
    for fname in MMNL_FILES:
        cfg = json.load(open(os.path.join(UPSTREAM, "hard_data", fname)))
        for key, g in cfg.items():
            n = int(key.split("_")[0])
            ecs1 = (n + 1) // 2
            for i in range(len(g["seeds"])):
                total_mm += 1
                u = np.asarray(g["data"][i]["u"], dtype=np.float64)
                d0 = float(np.max(np.abs(u[:, :ecs1] - u[:, 0:1])))
                d1 = float(np.max(np.abs(u[:, ecs1:] - u[:, ecs1:ecs1 + 1])))
                max_mm_dev = max(max_mm_dev, d0, d1)
    print(f"[MMNL 2-UNIQUE-COLUMN] N={total_mm} | max_col_deviation={max_mm_dev:.3e}")

    assert recovered == total_nl, f"Only recovered {recovered}/{total_nl}"
    assert max_corr_01 < 1e-12 and max_corr_34 < 1e-12
    assert max_mm_dev == 0.0
    print("ALL UPSTREAM ROOT-CAUSE VERIFICATIONS PASSED.")


if __name__ == "__main__":
    main()
