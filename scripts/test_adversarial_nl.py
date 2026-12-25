#!/usr/bin/env python3
"""
Adversarial & exhaustive unit test suite for cpp/solve_nl_exact.
Accepts optional solver binary path as argv[1] (e.g., ASan+UBSan instrumented build).
"""

import itertools
import os
import subprocess
import sys

import numpy as np

DEFAULT_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cpp", "solve_nl_exact")


def encode_instance(v0, vi0_list, gam_list, v_mat, p_mat, cap):
    m, n = v_mat.shape
    lines = [f"{m} {n} {cap} {v0:.17g}"]
    lines.append(" ".join(f"{x:.17g}" for x in vi0_list))
    lines.append(" ".join(f"{x:.17g}" for x in gam_list))
    for r in range(m):
        lines.append(" ".join(f"{x:.17g}" for x in v_mat[r]))
    for r in range(m):
        lines.append(" ".join(f"{x:.17g}" for x in p_mat[r]))
    return "\n".join(lines)


def brute_force_nl_single_nest(v, p, v0, vi0, gam, cap):
    n = len(v)
    best_rev = 0.0
    for r in range(cap + 1):
        for comb in itertools.combinations(range(n), r):
            idx = list(comb)
            X = float(np.sum(v[idx])) if idx else 0.0
            Y = float(np.sum(v[idx] * p[idx])) if idx else 0.0
            V = vi0 + X
            Vg = V ** gam
            rev = (Vg * (Y / V)) / (v0 + Vg)
            if rev > best_rev:
                best_rev = rev
    return best_rev


def run_batch(bin_path, cases):
    payload = f"{len(cases)}\n" + "\n".join(c["payload"] for c in cases) + "\n"
    proc = subprocess.run([bin_path], input=payload, text=True, capture_output=True)
    if proc.returncode != 0:
        print("STDOUT:", proc.stdout[:500])
        print("STDERR:", proc.stderr[:1000])
        raise AssertionError(f"Solver exited with code {proc.returncode}")
    out_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(out_lines) == len(cases), f"Expected {len(cases)} lines, got {len(out_lines)}"

    max_opt_err = 0.0
    max_ub_viol = 0.0
    for ln, c in zip(out_lines, cases):
        toks = ln.split()
        best_rev = float(toks[2])
        ub = float(toks[3])
        proven = int(toks[4])
        assert proven == 1, f"Case {c['name']} failed to prove optimality"
        true_opt = c["true_opt"]
        err = abs(best_rev - true_opt)
        ub_viol = true_opt - ub
        max_opt_err = max(max_opt_err, err)
        max_ub_viol = max(max_ub_viol, ub_viol)
        tol_opt = max(1e-10, 1e-10 * abs(true_opt))
        tol_ub = max(1e-11, 1e-11 * abs(true_opt))
        assert err <= tol_opt, f"[{c['name']}] opt mismatch: got={best_rev:.16g} true={true_opt:.16g} err={err:.3e}"
        assert ub_viol <= tol_ub, f"[{c['name']}] UNSOUND UB: ub={ub:.16g} < true={true_opt:.16g} viol={ub_viol:.3e}"
    return max_opt_err, max_ub_viol


def main():
    bin_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_BIN
    print(f"Testing binary: {bin_path}")

    cases = []

    # 1. Tiny v_j ~ 1e-14 with large p_j (tests removed dx <= 1e-13 shortcut)
    v = np.array([[1e-14, 2e-14, 1.5e-14, 0.5e-14, 3e-14, 1e-14]])
    p = np.array([[1e10, 5e11, 1e12, 2e11, 8e10, 3e12]])
    cases.append({
        "name": "tiny_v_huge_p",
        "payload": encode_instance(1.0, [1e-4], [2.5], v, p, 3),
        "true_opt": brute_force_nl_single_nest(v[0], p[0], 1.0, 1e-4, 2.5, 3),
    })

    # 2. Strict-weak-ordering UB counterexample (v_j separated by 0.8e-15, reversed pv)
    v = np.array([[1.0 + 0.8e-15, 1.0, 1.0 - 0.8e-15, 1.0 + 0.4e-15, 1.0 - 0.4e-15, 1.0]])
    p = np.array([[1.0, 10.0, 100.0, 5.0, 50.0, 20.0]])
    cases.append({
        "name": "strict_weak_order_ties",
        "payload": encode_instance(5.0, [0.5], [2.3], v, p, 3),
        "true_opt": brute_force_nl_single_nest(v[0], p[0], 5.0, 0.5, 2.3, 3),
    })

    # 3. Steep hull slope |mu| ~ 1e10 (catastrophic cancellation test)
    v = np.array([[1e-10, 1.0, 1.0 + 1e-9, 1.0 + 2e-9, 2.0, 0.5]])
    p = np.array([[100.0, 1.0, 10.0, 15.0, 5.0, 30.0]])
    for gam in (0.2, 0.5, 1.0, 2.5, 3.0):
        cases.append({
            "name": f"steep_slope_g{gam}",
            "payload": encode_instance(2.0, [0.2], [gam], v, p, 3),
            "true_opt": brute_force_nl_single_nest(v[0], p[0], 2.0, 0.2, gam, 3),
        })

    # 4. Near-zero A (|mu - lam| < 1e-15) with large u in [450, 550] and gamma=3
    v = np.array([[100.0, 200.0, 300.0, 150.0, 250.0]])
    p = np.array([[10.0, 10.0 + 1e-15, 10.0 - 1e-15, 9.999999999999, 10.000000000001]])
    cases.append({
        "name": "near_zero_A_large_u",
        "payload": encode_instance(1.0, [150.0], [3.0], v, p, 3),
        "true_opt": brute_force_nl_single_nest(v[0], p[0], 1.0, 150.0, 3.0, 3),
    })

    # 5. Boundary cases: cap=0, cap=n, n=1, small vi0=1e-4, large vi0=10.0
    for cap in (0, 1, 5):
        v = np.array([[0.1, 2.0, 5.0, 0.5, 1.5]])
        p = np.array([[12.0, 5.0, 2.0, 8.0, 6.0]])
        for vi0 in (1e-4, 10.0):
            for gam in (0.2, 1.0, 3.0):
                cases.append({
                    "name": f"boundary_cap{cap}_vi0{vi0}_g{gam}",
                    "payload": encode_instance(10.0, [vi0], [gam], v, p, cap),
                    "true_opt": brute_force_nl_single_nest(v[0], p[0], 10.0, vi0, gam, cap),
                })
    v1 = np.array([[3.0]])
    p1 = np.array([[7.0]])
    cases.append({
        "name": "n1_cap1",
        "payload": encode_instance(2.0, [0.5], [0.6], v1, p1, 1),
        "true_opt": brute_force_nl_single_nest(v1[0], p1[0], 2.0, 0.5, 0.6, 1),
    })

    # 6. 2,000 random small nests covering classical RUM (gamma < 1) & non-RUM (gamma > 1)
    rng = np.random.default_rng(2026)
    for t in range(2000):
        n = int(rng.integers(4, 12))
        cap = int(rng.integers(1, n + 1))
        if t % 2 == 0:
            gam = float(rng.uniform(0.15, 0.95))
        else:
            gam = float(rng.uniform(1.1, 3.5))
        vi0 = float(10 ** rng.uniform(-3.0, 1.0))
        v0 = float(10 ** rng.uniform(-1.0, 1.5))
        v = rng.uniform(0.0, 10.0, size=(1, n))
        p = rng.uniform(0.0, 20.0, size=(1, n))
        if t % 20 == 0:
            # Force near-ties in v and p
            v[0, 1] = v[0, 0] + rng.uniform(-1e-14, 1e-14)
            v[0, 1] = max(0.0, v[0, 1])
        if t % 50 == 0:
            # Force huge price ratio
            p[0, 0] *= 1e4
            v[0, 0] *= 1e-6
        cases.append({
            "name": f"rand_{t}",
            "payload": encode_instance(v0, [vi0], [gam], v, p, cap),
            "true_opt": brute_force_nl_single_nest(v[0], p[0], v0, vi0, gam, cap),
        })

    max_opt_err, max_ub_viol = run_batch(bin_path, cases)
    print(f"[ADVERSARIAL SUITE] {len(cases)}/{len(cases)} PASSED | max_opt_err={max_opt_err:.3e} | max_ub_viol={max_ub_viol:.3e}")

    # 7. Explicit guard test: n = 65 must be rejected cleanly with non-zero exit code
    v65 = np.ones((1, 65))
    p65 = np.ones((1, 65))
    bad_payload = "1\n" + encode_instance(1.0, [1.0], [0.5], v65, p65, 5) + "\n"
    proc = subprocess.run([bin_path], input=bad_payload, text=True, capture_output=True)
    assert proc.returncode != 0, "Expected non-zero exit code for n=65"
    print(f"[GUARD TEST] n=65 cleanly rejected (exit={proc.returncode}): {proc.stderr.strip()}")

    # 8. Overflow fail-closed test: gamma=500, vi0=5 (5^500 > 1.8e308) overflows double -> must report proven=0
    v_ov = np.array([[1.0, 2.0, 3.0]])
    p_ov = np.array([[5.0, 3.0, 1.0]])
    ov_payload = "1\n" + encode_instance(10.0, [5.0], [500.0], v_ov, p_ov, 2) + "\n"
    proc_ov = subprocess.run([bin_path], input=ov_payload, text=True, capture_output=True)
    assert proc_ov.returncode == 0, f"Unexpected exit {proc_ov.returncode}: {proc_ov.stderr}"
    toks_ov = proc_ov.stdout.strip().split()
    assert int(toks_ov[4]) == 0 and float(toks_ov[3]) == -1.0, f"Expected fail-closed uncertified result, got {toks_ov}"
    print(f"[OVERFLOW TEST] gamma=500, vi0=5 cleanly failed closed (proven=0, exact_ub=-1)")
    print("ALL ADVERSARIAL TESTS PASSED.")


if __name__ == "__main__":
    main()
