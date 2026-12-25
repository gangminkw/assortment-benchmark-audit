#!/usr/bin/env python3
"""
Comprehensive audit of INFORMS wch444/Assortment-Benchmark hard_data/.
Independently re-evaluates all stored best_ass assortments using exact float64 formulas
from models/mmnl_functions.py and models/nl_functions.py, verifies constraints, and
summarizes dimensions, stored benchmark values, gaps, and open/improvable instances.
"""

import json
import math
import os
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np

UPSTREAM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "upstream")
HARD_DATA = os.path.join(UPSTREAM, "hard_data")
RESULTS_DIR = os.path.join(UPSTREAM, "results")


def parse_best_ass(raw, expected_len):
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        # Handle stringified list or bitstring
        if s.startswith("["):
            arr = np.array(json.loads(s), dtype=int).reshape(-1)
        elif "," in s:
            arr = np.array([float(x.strip()) for x in s.strip("[]() ").split(",") if x.strip()], dtype=int)
        elif all(c in "01" for c in s) and len(s) == expected_len:
            arr = np.array([int(c) for c in s], dtype=int)
        else:
            # Space separated
            parts = s.strip("[]() ").split()
            arr = np.array([int(round(float(x))) for x in parts], dtype=int)
    else:
        arr = np.array(raw, dtype=float).reshape(-1)
        arr = (arr > 0.5).astype(int)
    if arr.size != expected_len:
        raise ValueError(f"Expected len {expected_len}, got {arr.size} from {type(raw)}: {str(raw)[:80]}")
    return arr


def eval_mmnl_exact(x, u, price, v0, omega):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    u = np.asarray(u, dtype=np.float64)
    p = np.asarray(price, dtype=np.float64).reshape(-1)
    v0 = np.asarray(v0, dtype=np.float64).reshape(-1)
    omega = np.asarray(omega, dtype=np.float64).reshape(-1)
    denom = v0 + u @ x
    num = (u * p[None, :]) @ x
    return float(np.sum(omega * (num / denom)))


def eval_nl_exact(x, v, price, v0, vi0, gamma):
    m, n = v.shape
    x = np.asarray(x, dtype=np.float64).reshape(m, n)
    v = np.asarray(v, dtype=np.float64)
    p = np.asarray(price, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64).reshape(m)
    v0 = float(np.asarray(v0).reshape(-1)[0])
    vi0_arr = np.asarray(vi0, dtype=np.float64).reshape(-1)
    if vi0_arr.size == 1:
        vi0_arr = np.full(m, vi0_arr[0], dtype=np.float64)
    V_nest = np.sum(x * v, axis=1) + vi0_arr
    V_gamma = V_nest ** gamma
    num_nest = np.sum(x * v * p, axis=1)
    rev_nest = num_nest / V_nest
    denom = v0 + np.sum(V_gamma)
    return float(np.sum(V_gamma * rev_nest) / denom)


def read_xlsx_summary(path):
    print(f"\n=== XLSX: {os.path.basename(path)} ===")
    with zipfile.ZipFile(path, "r") as z:
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                texts = [t.text or "" for t in si.findall(".//m:t", ns)]
                shared.append("".join(texts))
        wb_root = ET.fromstring(z.read("xl/workbook.xml"))
        rels_root = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {}
        for rel in rels_root:
            rid_to_target[rel.attrib["Id"]] = rel.attrib["Target"]
        for sh in wb_root.findall(".//m:sheet", ns):
            name = sh.attrib["name"]
            rid = sh.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rid_to_target[rid]
            if not target.startswith("xl/"):
                target = "xl/" + target.lstrip("/")
            if target not in z.namelist():
                continue
            sroot = ET.fromstring(z.read(target))
            rows = []
            for row in sroot.findall(".//m:sheetData/m:row", ns):
                rvals = []
                for c in row.findall("m:c", ns):
                    t = c.attrib.get("t", "")
                    v = c.find("m:v", ns)
                    if v is None or v.text is None:
                        is_el = c.find("m:is", ns)
                        if is_el is not None:
                            rvals.append("".join(x.text or "" for x in is_el.findall(".//m:t", ns)))
                        else:
                            rvals.append("")
                    elif t == "s":
                        rvals.append(shared[int(v.text)])
                    else:
                        rvals.append(v.text)
                if any(str(x) != "" for x in rvals):
                    rows.append(rvals)
            print(f"-- Sheet: {name} ({len(rows)} non-empty rows) --")
            for r in rows[:25]:
                print("  ", r)
            if len(rows) > 25:
                print(f"  ... ({len(rows) - 25} more rows)")


def audit_mmnl(fname):
    path = os.path.join(HARD_DATA, fname)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    total = 0
    groups = []
    max_diff = 0.0
    diff_issues = []
    infeasible = []
    has_best_ass = 0
    sample_schema = None
    sample_data_schema = None
    price_neg = 0
    u_neg = 0
    v0_range = [float("inf"), float("-inf")]
    omega_sum_err = 0.0
    extra_group_keys = set()
    extra_data_keys = set()

    for key, g in cfg.items():
        if sample_schema is None:
            sample_schema = list(g.keys())
        extra_group_keys.update(g.keys())
        parts = key.split("_")
        n = int(parts[0])
        m = int(parts[1])
        cap_rate = g.get("cap_rate", 1.0)
        cap = int(math.ceil(cap_rate * n)) if cap_rate < 1.0 else n
        seeds = g["seeds"]
        max_revs = g["max_rev"]
        best_ass_list = g.get("best_ass", [None] * len(seeds))
        data_list = g["data"]
        groups.append((n, m, cap_rate, cap, len(seeds)))

        for i, seed in enumerate(seeds):
            total += 1
            d = data_list[i]
            if sample_data_schema is None:
                sample_data_schema = list(d.keys())
            extra_data_keys.update(d.keys())
            u = np.asarray(d["u"], dtype=np.float64)
            p = np.asarray(d["price"], dtype=np.float64).reshape(-1)
            v0 = np.asarray(d["v0"], dtype=np.float64).reshape(-1)
            omega = np.asarray(d["omega"], dtype=np.float64).reshape(-1)
            assert u.shape == (m, n), f"u shape {u.shape} != {(m, n)}"
            assert p.shape == (n,), f"p shape {p.shape} != {(n,)}"
            assert v0.shape == (m,), f"v0 shape {v0.shape} != {(m,)}"
            assert omega.shape == (m,), f"omega shape {omega.shape} != {(m,)}"
            if np.any(p < 0):
                price_neg += 1
            if np.any(u < 0):
                u_neg += 1
            v0_range[0] = min(v0_range[0], float(np.min(v0)))
            v0_range[1] = max(v0_range[1], float(np.max(v0)))
            omega_sum_err = max(omega_sum_err, abs(float(np.sum(omega)) - 1.0))

            stored = float(max_revs[i])
            raw_ass = best_ass_list[i]
            if raw_ass is not None:
                has_best_ass += 1
                x = parse_best_ass(raw_ass, n)
                ev = eval_mmnl_exact(x, u, p, v0, omega)
                diff = abs(ev - stored)
                if diff > max_diff:
                    max_diff = diff
                if diff > 1e-6:
                    diff_issues.append((key, seed, stored, ev, diff, int(x.sum()), cap))
                if cap_rate < 1.0 and int(x.sum()) > cap:
                    infeasible.append((key, seed, int(x.sum()), cap))

    print(f"\n=== MMNL: {fname} ({size_mb:.2f} MB) ===")
    print(f"Total instances: {total} | Groups: {len(groups)} | has_best_ass: {has_best_ass}/{total}")
    print(f"Group keys: {sorted(extra_group_keys)}")
    print(f"Data keys:  {sorted(extra_data_keys)}")
    print(f"Dimensions (n, m, cap_rate, cap, count):")
    for row in sorted(groups):
        print(f"  n={row[0]:3d}, m={row[1]:2d}, cap_rate={row[2]:.1f}, cap={row[3]:3d}, count={row[4]}")
    print(f"v0 range: [{v0_range[0]:.6g}, {v0_range[1]:.6g}] | max|sum(omega)-1|={omega_sum_err:.2e} | neg_price={price_neg} | neg_u={u_neg}")
    print(f"Eval check: max|eval - stored_max_rev| = {max_diff:.3e} | diffs>1e-6: {len(diff_issues)} | infeasible: {len(infeasible)}")
    if diff_issues:
        print("  Sample diff issues (first 10):")
        for item in diff_issues[:10]:
            print(f"    key={item[0]} seed={item[1]} stored={item[2]:.8f} eval={item[3]:.8f} diff={item[4]:.3e} card={item[5]}/{item[6]}")
    if infeasible:
        print("  Sample infeasible (first 5):", infeasible[:5])


def audit_nl(fname):
    path = os.path.join(HARD_DATA, fname)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    total = 0
    groups = []
    max_diff = 0.0
    diff_issues = []
    infeasible = []
    has_best_ass = 0
    gaps_pct = []
    nonzero_gaps = []
    extra_group_keys = set()
    extra_data_keys = set()
    gamma_range = [float("inf"), float("-inf")]
    vi0_range = [float("inf"), float("-inf")]
    v0_range = [float("inf"), float("-inf")]

    for key, g in cfg.items():
        extra_group_keys.update(g.keys())
        parts = key.split("_")
        n = int(parts[0])
        m = int(parts[1])
        cap_rate = g.get("cap_rate", 1.0)
        cap = int(math.ceil(cap_rate * n)) if cap_rate < 1.0 else n
        seeds = g["seeds"]
        ubs = g["upper_bound"]
        best_revs = g["best_rev"]
        best_ass_list = g.get("best_ass", [None] * len(seeds))
        data_list = g["data"]
        groups.append((n, m, cap_rate, cap, len(seeds)))

        for i, seed in enumerate(seeds):
            total += 1
            d = data_list[i]
            extra_data_keys.update(d.keys())
            v = np.asarray(d["v"], dtype=np.float64)
            p = np.asarray(d["price"], dtype=np.float64)
            gamma = np.asarray(d["gamma"], dtype=np.float64).reshape(-1)
            v0 = float(np.asarray(d["v0"]).reshape(-1)[0])
            vi0_arr = np.asarray(d["vi0"], dtype=np.float64).reshape(-1)
            assert v.shape == (m, n), f"v shape {v.shape} != {(m, n)}"
            assert p.shape == (m, n), f"p shape {p.shape} != {(m, n)}"
            assert gamma.shape == (m,), f"gamma shape {gamma.shape} != {(m,)}"
            gamma_range[0] = min(gamma_range[0], float(np.min(gamma)))
            gamma_range[1] = max(gamma_range[1], float(np.max(gamma)))
            vi0_range[0] = min(vi0_range[0], float(np.min(vi0_arr)))
            vi0_range[1] = max(vi0_range[1], float(np.max(vi0_arr)))
            v0_range[0] = min(v0_range[0], v0)
            v0_range[1] = max(v0_range[1], v0)

            ub = float(ubs[i])
            br = float(best_revs[i])
            gap_pct = (ub - br) / ub * 100.0 if ub > 0 else 0.0
            gaps_pct.append(gap_pct)
            if gap_pct > 1e-4:
                nonzero_gaps.append((key, seed, cap_rate, br, ub, gap_pct))

            raw_ass = best_ass_list[i]
            if raw_ass is not None:
                has_best_ass += 1
                x = parse_best_ass(raw_ass, m * n)
                ev = eval_nl_exact(x, v, p, v0, vi0_arr, gamma)
                diff = abs(ev - br)
                if diff > max_diff:
                    max_diff = diff
                if diff > 1e-6:
                    diff_issues.append((key, seed, br, ev, diff))
                x_mat = x.reshape(m, n)
                if cap_rate < 1.0 and np.any(x_mat.sum(axis=1) > cap):
                    infeasible.append((key, seed, x_mat.sum(axis=1).tolist(), cap))

    gaps_arr = np.array(gaps_pct)
    print(f"\n=== NL: {fname} ({size_mb:.2f} MB) ===")
    print(f"Total instances: {total} | Groups: {len(groups)} | has_best_ass: {has_best_ass}/{total}")
    print(f"Group keys: {sorted(extra_group_keys)}")
    print(f"Data keys:  {sorted(extra_data_keys)}")
    print(f"Dimensions (n_per_nest, m_nests, cap_rate, cap_per_nest, count):")
    for row in sorted(groups):
        print(f"  n={row[0]:2d}, m={row[1]:2d}, cap_rate={row[2]:.1f}, cap={row[3]:2d}, count={row[4]}")
    print(f"gamma range: [{gamma_range[0]:.4f}, {gamma_range[1]:.4f}] | vi0 range: [{vi0_range[0]:.4f}, {vi0_range[1]:.4f}] | v0 range: [{v0_range[0]:.4f}, {v0_range[1]:.4f}]")
    print(f"Gap (UB - best_rev)/UB %: min={gaps_arr.min():.4f}% median={np.median(gaps_arr):.4f}% mean={gaps_arr.mean():.4f}% max={gaps_arr.max():.4f}% | >1e-4%: {len(nonzero_gaps)}/{total}")
    if nonzero_gaps:
        top = sorted(nonzero_gaps, key=lambda t: -t[5])[:10]
        print("  Top 10 gaps:")
        for t in top:
            print(f"    key={t[0]} seed={t[1]} cap_rate={t[2]} best_rev={t[3]:.6f} ub={t[4]:.6f} gap={t[5]:.4f}%")
    print(f"Eval check: max|eval - stored_best_rev| = {max_diff:.3e} | diffs>1e-6: {len(diff_issues)} | infeasible: {len(infeasible)}")
    if diff_issues:
        print("  Sample diff issues (first 10):", diff_issues[:10])
    if infeasible:
        print("  Sample infeasible (first 5):", infeasible[:5])


def main():
    files = sorted(f for f in os.listdir(HARD_DATA) if f.endswith(".json"))
    print(f"Found {len(files)} JSON files in {HARD_DATA}")
    for f in files:
        if f.startswith("mmnl_"):
            audit_mmnl(f)
        elif f.startswith("nl_"):
            audit_nl(f)
    for f in sorted(os.listdir(RESULTS_DIR)):
        if f.endswith(".xlsx"):
            read_xlsx_summary(os.path.join(RESULTS_DIR, f))


if __name__ == "__main__":
    main()
