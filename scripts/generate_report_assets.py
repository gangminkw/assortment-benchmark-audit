#!/usr/bin/env python3
"""
Exports publication-ready CSV tables and self-contained vector SVG figures
(zero external plotting dependencies) from verified exact benchmark results.
"""

import csv
import html
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM_DATA = os.path.join(ROOT, "upstream", "hard_data")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "docs", "figures")


def export_csvs(mmnl_res, nl_res):
    # 1. All 39 verified beaten NL benchmark entries
    beaten = [r for r in nl_res if r["gain_vs_upstream"] > 1e-5]
    beaten.sort(key=lambda r: -r["gain_pct"])
    rec_csv = os.path.join(RESULTS_DIR, "nl_improved_bks.csv")
    with open(rec_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "rank", "dataset", "group_key", "seed", "m_nests", "n_per_nest", "cap_rate", "cap",
            "upstream_best_rev", "exact_global_opt", "gain_abs", "gain_pct",
            "upstream_kunnumkal_ub", "ub_gap_closed_pct", "exact_certified_ub",
            "certified_gap", "ro_rev", "bb_nodes", "solve_ms", "proven",
        ])
        for rank, r in enumerate(beaten, 1):
            ub_gap = r["upstream_ub"] - r["upstream_best_rev"]
            closed_pct = (r["gain_vs_upstream"] / ub_gap * 100.0) if ub_gap > 1e-12 else 100.0
            w.writerow([
                rank, r["file"], r["key"], r["seed"], r["m"], r["n"], r["cap_rate"], r["cap"],
                f"{r['upstream_best_rev']:.6f}", f"{r['exact_rev']:.8f}",
                f"{r['gain_vs_upstream']:.8f}", f"{r['gain_pct']:.4f}",
                f"{r['upstream_ub']:.6f}", f"{closed_pct:.2f}",
                f"{r['exact_ub']:.8f}", f"{r['opt_gap']:.3e}",
                f"{r['ro_rev']:.8f}", r["total_nodes"], f"{r['elapsed_ms']:.3f}", r["proven"],
            ])

    # 2. 8-dataset summary table
    sum_csv = os.path.join(RESULTS_DIR, "benchmark_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset", "model", "instances", "proven_optimal", "upstream_open_ub_gaps",
            "new_records_gt_1e5", "new_records_gt_1e4", "max_gain_pct",
            "non_ro_optimal_count", "mean_time_ms", "max_time_ms", "mean_nodes",
        ])
        for fn in [
            "mmnl_unconstrained_RS2_data.json",
            "mmnl_unconstrained_RS4_data.json",
            "mmnl_card_RS2_data.json",
            "mmnl_card_RS4_data.json",
        ]:
            sub = [r for r in mmnl_res if r["file"] == fn]
            t = np.array([r["elapsed_ms"] for r in sub])
            w.writerow([
                fn, "MMNL", len(sub), sum(r["proven"] for r in sub), "N/A",
                sum(r["gain"] > 1e-5 for r in sub), sum(r["gain"] > 1e-4 for r in sub),
                f"{max(r['gain'] for r in sub):.6f}", "N/A",
                f"{t.mean():.3f}", f"{t.max():.3f}", "0",
            ])
        for fn in [
            "nl_unconstrained_01_data.json",
            "nl_unconstrained_34_data.json",
            "nl_card_01_data.json",
            "nl_card_34_data.json",
        ]:
            sub = [r for r in nl_res if r["file"] == fn]
            t = np.array([r["elapsed_ms"] for r in sub])
            nd = np.array([r["total_nodes"] for r in sub])
            open_ub = sum((r["upstream_ub"] - r["upstream_best_rev"]) / r["upstream_ub"] > 1e-6 for r in sub)
            w.writerow([
                fn, "NL", len(sub), sum(r["proven"] for r in sub), open_ub,
                sum(r["gain_vs_upstream"] > 1e-5 for r in sub),
                sum(r["gain_vs_upstream"] > 1e-4 for r in sub),
                f"{max(r['gain_pct'] for r in sub):.4f}",
                sum(r["gain_vs_ro"] > 1e-6 for r in sub),
                f"{t.mean():.3f}", f"{t.max():.3f}", f"{nd.mean():.1f}",
            ])
    print(f"Exported {rec_csv} ({len(beaten)} records) and {sum_csv}")
    return beaten


def svg_header(w, h, bg="#ffffff"):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif">'
        f'<rect width="{w}" height="{h}" fill="{bg}" rx="8"/>'
    )


def build_fig1_world_records(beaten):
    # Pick top 10 UNIQUE (dataset, m, n, cap_rate, seed) excluding exact duplicate revenue rows?
    # Better: show top 10 distinct (vi0, m, n, seed) instances so every bar tells a distinct story!
    seen = set()
    rows = []
    for r in beaten:
        tag = (r["file"].replace("_data.json", "").replace("nl_", ""), r["m"], r["n"], r["seed"])
        sig = (r["m"], r["n"], r["seed"], round(r["exact_rev"], 6))
        if sig in seen:
            continue
        seen.add(sig)
        rows.append(r)
        if len(rows) == 10:
            break

    W, H = 960, 500
    ml, mr, mt, mb = 250, 110, 82, 58
    pw = W - ml - mr
    ph = H - mt - mb
    bar_h = ph / len(rows)

    max_pct = max(r["gain_pct"] for r in rows) * 1.15
    parts = [svg_header(W, H, "#ffffff")]
    parts.append('<text x="32" y="36" font-size="19" font-weight="700" fill="#0f172a">Top 10 Distinct Improved Best-Known Solutions (INFORMS NL Benchmark)</text>')
    parts.append('<text x="32" y="58" font-size="12.5" fill="#475569">Revenue gain (%) over published upstream Best-Known Solution (best_rev), with % of Kunnumkal (2023) UB gap closed</text>')

    # Grid lines
    for tick in np.linspace(0, 0.12, 7):
        if tick > max_pct:
            break
        x = ml + (tick / max_pct) * pw
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{mt+ph+22}" font-size="11" fill="#64748b" text-anchor="middle">+{tick:.2f}%</text>')

    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<text x="{ml + pw/2:.1f}" y="{H-14}" font-size="12" font-weight="600" fill="#334155" text-anchor="middle">Verified Revenue Improvement vs. Published Upstream BKS (%)</text>')

    for idx, r in enumerate(rows):
        yc = mt + idx * bar_h + bar_h * 0.5
        bh = bar_h * 0.58
        ds = r["file"].replace("nl_", "").replace("_data.json", "")
        label = f"{ds}  {r['key']}  s={r['seed']}"
        ub_gap_pct = (r["upstream_ub"] - r["upstream_best_rev"]) / r["upstream_best_rev"] * 100.0
        closed_pct = (r["gain_vs_upstream"] / max(r["upstream_ub"] - r["upstream_best_rev"], 1e-15)) * 100.0

        # Background whisker bar showing full upstream UB gap
        w_ub = min(pw, (ub_gap_pct / max_pct) * pw)
        parts.append(f'<rect x="{ml}" y="{yc - bh/2:.1f}" width="{w_ub:.1f}" height="{bh:.1f}" fill="#e2e8f0" rx="3"/>')
        # Foreground solid bar showing our proven gain
        w_opt = (r["gain_pct"] / max_pct) * pw
        color = "#0ea5e9" if closed_pct < 60 else "#0284c7"
        if idx == 0:
            color = "#0f766e"
        parts.append(f'<rect x="{ml}" y="{yc - bh/2:.1f}" width="{w_opt:.1f}" height="{bh:.1f}" fill="{color}" rx="3"/>')

        parts.append(f'<text x="{ml - 12}" y="{yc + 4:.1f}" font-size="11.5" font-weight="500" fill="#1e293b" text-anchor="end">{html.escape(label)}</text>')
        tx = ml + max(w_opt, w_ub) + 8
        parts.append(
            f'<text x="{tx:.1f}" y="{yc + 4:.1f}" font-size="11" font-weight="600" fill="#0f172a">'
            f'+{r["gain_pct"]:.4f}% <tspan fill="#64748b" font-weight="400">({closed_pct:.0f}% closed)</tspan></text>'
        )

    # Legend
    lx, ly = W - 340, 26
    parts.append(f'<rect x="{lx}" y="{ly}" width="12" height="10" fill="#0284c7" rx="2"/>')
    parts.append(f'<text x="{lx+18}" y="{ly+9}" font-size="11" fill="#334155">Verified BKS Gain (Global Opt)</text>')
    parts.append(f'<rect x="{lx+175}" y="{ly}" width="12" height="10" fill="#e2e8f0" rx="2"/>')
    parts.append(f'<text x="{lx+193}" y="{ly+9}" font-size="11" fill="#334155">Upstream UB Gap</text>')

    parts.append("</svg>")
    out = os.path.join(FIG_DIR, "fig1_improved_bks.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"Wrote {out}")


def build_fig2_gap_and_speed(mmnl_res, nl_res):
    datasets = [
        ("MMNL Unc RS2", [r for r in mmnl_res if r["file"] == "mmnl_unconstrained_RS2_data.json"], "MMNL"),
        ("MMNL Unc RS4", [r for r in mmnl_res if r["file"] == "mmnl_unconstrained_RS4_data.json"], "MMNL"),
        ("MMNL Card RS2", [r for r in mmnl_res if r["file"] == "mmnl_card_RS2_data.json"], "MMNL"),
        ("MMNL Card RS4", [r for r in mmnl_res if r["file"] == "mmnl_card_RS4_data.json"], "MMNL"),
        ("NL Unc U(0,1)", [r for r in nl_res if r["file"] == "nl_unconstrained_01_data.json"], "NL"),
        ("NL Unc U(3,4)", [r for r in nl_res if r["file"] == "nl_unconstrained_34_data.json"], "NL"),
        ("NL Card U(0,1)", [r for r in nl_res if r["file"] == "nl_card_01_data.json"], "NL"),
        ("NL Card U(3,4)", [r for r in nl_res if r["file"] == "nl_card_34_data.json"], "NL"),
    ]

    W, H = 960, 440
    parts = [svg_header(W, H, "#ffffff")]
    parts.append('<text x="32" y="36" font-size="19" font-weight="700" fill="#0f172a">Exact Solve Speed Across All 1,599 Benchmark Instances</text>')
    parts.append('<text x="32" y="58" font-size="12.5" fill="#475569">NL (971/971): double-precision certified optimality   |   MMNL (628/628): exact 2-block reduction — mean &amp; max C++20 runtime (ms)</text>')

    max_mean = max(float(np.mean([r["elapsed_ms"] for r in sub])) for _, sub, _ in datasets)
    max_worst = max(float(np.max([r["elapsed_ms"] for r in sub])) for _, sub, _ in datasets)
    mean_xmax = math.ceil(max_mean * 1.15)
    mean_step = max(1.0, math.ceil(mean_xmax / 5.0))
    mean_xmax = mean_step * 5.0
    worst_xmax = math.ceil(max_worst * 1.15 / 10.0) * 10.0
    worst_step = max(5.0, worst_xmax / 5.0)

    # Left panel: Mean runtime (ms), Right panel: Max runtime (ms)
    panels = [
        ("Mean Runtime per Instance (ms)", 150, 340, "mean", mean_xmax, mean_step),
        ("Worst-Case (Max) Runtime (ms)", 565, 340, "max", worst_xmax, worst_step),
    ]
    mt, ph = 100, 272
    bh = ph / len(datasets)

    for title, px, pw, stat, xmax, step in panels:
        parts.append(f'<text x="{px + pw/2:.1f}" y="{mt - 14}" font-size="13" font-weight="600" fill="#1e293b" text-anchor="middle">{title}</text>')
        tick = 0.0
        while tick <= xmax + 1e-9:
            x = px + (tick / xmax) * pw
            parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{x:.1f}" y="{mt+ph+18}" font-size="10.5" fill="#64748b" text-anchor="middle">{tick:.2f}</text>')
            tick += step
        parts.append(f'<line x1="{px}" y1="{mt}" x2="{px}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')

        for i, (label, sub, kind) in enumerate(datasets):
            yc = mt + i * bh + bh * 0.5
            vals = np.array([r["elapsed_ms"] for r in sub])
            val = float(vals.mean() if stat == "mean" else vals.max())
            bw = max(2.0, (val / xmax) * pw)
            color = "#6366f1" if kind == "MMNL" else "#0f766e"
            parts.append(f'<rect x="{px}" y="{yc - bh*0.30:.1f}" width="{bw:.1f}" height="{bh*0.60:.1f}" fill="{color}" rx="3"/>')
            parts.append(f'<text x="{px + bw + 6:.1f}" y="{yc + 4:.1f}" font-size="10.5" font-weight="600" fill="#0f172a">{val:.3f} ms</text>')
            if stat == "mean":
                parts.append(f'<text x="{px - 10}" y="{yc + 4:.1f}" font-size="11.5" font-weight="500" fill="#1e293b" text-anchor="end">{label} (n={len(sub)})</text>')

    # Bottom summary strip
    parts.append(f'<rect x="32" y="{H-46}" width="896" height="30" fill="#f1f5f9" rx="6"/>')
    parts.append(
        f'<text x="480" y="{H-27}" font-size="11.5" font-weight="600" fill="#0f172a" text-anchor="middle">'
        f'MMNL (Indigo): 628/628 Exact 2-Block Reduction (0.011–0.038 ms mean)   |   '
        f'NL (Teal): 971/971 Dinkelbach + 2D Upper-Hull B&amp;B (1.19–3.71 ms mean, max rel gap 2.01e-08%)</text>'
    )
    parts.append("</svg>")
    out = os.path.join(FIG_DIR, "fig2_gap_and_speed.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"Wrote {out}")


def build_fig3_strategy_case(nl_res):
    # Plot #1 beaten instance: nl_unconstrained_01 25_20 seed=58, nest 8
    rec = [r for r in nl_res if r["file"] == "nl_unconstrained_01_data.json" and r["key"] == "25_20" and r["seed"] == 58][0]
    cfg = json.load(open(os.path.join(UPSTREAM_DATA, "nl_unconstrained_01_data.json")))
    d = cfg[rec["key"]]["data"][rec["index"]]
    nest_idx = 8
    v = np.asarray(d["v"][nest_idx], dtype=np.float64)
    p = np.asarray(d["price"][nest_idx], dtype=np.float64)
    gam = float(d["gamma"][nest_idx])
    vi0 = float(d["vi0"][nest_idx])
    opt_mask = np.asarray(rec["assortment"][nest_idx], dtype=int)

    # Also compute second panel: nl_card_01 25_10_0.1 seed=72, nest 1 (showing multiple traffic-driver swaps)
    rec2 = [r for r in nl_res if r["file"] == "nl_card_01_data.json" and r["key"] == "25_10_0.1" and r["seed"] == 72][0]
    cfg2 = json.load(open(os.path.join(UPSTREAM_DATA, "nl_card_01_data.json")))
    d2 = cfg2[rec2["key"]]["data"][rec2["index"]]
    nest2 = 1
    v2 = np.asarray(d2["v"][nest2], dtype=np.float64)
    p2 = np.asarray(d2["price"][nest2], dtype=np.float64)
    gam2 = float(d2["gamma"][nest2])
    vi0_2 = float(d2["vi0"][nest2])
    opt_mask2 = np.asarray(rec2["assortment"][nest2], dtype=int)

    # Compare vs revenue-ordered subset of SAME cardinality for illustration
    def ro_mask_same_k(prices, k):
        order = np.argsort(-prices)
        m = np.zeros_like(prices, dtype=int)
        m[order[:k]] = 1
        return m

    ro1 = ro_mask_same_k(p, int(opt_mask.sum()))
    ro2 = ro_mask_same_k(p2, int(opt_mask2.sum()))

    W, H = 1040, 540
    parts = [svg_header(W, H, "#ffffff")]
    # Outer subtle border
    parts.append(f'<rect x="1" y="1" width="{W-2}" height="{H-2}" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5" rx="10"/>')
    # Header
    parts.append('<text x="40" y="42" font-size="21" font-weight="700" fill="#0f172a">Why Revenue-Ordered Merchandising Leaves Money on the Table</text>')
    parts.append('<text x="40" y="66" font-size="12.5" fill="#475569">Exact C++20 Nested Logit optima vs. Revenue-Ordered (RO) assortments on wch444/Assortment-Benchmark</text>')

    nest_ro_1 = float(rec.get("ro_rev", rec["exact_rev"]))
    nest_ro_2 = float(rec2.get("ro_rev", rec2["exact_rev"]))
    gain_ro_1 = (rec["exact_rev"] - nest_ro_1) / nest_ro_1 * 100.0
    gain_ro_2 = (rec2["exact_rev"] - nest_ro_2) / nest_ro_2 * 100.0

    cases = [
        (
            "Case A · Largest Gain vs. Stored Best (+0.104%)",
            f"25_20, seed=58, Nest 8 (γ={gam:.2f}, vᵢ₀={vi0:.2f}) · OPT +{gain_ro_1:.2f}% vs. nest-RO",
            "Swap: drop #8 (p=6.85, v=2.32) → add #6 (p=6.84, v=1.32)",
            "Non-RUM (γ > 1): below R* = 7.66, lower utility cuts cannibalization.",
            74, 426, v, p, opt_mask, ro1, rec["exact_rev"],
            {8: (11, 4, "start"), 6: (-10, 4, "end")},
        ),
        (
            "Case B · Tight Shelf Space (cap = 10%)",
            f"25_10_0.1, seed=72, Nest 1 (γ={gam2:.2f}, vᵢ₀={vi0_2:.2f}) · OPT +{gain_ro_2:.2f}% vs. nest-RO",
            "Swap: drop #0 (p=9.95, v=0.07) → add #6 (p=8.05, v=1.84)",
            f"Traffic-driver swap: {v2[6]/v2[0]:.0f}× higher utility lifts overall nest conversion.",
            572, 426, v2, p2, opt_mask2, ro2, rec2["exact_rev"],
            {0: (11, -3, "start"), 6: (11, 4, "start")},
        ),
    ]
    mt, ph = 126, 252
    for ctitle, csub, swap_line, insight_line, px, pw, vv, pp, om, rm, lam, label_offsets in cases:
        vmax = float(vv.max()) * 1.08
        pmax = float(pp.max()) * 1.08
        parts.append(f'<text x="{px + pw/2:.1f}" y="{mt - 30}" font-size="13.5" font-weight="700" fill="#0f172a" text-anchor="middle">{html.escape(ctitle)}</text>')
        parts.append(f'<text x="{px + pw/2:.1f}" y="{mt - 12}" font-size="11" fill="#475569" text-anchor="middle">{html.escape(csub)}</text>')
        parts.append(f'<rect x="{px}" y="{mt}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" rx="3"/>')

        # Subtle gridlines + axis ticks
        for f in (0.0, 0.25, 0.5, 0.75, 1.0):
            xx = px + f * pw
            yy = mt + ph - f * ph
            if 0.0 < f < 1.0:
                parts.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="#e2e8f0" stroke-width="0.8"/>')
                parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="0.8"/>')
            parts.append(f'<text x="{xx:.1f}" y="{mt+ph+16}" font-size="10" fill="#64748b" text-anchor="middle">{f*vmax:.1f}</text>')
            parts.append(f'<text x="{px-8}" y="{yy+3.5:.1f}" font-size="10" fill="#64748b" text-anchor="end">{f*pmax:.1f}</text>')

        # Threshold price line y = lam
        y_lam = mt + ph - (lam / pmax) * ph
        parts.append(f'<line x1="{px}" y1="{y_lam:.1f}" x2="{px+pw}" y2="{y_lam:.1f}" stroke="#64748b" stroke-dasharray="5,4" stroke-width="1.3"/>')
        parts.append(f'<text x="{px+pw-8}" y="{y_lam-6:.1f}" font-size="10" font-weight="600" fill="#334155" text-anchor="end">R* = {lam:.2f}</text>')

        parts.append(f'<text x="{px+pw/2:.1f}" y="{mt+ph+34}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle">Customer Utility (v_ij)</text>')
        if px < 200:
            parts.append(f'<text transform="translate(26,{mt+ph/2:.1f}) rotate(-90)" font-size="11" font-weight="600" fill="#334155" text-anchor="middle">Unit Price (p_ij)</text>')

        # Plot unselected first, kept second, highlighted swaps on top
        for j in range(len(vv)):
            cx = px + (vv[j] / vmax) * pw
            cy = mt + ph - (pp[j] / pmax) * ph
            if not bool(om[j]) and not bool(rm[j]):
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="#cbd5e1"/>')
        for j in range(len(vv)):
            cx = px + (vv[j] / vmax) * pw
            cy = mt + ph - (pp[j] / pmax) * ph
            if bool(om[j]) and bool(rm[j]):
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#0f766e" stroke="#ffffff" stroke-width="1.2"/>')
        for j in range(len(vv)):
            cx = px + (vv[j] / vmax) * pw
            cy = mt + ph - (pp[j] / pmax) * ph
            in_opt = bool(om[j])
            in_ro = bool(rm[j])
            if in_opt and not in_ro:
                dx, dy, anch = label_offsets.get(j, (10, 4, "start"))
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.2" fill="#0284c7" stroke="#0f172a" stroke-width="1.4"/>')
                parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" font-size="10.5" font-weight="700" fill="#0369a1" text-anchor="{anch}">+{j}</text>')
            elif (not in_opt) and in_ro:
                dx, dy, anch = label_offsets.get(j, (10, -4, "start"))
                parts.append(f'<rect x="{cx-5.8:.1f}" y="{cy-5.8:.1f}" width="11.6" height="11.6" fill="#ef4444" stroke="#7f1d1d" stroke-width="1.2" transform="rotate(45 {cx:.1f} {cy:.1f})"/>')
                parts.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" font-size="10.5" font-weight="700" fill="#b91c1c" text-anchor="{anch}">−{j}</text>')

        # Clean callout card beneath each plot
        cy_box = mt + ph + 46
        parts.append(f'<rect x="{px}" y="{cy_box}" width="{pw}" height="44" fill="#f1f5f9" stroke="#e2e8f0" stroke-width="1" rx="6"/>')
        parts.append(f'<text x="{px+12}" y="{cy_box+18}" font-size="10.8" font-weight="700" fill="#0f172a">{html.escape(swap_line)}</text>')
        parts.append(f'<text x="{px+12}" y="{cy_box+35}" font-size="10.3" fill="#475569">{html.escape(insight_line)}</text>')

    # Shared Legend
    ly = 491
    items = [
        (170, "#0f766e", "circle", "Kept by both RO & OPT"),
        (395, "#0284c7", "circle", "Added by OPT (+SKU)"),
        (600, "#ef4444", "diamond", "Dropped by OPT (−SKU)"),
        (805, "#cbd5e1", "circle", "Unselected SKUs"),
    ]
    for lx, col, shp, txt in items:
        if shp == "circle":
            parts.append(f'<circle cx="{lx}" cy="{ly-4}" r="5.2" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
        else:
            parts.append(f'<rect x="{lx-4.8}" y="{ly-8.8}" width="9.6" height="9.6" fill="{col}" stroke="#7f1d1d" stroke-width="0.8" transform="rotate(45 {lx} {ly-4})"/>')
        parts.append(f'<text x="{lx+11}" y="{ly}" font-size="11.5" font-weight="500" fill="#1e293b">{html.escape(txt)}</text>')

    # Footer attribution bar
    parts.append(f'<line x1="40" y1="506" x2="{W-40}" y2="506" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append('<text x="40" y="525" font-size="10.5" fill="#475569"><tspan font-weight="700" fill="#0f172a">Analysis &amp; C++20 Solver: Gangmin Kwon</tspan> · github.com/gangminkw/assortment-benchmark-audit</text>')
    parts.append(f'<text x="{W-40}" y="525" font-size="10.5" fill="#64748b" text-anchor="end">Data: wch444/Assortment-Benchmark (Guo et al., 2025) · v1.0.1</text>')

    parts.append("</svg>")
    out = os.path.join(FIG_DIR, "fig3_marketing_strategy_case.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"Wrote {out}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "mmnl_exact_results.json"), "r", encoding="utf-8") as f:
        mmnl_res = json.load(f)
    with open(os.path.join(RESULTS_DIR, "nl_exact_results.json"), "r", encoding="utf-8") as f:
        nl_res = json.load(f)
    beaten = export_csvs(mmnl_res, nl_res)
    build_fig1_world_records(beaten)
    build_fig2_gap_and_speed(mmnl_res, nl_res)
    build_fig3_strategy_case(nl_res)


if __name__ == "__main__":
    main()
