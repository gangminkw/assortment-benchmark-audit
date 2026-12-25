# Exact C++20 Assortment Optimization & Audit of `wch444/Assortment-Benchmark`

[![Verify Solvers & Benchmarks](https://github.com/gangminkw/assortment-benchmark-audit/actions/workflows/verify.yml/badge.svg)](https://github.com/gangminkw/assortment-benchmark-audit/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/github/1511678979.svg)](https://doi.org/10.5281/zenodo.25638333)

**Exact C++20 solvers certifying all 971 Nested Logit instances to IEEE-754 double-precision optimality (`max rel gap 2.01e-08%`), independently confirming the known 2-unique-column structure across all 628 MMNL instances (Baek, 2026), improving 39 stored NL best values (19 distinct instances), tracing bit-exact upstream data mismatches, and validating via ASan/UBSan tests in GitHub Actions CI.**

> **Summary.** Retail assortment optimization—selecting which SKUs to offer across customer segments or product categories to maximize expected revenue—is a central NP-hard problem in quantitative marketing and commercial strategy. Using **Dinkelbach Fractional Programming + 2D Upper-Hull Branch-and-Bound** (building on fractional-programming B&B frameworks such as Alfandari, Hassanzadeh & Ljubić, *EJOR* 2021), we certify all **971 Nested Logit (NL) instances** of [`wch444/Assortment-Benchmark`](https://github.com/wch444/Assortment-Benchmark) (Guo et al., 2025, SSRN 5671592) to **floating-point global optimality** (`max rel gap <= 2.01e-08%`, `1.22–3.87 ms` mean), and via an **exact 2-unique-column block reduction** we independently confirm the 2-block structure previously identified by **Baek (2026, `arXiv:2608.27296`)** across all **628 MMNL instances** (`0.010–0.035 ms` mean, `max_col_deviation = 0.000`). We improve **39 stored NL best values (19 distinct `(vi0, m, n, seed)` instances, up to +0.1039%)**, trace a **solution-file ordering mismatch across all 971 NL records** and **exact RNG seed-reuse coupling**, and verify generality across **240 NL instances with conventional dissimilarity parameters** ($\gamma \in [0.2, 0.8]$, $v_{i0} > 0$) and **60 full-rank MMNL instances** (heuristic ILS extension).

---

## Verified Benchmark Results

| Benchmark Suite | Instances | Exact / Certified | Upstream Open UB Gaps (rel `>1e-6`) | Improved BKS (`>1e-5`) | Max Gain vs. BKS | Mean Time (C++20) | Max Eval Error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mmnl_unconstrained_RS2` | 70 | **70 / 70** | N/A | 0 | — | 0.035 ms | `2.22e-16` |
| `mmnl_unconstrained_RS4` | 86 | **86 / 86** | N/A | 0 | — | 0.032 ms | `2.22e-16` |
| `mmnl_card_RS2` | 214 | **214 / 214** | N/A | 0 | — | 0.010 ms | `2.22e-16` |
| `mmnl_card_RS4` | 258 | **258 / 258** | N/A | 0 | — | 0.010 ms | `2.22e-16` |
| `nl_unconstrained_01` | 139 | **139 / 139** | 110 → **0** | **11** (9 `>1e-4`) | **+0.1039%** | 1.36 ms | `5.33e-15` |
| `nl_unconstrained_34` | 143 | **143 / 143** | 65 → **0** | **2** (1 `>1e-4`) | **+0.0025%** | 1.22 ms | `5.33e-15` |
| `nl_card_01` | 345 | **345 / 345** | 266 → **0** | **23** (19 `>1e-4`) | **+0.1039%** | 3.50 ms | `5.33e-15` |
| `nl_card_34` | 344 | **344 / 344** | 148 → **0** | **3** (2 `>1e-4`) | **+0.0037%** | 3.87 ms | `5.33e-15` |
| **Official Total** | **1,599** | **1,599 / 1,599** | **589 → 0** *(abs: 611 → 0)* | **39** *(19 distinct; 31 `>1e-4` / 16 distinct)* | **+0.1039%** | **0.010–3.87 ms** | **`<= 5.33e-15`** |
| RUM-Compatible NL ($\gamma \in [0.2, 0.8]$) | 240 | **240 / 240** | — | 96 beat nest-RO | +38.62% vs. nest-RO | 1.65 ms | `3.55e-15` |
| Full-Rank MMNL *(ILS heuristic)* | 60 | 30/30 exact on 2-block | — | 10/15 beat 1-flip | +19.25% vs. RO | 0.45–103.1 ms | `1.33e-15` |

**Certification & tolerance notes:**
- **MMNL (`628 / 628`)** uses the exact 2-unique-column block reduction (independently confirming Baek, 2026, `arXiv:2608.27296`) with bit-exact `max_col_deviation == 0.0` (no numerical upper-bound gap reported).
- **NL (`971 / 971`)** is certified via Dinkelbach + 2D upper-hull B&B to **IEEE-754 double-precision optimality** with condition-number-scaled margins and padded leaf returns (`max rel gap = 2.008e-08%`, `mean = 3.706e-09%`). Outward-rounded interval arithmetic certification is left as future work.
- Upstream JSON revenues are rounded to ~6 decimal places; `max(exact_rev - stored_upstream_ub) = 4.988e-07`, so comparisons against stored `best_rev` and `upper_bound` use tolerance `1e-6` (and `1e-5` when counting improved BKS entries).
- All 39 improved NL entries come from **19 distinct `(vi0, m, n, seed)` instances** (since unconstrained, `cap=0.3`, and `cap=0.5` often share the same optimal assortment).
- Revenue evaluations are independently verified using upstream's unmodified `models/mmnl_functions.py` and `models/nl_functions.py`. We also independently cross-checked **116 small NL instances** (`n=25, cap=3`) against **exhaustive per-nest enumeration of all 2,626 feasible subsets** ($\sum_{r=0}^3 \binom{25}{r} = 2,626$): **0 mismatches**.

---

## Top 10 Improved Stored Best Values (Nested Logit)

![Top 10 Distinct Improved Best-Known Solutions on INFORMS NL Benchmark](docs/figures/fig1_improved_bks.svg)

Full table: [`results/nl_improved_bks.csv`](results/nl_improved_bks.csv) · 8-dataset summary: [`results/benchmark_summary.csv`](results/benchmark_summary.csv)

*Note: On the official NL benchmark, upstream did not run an exact NL solver—it selected instances where tested heuristics left gaps to Kunnumkal (2023) upper bounds. Most of the 589 previously open relative gaps reflected loose upper bounds on already-optimal assortments; on the 19 distinct suboptimal instances, our exact solver closes up to **91.22%** of the open UB gap.*

| Rank | Dataset | Group | Seed | Old BKS (`best_rev`) | **Certified Opt** | Gain (%) | Upstream UB | UB Gap Closed | Cert Gap (`UB - Opt`) |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `nl_unconstrained_01` | `25_20` | 58 | 7.655843 | **7.66379788** | **+0.1039%** | 7.664564 | **91.22%** | `2.417e-10` |
| 2 | `nl_card_01` | `25_20_0.3` | 58 | 7.655843 | **7.66379788** | **+0.1039%** | 7.664564 | **91.22%** | `2.417e-10` |
| 3 | `nl_card_01` | `25_20_0.5` | 58 | 7.656868 | **7.66379788** | **+0.0905%** | 7.664564 | **90.05%** | `2.417e-10` |
| 4 | `nl_card_01` | `25_10_0.1` | 72 | 6.937808 | **6.94132366** | **+0.0507%** | 6.947507 | 36.25% | `1.476e-10` |
| 5 | `nl_card_01` | `25_20_0.1` | 97 | 7.150344 | **7.15378435** | **+0.0481%** | 7.154880 | **75.85%** | `1.550e-10` |
| 6 | `nl_card_01` | `25_20_0.1` | 90 | 7.152100 | **7.15461100** | **+0.0351%** | 7.161152 | 27.74% | `1.603e-10` |
| 7 | `nl_card_01` | `50_5_0.3` | 80 | 8.407068 | **8.40902045** | **+0.0232%** | 8.410282 | 60.75% | `3.928e-10` |
| 8 | `nl_card_01` | `25_5_0.3` | 61 | 6.713945 | **6.71544338** | **+0.0223%** | 6.716095 | 69.69% | `3.237e-10` |
| 9 | `nl_unconstrained_01` | `50_10` | 52 | 7.741846 | **7.74323915** | **+0.0180%** | 7.745119 | 42.56% | `3.450e-10` |
| 10 | `nl_card_01` | `50_10_0.3` | 52 | 7.741846 | **7.74323915** | **+0.0180%** | 7.745119 | 42.56% | `3.450e-10` |

---

## Marketing & Strategy Insight: Revenue-Ordered Merchandising Under NP-Hard NL Regimes

![Strategic Insight: Revenue-Ordered vs Optimal Traffic-Driver Assortment](docs/figures/fig3_marketing_strategy_case.svg)

Classical polynomial-time revenue-ordering theorems for Nested Logit require *both* $\gamma_i \in (0, 1]$ and full capture within nests ($v_{i0} = 0$) with no cardinality limits (Davis, Gallego & Topaloglu, *Operations Research* 2014). Relaxing **either** condition makes the problem NP-hard—and in practice, **optimal nest-level Revenue-Ordered (RO)** (choosing the optimal prefix length $k_i \in \{0, \dots, c_i\}$ independently per nest via Dinkelbach) leaves substantial revenue on the table:

- **Official INFORMS NL benchmark** ($\gamma_i \in [2, 3]$, $v_{i0} > 0$): **360 / 971 (37.1%)** optimal solutions are strictly non-revenue-ordered (nest-level RO loses up to **16.48%** on `nl_card_01` and **27.14%** on `nl_card_34`).
- **RUM-compatible NL suite** ($\gamma_i \in [0.2, 0.8]$, $v_{i0} > 0$, 240 instances): **96 / 240 (40.0%)** optimal solutions are strictly non-revenue-ordered; under tight shelf space (`cap_rate = 0.1`, `vi0 ~ U(3,4)`), nest-level RO loses **22.51% on average** and up to **38.62%**.
- **Managerial takeaway:** When shelf space binds or within-nest outside options exist, dropping a low-utility, high-price SKU to stock a slightly cheaper, higher-utility SKU lifts total category conversion enough to increase overall portfolio revenue.

---

## Solve Speed & Certification Summary

![Exact Solve Speed Across All 1,599 Benchmark Instances](docs/figures/fig2_gap_and_speed.svg)

- **MMNL (`cpp/solve_mmnl_exact.cpp`):** Exact 2-unique-column reduction (bit-exact `max_col_deviation == 0.0`, independently confirming Baek 2026) solves all 628 instances in **0.010–0.035 ms mean** (max **0.132 ms**) with no commercial solver.
- **NL (`cpp/solve_nl_exact.cpp`):** Dinkelbach + 2D Upper-Hull B&B with anchored cancellation-free bounds, condition-number-scaled margins, padded leaf returns, strict-weak-ordering tie breaks, fail-closed `NaN`/`inf` guards, portable C++20 `std::countr_zero`, explicit input validation (`n <= 64`, `pv == p * v`, valid `p_order` permutation, `v0, vi0, gamma > 0`, `v >= 0`), and tightened denominator lower bound $v_0 + \sum_i v_{i0}^{\gamma_i}$. Solves all 971 official instances in **1.22–3.87 ms mean** (max **24.66 ms**).

---

## Upstream Benchmark Audit (`wch444/Assortment-Benchmark`, commit `06107bf`)

All findings are reproduced by `python3 scripts/verify_upstream_bugs.py`; full proofs and diagnostics appear in [`docs/BENCHMARK_AUDIT.md`](docs/BENCHMARK_AUDIT.md):

1. **NL `best_ass` Serialization Ordering Mismatch (971 / 971):** JSON stores `v` and `price` sorted ascending by `v`, while `best_ass` is stored in the generator's **original unsorted order**. Evaluating stored `best_ass` directly under `expected_revenue_nl_cpu` produces errors of **`1.7434` to `7.2581`**. Regenerating `G` from the recorded seed and applying `np.take_along_axis(best_ass, np.argsort(G.v, axis=1, kind="stable"), axis=1)` reproduces `stored best_rev` on **971 / 971** instances (`max |diff| = 5.380e-07`, `max |gen_sorted - json| = 0.000`).
2. **NL `gamma` / `vi0` Seed-Reuse Coupling (971 / 971):** Because `nl_data_vi0_uniform01` / `uniform34` re-seed a fresh RNG with the same seed after `_base_NewBounds`, `gamma` and `vi0` are **perfectly coupled**: `max |gamma - (2 + vi0)| = 0.000` on all **484** `01` instances, and `max |gamma - (vi0 - 1)| = 0.000` on all **487** `34` instances. (Using $\gamma \in [2, 3]$ itself appears deliberate as a hard non-RUM regime.)
3. **MMNL 2-Unique-Column Design Limitation (628 / 628 — independent confirmation of Baek, 2026):** As previously identified by **Baek (2026, `arXiv:2608.27296`)**, because `mmnl_data_v0_lognorm` constructs `V = omega_ec @ epsilon` (`n_ec = 2`) without a product-specific base utility term, all 628 MMNL instances contain exactly two distinct utility columns (`max_col_deviation = 0.000e+00`). All 628 stored `max_rev` values are confirmed optimal, though these instances do not exercise general full-rank MMNL complexity.

---

## Supplementary Extensions & Adversarial Testing

- **RUM-Compatible NL (`scripts/benchmark_classical_nl.py`):** 240 instances (`m in {5,10,20}`, `n in {25,50}`, `cap_rate in {0.1,0.3,0.5,1.0}`, $\gamma \in [0.2, 0.8]$, `vi0 in {U(0,1), U(3,4)}`, seeds `1..5`). **240 / 240 certified optimal** (`max rel gap = 1.12e-09%`, `max_eval_err = 3.55e-15`, mean `1.646 ms`, max `7.718 ms`, mean `885.8` nodes).
- **Full-Rank MMNL Multi-Start $O(m)$ ILS *(heuristic extension)* (`cpp/solve_mmnl_general.cpp`):** Not an exact solver—provided as a supplementary heuristic for general full-rank utility matrices. Matches the exact 2-block solver on 30/30 sampled upstream instances (`max_gap = 5.80e-14%`) and achieves up to **+19.25% lift vs. RO** (`sparse_hard_n100_m100_cap0.2`, mean `+13.31%`) and beats single-start 1-flip local search on **10/15** tight-capacity sparse instances (up to `+1.08%`).
- **Adversarial Exhaustive & Sanitizer Suite (`scripts/test_adversarial_nl.py`):** **2,027 / 2,027 passed** under both `-O3 -Wall -Wextra -Werror` and `-fsanitize=address,undefined` (`max_opt_err = 2.842e-14`, `max_ub_viol = 0.000e+00`), covering tiny $v_j \sim 10^{-14}$ with huge $p_j$, strict-weak-ordering $10^{-15}$ utility ties, steep chord slopes $|\mu| \sim 10^{10}$, near-zero $A = \mu - \lambda$ with large $u$, boundary cases (`cap=0, cap=n, n=1`), 2,000 random exhaustive nests ($\gamma \in [0.15, 0.95]$ and $[1.1, 3.5]$), clean rejection of `n=65`, and fail-closed `proven=0` on `gamma=500, vi0=5` overflow.

---

## Limitations & Future Work

- **Literature comparison:** We do not yet benchmark head-to-head against Alfandari, Hassanzadeh & Ljubić (*EJOR* 2021) on large-scale instances (`n > 64`).
- **Arithmetic certification:** Certificates are double-precision with condition-number-scaled margins rather than outward-rounded interval arithmetic (`mpmath.iv` / `FE_UPWARD`).
- **Full-rank MMNL baseline:** `solve_mmnl_general.cpp` has not yet been benchmarked against a conic MIP / SOCP upper bound (e.g., Şen et al., 2018) or upstream's first-order/neural methods.

---

## Repository Structure

```text
.
├── .github/workflows/verify.yml        # Automated build (-Werror), ASan/UBSan & verification CI
├── Makefile                            # One-command build, run, verify, extensions, tests, figures
├── cpp/
│   ├── solve_nl_exact.cpp              # Exact Dinkelbach + 2D Upper-Hull B&B (NL, n <= 64)
│   ├── solve_mmnl_exact.cpp            # Exact O(mn + n log n + m·cap^2) 2-block solver (MMNL)
│   └── solve_mmnl_general.cpp          # Supplementary full-rank MMNL Multi-Start O(m) ILS
├── scripts/
│   ├── fetch_upstream.sh               # Clones wch444/Assortment-Benchmark into upstream/
│   ├── audit_benchmark.py              # Initial audit of all 8 upstream hard_data JSONs
│   ├── verify_upstream_bugs.py         # Verifies 971/971 ordering fix & seed-reuse coupling
│   ├── run_all_exact.py                # Parallel runner for all 1,599 official instances
│   ├── verify_all.py                   # Upstream evaluator + 116 per-nest exhaustive checks
│   ├── test_adversarial_nl.py          # 2,027 adversarial & exhaustive tests (+ ASan/UBSan)
│   ├── benchmark_classical_nl.py       # 240-instance RUM-compatible NL (gamma in [0.2, 0.8])
│   ├── benchmark_fullrank_mmnl.py      # 60-instance full-rank MMNL + 30-instance cross-check
│   └── generate_report_assets.py       # Exports CSV tables and vector SVG figures
├── results/
│   ├── nl_improved_bks.csv             # All 39 improved NL entries (19 distinct instances)
│   ├── benchmark_summary.csv           # 8-dataset summary metrics
│   ├── classical_nl_generality.json    # RUM-compatible NL verification summary
│   └── fullrank_mmnl_benchmark.json    # Full-rank MMNL ILS heuristic summary
└── docs/
    ├── BENCHMARK_AUDIT.md              # Proposition 1, Theorem 2 & upstream audit evidence
    └── figures/                        # Vector SVG charts embedded above
```

---

## Reproduce Everything

Requirements: `clang++` or `g++` (C++20), Python 3.9+, `numpy`. No commercial solver required.

```bash
make fetch   # Clones wch444/Assortment-Benchmark into ./upstream
make all     # Builds all 3 binaries (-O3 -Wall -Wextra -Werror), runs all 1,599 official
             # instances, independent verification, upstream root-cause audit, extensions,
             # SVG/CSV generation, and 2,027 adversarial tests (Release + ASan/UBSan)
```

---

## References

- **Guo, Q., Lagzi, S., Wang, C., Chen, N., Gallego, G., Kunnumkal, S., Wang, Y., & Yu, L. (2025).** *Solving Assortment Optimization with First-Order Methods and Neural Networks: A Computational Framework and Public Benchmark.* SSRN 5671592.
- **Baek, J. (2026).** *LLMs Can Design Near-Optimal OR Algorithms.* arXiv:2608.27296.
- **Alfandari, L., Hassanzadeh, A., & Ljubić, I. (2021).** *An exact method for assortment optimization under the nested-logit model.* European Journal of Operational Research, 291(3), 830–845.
- **Davis, J. M., Gallego, G., & Topaloglu, H. (2014).** *Assortment optimization under variants of the nested logit model.* Operations Research, 62(2), 250–273.
- **Kunnumkal, S. (2023).** *New bounds for cardinality-constrained assortment optimization under the nested logit model.* Operations Research, 71(4), 1112–1119.
- **Şen, A., Atamtürk, A., & Kaminsky, P. (2018).** *A conic integer optimization approach to the constrained assortment problem under the mixed multinomial logit model.* Operations Research, 66(4), 994–1003.
