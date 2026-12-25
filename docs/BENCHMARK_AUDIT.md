# Mathematical Formulations & Upstream Benchmark Audit

This document states the exact propositions, hypotheses, and numerical-certification details behind our C++20 solvers, alongside reproducible root-cause evidence for three structural/serialization findings on [`wch444/Assortment-Benchmark`](https://github.com/wch444/Assortment-Benchmark) (commit `06107bf`, Guo et al. 2025, SSRN 5671592).

---

## 1. Proposition 1 — 2-Unique-Column (2-Block) Utility Collapse for MMNL

> **Prior discovery:** This two-unique-column structure across the 628 official MMNL instances in `wch444/Assortment-Benchmark` was previously identified and exploited by **Baek (2026, `arXiv:2608.27296`, *LLMs Can Design Near-Optimal OR Algorithms*)**. Our C++20 implementation and bit-exact verification below serve as an **independent confirmation** of that result.

Under the Mixed Multinomial Logit (MMNL) model, the expected revenue of an assortment $S \subseteq \{1,\dots,n\}$ is:

$$R_{\mathrm{MMNL}}(S) = \sum_{i=1}^{m} \omega_i \frac{\sum_{j \in S} u_{ij} p_j}{v_{i0} + \sum_{j \in S} u_{ij}}.$$

**Hypotheses.** Assume $\omega_i \ge 0$, $v_{i0} > 0$, $u_{ij} \ge 0$, finite prices $p_j$, and a partition $B_0 \sqcup B_1 = \{1,\dots,n\}$ such that $u_{ij} = a_i$ for all $j \in B_0$ and $u_{ij} = b_i$ for all $j \in B_1$. (Note: this is a stronger condition than general matrix rank 2; it is induced by a binary block-indicator matrix $\epsilon \in \{0,1\}^{2 \times n}$ with no product-specific base utility.)

**Statement.** For any fixed counts $k_0 = |S \cap B_0|$ and $k_1 = |S \cap B_1|$ with $k_0 + k_1 \le \text{cap}$, every segment denominator $D_i(k_0, k_1) = v_{i0} + k_0 a_i + k_1 b_i > 0$ depends only on $(k_0, k_1)$, and

$$R_{\mathrm{MMNL}}(S) = \underbrace{\left(\sum_{i=1}^m \frac{\omega_i a_i}{D_i(k_0, k_1)}\right)}_{\ge 0} \sum_{j \in S \cap B_0} p_j + \underbrace{\left(\sum_{i=1}^m \frac{\omega_i b_i}{D_i(k_0, k_1)}\right)}_{\ge 0} \sum_{j \in S \cap B_1} p_j.$$

Hence the optimal assortment for fixed $(k_0, k_1)$ selects the $k_0$ highest-priced items in $B_0$ and the $k_1$ highest-priced items in $B_1$. Enumerating all feasible $(k_0, k_1)$ solves the problem exactly in

$$O\big(mn + n \log n + m \cdot \min(\text{cap}, n)^2\big)$$

time (or $O(mn + n \log n + m \cdot n_0 n_1)$ when unconstrained).

On all **628 official MMNL instances**, `scripts/verify_upstream_bugs.py` verifies `max_col_deviation = 0.000e+00`, and `cpp/solve_mmnl_exact.cpp` (enforcing bit-exact `max_col_deviation == 0.0`) independently confirms all 628 stored `max_rev` values as already optimal (`max_eval_err = 2.220e-16`, `0.010–0.035 ms` mean).

---

## 2. Theorem 2 — Dinkelbach + 2D Upper-Hull Branch-and-Bound for Nested Logit

Consider the cardinality-constrained Nested Logit (NL) assortment problem:

$$\max_{x_i \in \{0,1\}^n,\ \sum_j x_{ij} \le c} \quad R_{\mathrm{NL}}(x) = \frac{\sum_{i=1}^{m} V_i(x_i)^{\gamma_i - 1} Y_i(x_i)}{v_0 + \sum_{i=1}^{m} V_i(x_i)^{\gamma_i}},$$

where $X_i(x_i) = \sum_{j=1}^n v_{ij} x_{ij}$, $Y_i(x_i) = \sum_{j=1}^n p_{ij} v_{ij} x_{ij}$, and $V_i(x_i) = v_{i0} + X_i(x_i)$.

**Hypotheses.** $v_0 > 0$, $v_{i0} > 0$, $\gamma_i > 0$, $v_{ij} \ge 0$, finite inputs, and $0 \le c \le n \le 64$ (enforced at entry in `cpp/solve_nl_exact.cpp`).

### Prior Literature Context
Relaxing either $\gamma_i \le 1$ or full nest capture ($v_{i0} = 0$) makes NL assortment optimization NP-hard (Davis, Gallego & Topaloglu, *Operations Research* 2014). Exact fractional-programming Branch-and-Bound algorithms for general NL have been studied previously, notably by **Alfandari, Hassanzadeh & Ljubić (*EJOR* 2021)**. Our solver uses a 2D upper-hull supporting-line relaxation inside Dinkelbach decomposition with a closed-form 1D stationary-point bound that applies uniformly to any $\gamma_i > 0$. We do not claim priority as the first exact NL algorithm; a head-to-head benchmark against Alfandari et al. (2021) at $n > 64$ is noted as future work.

### Dinkelbach Decomposition & Supporting-Line Bound
1. **Separability:** Since $v_0 + \sum_i V_i^{\gamma_i} > 0$, $R_{\mathrm{NL}}(x) \ge \lambda \iff \sum_{i=1}^m g_i(x_i; \lambda) - v_0 \lambda \ge 0$, where $g_i(X, Y; \lambda) = (v_{i0} + X)^{\gamma_i - 1}(Y - \lambda(v_{i0} + X))$.
2. **2D Upper-Hull Relaxation:** At any B&B node of nest $i$ with fixed-1 sum $(X_1, Y_1)$, free set $F$, and remaining capacity $r$, let $\mathcal{Q} = \mathrm{conv}\{(X(x), Y(x)) : x_F \in \{0,1\}^{|F|}, \sum_{j \in F} x_j \le r\}$. Because $v_{ij} \ge 0$, $X \in [X_a, X_b]$ spans from the empty free selection ($P_L$) to the max-$X$ selection ($P_R$). Because $\partial g_i / \partial Y = (v_{i0} + X)^{\gamma_i - 1} > 0$, maximizing $Y - \mu X$ over $\{x_F \in [0,1]^{|F|}, \sum x_j \le r\}$ yields an exact integer vertex $P_m = (X_m, Y_m)$ (cardinality polytope integrality) and a globally valid supporting line $Y(x) \le Y_m + \mu(X - X_m)$ over **all** of $\mathcal{Q}$.
   - **Soundness under incomplete hull search:** Every line generated is a valid global upper bound on its subinterval regardless of whether the recursive hull traversal reaches depth 24.
   - **Degenerate-interval fallback:** When $P_b.X - P_a.X \le 10^{-13}$ (or $\mu$ is non-finite), `solve_nl_exact.cpp` solves $\mu = 0$ (maximizing $Y$ globally over the node) rather than evaluating endpoints only.
3. **Closed-form 1D Maximum:** Writing $u = v_{i0} + X \in [u_a, u_b]$ gives $h(u) = A u^{\gamma_i} + B u^{\gamma_i - 1}$ with $A = \mu - \lambda$ and $B = Y_m - \mu X_m - \mu v_{i0}$. Its derivative $h'(u) = u^{\gamma_i - 2}(A \gamma_i u + B(\gamma_i - 1))$ has at most one positive root $u^* = -\frac{B(\gamma_i - 1)}{A \gamma_i}$ for any $\gamma_i > 0$ (checked for all $A \ne 0$ with finite $u^* \in (u_a, u_b)$). To prevent catastrophic cancellation under steep slopes $|\mu|$, $h(u)$ is evaluated in anchored form:
   $$h(u) = u^{\gamma_i - 1}\big(Y_m + \mu(X - X_m) - \lambda u\big),$$
   and padded by a condition-number-scaled margin proportional to $n \cdot \epsilon_{\mathrm{mach}} \cdot \max(u_a^{\gamma_i - 1}, u_b^{\gamma_i - 1}) \cdot (|Y_m| + |\mu|(|X_b - X_m| + |X_a - X_m| + |X_m| + v_{i0}) + |\lambda| u_b)$.
4. **Tightened Global Optimality Certificate:** Since $v_{ij} \ge 0 \implies V_i(S_i) \ge v_{i0}$, the denominator satisfies $D(S) \ge D_{\mathrm{lb}} := v_0 + \sum_{i=1}^m v_{i0}^{\gamma_i}$. Thus, given feasible revenue $R^* = \lambda$ and residual $\varepsilon = (\sum_i UB_i(\lambda) - v_0 \lambda) + \varepsilon_{\mathrm{pad}}$,
   $$R_{\mathrm{OPT}} \le \lambda + \frac{\max(0, \varepsilon)}{v_0 + \sum_{i=1}^m v_{i0}^{\gamma_i}}.$$

**Precision qualification:** All certificates are **IEEE-754 double-precision certifications** (`mean rel gap = 3.706e-09%`, `max = 2.008e-08%` across all 971 official NL instances). While hardened with anchored arithmetic, condition-number margins, padded leaf returns, fail-closed non-finite handling, and 2,027 adversarial exhaustive tests (Release + ASan/UBSan), formal outward-rounded interval arithmetic certification is a separate future step.

---

## 3. Verified Root Causes of Upstream Findings (`scripts/verify_upstream_bugs.py`)

### Finding 1: NL `best_ass` Serialization Ordering Mismatch (971 / 971)
- Evaluating the raw stored `best_ass` bitmaps directly with upstream's `models/nl_functions.py:expected_revenue_nl_cpu` yields revenue discrepancies in **`[1.7434, 7.2581]`** across all 971 NL instances.
- **Confirmed root cause:** The JSON files store `v` and `price` sorted ascending by `v`, while `best_ass` is stored in the **generator's original unsorted column order**.
- Regenerating each instance from its stored seed (`G = nl_data_vi0_uniform01(m, n, [2, 3], seed=seed)` or `uniform34`) and applying:
  ```python
  order = np.argsort(G.v, axis=1, kind="stable")
  v_sorted = np.take_along_axis(G.v, order, axis=1)      # max |diff| vs JSON = 0.000
  p_sorted = np.take_along_axis(G.price, order, axis=1)  # max |diff| vs JSON = 0.000
  fixed_ass = np.take_along_axis(raw_best_ass, order, axis=1)
  ```
  recovers stored `best_rev` on **971 / 971** instances (`max |fixed_rev - best_rev| = 5.380e-07`, consistent with 6-decimal JSON rounding).

### Finding 2: NL `gamma` / `vi0` Seed-Reuse Coupling (971 / 971)
- In `generator/nl_data_generator.py`, `nl_data_vi0_uniform01` and `nl_data_vi0_uniform34` call `_base_NewBounds(..., seed)` (which draws `gamma ~ U(2, 3)` from a fresh `default_rng(seed)`), then create a **second** `default_rng(seed)` to draw `vi0` from `U(0, 1)` or `U(3, 4)`.
- Result across all 971 official instances:
  - `nl_*_01` (`N = 484`): `max |gamma - (2 + vi0)| = 0.000e+00`
  - `nl_*_34` (`N = 487`): `max |gamma - (vi0 - 1)| = 0.000e+00`
- Using $\gamma \in [2, 3]$ itself appears deliberate as a hard non-RUM regime; the **perfect deterministic coupling** between $\gamma$ and $v_{i0}$ is the unintended generator artifact worth flagging.

### Finding 3: MMNL 2-Unique-Column Structure (628 / 628 — independent confirmation of Baek, 2026)
- As previously identified by **Baek (2026, `arXiv:2608.27296`)**, `generator/mmnl_data_generator.py:mmnl_data_v0_lognorm` sets `n_ec = 2` and computes `V = omega_ec @ epsilon` without a product-specific base utility term $\beta_j$.
- This is a **benchmark design limitation** (not a wrong `max_rev` bug): all 628 stored `max_rev` values are independently confirmed already optimal (`max_col_deviation = 0.000e+00`).

### Exact Gap & Rounding Accounting
- Open upstream Kunnumkal (2023) UB gaps on NL (`N = 971`):
  - **Relative** `(ub - best_rev) / ub > 1e-6`: **589 / 971**
  - **Absolute** `(ub - best_rev) > 1e-6`: **611 / 971**
- Stored rounding overshoot: `max(exact_rev - stored_upstream_ub) = 4.988e-07` (consistent with 6-decimal rounding in the upstream JSON files).
- Improved BKS counts: **39 entries (19 distinct `(vi0, m, n, seed)` instances)** with gain `> 1e-5`; **31 entries (16 distinct)** with gain `> 1e-4`.

---

## 4. Independent & Adversarial Verification Summary

1. **Upstream evaluator verification (`scripts/verify_all.py`):**
   - MMNL (628): `max_eval_err = 2.220e-16`, `non_binary = 0`, `infeasible = 0`, `worse_than_up = 0`.
   - NL (971): `max_eval_err = 5.329e-15`, `non_binary = 0`, `infeasible = 0`, `worse_than_up = 0`, `above_up_ub = 0` (tol `1e-5`).
   - Exact Dinkelbach with exhaustive per-nest subset enumeration (2,626 subsets/nest) on all **116** `n=25, cap=3` NL instances: **0 mismatches**.
2. **Adversarial & sanitizer suite (`scripts/test_adversarial_nl.py`, both Release `-O3 -Werror` and `-fsanitize=address,undefined`):**
   - **2,027 / 2,027 passed** (`max_opt_err = 2.842e-14`, `max_ub_viol = 0.000e+00`), including tiny `v_j ~ 1e-14` with large `p_j`, `0.8e-15` utility-tie strict-weak-ordering stress tests, steep hull slopes `|mu| ~ 1e10`, near-zero `A = mu - lam` with large `u` and `gamma = 3`, boundary cases (`cap=0, cap=n, n=1`), 2,000 random exhaustive nests across $\gamma \in [0.15, 0.95]$ and $[1.1, 3.5]$, explicit `n=65` rejection (`exit=2`), and fail-closed `proven=0` on `gamma=500, vi0=5` overflow.
