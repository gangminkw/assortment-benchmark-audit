// Exact Dinkelbach + 2D Upper-Hull Branch-and-Bound solver for Nested Logit
// assortment optimization with per-nest cardinality constraints (n <= 64).
//
// Objective:
//   R(x) = sum_i V_i^{gamma_i - 1} (sum_j p_ij v_ij x_ij) / (v0 + sum_i V_i^{gamma_i})
//   where V_i = vi0_i + sum_j v_ij x_ij, x_ij in {0,1}, sum_j x_ij <= cap.
//
// Hypotheses enforced at entry:
//   0 <= n <= 64, 0 <= cap <= n, v0 > 0, vi0_i > 0, gamma_i > 0, v_ij >= 0,
//   all inputs finite (IEEE-754 double-precision certification).
//
// Compile:
//   clang++ -O3 -Wall -Wextra -Werror -std=c++20 -march=native -o solve_nl_exact solve_nl_exact.cpp

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

struct NestData {
    int n = 0;
    int cap = 0;
    double vi0 = 0.0;
    double gamma = 1.0;
    std::vector<double> v;
    std::vector<double> p;
    std::vector<double> pv;
    // Order by descending price (for warm-start RO heuristic)
    std::vector<int> p_order;
};

struct Pt {
    double x;
    double y;
    uint64_t mask;
};

class NestSolver {
public:
    const NestData& nd;
    double lam = 0.0;
    double best_val = -std::numeric_limits<double>::infinity();
    uint64_t best_mask = 0;
    uint64_t nodes = 0;
    uint64_t max_nodes = 1000000;
    bool hit_limit = false;
    double rel_tol = 1e-11;
    std::vector<std::pair<double, int>> scratch;

    // Best active facet encountered in the current node's hull traversal
    double node_best_ub = -std::numeric_limits<double>::infinity();
    uint64_t node_facet_mask_a = 0;
    uint64_t node_facet_mask_b = 0;
    double node_facet_mu = 0.0;

    // Active free items at current node (populated only inside a single node's hull check)
    std::vector<int> free_buf;

    explicit NestSolver(const NestData& d) : nd(d) {
        if (d.n < 0 || d.n > 64) {
            throw std::invalid_argument("Unsupported item count n (must satisfy 0 <= n <= 64)");
        }
        if (d.cap < 0 || d.cap > d.n) {
            throw std::invalid_argument("Invalid capacity cap (must satisfy 0 <= cap <= n)");
        }
        if (!std::isfinite(d.vi0) || !(d.vi0 > 0.0)) {
            throw std::invalid_argument("vi0 must be finite and strictly positive");
        }
        if (!std::isfinite(d.gamma) || !(d.gamma > 0.0)) {
            throw std::invalid_argument("gamma must be finite and strictly positive");
        }
        const std::size_t N = static_cast<std::size_t>(d.n);
        if (d.v.size() != N || d.p.size() != N || d.pv.size() != N || d.p_order.size() != N) {
            throw std::invalid_argument("v, p, pv, and p_order sizes must equal n");
        }
        uint64_t seen = 0;
        for (int j = 0; j < d.n; ++j) {
            if (!std::isfinite(d.v[j]) || d.v[j] < 0.0) {
                throw std::invalid_argument("v_ij must be finite and nonnegative");
            }
            if (!std::isfinite(d.p[j]) || !std::isfinite(d.pv[j])) {
                throw std::invalid_argument("p_ij and p_ij*v_ij must be finite");
            }
            if (d.pv[j] != d.p[j] * d.v[j]) {
                throw std::invalid_argument("pv[j] must equal p[j] * v[j]");
            }
            int idx = d.p_order[j];
            if (idx < 0 || idx >= d.n || ((seen >> idx) & uint64_t(1))) {
                throw std::invalid_argument("p_order must be a valid permutation of 0..n-1");
            }
            seen |= (uint64_t(1) << idx);
        }
        scratch.reserve(d.n);
        free_buf.reserve(d.n);
    }

    inline double eval_g(double x, double y) const {
        double u = nd.vi0 + x;
        return std::pow(u, nd.gamma - 1.0) * (y - lam * u);
    }

    // Cancellation-free evaluation of supporting-line upper bound function around (xm, ym):
    //   h(u) = u^{gamma - 1} * (ym + mu * (x - xm) - lam * u),  where x = u - vi0.
    inline double eval_h_anchored(double u, double xm, double ym, double mu) const {
        double x = u - nd.vi0;
        double lin = ym + mu * (x - xm) - lam * u;
        return std::pow(u, nd.gamma - 1.0) * lin;
    }

    // Computes a sound upper bound on max_{x in [xa, xb]} g(x, y; lam) given a global
    // supporting line passing through integer vertex (xm, ym) with slope mu:
    //   Y(x) <= ym + mu * (x - xm).
    // Fails closed by returning +infinity if any intermediate or margin is non-finite.
    inline double line_max_ub(double xa, double xb, double xm, double ym, double mu) const {
        const double inf = std::numeric_limits<double>::infinity();
        double ua = nd.vi0 + xa;
        double ub = nd.vi0 + xb;
        if (!std::isfinite(ua) || !std::isfinite(ub) || ua <= 0.0) return inf;
        if (ub < ua) ub = ua;

        double mx = eval_h_anchored(ua, xm, ym, mu);
        if (!std::isfinite(mx)) return inf;
        if (ub > ua) {
            double hb = eval_h_anchored(ub, xm, ym, mu);
            if (!std::isfinite(hb)) return inf;
            if (hb > mx) mx = hb;

            // Derivative of h(u) = A * u^gamma + B * u^{gamma-1} vanishes at u* = -B(gamma-1)/(A*gamma)
            // for ANY A != 0 (no |A| > 1e-15 cutoff).
            double A = mu - lam;
            if (A != 0.0) {
                double B = ym - mu * (xm + nd.vi0);
                double ustar = -(B * (nd.gamma - 1.0)) / (A * nd.gamma);
                if (std::isfinite(ustar) && ustar > ua && ustar < ub) {
                    double hs = eval_h_anchored(ustar, xm, ym, mu);
                    if (!std::isfinite(hs)) return inf;
                    if (hs > mx) mx = hs;
                }
            }
        }

        // Condition-number-scaled margin accounting for uncancelled term magnitudes,
        // avoiding underestimation under steep slopes |mu| or near-zero g_i at optimality.
        double pa_pow = std::pow(ua, nd.gamma - 1.0);
        double pb_pow = std::pow(ub, nd.gamma - 1.0);
        if (!std::isfinite(pa_pow) || !std::isfinite(pb_pow)) return inf;
        double u_pow_max = std::max(pa_pow, pb_pow);
        double term_scale = std::fabs(ym)
                          + std::fabs(mu) * (std::fabs(xb - xm) + std::fabs(xa - xm) + std::fabs(xm) + nd.vi0)
                          + std::fabs(lam) * ub;
        double eps = std::numeric_limits<double>::epsilon();
        double margin = 64.0 * std::max(1, nd.n) * eps * u_pow_max * std::max(1.0, term_scale)
                      + 1e-11 * std::max(1.0, std::fabs(mx));
        double out = mx + margin;
        if (!std::isfinite(margin) || !std::isfinite(out)) return inf;
        return out;
    }

    inline void update_incumbent(double x, double y, uint64_t mask) {
        double g = eval_g(x, y);
        if (g > best_val) {
            best_val = g;
            best_mask = mask;
        }
    }

    // Exact integer solution to max_{x_F in {0,1}^|F|, sum <= rem} sum_j (p_j - mu) * v_j * x_j
    Pt solve_linear(double base_x, double base_y, uint64_t base_mask,
                    int f_start, int f_end, int rem, double mu) {
        if (rem <= 0 || f_start >= f_end) {
            return {base_x, base_y, base_mask};
        }
        scratch.clear();
        for (int idx = f_start; idx < f_end; ++idx) {
            int j = free_buf[idx];
            double w = nd.pv[j] - mu * nd.v[j];
            if (w > 0.0) {
                scratch.emplace_back(w, j);
            }
        }
        int take = static_cast<int>(scratch.size());
        if (take > rem) {
            std::nth_element(scratch.begin(), scratch.begin() + rem, scratch.end(),
                             [](const auto& a, const auto& b) {
                                 if (a.first != b.first) return a.first > b.first;
                                 return a.second < b.second;
                             });
            take = rem;
        }
        double x = base_x, y = base_y;
        uint64_t m = base_mask;
        for (int k = 0; k < take; ++k) {
            int j = scratch[k].second;
            x += nd.v[j];
            y += nd.pv[j];
            m |= (uint64_t(1) << j);
        }
        return {x, y, m};
    }

    // Right endpoint: exact max X, strict-weak-ordering tie-break by max pv then index.
    Pt solve_right_endpoint(double base_x, double base_y, uint64_t base_mask,
                            int f_start, int f_end, int rem) {
        if (rem <= 0 || f_start >= f_end) {
            return {base_x, base_y, base_mask};
        }
        scratch.clear();
        for (int idx = f_start; idx < f_end; ++idx) {
            int j = free_buf[idx];
            if (nd.v[j] > 0.0) {
                scratch.emplace_back(nd.v[j], j);
            }
        }
        int take = static_cast<int>(scratch.size());
        if (take > rem) {
            std::nth_element(scratch.begin(), scratch.begin() + rem, scratch.end(),
                             [&](const auto& a, const auto& b) {
                                 if (a.first != b.first) return a.first > b.first;
                                 if (nd.pv[a.second] != nd.pv[b.second]) return nd.pv[a.second] > nd.pv[b.second];
                                 return a.second < b.second;
                             });
            take = rem;
        }
        double x = base_x, y = base_y;
        uint64_t m = base_mask;
        for (int k = 0; k < take; ++k) {
            int j = scratch[k].second;
            x += nd.v[j];
            y += nd.pv[j];
            m |= (uint64_t(1) << j);
        }
        return {x, y, m};
    }

    double bound_segment(const Pt& pa, const Pt& pb,
                         double base_x, double base_y, uint64_t base_mask,
                         int f_start, int f_end, int rem, int depth) {
        double dx = pb.x - pa.x;
        // Sound fallback for degenerate/tiny X intervals: maximize Y directly (mu = 0)
        // so Y(x) <= py.y holds globally across [pa.x, pb.x].
        if (dx <= 1e-13) {
            Pt py = solve_linear(base_x, base_y, base_mask, f_start, f_end, rem, 0.0);
            update_incumbent(py.x, py.y, py.mask);
            double ub_seg = line_max_ub(pa.x, pb.x, py.x, py.y, 0.0);
            if (ub_seg > node_best_ub) {
                node_best_ub = ub_seg;
                node_facet_mask_a = pa.mask;
                node_facet_mask_b = py.mask;
                node_facet_mu = 0.0;
            }
            return ub_seg;
        }

        double mu = (pb.y - pa.y) / dx;
        if (!std::isfinite(mu)) {
            Pt py = solve_linear(base_x, base_y, base_mask, f_start, f_end, rem, 0.0);
            update_incumbent(py.x, py.y, py.mask);
            double ub_seg = line_max_ub(pa.x, pb.x, py.x, py.y, 0.0);
            if (ub_seg > node_best_ub) {
                node_best_ub = ub_seg;
                node_facet_mask_a = pa.mask;
                node_facet_mask_b = py.mask;
                node_facet_mu = 0.0;
            }
            return ub_seg;
        }

        Pt pm = solve_linear(base_x, base_y, base_mask, f_start, f_end, rem, mu);
        update_incumbent(pm.x, pm.y, pm.mask);

        // Supporting line Y(x) <= pm.y + mu * (x - pm.x) holds globally over ALL feasible
        // points in this node regardless of whether the hull traversal completes.
        double ub_seg = line_max_ub(pa.x, pb.x, pm.x, pm.y, mu);
        if (ub_seg <= best_val + rel_tol * std::max(1.0, std::fabs(best_val))) {
            return ub_seg;
        }

        // Compare pm's vertical elevation above chord pa->pb in anchored form
        double gap = (pm.y - pa.y) - mu * (pm.x - pa.x);
        double hull_tol = 1e-11 * std::max(1.0, std::max(std::fabs(pm.y), std::fabs(pa.y)));
        if (depth < 24 && gap > hull_tol && pm.x > pa.x + 1e-12 && pm.x < pb.x - 1e-12) {
            double ul = bound_segment(pa, pm, base_x, base_y, base_mask, f_start, f_end, rem, depth + 1);
            double ur = bound_segment(pm, pb, base_x, base_y, base_mask, f_start, f_end, rem, depth + 1);
            return std::max(ul, ur);
        } else {
            if (ub_seg > node_best_ub) {
                node_best_ub = ub_seg;
                node_facet_mask_a = pa.mask;
                node_facet_mask_b = pb.mask;
                node_facet_mu = mu;
            }
            return ub_seg;
        }
    }

    double dfs(double base_x, double base_y, uint64_t base_mask,
               int rem, uint64_t free_mask) {
        if (hit_limit) return std::numeric_limits<double>::infinity();
        ++nodes;
        if (nodes > max_nodes) {
            hit_limit = true;
            return std::numeric_limits<double>::infinity();
        }

        update_incumbent(base_x, base_y, base_mask);
        if (rem == 0 || free_mask == 0) {
            return line_max_ub(base_x, base_x, base_x, base_y, 0.0);
        }

        int local_free[64];
        int f_cnt = 0;
        uint64_t fm = free_mask;
        while (fm) {
            int j = std::countr_zero(fm);
            local_free[f_cnt++] = j;
            fm &= fm - 1;
        }
        free_buf.assign(local_free, local_free + f_cnt);

        Pt pl = {base_x, base_y, base_mask};
        Pt pr = solve_right_endpoint(base_x, base_y, base_mask, 0, f_cnt, rem);
        update_incumbent(pr.x, pr.y, pr.mask);

        node_best_ub = -std::numeric_limits<double>::infinity();
        node_facet_mask_a = base_mask;
        node_facet_mask_b = base_mask;
        node_facet_mu = 0.0;

        Pt p_lam = solve_linear(base_x, base_y, base_mask, 0, f_cnt, rem, lam);
        update_incumbent(p_lam.x, p_lam.y, p_lam.mask);

        double ub = bound_segment(pl, pr, base_x, base_y, base_mask, 0, f_cnt, rem, 0);
        uint64_t fa = node_facet_mask_a;
        uint64_t fb = node_facet_mask_b;
        double fmu = node_facet_mu;

        double tol_here = rel_tol * std::max(1.0, std::fabs(best_val));
        if (ub <= best_val + tol_here) {
            return ub;
        }

        uint64_t diff = (fa ^ fb) & free_mask;
        int branch_j = -1;
        double best_score = -1.0;
        uint64_t cand = diff ? diff : free_mask;
        while (cand) {
            int j = std::countr_zero(cand);
            double sc = nd.v[j] * (1.0 + std::fabs(nd.p[j] - fmu));
            if (sc > best_score) {
                best_score = sc;
                branch_j = j;
            }
            cand &= cand - 1;
        }
        if (branch_j < 0) {
            return ub;
        }

        uint64_t bit = uint64_t(1) << branch_j;
        uint64_t next_free = free_mask & ~bit;
        bool one_first = (nd.p[branch_j] >= fmu);
        double ub1, ub0;
        if (one_first) {
            ub1 = dfs(base_x + nd.v[branch_j], base_y + nd.pv[branch_j],
                      base_mask | bit, rem - 1, next_free);
            ub0 = dfs(base_x, base_y, base_mask, rem, next_free);
        } else {
            ub0 = dfs(base_x, base_y, base_mask, rem, next_free);
            ub1 = dfs(base_x + nd.v[branch_j], base_y + nd.pv[branch_j],
                      base_mask | bit, rem - 1, next_free);
        }
        return std::min(ub, std::max(ub0, ub1));
    }

    struct Result {
        double best_val;
        double ub;
        uint64_t mask;
        bool proven;
        uint64_t nodes;
    };

    Result solve(double lambda_val, double tol_override = 1e-11, uint64_t node_limit = 1000000) {
        if (!std::isfinite(lambda_val)) {
            throw std::invalid_argument("lambda_val must be finite");
        }
        lam = lambda_val;
        rel_tol = tol_override;
        max_nodes = node_limit;
        nodes = 0;
        hit_limit = false;

        best_val = eval_g(0.0, 0.0);
        best_mask = 0;
        double cx = 0.0, cy = 0.0;
        uint64_t cm = 0;
        int kmax = std::min(nd.n, nd.cap);
        for (int k = 0; k < kmax; ++k) {
            int j = nd.p_order[k];
            cx += nd.v[j];
            cy += nd.pv[j];
            cm |= (uint64_t(1) << j);
            update_incumbent(cx, cy, cm);
        }

        uint64_t all_mask = (nd.n == 0) ? uint64_t(0)
                          : (nd.n == 64) ? ~uint64_t(0)
                                         : ((uint64_t(1) << nd.n) - 1);
        free_buf.resize(nd.n);
        for (int j = 0; j < nd.n; ++j) free_buf[j] = j;
        for (double frac : {0.5, 0.75, 0.9, 1.0, 1.05, 1.15, 1.3}) {
            Pt pt = solve_linear(0.0, 0.0, 0, 0, nd.n, nd.cap, lam * frac);
            update_incumbent(pt.x, pt.y, pt.mask);
        }

        double root_ub = dfs(0.0, 0.0, 0, nd.cap, all_mask);
        bool completed = !hit_limit && std::isfinite(best_val) && std::isfinite(root_ub);
        double final_ub = completed ? std::max(best_val, root_ub)
                                    : std::numeric_limits<double>::infinity();
        return {best_val, final_ub, best_mask, completed, nodes};
    }
};

static double eval_nl_full(const std::vector<NestData>& nests,
                           double v0,
                           const std::vector<uint64_t>& masks) {
    double num = 0.0;
    double den = v0;
    for (size_t i = 0; i < nests.size(); ++i) {
        const auto& nd = nests[i];
        double X = 0.0, Y = 0.0;
        uint64_t m = masks[i];
        while (m) {
            int j = std::countr_zero(m);
            X += nd.v[j];
            Y += nd.pv[j];
            m &= m - 1;
        }
        double V = nd.vi0 + X;
        double Vg = std::pow(V, nd.gamma);
        den += Vg;
        num += Vg * (Y / V);
    }
    return num / den;
}

static std::pair<double, std::vector<uint64_t>> warm_start_ro(
    const std::vector<NestData>& nests, double v0) {
    int m = static_cast<int>(nests.size());
    double max_p = 0.0;
    std::vector<std::vector<double>> Vg(m), R(m);
    std::vector<std::vector<uint64_t>> M(m);
    for (int i = 0; i < m; ++i) {
        const auto& nd = nests[i];
        int kmax = std::min(nd.n, nd.cap);
        Vg[i].resize(kmax + 1);
        R[i].resize(kmax + 1);
        M[i].resize(kmax + 1);
        double X = 0.0, Y = 0.0;
        uint64_t mask = 0;
        Vg[i][0] = std::pow(nd.vi0, nd.gamma);
        R[i][0] = 0.0;
        M[i][0] = 0;
        for (int k = 0; k < kmax; ++k) {
            int j = nd.p_order[k];
            if (nd.p[j] > max_p) max_p = nd.p[j];
            X += nd.v[j];
            Y += nd.pv[j];
            mask |= (uint64_t(1) << j);
            double V = nd.vi0 + X;
            Vg[i][k + 1] = std::pow(V, nd.gamma);
            R[i][k + 1] = Y / V;
            M[i][k + 1] = mask;
        }
    }
    double lo = 0.0, hi = max_p;
    std::vector<uint64_t> best_masks(m, 0);
    for (int it = 0; it < 70; ++it) {
        double mid = 0.5 * (lo + hi);
        double sum_g = 0.0;
        std::vector<uint64_t> cur_m(m, 0);
        for (int i = 0; i < m; ++i) {
            double bg = -std::numeric_limits<double>::infinity();
            uint64_t bm = 0;
            for (size_t k = 0; k < Vg[i].size(); ++k) {
                double g = Vg[i][k] * (R[i][k] - mid);
                if (g > bg) {
                    bg = g;
                    bm = M[i][k];
                }
            }
            sum_g += bg;
            cur_m[i] = bm;
        }
        if (sum_g >= v0 * mid) {
            lo = mid;
            best_masks = std::move(cur_m);
        } else {
            hi = mid;
        }
    }
    double rev = eval_nl_full(nests, v0, best_masks);
    return {rev, best_masks};
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int num_instances = 0;
    if (!(std::cin >> num_instances)) return 0;

    std::cout << std::setprecision(16);

    for (int inst = 0; inst < num_instances; ++inst) {
        int m = 0, n = 0, cap = 0;
        double v0 = 0.0;
        if (!(std::cin >> m >> n >> cap >> v0)) {
            std::cerr << "Invalid input header for instance " << inst << "\n";
            return 2;
        }
        if (m <= 0 || n < 0 || n > 64 || cap < 0 || cap > n || !std::isfinite(v0) || !(v0 > 0.0)) {
            std::cerr << "Unsupported or invalid dimensions/v0 for instance " << inst
                      << ": m=" << m << " n=" << n << " cap=" << cap << " v0=" << v0 << "\n";
            return 2;
        }

        std::vector<NestData> nests(m);
        for (int i = 0; i < m; ++i) {
            nests[i].n = n;
            nests[i].cap = cap;
            std::cin >> nests[i].vi0;
        }
        for (int i = 0; i < m; ++i) {
            std::cin >> nests[i].gamma;
        }
        for (int i = 0; i < m; ++i) {
            nests[i].v.resize(n);
            for (int j = 0; j < n; ++j) std::cin >> nests[i].v[j];
        }
        for (int i = 0; i < m; ++i) {
            nests[i].p.resize(n);
            nests[i].pv.resize(n);
            nests[i].p_order.resize(n);
            for (int j = 0; j < n; ++j) {
                std::cin >> nests[i].p[j];
                nests[i].pv[j] = nests[i].p[j] * nests[i].v[j];
                nests[i].p_order[j] = j;
            }
            std::sort(nests[i].p_order.begin(), nests[i].p_order.end(),
                      [&](int a, int b) {
                          if (nests[i].p[a] != nests[i].p[b]) return nests[i].p[a] > nests[i].p[b];
                          return a < b;
                      });
        }

        auto t0 = std::chrono::steady_clock::now();

        std::vector<NestSolver> solvers;
        solvers.reserve(m);
        double denom_lb = v0;
        try {
            for (int i = 0; i < m; ++i) {
                solvers.emplace_back(nests[i]);
                denom_lb += std::pow(nests[i].vi0, nests[i].gamma);
            }
        } catch (const std::exception& ex) {
            std::cerr << "Validation failed for instance " << inst << ": " << ex.what() << "\n";
            return 2;
        }

        auto [ro_rev, best_masks] = warm_start_ro(nests, v0);
        double best_rev = ro_rev;
        double lam = best_rev;
        uint64_t total_nodes = 0;
        uint64_t max_nest_nodes = 0;
        bool all_proven = false;
        int dink_iters = 0;
        double exact_ub = std::numeric_limits<double>::infinity();

        if (std::isfinite(lam) && std::isfinite(denom_lb) && denom_lb > 0.0) {
            for (int it = 0; it < 30; ++it) {
                ++dink_iters;
                double sum_ub = 0.0;
                bool iter_proven = true;
                std::vector<uint64_t> cand_masks(m, 0);

                for (int i = 0; i < m; ++i) {
                    auto res = solvers[i].solve(lam, 1e-11, 2000000);
                    total_nodes += res.nodes;
                    if (res.nodes > max_nest_nodes) max_nest_nodes = res.nodes;
                    if (res.proven && std::isfinite(res.ub)) {
                        sum_ub += res.ub;
                    } else {
                        iter_proven = false;
                        sum_ub = std::numeric_limits<double>::infinity();
                    }
                    cand_masks[i] = res.mask;
                }

                if (iter_proven && std::isfinite(sum_ub)) {
                    double res_pad = 1e-13 * std::max(1.0, std::fabs(sum_ub) + std::fabs(v0 * lam));
                    double residual = (sum_ub - v0 * lam) + res_pad;
                    double iter_ub = lam + std::max(0.0, residual) / denom_lb;
                    if (std::isfinite(iter_ub) && iter_ub < exact_ub) {
                        exact_ub = iter_ub;
                    }
                }

                double cand_rev = eval_nl_full(nests, v0, cand_masks);
                if (std::isfinite(cand_rev) && cand_rev > best_rev) {
                    best_rev = cand_rev;
                    best_masks = cand_masks;
                }

                if (!std::isfinite(cand_rev) || !std::isfinite(best_rev)) {
                    all_proven = false;
                    exact_ub = std::numeric_limits<double>::infinity();
                    break;
                }

                if (cand_rev > lam + 1e-11) {
                    lam = best_rev;
                    continue;
                }

                all_proven = iter_proven && std::isfinite(exact_ub) && std::isfinite(best_rev);
                break;
            }
        } else {
            best_rev = 0.0;
            ro_rev = 0.0;
        }

        if (all_proven && exact_ub < best_rev - 1e-11 * std::max(1.0, std::fabs(best_rev))) {
            std::cerr << "Certificate soundness violation on instance " << inst
                      << ": exact_ub=" << exact_ub << " < best_rev=" << best_rev << "\n";
            return 3;
        }
        if (all_proven && exact_ub < best_rev) {
            exact_ub = best_rev;
        }

        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << inst << ' '
                  << ro_rev << ' '
                  << best_rev << ' '
                  << (all_proven ? exact_ub : -1.0) << ' '
                  << (all_proven ? 1 : 0) << ' '
                  << dink_iters << ' '
                  << total_nodes << ' '
                  << max_nest_nodes << ' '
                  << elapsed_ms;
        for (int i = 0; i < m; ++i) {
            std::cout << ' ' << best_masks[i];
        }
        std::cout << '\n';
    }
    return 0;
}
