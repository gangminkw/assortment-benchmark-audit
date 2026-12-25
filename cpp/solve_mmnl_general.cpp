// General Full-Rank MMNL Assortment Optimizer (C++20)
// Implements incremental O(m)-per-move Multi-Start Iterated Local Search (ILS)
// combining steepest-ascent 1-flip, best 1-swap, and perturbation restarts.
//
// Objective:
//   R(x) = sum_{i=1}^m omega_i * (sum_j u_{ij} p_j x_j) / (v0_i + sum_j u_{ij} x_j)
//   s.t. x in {0,1}^n, sum_j x_j <= cap.
//
// Compile:
//   clang++ -O3 -Wall -Wextra -std=c++20 -march=native -o solve_mmnl_general solve_mmnl_general.cpp

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

struct MMNLProblem {
    int m = 0;
    int n = 0;
    int cap = 0;
    // Column-major storage for cache-friendly O(m) incremental evaluation: col j at [j*m .. (j+1)*m-1]
    std::vector<double> u_col;
    std::vector<double> up_col;
    std::vector<double> p;
    std::vector<double> v0;
    std::vector<double> om;
    std::vector<int> p_order;

    inline double eval_arrays(const double* num, const double* den) const {
        double rev = 0.0;
        for (int i = 0; i < m; ++i) {
            rev += om[i] * (num[i] / den[i]);
        }
        return rev;
    }

    inline double eval_vec(const std::vector<uint8_t>& x) const {
        double rev = 0.0;
        for (int i = 0; i < m; ++i) {
            double num = 0.0, den = v0[i];
            for (int j = 0; j < n; ++j) {
                if (x[j]) {
                    double uij = u_col[j * m + i];
                    den += uij;
                    num += up_col[j * m + i];
                }
            }
            rev += om[i] * (num / den);
        }
        return rev;
    }

    double local_search_1flip(std::vector<uint8_t>& x, std::vector<double>& num,
                              std::vector<double>& den, int& card) const {
        double cur = eval_arrays(num.data(), den.data());
        while (true) {
            double best_rev = cur + 1e-13;
            int best_j = -1;
            for (int j = 0; j < n; ++j) {
                if (!x[j] && card >= cap) continue;
                const double* uj = &u_col[j * m];
                const double* upj = &up_col[j * m];
                double sgn = x[j] ? -1.0 : 1.0;
                double rv = 0.0;
                for (int i = 0; i < m; ++i) {
                    rv += om[i] * (num[i] + sgn * upj[i]) / (den[i] + sgn * uj[i]);
                }
                if (rv > best_rev) {
                    best_rev = rv;
                    best_j = j;
                }
            }
            if (best_j < 0) break;
            const double* uj = &u_col[best_j * m];
            const double* upj = &up_col[best_j * m];
            double sgn = x[best_j] ? -1.0 : 1.0;
            for (int i = 0; i < m; ++i) {
                den[i] += sgn * uj[i];
                num[i] += sgn * upj[i];
            }
            if (x[best_j]) {
                x[best_j] = 0;
                --card;
            } else {
                x[best_j] = 1;
                ++card;
            }
            cur = eval_arrays(num.data(), den.data());
        }
        return cur;
    }

    double local_search_full(std::vector<uint8_t>& x, std::vector<double>& num,
                             std::vector<double>& den, int& card) const {
        std::vector<double> num_a(m), den_a(m);
        double cur = local_search_1flip(x, num, den, card);
        while (true) {
            bool improved = false;
            // Best 1-swap
            double best_rev = cur + 1e-13;
            int best_out = -1, best_in = -1;
            for (int a = 0; a < n; ++a) {
                if (!x[a]) continue;
                const double* ua = &u_col[a * m];
                const double* upa = &up_col[a * m];
                for (int i = 0; i < m; ++i) {
                    den_a[i] = den[i] - ua[i];
                    num_a[i] = num[i] - upa[i];
                }
                for (int b = 0; b < n; ++b) {
                    if (x[b]) continue;
                    const double* ub = &u_col[b * m];
                    const double* upb = &up_col[b * m];
                    double rv = 0.0;
                    for (int i = 0; i < m; ++i) {
                        rv += om[i] * (num_a[i] + upb[i]) / (den_a[i] + ub[i]);
                    }
                    if (rv > best_rev) {
                        best_rev = rv;
                        best_out = a;
                        best_in = b;
                    }
                }
            }
            if (best_out >= 0) {
                const double* ua = &u_col[best_out * m];
                const double* upa = &up_col[best_out * m];
                const double* ub = &u_col[best_in * m];
                const double* upb = &up_col[best_in * m];
                for (int i = 0; i < m; ++i) {
                    den[i] += ub[i] - ua[i];
                    num[i] += upb[i] - upa[i];
                }
                x[best_out] = 0;
                x[best_in] = 1;
                cur = local_search_1flip(x, num, den, card);
                improved = true;
            }
            if (!improved) break;
        }
        return cur;
    }

    inline void sync_state(const std::vector<uint8_t>& x, std::vector<double>& num,
                           std::vector<double>& den, int& card) const {
        card = 0;
        for (int i = 0; i < m; ++i) {
            num[i] = 0.0;
            den[i] = v0[i];
        }
        for (int j = 0; j < n; ++j) {
            if (x[j]) {
                ++card;
                const double* uj = &u_col[j * m];
                const double* upj = &up_col[j * m];
                for (int i = 0; i < m; ++i) {
                    den[i] += uj[i];
                    num[i] += upj[i];
                }
            }
        }
    }
};

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int num_instances = 0;
    if (!(std::cin >> num_instances)) return 0;

    std::cout << std::setprecision(16);

    for (int inst = 0; inst < num_instances; ++inst) {
        MMNLProblem prob;
        int restarts = 32;
        uint64_t seed = 42;
        std::cin >> prob.m >> prob.n >> prob.cap >> restarts >> seed;
        prob.u_col.assign(prob.m * prob.n, 0.0);
        prob.up_col.assign(prob.m * prob.n, 0.0);
        prob.p.assign(prob.n, 0.0);
        prob.v0.assign(prob.m, 0.0);
        prob.om.assign(prob.m, 0.0);
        prob.p_order.resize(prob.n);

        for (int i = 0; i < prob.m; ++i) {
            for (int j = 0; j < prob.n; ++j) {
                std::cin >> prob.u_col[j * prob.m + i];
            }
        }
        for (int j = 0; j < prob.n; ++j) {
            std::cin >> prob.p[j];
            prob.p_order[j] = j;
            for (int i = 0; i < prob.m; ++i) {
                prob.up_col[j * prob.m + i] = prob.u_col[j * prob.m + i] * prob.p[j];
            }
        }
        for (int i = 0; i < prob.m; ++i) std::cin >> prob.v0[i];
        for (int i = 0; i < prob.m; ++i) std::cin >> prob.om[i];

        std::sort(prob.p_order.begin(), prob.p_order.end(),
                  [&](int a, int b) { return prob.p[a] > prob.p[b]; });

        // 1. Revenue-Ordered baseline
        auto t0 = std::chrono::steady_clock::now();
        std::vector<double> num(prob.m, 0.0), den(prob.m, 0.0);
        for (int i = 0; i < prob.m; ++i) den[i] = prob.v0[i];
        double ro_rev = 0.0;
        int ro_k = 0;
        int kmax = std::min(prob.n, prob.cap);
        for (int k = 1; k <= kmax; ++k) {
            int j = prob.p_order[k - 1];
            for (int i = 0; i < prob.m; ++i) {
                den[i] += prob.u_col[j * prob.m + i];
                num[i] += prob.up_col[j * prob.m + i];
            }
            double rv = prob.eval_arrays(num.data(), den.data());
            if (rv > ro_rev) {
                ro_rev = rv;
                ro_k = k;
            }
        }
        auto t_ro = std::chrono::steady_clock::now();

        // 2. Single-start 1-flip Local Search from empty set (greedy ADXOpt-style baseline)
        std::vector<uint8_t> x_ls1(prob.n, 0);
        int card_ls1 = 0;
        prob.sync_state(x_ls1, num, den, card_ls1);
        double ls1_rev = prob.local_search_1flip(x_ls1, num, den, card_ls1);
        auto t_ls1 = std::chrono::steady_clock::now();

        // 3. Multi-start ILS (1-flip + 1-swap + destroy-repair perturbation)
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        std::vector<uint8_t> best_x(prob.n, 0);
        double best_rev = 0.0;

        // Seed 0: start from best RO solution
        std::vector<uint8_t> x_ro(prob.n, 0);
        for (int k = 0; k < ro_k; ++k) x_ro[prob.p_order[k]] = 1;
        int card = 0;
        prob.sync_state(x_ro, num, den, card);
        double r0 = prob.local_search_full(x_ro, num, den, card);
        best_rev = r0;
        best_x = x_ro;

        // Seed 1: start from greedy 1-flip solution
        {
            std::vector<uint8_t> x = x_ls1;
            prob.sync_state(x, num, den, card);
            double r = prob.local_search_full(x, num, den, card);
            if (r > best_rev) {
                best_rev = r;
                best_x = x;
            }
        }

        // Remaining restarts: mix of random initializations and ILS perturbations of best_x
        std::vector<int> perm(prob.n);
        for (int j = 0; j < prob.n; ++j) perm[j] = j;
        for (int s = 2; s < restarts; ++s) {
            std::vector<uint8_t> x(prob.n, 0);
            if (s % 2 == 0) {
                // Perturb current global incumbent (flip k items)
                x = best_x;
                int flips = std::max(2, std::min(8, static_cast<int>(prob.cap * 0.25) + 1));
                std::shuffle(perm.begin(), perm.end(), rng);
                int c = 0;
                for (int j = 0; j < prob.n; ++j) c += x[j];
                for (int f = 0; f < flips; ++f) {
                    int j = perm[f];
                    if (x[j]) {
                        x[j] = 0;
                        --c;
                    } else if (c < prob.cap) {
                        x[j] = 1;
                        ++c;
                    }
                }
            } else {
                // Random feasible start with varying density
                double dens = uni(rng) * std::min(1.0, static_cast<double>(prob.cap) / prob.n);
                std::shuffle(perm.begin(), perm.end(), rng);
                int target = std::max(1, static_cast<int>(std::round(dens * prob.n)));
                if (target > prob.cap) target = prob.cap;
                for (int k = 0; k < target; ++k) x[perm[k]] = 1;
            }
            prob.sync_state(x, num, den, card);
            double r = prob.local_search_full(x, num, den, card);
            if (r > best_rev) {
                best_rev = r;
                best_x = x;
            }
        }
        auto t_ils = std::chrono::steady_clock::now();

        double ro_ms = std::chrono::duration<double, std::milli>(t_ro - t0).count();
        double ls1_ms = std::chrono::duration<double, std::milli>(t_ls1 - t_ro).count();
        double ils_ms = std::chrono::duration<double, std::milli>(t_ils - t_ls1).count();
        double exact_check = prob.eval_vec(best_x);

        std::cout << inst << ' ' << ro_rev << ' ' << ls1_rev << ' ' << exact_check << ' '
                  << ro_ms << ' ' << ls1_ms << ' ' << ils_ms << ' ';
        for (int j = 0; j < prob.n; ++j) std::cout << static_cast<int>(best_x[j]);
        std::cout << '\n';
    }
    return 0;
}
