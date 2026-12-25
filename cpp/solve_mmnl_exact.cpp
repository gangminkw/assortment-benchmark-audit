// Exact 2-block solver for the MMNL hard instances in wch444/Assortment-Benchmark.
// Exploits the exact 2-unique-column utility partition u_{i,j} = a_i (j in B0) or b_i (j in B1)
// (independently confirming Baek 2026, arXiv:2608.27296), where within each block the optimal
// subset of size k is provably top-k by price.
//
// Compile:
//   clang++ -O3 -Wall -Wextra -Werror -std=c++20 -march=native -o solve_mmnl_exact solve_mmnl_exact.cpp

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int num_instances = 0;
    if (!(std::cin >> num_instances)) return 0;

    std::cout << std::setprecision(16);

    for (int inst = 0; inst < num_instances; ++inst) {
        int m = 0, n = 0, cap = 0;
        std::cin >> m >> n >> cap;

        std::vector<double> u(m * n), p(n), v0(m), om(m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                std::cin >> u[i * n + j];
        for (int j = 0; j < n; ++j) std::cin >> p[j];
        for (int i = 0; i < m; ++i) std::cin >> v0[i];
        for (int i = 0; i < m; ++i) std::cin >> om[i];

        auto t0 = std::chrono::steady_clock::now();

        for (int i = 0; i < m; ++i) {
            if (!std::isfinite(v0[i]) || !(v0[i] > 0.0) || !std::isfinite(om[i]) || om[i] < 0.0) {
                std::cerr << "Invalid v0/omega for instance " << inst << "\n";
                return 2;
            }
        }
        for (int j = 0; j < n; ++j) {
            if (!std::isfinite(p[j])) {
                std::cerr << "Invalid price for instance " << inst << "\n";
                return 2;
            }
        }

        // Detect exact 2-unique-column utility partition
        int ecs1 = (n + 1) / 2;
        bool is_two_block = true;
        double max_col_diff = 0.0;
        for (int i = 0; i < m; ++i) {
            double a = u[i * n + 0];
            double b = u[i * n + ecs1];
            for (int j = 0; j < ecs1; ++j) {
                double val = u[i * n + j];
                if (!std::isfinite(val) || val < 0.0) {
                    std::cerr << "Invalid utility for instance " << inst << "\n";
                    return 2;
                }
                double diff = std::fabs(val - a);
                if (diff > max_col_diff) max_col_diff = diff;
            }
            for (int j = ecs1; j < n; ++j) {
                double val = u[i * n + j];
                if (!std::isfinite(val) || val < 0.0) {
                    std::cerr << "Invalid utility for instance " << inst << "\n";
                    return 2;
                }
                double diff = std::fabs(val - b);
                if (diff > max_col_diff) max_col_diff = diff;
            }
        }
        if (max_col_diff != 0.0) is_two_block = false;

        if (!is_two_block) {
            std::cout << inst << " -1 0 0 0\n";
            continue;
        }

        int n0 = ecs1;
        int n1 = n - ecs1;
        std::vector<int> idx0(n0), idx1(n1);
        for (int j = 0; j < n0; ++j) idx0[j] = j;
        for (int j = 0; j < n1; ++j) idx1[j] = ecs1 + j;
        std::sort(idx0.begin(), idx0.end(), [&](int x, int y) { return p[x] > p[y]; });
        std::sort(idx1.begin(), idx1.end(), [&](int x, int y) { return p[x] > p[y]; });

        std::vector<double> cs0(n0 + 1, 0.0), cs1(n1 + 1, 0.0);
        for (int k = 0; k < n0; ++k) cs0[k + 1] = cs0[k] + p[idx0[k]];
        for (int k = 0; k < n1; ++k) cs1[k + 1] = cs1[k] + p[idx1[k]];

        std::vector<double> a(m), b(m);
        for (int i = 0; i < m; ++i) {
            a[i] = u[i * n + 0];
            b[i] = u[i * n + ecs1];
        }

        double best_rev = -1.0;
        int best_k0 = 0, best_k1 = 0;
        int k0_max = std::min(n0, cap);
        std::vector<double> d0(m), n0_vec(m);

        for (int k0 = 0; k0 <= k0_max; ++k0) {
            int k1_max = std::min(n1, cap - k0);
            for (int i = 0; i < m; ++i) {
                d0[i] = v0[i] + k0 * a[i];
                n0_vec[i] = a[i] * cs0[k0];
            }
            for (int k1 = 0; k1 <= k1_max; ++k1) {
                double rev = 0.0;
                double s1 = cs1[k1];
                double fk1 = static_cast<double>(k1);
                for (int i = 0; i < m; ++i) {
                    double bi = b[i];
                    rev += om[i] * (n0_vec[i] + bi * s1) / (d0[i] + bi * fk1);
                }
                if (rev > best_rev) {
                    best_rev = rev;
                    best_k0 = k0;
                    best_k1 = k1;
                }
            }
        }

        std::vector<int> x(n, 0);
        for (int k = 0; k < best_k0; ++k) x[idx0[k]] = 1;
        for (int k = 0; k < best_k1; ++k) x[idx1[k]] = 1;

        auto t1 = std::chrono::steady_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << inst << ' ' << best_rev << " 1 " << best_k0 << ' ' << best_k1 << ' ' << elapsed_ms << ' ';
        for (int j = 0; j < n; ++j) std::cout << x[j];
        std::cout << '\n';
    }
    return 0;
}
