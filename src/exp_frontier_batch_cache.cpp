#include "../lib/logfact_avx2.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kPi = 3.14159265358979323846264338327950288;

template <int D>
struct DirectChebPoly {
    double mid = 0.0, inv_half = 0.0;
    std::array<double, D + 1> a{};

    DirectChebPoly(double lo, double hi) {
        mid = 0.5 * (lo + hi);
        const double half = 0.5 * (hi - lo);
        inv_half = 1.0 / half;
        constexpr int M = D + 1;
        std::array<double, M> angles{}, vals{}, c{};
        for (int j = 0; j < M; ++j) {
            angles[j] = kPi * (2.0 * j + 1.0) / (2.0 * M);
            vals[j] = std::lgamma(mid + half * std::cos(angles[j]) + 1.0);
        }
        for (int k = 0; k < M; ++k) {
            double acc = 0.0;
            for (int j = 0; j < M; ++j) acc += vals[j] * std::cos(k * angles[j]);
            c[k] = (2.0 / M) * acc;
        }
        c[0] *= 0.5;
        std::array<double, M> t_prev2{}, t_prev1{}, t_curr{};
        a.fill(0.0);
        t_prev2[0] = 1.0; a[0] += c[0];
        t_prev1[1] = 1.0; a[1] += c[1];
        for (int k = 2; k <= D; ++k) {
            t_curr.fill(0.0);
            for (int j = 1; j <= k; ++j) t_curr[j] += 2.0 * t_prev1[j - 1];
            for (int j = 0; j <= k - 2; ++j) t_curr[j] -= t_prev2[j];
            for (int j = 0; j <= k; ++j) a[j] += c[k] * t_curr[j];
            t_prev2 = t_prev1;
            t_prev1 = t_curr;
        }
    }

    [[gnu::always_inline]] double eval_horner(double n) const noexcept {
        const double u = (n - mid) * inv_half;
        double acc = a[D];
        for (int k = D - 1; k >= 0; --k) acc = std::fma(acc, u, a[k]);
        return acc;
    }

    void eval_batch_avx2(const double* __restrict xs, double* __restrict out, std::size_t n_elem) const noexcept {
        const __m256d vmid = _mm256_set1_pd(mid);
        const __m256d vinv = _mm256_set1_pd(inv_half);
        std::size_t i = 0;
        for (; i + 4 <= n_elem; i += 4) {
            __m256d vx = _mm256_loadu_pd(xs + i);
            __m256d vu = _mm256_mul_pd(_mm256_sub_pd(vx, vmid), vinv);
            __m256d vacc = _mm256_set1_pd(a[D]);
            for (int k = D - 1; k >= 0; --k) {
                vacc = _mm256_fmadd_pd(vacc, vu, _mm256_set1_pd(a[k]));
            }
            _mm256_storeu_pd(out + i, vacc);
        }
        for (; i < n_elem; ++i) out[i] = eval_horner(xs[i]);
    }
};

template <class Fn>
double measure_ns_per_op(const std::vector<double>& xs, std::vector<double>& out, Fn&& fn, int reps) {
    fn(xs.data(), out.data(), xs.size()); // warmup
    double sink = 0.0;
    const auto t0 = Clock::now();
    for (int r = 0; r < reps; ++r) {
        fn(xs.data(), out.data(), xs.size());
        sink += out[static_cast<std::size_t>(r) % xs.size()];
    }
    const auto t1 = Clock::now();
    volatile double keep = sink;
    (void)keep;
    const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return total_ns / (static_cast<double>(reps) * static_cast<double>(xs.size()));
}

} // namespace

int main() {
    // Sweep N from 1 double (16 B R+W) up to 4,194,304 doubles (64 MB R+W > 33 MB L3 cache!)
    const std::vector<std::size_t> ns = {
        1, 2, 3, 4, 8, 16, 32, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304
    };

    DirectChebPoly<14> poly14(1000.0, 2000.0);

    std::ofstream csv("benchmarks/exp_frontier_batch_cache.csv");
    csv << "N,rw_kib,lgamma_ns,stirling3_avx2_ns,poly14_avx2_ns,speedup_stirling_vs_lgamma,speedup_poly14_vs_stirling\n";

    std::cout << std::right
              << std::setw(10) << "N"
              << std::setw(11) << "R+W KiB"
              << std::setw(12) << "lgamma(ns)"
              << std::setw(14) << "Stir3AVX2(ns)"
              << std::setw(14) << "Poly14AVX2(ns)"
              << std::setw(12) << "Stir/lgam"
              << std::setw(12) << "Poly/Stir" << "\n";
    std::cout << std::string(85, '-') << "\n";

    for (std::size_t N : ns) {
        std::vector<double> xs(N), out(N, 0.0);
        for (std::size_t i = 0; i < N; ++i) {
            xs[i] = 1000.0 + 1000.0 * (static_cast<double>(i) / static_cast<double>(std::max<std::size_t>(1, N - 1)));
        }
        // Keep ~10-20ms per measurement so small N isn't timer-noisy and large N finishes fast
        int reps = static_cast<int>(std::clamp<std::size_t>(2'000'000ULL / N, 4ULL, 200'000ULL));

        double ns_lg = measure_ns_per_op(xs, out, [](const double* in, double* o, std::size_t n) {
            for (std::size_t i = 0; i < n; ++i) o[i] = std::lgamma(in[i] + 1.0);
        }, reps);

        double ns_st = measure_ns_per_op(xs, out, [](const double* in, double* o, std::size_t n) {
            jiju::logfact_stirling3_batch_avx2(in, o, n);
        }, reps);

        double ns_p14 = measure_ns_per_op(xs, out, [&](const double* in, double* o, std::size_t n) {
            poly14.eval_batch_avx2(in, o, n);
        }, reps);

        double rw_kib = static_cast<double>(N * 2ULL * sizeof(double)) / 1024.0;
        double sp_st = ns_lg / ns_st;
        double sp_p14 = ns_st / ns_p14;

        std::cout << std::right << std::setw(10) << N
                  << std::fixed << std::setprecision(1) << std::setw(11) << rw_kib
                  << std::setprecision(3) << std::setw(12) << ns_lg
                  << std::setw(14) << ns_st
                  << std::setw(14) << ns_p14
                  << std::setprecision(2) << std::setw(11) << sp_st << "x"
                  << std::setw(11) << sp_p14 << "x\n";

        csv << N << "," << std::fixed << std::setprecision(2) << rw_kib << ","
            << std::setprecision(4) << ns_lg << "," << ns_st << "," << ns_p14 << ","
            << std::setprecision(3) << sp_st << "," << sp_p14 << "\n";
    }
    return 0;
}
