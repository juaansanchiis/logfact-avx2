#include "../lib/logfact_avx2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

template <class Fn>
double bench_ns(std::size_t n, int reps, double* out, Fn&& fn) {
    fn(); // warmup
    double sink = 0.0;
    const auto t0 = Clock::now();
    for (int r = 0; r < reps; ++r) {
        fn();
        sink += out[static_cast<std::size_t>(r) % n];
    }
    const auto t1 = Clock::now();
    volatile double keep = sink;
    (void)keep;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() /
           (static_cast<double>(reps) * static_cast<double>(n));
}

struct Row {
    std::string primitive;
    std::string regime;
    std::size_t N;
    double rw_mib;
    double std_ns;
    double avx2_ns;
    double speedup;
    double max_rel_err;
};

} // namespace

int main() {
    struct SizeSpec { std::string label; std::size_t N; int reps; };
    const std::vector<SizeSpec> sizes = {
        {"L1/L2 (4K)", 4096, 400},
        {"L3 (262K)", 262144, 15},
        {"DRAM (2.1M)", 2097152, 4} // 3 arrays * 2.1M * 8B = 48 MiB > 33 MiB L3!
    };

    std::vector<Row> rows;

    for (const auto& sz : sizes) {
        const std::size_t N = sz.N;
        std::vector<double> a(N), b(N), out_std(N), out_avx(N);

        // 1. log_binom(n, k)
        for (std::size_t i = 0; i < N; ++i) {
            double t = static_cast<double>(i) / static_cast<double>(N - 1);
            a[i] = 200.0 + 1800.0 * t;
            b[i] = a[i] * (0.25 + 0.5 * std::fmod(t * 17.0, 1.0));
        }
        double ns_std = bench_ns(N, sz.reps, out_std.data(), [&]() {
            for (std::size_t i = 0; i < N; ++i)
                out_std[i] = std::lgamma(a[i] + 1.0) - std::lgamma(b[i] + 1.0) - std::lgamma(a[i] - b[i] + 1.0);
        });
        double ns_avx = bench_ns(N, sz.reps, out_avx.data(), [&]() {
            jiju::log_binom_batch_avx2(a.data(), b.data(), out_avx.data(), N);
        });
        double max_rel = 0.0;
        for (std::size_t i = 0; i < N; ++i)
            max_rel = std::max(max_rel, std::abs(out_avx[i] - out_std[i]) / std::max(1.0, std::abs(out_std[i])));
        rows.push_back({"log_binom", sz.label, N, (3.0 * N * 8.0) / (1024.0 * 1024.0), ns_std, ns_avx, ns_std / ns_avx, max_rel});

        // 2. log_poisson_pmf(k, lambda)
        for (std::size_t i = 0; i < N; ++i) {
            double t = static_cast<double>(i) / static_cast<double>(N - 1);
            a[i] = 100.0 + 1900.0 * t;
            b[i] = a[i] * (0.7 + 0.6 * std::fmod(t * 23.0, 1.0));
        }
        ns_std = bench_ns(N, sz.reps, out_std.data(), [&]() {
            for (std::size_t i = 0; i < N; ++i)
                out_std[i] = a[i] * std::log(b[i]) - b[i] - std::lgamma(a[i] + 1.0);
        });
        ns_avx = bench_ns(N, sz.reps, out_avx.data(), [&]() {
            jiju::log_poisson_pmf_batch_avx2(a.data(), b.data(), out_avx.data(), N);
        });
        max_rel = 0.0;
        for (std::size_t i = 0; i < N; ++i)
            max_rel = std::max(max_rel, std::abs(out_avx[i] - out_std[i]) / std::max(1.0, std::abs(out_std[i])));
        rows.push_back({"log_poisson_pmf", sz.label, N, (3.0 * N * 8.0) / (1024.0 * 1024.0), ns_std, ns_avx, ns_std / ns_avx, max_rel});

        // 3. log_beta(a, b)
        for (std::size_t i = 0; i < N; ++i) {
            double t = static_cast<double>(i) / static_cast<double>(N - 1);
            a[i] = 101.0 + 1900.0 * t;
            b[i] = 101.0 + 1900.0 * std::fmod(t * 31.0, 1.0);
        }
        ns_std = bench_ns(N, sz.reps, out_std.data(), [&]() {
            for (std::size_t i = 0; i < N; ++i)
                out_std[i] = std::lgamma(a[i]) + std::lgamma(b[i]) - std::lgamma(a[i] + b[i]);
        });
        ns_avx = bench_ns(N, sz.reps, out_avx.data(), [&]() {
            jiju::log_beta_batch_avx2(a.data(), b.data(), out_avx.data(), N);
        });
        max_rel = 0.0;
        for (std::size_t i = 0; i < N; ++i)
            max_rel = std::max(max_rel, std::abs(out_avx[i] - out_std[i]) / std::max(1.0, std::abs(out_std[i])));
        rows.push_back({"log_beta", sz.label, N, (3.0 * N * 8.0) / (1024.0 * 1024.0), ns_std, ns_avx, ns_std / ns_avx, max_rel});
    }

    std::ofstream csv("benchmarks/stat_primitives_avx2.csv");
    csv << "primitive,regime,N,rw_mib,std_lgamma_ns,avx2_fused_ns,speedup,max_rel_err\n";

    std::cout << std::left << std::setw(18) << "Primitive"
              << std::setw(14) << "Regime"
              << std::right << std::setw(10) << "R+W MiB"
              << std::setw(12) << "std(ns/op)"
              << std::setw(12) << "AVX2(ns/op)"
              << std::setw(10) << "Speedup"
              << std::setw(14) << "max_rel_err" << "\n";
    std::cout << std::string(90, '-') << "\n";

    for (const auto& r : rows) {
        csv << r.primitive << ",\"" << r.regime << "\"," << r.N << ","
            << std::fixed << std::setprecision(2) << r.rw_mib << ","
            << std::setprecision(4) << r.std_ns << "," << r.avx2_ns << ","
            << std::setprecision(3) << r.speedup << ","
            << std::scientific << std::setprecision(3) << r.max_rel_err << "\n";

        std::cout << std::left << std::setw(18) << r.primitive
                  << std::setw(14) << r.regime
                  << std::right << std::fixed << std::setprecision(2) << std::setw(10) << r.rw_mib
                  << std::setprecision(3) << std::setw(12) << r.std_ns
                  << std::setw(12) << r.avx2_ns
                  << std::setprecision(2) << std::setw(9) << r.speedup << "x"
                  << std::scientific << std::setprecision(2) << std::setw(14) << r.max_rel_err << "\n";
    }
    return 0;
}
