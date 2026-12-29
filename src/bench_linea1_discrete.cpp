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

inline double lbinom_std(double n, double k) noexcept {
    return std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0);
}
inline long double lbinom_ld(long double n, long double k) noexcept {
    return std::lgammal(n + 1.0L) - std::lgammal(k + 1.0L) - std::lgammal(n - k + 1.0L);
}
inline double lbeta_std(double a, double b) noexcept {
    return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
}
inline long double lbeta_ld(long double a, long double b) noexcept {
    return std::lgammal(a) + std::lgammal(b) - std::lgammal(a + b);
}

struct Row {
    std::string name;
    std::string regime;
    std::size_t N;
    double std_ns;
    double avx2_ns;
    double speedup;
    double avx2_err_vs_ld;
    double naive_err_vs_ld;
    double prec_gain;
};

} // namespace

int main() {
    struct SizeSpec { std::string label; std::size_t N; int reps; };
    const std::vector<SizeSpec> sizes = {
        {"L1/L2 (4K)", 4096, 300},
        {"DRAM (1.5M)", 1572864, 3} // 5 arrays * 1.5M * 8B = 60 MiB > 33 MiB L3!
    };

    std::vector<Row> rows;

    for (const auto& sz : sizes) {
        const std::size_t M = sz.N;
        std::vector<double> a(M), b(M), c(M), d(M), out_std(M), out_avx(M);

        // 1. Hypergeometric (genomic enrichment regime: N in [20k, 100k], K in [200, 1000], n in [100, 500], k in [15, 80])
        for (std::size_t i = 0; i < M; ++i) {
            double t = static_cast<double>(i) / static_cast<double>(M - 1);
            a[i] = 20000.0 + 80000.0 * t;                              // N
            b[i] = 200.0 + 800.0 * std::fmod(t * 17.0, 1.0);           // K
            c[i] = 100.0 + 400.0 * std::fmod(t * 29.0, 1.0);           // n
            d[i] = 15.0 + 65.0 * std::fmod(t * 43.0, 1.0);             // k
        }
        double ns_std = bench_ns(M, sz.reps, out_std.data(), [&]() {
            for (std::size_t i = 0; i < M; ++i)
                out_std[i] = lbinom_std(b[i], d[i]) + lbinom_std(a[i] - b[i], c[i] - d[i]) - lbinom_std(a[i], c[i]);
        });
        double ns_avx = bench_ns(M, sz.reps, out_avx.data(), [&]() {
            jiju::log_hypergeom_pmf_batch_avx2(a.data(), b.data(), c.data(), d.data(), out_avx.data(), M);
        });
        double err_avx = 0.0, err_naive = 0.0;
        const std::size_t check_n = std::min<std::size_t>(M, 4096);
        for (std::size_t i = 0; i < check_n; ++i) {
            double ref = static_cast<double>(lbinom_ld(b[i], d[i]) + lbinom_ld(a[i] - b[i], c[i] - d[i]) - lbinom_ld(a[i], c[i]));
            double denom = std::max(1.0, std::abs(ref));
            err_avx   = std::max(err_avx,   std::abs(out_avx[i] - ref) / denom);
            err_naive = std::max(err_naive, std::abs(out_std[i] - ref) / denom);
        }
        rows.push_back({"log_hypergeom_pmf", sz.label, M, ns_std, ns_avx, ns_std / ns_avx, err_avx, err_naive, err_naive / std::max(1e-30, err_avx)});

        // 2. Negative Binomial (asymmetric tail: k in [15, 100], r in [1e4, 1e5], p in [0.99, 0.999])
        for (std::size_t i = 0; i < M; ++i) {
            double t = static_cast<double>(i) / static_cast<double>(M - 1);
            a[i] = 15.0 + 85.0 * std::fmod(t * 13.0, 1.0);             // k
            b[i] = 10000.0 + 90000.0 * t;                              // r
            c[i] = 0.99 + 0.009 * std::fmod(t * 31.0, 1.0);            // p
        }
        ns_std = bench_ns(M, sz.reps, out_std.data(), [&]() {
            for (std::size_t i = 0; i < M; ++i)
                out_std[i] = std::lgamma(a[i] + b[i]) - std::lgamma(a[i] + 1.0) - std::lgamma(b[i])
                           + b[i] * std::log(c[i]) + a[i] * std::log1p(-c[i]);
        });
        ns_avx = bench_ns(M, sz.reps, out_avx.data(), [&]() {
            jiju::log_negbinom_pmf_batch_avx2(a.data(), b.data(), c.data(), out_avx.data(), M);
        });
        err_avx = 0.0; err_naive = 0.0;
        for (std::size_t i = 0; i < check_n; ++i) {
            long double kl = a[i], rl = b[i], pl = c[i];
            double ref = static_cast<double>(std::lgammal(kl + rl) - std::lgammal(kl + 1.0L) - std::lgammal(rl)
                                           + rl * std::logl(pl) + kl * std::log1pl(-pl));
            double denom = std::max(1.0, std::abs(ref));
            err_avx   = std::max(err_avx,   std::abs(out_avx[i] - ref) / denom);
            err_naive = std::max(err_naive, std::abs(out_std[i] - ref) / denom);
        }
        rows.push_back({"log_negbinom_pmf", sz.label, M, ns_std, ns_avx, ns_std / ns_avx, err_avx, err_naive, err_naive / std::max(1e-30, err_avx)});

        // 3. Beta-Binomial (asymmetric prior: n in [500, 2000], k in [15, 80], alpha in [15, 50], beta in [1e4, 1e5])
        for (std::size_t i = 0; i < M; ++i) {
            double t = static_cast<double>(i) / static_cast<double>(M - 1);
            a[i] = 500.0 + 1500.0 * t;                                 // n
            b[i] = 15.0 + 65.0 * std::fmod(t * 19.0, 1.0);             // k
            c[i] = 15.0 + 35.0 * std::fmod(t * 23.0, 1.0);             // alpha
            d[i] = 10000.0 + 90000.0 * t;                              // beta
        }
        ns_std = bench_ns(M, sz.reps, out_std.data(), [&]() {
            for (std::size_t i = 0; i < M; ++i)
                out_std[i] = lbinom_std(a[i], b[i]) + lbeta_std(b[i] + c[i], a[i] - b[i] + d[i]) - lbeta_std(c[i], d[i]);
        });
        ns_avx = bench_ns(M, sz.reps, out_avx.data(), [&]() {
            jiju::log_betabinom_pmf_batch_avx2(a.data(), b.data(), c.data(), d.data(), out_avx.data(), M);
        });
        err_avx = 0.0; err_naive = 0.0;
        for (std::size_t i = 0; i < check_n; ++i) {
            double ref = static_cast<double>(lbinom_ld(a[i], b[i]) + lbeta_ld(b[i] + c[i], a[i] - b[i] + d[i]) - lbeta_ld(c[i], d[i]));
            double denom = std::max(1.0, std::abs(ref));
            err_avx   = std::max(err_avx,   std::abs(out_avx[i] - ref) / denom);
            err_naive = std::max(err_naive, std::abs(out_std[i] - ref) / denom);
        }
        rows.push_back({"log_betabinom_pmf", sz.label, M, ns_std, ns_avx, ns_std / ns_avx, err_avx, err_naive, err_naive / std::max(1e-30, err_avx)});
    }

    std::ofstream csv("benchmarks/linea1_discrete_avx2.csv");
    csv << "primitive,regime,N,std_lgamma_ns,avx2_ns,speedup,avx2_err_vs_ld,naive_err_vs_ld,prec_gain\n";

    std::cout << std::left << std::setw(20) << "Primitive"
              << std::setw(13) << "Regime"
              << std::right << std::setw(10) << "std(ns)"
              << std::setw(10) << "AVX2(ns)"
              << std::setw(9) << "Speedup"
              << std::setw(13) << "AVX2 err"
              << std::setw(13) << "Naive err"
              << std::setw(10) << "PrecGain" << "\n";
    std::cout << std::string(98, '-') << "\n";

    for (const auto& r : rows) {
        csv << r.name << ",\"" << r.regime << "\"," << r.N << ","
            << std::fixed << std::setprecision(3) << r.std_ns << "," << r.avx2_ns << ","
            << std::setprecision(2) << r.speedup << ","
            << std::scientific << std::setprecision(3) << r.avx2_err_vs_ld << "," << r.naive_err_vs_ld << ","
            << std::fixed << std::setprecision(1) << r.prec_gain << "\n";

        std::cout << std::left << std::setw(20) << r.name
                  << std::setw(13) << r.regime
                  << std::right << std::fixed << std::setprecision(2) << std::setw(10) << r.std_ns
                  << std::setw(10) << r.avx2_ns
                  << std::setw(8) << r.speedup << "x"
                  << std::scientific << std::setprecision(2) << std::setw(13) << r.avx2_err_vs_ld
                  << std::setw(13) << r.naive_err_vs_ld
                  << std::fixed << std::setprecision(1) << std::setw(9) << r.prec_gain << "x\n";
    }
    return 0;
}
