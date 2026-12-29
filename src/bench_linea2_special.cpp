#include "../lib/special_avx2.hpp"

#include <boost/math/special_functions/digamma.hpp>
#include <boost/math/special_functions/erf.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;

template <class Fn>
double bench_ns(std::size_t n, int reps, double* out, Fn&& fn) {
    fn();
    double best = 1e30;
    for (int trial = 0; trial < 3; ++trial) {
        double sink = 0.0;
        const auto t0 = Clock::now();
        for (int r = 0; r < reps; ++r) {
            fn();
            sink += out[static_cast<std::size_t>(r) % n];
        }
        const auto t1 = Clock::now();
        volatile double keep = sink;
        (void)keep;
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                    (static_cast<double>(reps) * static_cast<double>(n));
        if (ns < best) best = ns;
    }
    return best;
}

struct Row {
    std::string fn;
    std::string range;
    double ref_ns;
    double avx2_ns;
    double speedup;
    double max_rel_err;
    std::string note;
};

} // namespace

int main() {
#ifdef _WIN32
    SetProcessAffinityMask(GetCurrentProcess(), 1ULL); // Pin to P-core 0 to eliminate P/E-core jitter
#endif
    constexpr std::size_t N = 4096;
    constexpr int REPS = 400;
    std::vector<double> xs(N), out_ref(N), out_avx(N);
    std::vector<Row> rows;

    // 1. digamma(x) in [10, 1000] vs boost::math::digamma
    for (std::size_t i = 0; i < N; ++i) xs[i] = 10.0 + 990.0 * (static_cast<double>(i) / (N - 1));
    double t_ref = bench_ns(N, REPS, out_ref.data(), [&]() {
        for (std::size_t i = 0; i < N; ++i) out_ref[i] = boost::math::digamma(xs[i]);
    });
    double t_avx = bench_ns(N, REPS, out_avx.data(), [&]() {
        jiju::digamma_batch_avx2(xs.data(), out_avx.data(), N);
    });
    double max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i)
        max_rel = std::max(max_rel, std::abs(out_avx[i] - out_ref[i]) / std::max(1.0, std::abs(out_ref[i])));
    rows.push_back({"digamma", "[10, 1000]", t_ref, t_avx, t_ref / t_avx, max_rel, "vs boost::math::digamma"});

    // 2. erfcx(x) in [0, 4) vs exp(x^2)*std::erfc(x)
    for (std::size_t i = 0; i < N; ++i) xs[i] = 3.999 * (static_cast<double>(i) / (N - 1));
    t_ref = bench_ns(N, REPS, out_ref.data(), [&]() {
        for (std::size_t i = 0; i < N; ++i) out_ref[i] = std::exp(xs[i] * xs[i]) * std::erfc(xs[i]);
    });
    t_avx = bench_ns(N, REPS, out_avx.data(), [&]() {
        jiju::erfcx_batch_avx2(xs.data(), out_avx.data(), N);
    });
    max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i)
        max_rel = std::max(max_rel, std::abs(out_avx[i] - out_ref[i]) / std::abs(out_ref[i]));
    rows.push_back({"erfcx", "[0, 4)", t_ref, t_avx, t_ref / t_avx, max_rel, "vs exp(x^2)*std::erfc(x)"});

    // 3. erfcx(x) in [4, 25] vs exp(x^2)*std::erfc(x) (still no overflow in double, exp(625) < 1e308)
    for (std::size_t i = 0; i < N; ++i) xs[i] = 4.0 + 21.0 * (static_cast<double>(i) / (N - 1));
    t_ref = bench_ns(N, REPS, out_ref.data(), [&]() {
        for (std::size_t i = 0; i < N; ++i) out_ref[i] = std::exp(xs[i] * xs[i]) * std::erfc(xs[i]);
    });
    t_avx = bench_ns(N, REPS, out_avx.data(), [&]() {
        jiju::erfcx_batch_avx2(xs.data(), out_avx.data(), N);
    });
    max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i)
        max_rel = std::max(max_rel, std::abs(out_avx[i] - out_ref[i]) / std::abs(out_ref[i]));
    rows.push_back({"erfcx", "[4, 25]", t_ref, t_avx, t_ref / t_avx, max_rel, "vs exp(x^2)*std::erfc(x)"});

    // 4. erfcx(x) extreme tail [30, 1000] vs Laplace CF (exp(x^2)*erfc(x) gives NaN = inf*0!)
    for (std::size_t i = 0; i < N; ++i) xs[i] = 30.0 + 970.0 * (static_cast<double>(i) / (N - 1));
    t_ref = bench_ns(N, REPS, out_ref.data(), [&]() {
        for (std::size_t i = 0; i < N; ++i) out_ref[i] = jiju::detail::erfcx_ref_exact(xs[i]);
    });
    t_avx = bench_ns(N, REPS, out_avx.data(), [&]() {
        jiju::erfcx_batch_avx2(xs.data(), out_avx.data(), N);
    });
    max_rel = 0.0;
    int naive_nans = 0;
    for (std::size_t i = 0; i < N; ++i) {
        max_rel = std::max(max_rel, std::abs(out_avx[i] - out_ref[i]) / std::abs(out_ref[i]));
        if (!std::isfinite(std::exp(xs[i] * xs[i]) * std::erfc(xs[i]))) ++naive_nans;
    }
    rows.push_back({"erfcx", "[30, 1000]", t_ref, t_avx, t_ref / t_avx, max_rel,
                    "vs Laplace CF (naive NaN=" + std::to_string(naive_nans) + "/" + std::to_string(N) + ")"});

    // 5. log_ndtr(x) in [-35, 0] vs std::log(0.5 * std::erfc(-x / sqrt(2)))
    constexpr double kInvSqrt2 = 0.70710678118654752440084436210484904;
    for (std::size_t i = 0; i < N; ++i) xs[i] = -35.0 + 35.0 * (static_cast<double>(i) / (N - 1));
    t_ref = bench_ns(N, REPS, out_ref.data(), [&]() {
        for (std::size_t i = 0; i < N; ++i) out_ref[i] = std::log(0.5 * std::erfc(-xs[i] * kInvSqrt2));
    });
    t_avx = bench_ns(N, REPS, out_avx.data(), [&]() {
        jiju::log_ndtr_batch_avx2(xs.data(), out_avx.data(), N);
    });
    max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i)
        max_rel = std::max(max_rel, std::abs(out_avx[i] - out_ref[i]) / std::max(1.0, std::abs(out_ref[i])));
    rows.push_back({"log_ndtr", "[-35, 0]", t_ref, t_avx, t_ref / t_avx, max_rel, "vs log(0.5*erfc(-x/sqrt2))"});

    // 6. log_ndtr(x) extreme tail [-500, -40] where std::erfc underflows to -inf!
    for (std::size_t i = 0; i < N; ++i) xs[i] = -500.0 + 460.0 * (static_cast<double>(i) / (N - 1));
    t_avx = bench_ns(N, REPS, out_avx.data(), [&]() {
        jiju::log_ndtr_batch_avx2(xs.data(), out_avx.data(), N);
    });
    max_rel = 0.0;
    int naive_infs = 0;
    for (std::size_t i = 0; i < N; ++i) {
        double z = -xs[i] * kInvSqrt2;
        double ref = -0.5 * xs[i] * xs[i] - jiju::kLn2 + std::log(jiju::detail::erfcx_ref_exact(z));
        max_rel = std::max(max_rel, std::abs(out_avx[i] - ref) / std::abs(ref));
        if (!std::isfinite(std::log(0.5 * std::erfc(z)))) ++naive_infs;
    }
    rows.push_back({"log_ndtr", "[-500, -40]", t_ref, t_avx, t_ref / t_avx, max_rel,
                    "no underflow (naive -inf=" + std::to_string(naive_infs) + "/" + std::to_string(N) + ")"});

    // 7. log_ndtri(y) in [-500, -2] vs -sqrt(2) * boost::math::erfc_inv(2 * exp(y))
    constexpr double kSqrt2 = 1.41421356237309504880168872420969808;
    for (std::size_t i = 0; i < N; ++i) xs[i] = -500.0 + 498.0 * (static_cast<double>(i) / (N - 1));
    t_ref = bench_ns(N, REPS, out_ref.data(), [&]() {
        for (std::size_t i = 0; i < N; ++i) out_ref[i] = -kSqrt2 * boost::math::erfc_inv(2.0 * std::exp(xs[i]));
    });
    t_avx = bench_ns(N, REPS, out_avx.data(), [&]() {
        jiju::log_ndtri_batch_avx2(xs.data(), out_avx.data(), N);
    });
    max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i)
        max_rel = std::max(max_rel, std::abs(out_avx[i] - out_ref[i]) / std::abs(out_ref[i]));
    rows.push_back({"log_ndtri", "[-500, -2]", t_ref, t_avx, t_ref / t_avx, max_rel, "vs boost::math::erfc_inv(2*exp(y))"});

    // 8. log_ndtri(y) extreme tail [-1e6, -800] (exp(y) underflows to 0.0 for all 4096 points!)
    for (std::size_t i = 0; i < N; ++i) xs[i] = -800.0 * std::pow(1250.0, static_cast<double>(i) / (N - 1));
    t_avx = bench_ns(N, REPS, out_avx.data(), [&]() {
        jiju::log_ndtri_batch_avx2(xs.data(), out_avx.data(), N);
    });
    std::vector<double> back(N);
    jiju::log_ndtr_batch_avx2(out_avx.data(), back.data(), N);
    max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i)
        max_rel = std::max(max_rel, std::abs(back[i] - xs[i]) / std::abs(xs[i]));
    rows.push_back({"log_ndtri", "[-1e6, -800]", t_ref, t_avx, t_ref / t_avx, max_rel, "no underflow (exp(y)==0 for 4096/4096!)"});

    std::ofstream csv("benchmarks/linea2_special_avx2.csv");
    csv << "function,range,ref_ns,avx2_ns,speedup,max_rel_err,note\n";

    std::cout << std::left << std::setw(12) << "Function"
              << std::setw(14) << "Range"
              << std::right << std::setw(10) << "Ref(ns)"
              << std::setw(10) << "AVX2(ns)"
              << std::setw(10) << "Speedup"
              << std::setw(13) << "max_rel_err"
              << "  Note\n";
    std::cout << std::string(96, '-') << "\n";

    for (const auto& r : rows) {
        csv << r.fn << ",\"" << r.range << "\","
            << std::fixed << std::setprecision(3) << r.ref_ns << "," << r.avx2_ns << ","
            << std::setprecision(2) << r.speedup << ","
            << std::scientific << std::setprecision(3) << r.max_rel_err << ",\"" << r.note << "\"\n";

        std::cout << std::left << std::setw(12) << r.fn
                  << std::setw(14) << r.range
                  << std::right << std::fixed << std::setprecision(2) << std::setw(10) << r.ref_ns
                  << std::setw(10) << r.avx2_ns
                  << std::setw(9) << r.speedup << "x"
                  << std::scientific << std::setprecision(2) << std::setw(13) << r.max_rel_err
                  << "  " << r.note << "\n";
    }
    return 0;
}
