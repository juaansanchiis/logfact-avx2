#include "../lib/special_avx2.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

int check_digamma() {
    int fails = 0;
    constexpr double kEulerGamma = 0.57721566490153286060651209008240243;

    // 1. Exact harmonic identity: psi(n) = -gamma + H_{n-1} for n = 1..500
    std::vector<double> ns(500), out(500);
    for (int i = 0; i < 500; ++i) ns[i] = static_cast<double>(i + 1);
    jiju::digamma_batch_avx2(ns.data(), out.data(), ns.size());

    double max_rel = 0.0;
    long double H = 0.0L;
    for (int i = 0; i < 500; ++i) {
        if (i > 0) H += 1.0L / static_cast<long double>(i);
        double ref = static_cast<double>(H - static_cast<long double>(kEulerGamma));
        double rel = std::abs(out[i] - ref) / std::max(1.0, std::abs(ref));
        if (rel > max_rel) max_rel = rel;
    }
    bool ok1 = (max_rel <= 2e-15);
    std::cout << (ok1 ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(26) << "digamma exact H_{n-1}"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel << " (limit=2.000e-15)\n";
    if (!ok1) ++fails;

    // 2. Functional recurrence: psi(x + 1) - psi(x) == 1/x on x in [0.1, 1000]
    const std::size_t N = 4096;
    std::vector<double> xs(N), xp1(N), ox(N), ox1(N);
    for (std::size_t i = 0; i < N; ++i) {
        xs[i] = 0.1 + 999.9 * (static_cast<double>(i) / (N - 1));
        xp1[i] = xs[i] + 1.0;
    }
    jiju::digamma_batch_avx2(xs.data(), ox.data(), N);
    jiju::digamma_batch_avx2(xp1.data(), ox1.data(), N);
    double max_rec = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double diff = (ox1[i] - ox[i]) - (1.0 / xs[i]);
        double rel = std::abs(diff) / std::max(1.0, std::abs(ox[i]));
        if (rel > max_rec) max_rec = rel;
    }
    bool ok2 = (max_rec <= 5e-15);
    std::cout << (ok2 ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(26) << "digamma recurrence [0.1,1e3]"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rec << " (limit=5.000e-15)\n";
    if (!ok2) ++fails;
    return fails;
}

int check_erfcx() {
    int fails = 0;
    const std::size_t N = 4096;
    std::vector<double> xs(N), out(N);

    // Region [0, 4)
    for (std::size_t i = 0; i < N; ++i) xs[i] = 3.999 * (static_cast<double>(i) / (N - 1));
    jiju::erfcx_batch_avx2(xs.data(), out.data(), N);
    double max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double ref = std::exp(xs[i] * xs[i]) * std::erfc(xs[i]);
        max_rel = std::max(max_rel, std::abs(out[i] - ref) / std::abs(ref));
    }
    bool ok1 = (max_rel <= 2e-14);
    std::cout << (ok1 ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(26) << "erfcx [0, 4)"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel << " (limit=2.000e-14)\n";
    if (!ok1) ++fails;

    // Region [4, 1000] vs Laplace CF
    for (std::size_t i = 0; i < N; ++i) xs[i] = 4.0 + 996.0 * (static_cast<double>(i) / (N - 1));
    jiju::erfcx_batch_avx2(xs.data(), out.data(), N);
    max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double ref = jiju::detail::erfcx_ref_exact(xs[i]);
        max_rel = std::max(max_rel, std::abs(out[i] - ref) / std::abs(ref));
    }
    bool ok2 = (max_rel <= 5e-15);
    std::cout << (ok2 ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(26) << "erfcx [4, 1000]"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel << " (limit=5.000e-15)\n";
    if (!ok2) ++fails;
    return fails;
}

int check_log_ndtr() {
    int fails = 0;
    constexpr double kInvSqrt2 = 0.70710678118654752440084436210484904;
    const std::size_t N = 4096;
    std::vector<double> xs(N), out(N);

    // [-35, 8] vs std::log(0.5 * std::erfc(-x / sqrt(2)))
    for (std::size_t i = 0; i < N; ++i) xs[i] = -35.0 + 43.0 * (static_cast<double>(i) / (N - 1));
    jiju::log_ndtr_batch_avx2(xs.data(), out.data(), N);
    double max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double ref = std::log(0.5 * std::erfc(-xs[i] * kInvSqrt2));
        max_rel = std::max(max_rel, std::abs(out[i] - ref) / std::max(1.0, std::abs(ref)));
    }
    bool ok1 = (max_rel <= 1e-14);
    std::cout << (ok1 ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(26) << "log_ndtr [-35, 8]"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel << " (limit=1.000e-14)\n";
    if (!ok1) ++fails;

    // Extreme tail [-500, -40] where std::erfc underflows to 0
    for (std::size_t i = 0; i < N; ++i) xs[i] = -500.0 + 460.0 * (static_cast<double>(i) / (N - 1));
    jiju::log_ndtr_batch_avx2(xs.data(), out.data(), N);
    max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double z = -xs[i] * kInvSqrt2;
        double ref = -0.5 * xs[i] * xs[i] - jiju::kLn2 + std::log(jiju::detail::erfcx_ref_exact(z));
        if (!std::isfinite(out[i])) ++fails;
        max_rel = std::max(max_rel, std::abs(out[i] - ref) / std::abs(ref));
    }
    bool ok2 = (max_rel <= 2e-15);
    std::cout << (ok2 ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(26) << "log_ndtr tail [-500, -40]"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel << " (limit=2.000e-15)\n";
    if (!ok2) ++fails;
    return fails;
}

int check_log_ndtri() {
    int fails = 0;
    const std::size_t N = 4096;
    std::vector<double> ys(N), xs(N), back(N);

    // 1. Moderate & extreme left tail: y in [-1e6, -2.0] (log-spaced)
    for (std::size_t i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / (N - 1);
        ys[i] = -2.0 * std::pow(5e5, t); // -2.0 down to -1e6 (p = exp(-1e6)!)
    }
    jiju::log_ndtri_batch_avx2(ys.data(), xs.data(), N);
    jiju::log_ndtr_batch_avx2(xs.data(), back.data(), N);
    double max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        if (!std::isfinite(xs[i])) ++fails;
        double rel = std::abs(back[i] - ys[i]) / std::abs(ys[i]);
        if (rel > max_rel) max_rel = rel;
    }
    bool ok1 = (fails == 0) && (max_rel <= 1e-14);
    std::cout << (ok1 ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(26) << "log_ndtri [-1e6, -2]"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel << " (limit=1.000e-14)\n";
    if (!ok1) ++fails;

    // 2. Near-zero & right half: y in [-2.0, -1e-12]
    for (std::size_t i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / (N - 1);
        ys[i] = -2.0 * std::pow(5e-13, t); // -2.0 up to -1e-12
    }
    jiju::log_ndtri_batch_avx2(ys.data(), xs.data(), N);
    jiju::log_ndtr_batch_avx2(xs.data(), back.data(), N);
    max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double rel = std::abs(back[i] - ys[i]) / std::abs(ys[i]);
        if (rel > max_rel) max_rel = rel;
    }
    bool ok2 = (max_rel <= 1e-12);
    std::cout << (ok2 ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(26) << "log_ndtri [-2, -1e-12]"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel << " (limit=1.000e-12)\n";
    if (!ok2) ++fails;

    // 3. Ultra-extreme y = -1e12 (p = exp(-1e12))
    double x_ext = jiju::log_ndtri_scalar(-1e12);
    double y_back = jiju::log_ndtr_scalar(x_ext);
    double rel_ext = std::abs(y_back - (-1e12)) / 1e12;
    bool ok3 = std::isfinite(x_ext) && (rel_ext <= 1e-14);
    std::cout << (ok3 ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(26) << "log_ndtri y=-1e12"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << rel_ext << " (x=" << std::fixed << std::setprecision(4) << x_ext << ")\n";
    if (!ok3) ++fails;
    return fails;
}

} // namespace

int main() {
    int fails = 0;
    fails += check_digamma();
    fails += check_erfcx();
    fails += check_log_ndtr();
    fails += check_log_ndtri();
    if (fails == 0) {
        std::cout << "ALL SPECIAL AVX2 TESTS PASSED.\n";
        return 0;
    }
    std::cerr << "SPECIAL AVX2 TESTS FAILED with " << fails << " errors.\n";
    return 1;
}
