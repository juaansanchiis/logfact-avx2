#include "../lib/logfact_avx2.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct RangeCase {
    std::string name;
    double lo;
    double hi;
    double max_allowed_rel_err;
};

int check_logfact_range(const RangeCase& rc, std::size_t n_pts) {
    std::vector<double> xs(n_pts), out(n_pts, 0.0);
    for (std::size_t i = 0; i < n_pts; ++i) {
        double t = (n_pts > 1) ? static_cast<double>(i) / static_cast<double>(n_pts - 1) : 0.0;
        xs[i] = rc.lo + (rc.hi - rc.lo) * t;
    }

    jiju::logfact_stirling3_batch_avx2(xs.data(), out.data(), n_pts);

    double max_rel = 0.0, worst_x = 0.0;
    int fails = 0;
    for (std::size_t i = 0; i < n_pts; ++i) {
        const double ref = std::lgamma(xs[i] + 1.0);
        const double got = out[i];
        if (!std::isfinite(got)) { ++fails; continue; }
        const double rel = std::abs(got - ref) / std::max(1.0, std::abs(ref));
        if (rel > max_rel) { max_rel = rel; worst_x = xs[i]; }
    }

    const bool ok = (fails == 0) && (max_rel <= rc.max_allowed_rel_err);
    std::cout << (ok ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(24) << rc.name
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel
              << " (limit=" << rc.max_allowed_rel_err << ", worst_x=" << std::fixed << std::setprecision(2) << worst_x << ")\n";
    return ok ? 0 : 1;
}

int check_log_binom() {
    int fails = 0;
    const std::size_t N = 4096;
    std::vector<double> ns(N), ks(N), out(N);

    // 1. Balanced regime: n in [200, 2000], k in [0.2n, 0.8n]
    for (std::size_t i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(N - 1);
        ns[i] = 200.0 + 1800.0 * t;
        ks[i] = ns[i] * (0.2 + 0.6 * std::fmod(t * 17.0, 1.0));
    }
    jiju::log_binom_batch_avx2(ns.data(), ks.data(), out.data(), N);
    double max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double ref = std::lgamma(ns[i] + 1.0) - std::lgamma(ks[i] + 1.0) - std::lgamma(ns[i] - ks[i] + 1.0);
        double rel = std::abs(out[i] - ref) / std::max(1.0, std::abs(ref));
        if (rel > max_rel) max_rel = rel;
    }
    bool ok_bal = (max_rel <= 2e-14);
    std::cout << (ok_bal ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(24) << "log_binom balanced"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel << " (limit=2.000e-14)\n";
    if (!ok_bal) ++fails;

    // 2. Asymmetric regime: n in [1e5, 1e6], k in [15, 100] (tests cancellation vs long double & naive double)
    for (std::size_t i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(N - 1);
        ns[i] = 100000.0 + 900000.0 * t;
        ks[i] = 15.0 + 85.0 * std::fmod(t * 13.0, 1.0);
    }
    jiju::log_binom_batch_avx2(ns.data(), ks.data(), out.data(), N);
    max_rel = 0.0;
    double max_rel_naive = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        long double nl = static_cast<long double>(ns[i]);
        long double kl = static_cast<long double>(ks[i]);
        double ref = static_cast<double>(std::lgammal(nl + 1.0L) - std::lgammal(kl + 1.0L) - std::lgammal(nl - kl + 1.0L));
        double naive = std::lgamma(ns[i] + 1.0) - std::lgamma(ks[i] + 1.0) - std::lgamma(ns[i] - ks[i] + 1.0);
        double rel = std::abs(out[i] - ref) / std::max(1.0, std::abs(ref));
        double rel_n = std::abs(naive - ref) / std::max(1.0, std::abs(ref));
        if (rel > max_rel) max_rel = rel;
        if (rel_n > max_rel_naive) max_rel_naive = rel_n;
    }
    bool ok_asym = (max_rel <= 1e-13);
    std::cout << (ok_asym ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(24) << "log_binom asym (k<<n)"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel
              << " (limit=1.000e-13, naive_double_err=" << max_rel_naive << ")\n";
    if (!ok_asym) ++fails;

    // 3. Edge cases & mixed lanes
    std::vector<double> en = {10.0, 10.0, 10.0, 10.0, 50.0, 50.0, 50.0, 50.0};
    std::vector<double> ek = {0.0, 10.0, -1.0, 11.0, 3.0, 47.0, 25.0, 10.0};
    std::vector<double> eo(en.size());
    jiju::log_binom_batch_avx2(en.data(), ek.data(), eo.data(), en.size());
    bool ok_edge = (eo[0] == 0.0) && (eo[1] == 0.0) &&
                   (eo[2] == -std::numeric_limits<double>::infinity()) &&
                   (eo[3] == -std::numeric_limits<double>::infinity()) &&
                   (std::abs(eo[4] - eo[5]) < 1e-12);
    std::cout << (ok_edge ? "[PASS] " : "[FAIL] ") << "log_binom edges & symmetry\n";
    if (!ok_edge) ++fails;
    return fails;
}

int check_log_poisson() {
    int fails = 0;
    const std::size_t N = 4096;
    std::vector<double> ks(N), lams(N), out(N);

    for (std::size_t i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(N - 1);
        ks[i] = 100.0 + 1900.0 * t;
        lams[i] = ks[i] * (0.7 + 0.6 * std::fmod(t * 23.0, 1.0));
    }
    jiju::log_poisson_pmf_batch_avx2(ks.data(), lams.data(), out.data(), N);
    double max_rel = 0.0;
    double max_rel_naive_double = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        long double kl = static_cast<long double>(ks[i]);
        long double ll = static_cast<long double>(lams[i]);
        long double ref_ld = kl * std::logl(ll) - ll - std::lgammal(kl + 1.0L);
        double ref = static_cast<double>(ref_ld);
        double naive = ks[i] * std::log(lams[i]) - lams[i] - std::lgamma(ks[i] + 1.0);
        double rel = std::abs(out[i] - ref) / std::max(1.0, std::abs(ref));
        double rel_naive = std::abs(naive - ref) / std::max(1.0, std::abs(ref));
        if (rel > max_rel) max_rel = rel;
        if (rel_naive > max_rel_naive_double) max_rel_naive_double = rel_naive;
    }
    bool ok = (max_rel <= 1e-13);
    std::cout << (ok ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(24) << "log_poisson [100,2000]"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel
              << " (limit=1.000e-13, naive_double_err=" << max_rel_naive_double << ")\n";
    if (!ok) ++fails;

    // Edge cases: k=0, lam=0, small k<10
    std::vector<double> ek = {0.0, 1.0, 5.0, 20.0, -1.0, 15.0};
    std::vector<double> el = {0.0, 0.0, 3.5, 20.0, 5.0, -2.0};
    std::vector<double> eo(ek.size());
    jiju::log_poisson_pmf_batch_avx2(ek.data(), el.data(), eo.data(), ek.size());
    double ref5 = 5.0 * std::log(3.5) - 3.5 - std::lgamma(6.0);
    bool ok_edge = (eo[0] == 0.0) &&
                   (eo[1] == -std::numeric_limits<double>::infinity()) &&
                   (std::abs(eo[2] - ref5) < 1e-14) &&
                   (eo[4] == -std::numeric_limits<double>::infinity()) &&
                   (eo[5] == -std::numeric_limits<double>::infinity());
    std::cout << (ok_edge ? "[PASS] " : "[FAIL] ") << "log_poisson edges & fallback\n";
    if (!ok_edge) ++fails;
    return fails;
}

int check_log_beta() {
    int fails = 0;
    const std::size_t N = 4096;
    std::vector<double> as(N), bs(N), out(N);

    for (std::size_t i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(N - 1);
        as[i] = 101.0 + 1900.0 * t;
        bs[i] = 101.0 + 1900.0 * std::fmod(t * 31.0, 1.0);
    }
    jiju::log_beta_batch_avx2(as.data(), bs.data(), out.data(), N);
    double max_rel = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        double ref = std::lgamma(as[i]) + std::lgamma(bs[i]) - std::lgamma(as[i] + bs[i]);
        double rel = std::abs(out[i] - ref) / std::max(1.0, std::abs(ref));
        if (rel > max_rel) max_rel = rel;
    }
    bool ok = (max_rel <= 2e-14);
    std::cout << (ok ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(24) << "log_beta [101,2000]"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel << " (limit=2.000e-14)\n";
    if (!ok) ++fails;

    // Asymmetric log_beta: a in [15, 100], b in [1e5, 1e6]
    for (std::size_t i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(N - 1);
        as[i] = 15.0 + 85.0 * std::fmod(t * 19.0, 1.0);
        bs[i] = 100000.0 + 900000.0 * t;
    }
    jiju::log_beta_batch_avx2(as.data(), bs.data(), out.data(), N);
    max_rel = 0.0;
    double max_rel_naive = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        long double al = static_cast<long double>(as[i]);
        long double bl = static_cast<long double>(bs[i]);
        double ref = static_cast<double>(std::lgammal(al) + std::lgammal(bl) - std::lgammal(al + bl));
        double naive = std::lgamma(as[i]) + std::lgamma(bs[i]) - std::lgamma(as[i] + bs[i]);
        double rel = std::abs(out[i] - ref) / std::max(1.0, std::abs(ref));
        double rel_n = std::abs(naive - ref) / std::max(1.0, std::abs(ref));
        if (rel > max_rel) max_rel = rel;
        if (rel_n > max_rel_naive) max_rel_naive = rel_n;
    }
    bool ok_asym = (max_rel <= 1e-13);
    std::cout << (ok_asym ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(24) << "log_beta asym (a<<b)"
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel
              << " (limit=1.000e-13, naive_double_err=" << max_rel_naive << ")\n";
    if (!ok_asym) ++fails;

    // Small values < 11 and invalid <= 0
    std::vector<double> ea = {0.5, 2.0, 10.5, 11.0, 0.0, -1.0};
    std::vector<double> eb = {0.5, 3.0, 15.0, 11.0, 5.0, 2.0};
    std::vector<double> eo(ea.size());
    jiju::log_beta_batch_avx2(ea.data(), eb.data(), eo.data(), ea.size());
    double ref0 = std::lgamma(0.5) + std::lgamma(0.5) - std::lgamma(1.0); // ln(pi)
    bool ok_edge = (std::abs(eo[0] - ref0) < 1e-14) &&
                   std::isnan(eo[4]) && std::isnan(eo[5]);
    std::cout << (ok_edge ? "[PASS] " : "[FAIL] ") << "log_beta edges & fallback\n";
    if (!ok_edge) ++fails;
    return fails;
}

int check_tail_and_alignment() {
    int fails = 0;
    const std::vector<std::size_t> sizes = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 1023};
    for (std::size_t sz : sizes) {
        std::vector<double> xs(sz + 2, 0.0), out(sz + 2, -1.0);
        for (std::size_t i = 0; i < sz; ++i) xs[i + 1] = 100.0 + 3.14159 * static_cast<double>(i);
        jiju::logfact_stirling3_batch_avx2(xs.data() + 1, out.data() + 1, sz);
        if (out[0] != -1.0 || out[sz + 1] != -1.0) ++fails;
        for (std::size_t i = 0; i < sz; ++i) {
            double ref = std::lgamma(xs[i + 1] + 1.0);
            if (std::abs(out[i + 1] - ref) / std::abs(ref) > 1e-15) ++fails;
        }
    }
    std::cout << (fails == 0 ? "[PASS] " : "[FAIL] ")
              << "tail_alignment_and_sentinels (13 sizes + unaligned)\n";
    return fails;
}

} // namespace

int main() {
    int fails = 0;
    const std::vector<RangeCase> cases = {
        {"logfact [0, 10)", 0.0, 9.99, 1e-15},
        {"logfact [10, 100]", 10.0, 100.0, 5e-12},
        {"logfact [100, 1000]", 100.0, 1000.0, 1e-15},
        {"logfact [1000, 2000]", 1000.0, 2000.0, 1e-15},
        {"logfact [1e5, 1e6]", 1e5, 1e6, 1e-15},
        {"logfact [1e6, 1e9]", 1e6, 1e9, 1e-15}
    };
    for (const auto& rc : cases) fails += check_logfact_range(rc, 4096);
    fails += check_log_binom();
    fails += check_log_poisson();
    fails += check_log_beta();
    fails += check_tail_and_alignment();

    if (fails == 0) {
        std::cout << "ALL REGRESSION TESTS PASSED.\n";
        return 0;
    }
    std::cerr << "REGRESSION FAILED with " << fails << " errors.\n";
    return 1;
}
