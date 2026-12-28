#include "../lib/logfact_avx2.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct RangeCase {
    std::string name;
    double lo;
    double hi;
    double max_allowed_rel_err;
};

int check_range(const RangeCase& rc, std::size_t n_pts) {
    std::vector<double> xs(n_pts), out(n_pts, 0.0);
    for (std::size_t i = 0; i < n_pts; ++i) {
        double t = (n_pts > 1) ? static_cast<double>(i) / static_cast<double>(n_pts - 1) : 0.0;
        xs[i] = rc.lo + (rc.hi - rc.lo) * t;
    }

    jiju::logfact_stirling3_batch_avx2(xs.data(), out.data(), n_pts);

    double max_rel = 0.0;
    double worst_x = 0.0;
    int fails = 0;

    for (std::size_t i = 0; i < n_pts; ++i) {
        const double ref = std::lgamma(xs[i] + 1.0);
        const double got = out[i];
        if (!std::isfinite(got)) {
            std::cerr << "[FAIL] Non-finite output at x=" << xs[i] << "\n";
            ++fails;
            continue;
        }
        const double denom = std::max(1.0, std::abs(ref));
        const double rel = std::abs(got - ref) / denom;
        if (rel > max_rel) {
            max_rel = rel;
            worst_x = xs[i];
        }
    }

    const bool ok = (fails == 0) && (max_rel <= rc.max_allowed_rel_err);
    std::cout << (ok ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(18) << rc.name
              << " | N=" << std::setw(5) << n_pts
              << " | max_rel_err=" << std::scientific << std::setprecision(3) << max_rel
              << " (limit=" << rc.max_allowed_rel_err << ", worst_x=" << std::fixed << std::setprecision(2) << worst_x << ")\n";
    return ok ? 0 : 1;
}

int check_tail_and_alignment() {
    int fails = 0;
    const std::vector<std::size_t> sizes = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 1023};
    for (std::size_t sz : sizes) {
        // +1 offset to force unaligned pointers
        std::vector<double> xs(sz + 2, 0.0);
        std::vector<double> out(sz + 2, -1.0);
        for (std::size_t i = 0; i < sz; ++i) {
            xs[i + 1] = 100.0 + 3.14159 * static_cast<double>(i);
        }
        jiju::logfact_stirling3_batch_avx2(xs.data() + 1, out.data() + 1, sz);

        // Sentinel check (no out-of-bounds write)
        if (out[0] != -1.0 || out[sz + 1] != -1.0) {
            std::cerr << "[FAIL] Out-of-bounds write for size=" << sz << "\n";
            ++fails;
        }
        for (std::size_t i = 0; i < sz; ++i) {
            double ref = std::lgamma(xs[i + 1] + 1.0);
            double rel = std::abs(out[i + 1] - ref) / std::abs(ref);
            if (rel > 1e-15) {
                std::cerr << "[FAIL] Alignment/tail error at sz=" << sz << " i=" << i << " rel=" << rel << "\n";
                ++fails;
            }
        }
    }
    // Mixed small (<10) and large (>=10) in the same 4-wide SIMD lane
    std::vector<double> mixed = {0.0, 1.0, 5.5, 1000.0, 9.99, 10.0, 10.01, 250.0};
    std::vector<double> out(mixed.size(), 0.0);
    jiju::logfact_stirling3_batch_avx2(mixed.data(), out.data(), mixed.size());
    for (std::size_t i = 0; i < mixed.size(); ++i) {
        double ref = std::lgamma(mixed[i] + 1.0);
        double rel = std::abs(out[i] - ref) / std::max(1.0, std::abs(ref));
        double lim = (mixed[i] < 10.0 || mixed[i] >= 100.0) ? 1e-15 : 5e-12;
        if (rel > lim) {
            std::cerr << "[FAIL] Mixed lane x=" << mixed[i] << " rel=" << rel << "\n";
            ++fails;
        }
    }
    std::cout << (fails == 0 ? "[PASS] " : "[FAIL] ")
              << "tail_alignment_and_mixed_lanes (13 sizes + unaligned + fallback)\n";
    return fails;
}

} // namespace

int main() {
    int fails = 0;
    const std::vector<RangeCase> cases = {
        {"[0, 10) fallback", 0.0, 9.99, 1e-15},
        {"[10, 100]", 10.0, 100.0, 5e-12},
        {"[100, 1000]", 100.0, 1000.0, 1e-15},
        {"[1000, 2000]", 1000.0, 2000.0, 1e-15},
        {"[1e5, 1e6]", 1e5, 1e6, 1e-15},
        {"[1e6, 1e9]", 1e6, 1e9, 1e-15}
    };

    for (const auto& rc : cases) {
        fails += check_range(rc, 4096);
    }
    fails += check_tail_and_alignment();

    if (fails == 0) {
        std::cout << "ALL REGRESSION TESTS PASSED.\n";
        return 0;
    }
    std::cerr << "REGRESSION FAILED with " << fails << " errors.\n";
    return 1;
}
