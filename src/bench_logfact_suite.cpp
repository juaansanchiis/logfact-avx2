#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kHalfLog2Pi = 0.91893853320467274178032973640561764;
constexpr double kLn2 = 0.69314718055994530941723212145817657;

[[gnu::noinline]] double log_fact_std(double n) noexcept {
    return std::lgamma(n + 1.0);
}

// 1. Original BandLogFactCheb (M=8) from bench_logfact.cpp
struct BandLogFactChebOrig {
    static constexpr int M = 8;
    double n_lo = 0.0, n_hi = 0.0, mid = 0.0, half = 0.0;
    std::array<double, M> c{};

    BandLogFactChebOrig(double lo, double hi) : n_lo(lo), n_hi(hi) {
        const double x_lo = n_lo + 0.5;
        const double x_hi = n_hi + 0.5;
        const double s_min = 1.0 / (x_hi * x_hi);
        const double s_max = 1.0 / (x_lo * x_lo);
        mid = 0.5 * (s_min + s_max);
        half = 0.5 * (s_max - s_min);

        std::array<double, M> angles{}, vals{};
        for (int j = 0; j < M; ++j) {
            angles[j] = kPi * (2.0 * j + 1.0) / (2.0 * M);
            const double s = mid + half * std::cos(angles[j]);
            const double x = 1.0 / std::sqrt(s);
            const double n = x - 0.5;
            const double r = std::lgamma(n + 1.0) - (x * std::log(x) - x + kHalfLog2Pi);
            vals[j] = x * r;
        }
        for (int k = 0; k < M; ++k) {
            double acc = 0.0;
            for (int j = 0; j < M; ++j) acc += vals[j] * std::cos(k * angles[j]);
            c[k] = (2.0 / M) * acc;
        }
        c[0] *= 0.5;
    }

    [[gnu::always_inline]] double eval(double n) const noexcept {
        const double x = n + 0.5;
        const double s = 1.0 / (x * x);
        const double u = (s - mid) / half;
        const double two_u = 2.0 * u;
        double b1 = 0.0, b2 = 0.0;
        for (int k = M - 1; k >= 1; --k) {
            const double bk = c[k] + two_u * b1 - b2;
            b2 = b1;
            b1 = bk;
        }
        const double fs = c[0] + u * b1 - b2;
        return x * std::log(x) - x + kHalfLog2Pi + (fs / x);
    }
};

// 2. Stirling centered at x = n + 0.5:
// ln Gamma(x + 1/2) = x ln x - x + 0.5 ln(2pi) - 1/(24x) + 7/(2880 x^3) - 31/(40320 x^5)
[[gnu::always_inline]] inline double stirling_x_1(double n) noexcept {
    const double x = n + 0.5;
    return x * std::log(x) - x + kHalfLog2Pi - (1.0 / 24.0) / x;
}

[[gnu::always_inline]] inline double stirling_x_2(double n) noexcept {
    const double x = n + 0.5;
    const double inv_x = 1.0 / x;
    const double inv_x2 = inv_x * inv_x;
    const double corr = inv_x * (-1.0 / 24.0 + (7.0 / 2880.0) * inv_x2);
    return x * std::log(x) - x + kHalfLog2Pi + corr;
}

[[gnu::always_inline]] inline double stirling_x_3(double n) noexcept {
    const double x = n + 0.5;
    const double inv_x = 1.0 / x;
    const double inv_x2 = inv_x * inv_x;
    const double corr = inv_x * (-1.0 / 24.0 + inv_x2 * (7.0 / 2880.0 - (31.0 / 40320.0) * inv_x2));
    return x * std::log(x) - x + kHalfLog2Pi + corr;
}

// 3. Direct Chebyshev polynomial on n in [lo, hi] (NO std::log, NO division!)
// Converted to monomial basis in u = (n - mid) * inv_half for fast Horner + AVX2!
template <int D>
struct DirectChebPoly {
    double mid = 0.0, inv_half = 0.0;
    std::array<double, D + 1> c{}; // Chebyshev coeffs
    std::array<double, D + 1> a{}; // Monomial coeffs in u (for Horner / AVX2)

    DirectChebPoly(double lo, double hi) {
        mid = 0.5 * (lo + hi);
        const double half = 0.5 * (hi - lo);
        inv_half = 1.0 / half;

        constexpr int M = D + 1;
        std::array<double, M> angles{}, vals{};
        for (int j = 0; j < M; ++j) {
            angles[j] = kPi * (2.0 * j + 1.0) / (2.0 * M);
            const double n = mid + half * std::cos(angles[j]);
            vals[j] = std::lgamma(n + 1.0);
        }
        for (int k = 0; k < M; ++k) {
            double acc = 0.0;
            for (int j = 0; j < M; ++j) acc += vals[j] * std::cos(k * angles[j]);
            c[k] = (2.0 / M) * acc;
        }
        c[0] *= 0.5;

        // Convert Chebyshev T_k(u) to monomial basis sum_{j=0}^D a[j] u^j
        std::array<double, M> t_prev2{}, t_prev1{}, t_curr{};
        a.fill(0.0);
        t_prev2[0] = 1.0;
        a[0] += c[0];
        if constexpr (D >= 1) {
            t_prev1[1] = 1.0;
            a[1] += c[1];
        }
        for (int k = 2; k <= D; ++k) {
            t_curr.fill(0.0);
            for (int j = 1; j <= k; ++j) t_curr[j] += 2.0 * t_prev1[j - 1];
            for (int j = 0; j <= k - 2; ++j) t_curr[j] -= t_prev2[j];
            for (int j = 0; j <= k; ++j) a[j] += c[k] * t_curr[j];
            t_prev2 = t_prev1;
            t_prev1 = t_curr;
        }
    }

    [[gnu::always_inline]] double eval_clenshaw(double n) const noexcept {
        const double u = (n - mid) * inv_half;
        const double two_u = 2.0 * u;
        double b1 = 0.0, b2 = 0.0;
        for (int k = D; k >= 1; --k) {
            const double bk = std::fma(two_u, b1, c[k] - b2);
            b2 = b1;
            b1 = bk;
        }
        return std::fma(u, b1, c[0] - b2);
    }

    [[gnu::always_inline]] double eval_horner(double n) const noexcept {
        const double u = (n - mid) * inv_half;
        double acc = a[D];
        for (int k = D - 1; k >= 0; --k) {
            acc = std::fma(acc, u, a[k]);
        }
        return acc;
    }

    void eval_batch_avx2(const double* __restrict xs, double* __restrict out, size_t n_elem) const noexcept {
        const __m256d vmid = _mm256_set1_pd(mid);
        const __m256d vinv = _mm256_set1_pd(inv_half);
        size_t i = 0;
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

// 4. General AVX2 fast_log_pd (IEEE-754 double, accuracy ~1e-16 on positive doubles)
// Using range reduction x = 2^e * m, m in [sqrt(0.5), sqrt(2)],
// t = (m - 1) / (m + 1), ln(m) = 2 * t * (1 + t^2/3 + t^4/5 + t^6/7 + t^8/9 + t^10/11 + t^12/13)
// Since |t| <= (sqrt(2)-1)/(sqrt(2)+1) = 3 - 2*sqrt(2) ~= 0.17157,
// t^14 / 15 ~= 1.2e-12; wait: for 1e-16 we need up to t^18/19 (~5e-16) or t^20/21 (~1.3e-17)!
// 10 FMAs in AVX2 -> 4 doubles in parallel!
[[gnu::always_inline]] inline __m256d fast_log_avx2(__m256d x) noexcept {
    const __m256i exp_mask = _mm256_set1_epi64x(0x7FF0000000000000LL);
    const __m256i mant_mask = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
    const __m256i half_bits = _mm256_set1_epi64x(0x3FE0000000000000LL); // 0.5 -> m in [0.5, 1.0)
    const __m256i bias = _mm256_set1_epi64x(1022); // since m in [0.5, 1), exp = raw_exp - 1022

    __m256i xi = _mm256_castpd_si256(x);
    __m256i raw_exp = _mm256_srli_epi64(_mm256_and_si256(xi, exp_mask), 52);
    __m256i e_int = _mm256_sub_epi64(raw_exp, bias);

    // m in [0.5, 1.0)
    __m256d m = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(xi, mant_mask), half_bits));

    // If m < sqrt(0.5), multiply m by 2 and decrement e
    const __m256d v_sqrt05 = _mm256_set1_pd(0.70710678118654752440);
    __m256d lt = _mm256_cmp_pd(m, v_sqrt05, _CMP_LT_OQ);
    m = _mm256_blendv_pd(m, _mm256_add_pd(m, m), lt);
    e_int = _mm256_sub_epi64(e_int, _mm256_and_si256(_mm256_castpd_si256(lt), _mm256_set1_epi64x(1)));

    // Convert 64-bit signed small int e_int (range [-1024, 1024]) to double via IEEE magic:
    // add 2^52 + 2^51 (0x4338000000000000) and subtract 6755399441055744.0
    const __m256i magic_i = _mm256_set1_epi64x(0x4338000000000000LL);
    const __m256d magic_d = _mm256_set1_pd(6755399441055744.0);
    __m256d e_dbl = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(e_int, magic_i)), magic_d);

    const __m256d vone = _mm256_set1_pd(1.0);
    __m256d t = _mm256_div_pd(_mm256_sub_pd(m, vone), _mm256_add_pd(m, vone));
    __m256d t2 = _mm256_mul_pd(t, t);

    // Horner for 2*(1 + t2/3 + t4/5 + ... + t18/19)
    __m256d p = _mm256_set1_pd(2.0 / 19.0);
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(2.0 / 17.0));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(2.0 / 15.0));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(2.0 / 13.0));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(2.0 / 11.0));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(2.0 / 9.0));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(2.0 / 7.0));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(2.0 / 5.0));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(2.0 / 3.0));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(2.0));

    return _mm256_fmadd_pd(e_dbl, _mm256_set1_pd(kLn2), _mm256_mul_pd(t, p));
}

void stirling3_batch_avx2(const double* __restrict xs, double* __restrict out, size_t n_elem) noexcept {
    const __m256d vhalf = _mm256_set1_pd(0.5);
    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d vhl2p = _mm256_set1_pd(kHalfLog2Pi);
    const __m256d vc1 = _mm256_set1_pd(-1.0 / 24.0);
    const __m256d vc2 = _mm256_set1_pd(7.0 / 2880.0);
    const __m256d vc3 = _mm256_set1_pd(-31.0 / 40320.0);
    size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        __m256d vn = _mm256_loadu_pd(xs + i);
        __m256d vx = _mm256_add_pd(vn, vhalf);
        __m256d vlogx = fast_log_avx2(vx);
        __m256d vinvx = _mm256_div_pd(vone, vx);
        __m256d vinvx2 = _mm256_mul_pd(vinvx, vinvx);
        __m256d vcorr = _mm256_fmadd_pd(vc3, vinvx2, vc2);
        vcorr = _mm256_fmadd_pd(vcorr, vinvx2, vc1);
        vcorr = _mm256_mul_pd(vcorr, vinvx);
        __m256d vres = _mm256_fmsub_pd(vx, vlogx, vx);
        vres = _mm256_add_pd(vres, _mm256_add_pd(vhl2p, vcorr));
        _mm256_storeu_pd(out + i, vres);
    }
    for (; i < n_elem; ++i) out[i] = stirling_x_3(xs[i]);
}

// 5. Incremental consecutive integer log_fact(n+1) = log_fact(n) + log(n+1)
void incremental_logfact(int n_start, double* __restrict out, size_t count) noexcept {
    if (count == 0) return;
    double cur = std::lgamma(static_cast<double>(n_start) + 1.0);
    out[0] = cur;
    for (size_t i = 1; i < count; ++i) {
        cur += std::log(static_cast<double>(n_start + static_cast<int>(i)));
        out[i] = cur;
    }
}

void incremental_logfact_avx2(int n_start, double* __restrict out, size_t count) noexcept {
    if (count == 0) return;
    double cur = std::lgamma(static_cast<double>(n_start) + 1.0);
    out[0] = cur;
    size_t i = 1;
    alignas(32) double tmp[4];
    for (; i + 4 <= count; i += 4) {
        double base = static_cast<double>(n_start + static_cast<int>(i));
        __m256d vn = _mm256_set_pd(base + 3.0, base + 2.0, base + 1.0, base);
        __m256d vl = fast_log_avx2(vn);
        _mm256_store_pd(tmp, vl);
        cur += tmp[0]; out[i] = cur;
        cur += tmp[1]; out[i + 1] = cur;
        cur += tmp[2]; out[i + 2] = cur;
        cur += tmp[3]; out[i + 3] = cur;
    }
    for (; i < count; ++i) {
        cur += std::log(static_cast<double>(n_start + static_cast<int>(i)));
        out[i] = cur;
    }
}

struct BenchRow {
    std::string range_name;
    std::string method;
    double ns_per_op;
    double speedup_vs_lgamma;
    double max_rel_err;
    double max_abs_err;
};

template <class BatchFn>
BenchRow run_batch_bench(const std::string& range_name,
                         const std::string& method,
                         const std::vector<double>& xs,
                         const std::vector<double>& refs,
                         double baseline_ns,
                         BatchFn&& fn,
                         int reps = 400) {
    std::vector<double> out(xs.size(), 0.0);
    fn(xs.data(), out.data(), xs.size()); // warmup + accuracy

    double max_rel = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < xs.size(); ++i) {
        double ae = std::abs(out[i] - refs[i]);
        double re = ae / std::max(1e-300, std::abs(refs[i]));
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
    }

    double sink = 0.0;
    const auto t0 = Clock::now();
    for (int r = 0; r < reps; ++r) {
        fn(xs.data(), out.data(), xs.size());
        sink += out[r & (xs.size() - 1)];
    }
    const auto t1 = Clock::now();
    volatile double prevent_opt = sink;
    (void)prevent_opt;

    double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    double ns_op = total_ns / (static_cast<double>(reps) * static_cast<double>(xs.size()));
    double sp = (baseline_ns > 0.0) ? (baseline_ns / ns_op) : 1.0;
    return {range_name, method, ns_op, sp, max_rel, max_abs};
}

} // namespace

int main() {
    struct RangeSpec { std::string name; double lo; double hi; int n_int_start; };
    const std::vector<RangeSpec> ranges = {
        {"[10, 100]", 10.0, 100.0, 10},
        {"[1000, 2000]", 1000.0, 2000.0, 1000},
        {"[1e5, 1e6]", 100000.0, 1000000.0, 100000}
    };

    constexpr size_t N = 4096;
    std::vector<BenchRow> rows;

    for (const auto& rg : ranges) {
        std::vector<double> xs(N), refs(N);
        for (size_t i = 0; i < N; ++i) {
            xs[i] = rg.lo + (rg.hi - rg.lo) * (static_cast<double>(i) / (N - 1));
            refs[i] = std::lgamma(xs[i] + 1.0);
        }

        auto r_std = run_batch_bench(rg.name, "std::lgamma", xs, refs, 0.0,
            [](const double* in, double* out, size_t n) {
                for (size_t i = 0; i < n; ++i) out[i] = log_fact_std(in[i]);
            });
        const double base_ns = r_std.ns_per_op;
        rows.push_back(r_std);

        BandLogFactChebOrig cheb_orig(rg.lo, rg.hi);
        rows.push_back(run_batch_bench(rg.name, "BandCheb_Orig_M8", xs, refs, base_ns,
            [&](const double* in, double* out, size_t n) {
                for (size_t i = 0; i < n; ++i) out[i] = cheb_orig.eval(in[i]);
            }));

        rows.push_back(run_batch_bench(rg.name, "Stirling_x_1term", xs, refs, base_ns,
            [](const double* in, double* out, size_t n) {
                for (size_t i = 0; i < n; ++i) out[i] = stirling_x_1(in[i]);
            }));

        rows.push_back(run_batch_bench(rg.name, "Stirling_x_2term", xs, refs, base_ns,
            [](const double* in, double* out, size_t n) {
                for (size_t i = 0; i < n; ++i) out[i] = stirling_x_2(in[i]);
            }));

        rows.push_back(run_batch_bench(rg.name, "Stirling_x_3term", xs, refs, base_ns,
            [](const double* in, double* out, size_t n) {
                for (size_t i = 0; i < n; ++i) out[i] = stirling_x_3(in[i]);
            }));

        rows.push_back(run_batch_bench(rg.name, "Stirling3_AVX2", xs, refs, base_ns,
            [](const double* in, double* out, size_t n) {
                stirling3_batch_avx2(in, out, n);
            }));

        DirectChebPoly<6> p6(rg.lo, rg.hi);
        rows.push_back(run_batch_bench(rg.name, "DirectPoly_D6_AVX2", xs, refs, base_ns,
            [&](const double* in, double* out, size_t n) {
                p6.eval_batch_avx2(in, out, n);
            }));

        DirectChebPoly<10> p10(rg.lo, rg.hi);
        rows.push_back(run_batch_bench(rg.name, "DirectPoly_D10_Scalar", xs, refs, base_ns,
            [&](const double* in, double* out, size_t n) {
                for (size_t i = 0; i < n; ++i) out[i] = p10.eval_horner(in[i]);
            }));
        rows.push_back(run_batch_bench(rg.name, "DirectPoly_D10_AVX2", xs, refs, base_ns,
            [&](const double* in, double* out, size_t n) {
                p10.eval_batch_avx2(in, out, n);
            }));

        DirectChebPoly<14> p14(rg.lo, rg.hi);
        rows.push_back(run_batch_bench(rg.name, "DirectPoly_D14_AVX2", xs, refs, base_ns,
            [&](const double* in, double* out, size_t n) {
                p14.eval_batch_avx2(in, out, n);
            }));

        // Consecutive integer incremental benchmark (4096 consecutive ints starting at n_int_start)
        std::vector<double> xs_int(N), refs_int(N);
        for (size_t i = 0; i < N; ++i) {
            xs_int[i] = static_cast<double>(rg.n_int_start + static_cast<int>(i));
            refs_int[i] = std::lgamma(xs_int[i] + 1.0);
        }
        rows.push_back(run_batch_bench(rg.name + "_int", "Inc_log_Scalar", xs_int, refs_int, base_ns,
            [&](const double*, double* out, size_t n) {
                incremental_logfact(rg.n_int_start, out, n);
            }));
        rows.push_back(run_batch_bench(rg.name + "_int", "Inc_log_AVX2", xs_int, refs_int, base_ns,
            [&](const double*, double* out, size_t n) {
                incremental_logfact_avx2(rg.n_int_start, out, n);
            }));
    }

    std::ofstream csv("benchmarks/rama_a_logfact.csv");
    csv << "range,method,ns_per_op,speedup_vs_lgamma,max_rel_err,max_abs_err\n";
    std::cout << std::left << std::setw(18) << "Range"
              << std::setw(24) << "Method"
              << std::right << std::setw(10) << "ns/op"
              << std::setw(10) << "Speedup"
              << std::setw(14) << "max_rel_err"
              << std::setw(14) << "max_abs_err" << "\n";
    std::cout << std::string(90, '-') << "\n";

    for (const auto& r : rows) {
        csv << "\"" << r.range_name << "\"," << r.method << ","
            << std::fixed << std::setprecision(4) << r.ns_per_op << ","
            << std::setprecision(3) << r.speedup_vs_lgamma << ","
            << std::scientific << std::setprecision(3) << r.max_rel_err << ","
            << r.max_abs_err << "\n";

        std::cout << std::left << std::setw(18) << r.range_name
                  << std::setw(24) << r.method
                  << std::right << std::fixed << std::setprecision(3) << std::setw(10) << r.ns_per_op
                  << std::setprecision(2) << std::setw(9) << r.speedup_vs_lgamma << "x"
                  << std::scientific << std::setprecision(2) << std::setw(14) << r.max_rel_err
                  << std::setw(14) << r.max_abs_err << "\n";
    }
    return 0;
}
