#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace jiju {

inline constexpr double kHalfLog2Pi = 0.91893853320467274178032973640561764;
inline constexpr double kLn2        = 0.69314718055994530941723212145817657;

// Scalar Stirling expansion of ln(n!) = ln(Gamma(n + 1)) centered at x = n + 0.5:
//   ln Gamma(x + 1/2) = x ln x - x + 0.5 ln(2*pi) - 1/(24 x) + 7/(2880 x^3) - 31/(40320 x^5)
// Accuracy:
//   n >= 100 : max_rel_err < 1e-15 (IEEE-754 double machine precision)
//   n >= 10  : max_rel_err < 3e-12
//   n < 10   : exact fallback to std::lgamma(n + 1.0)
[[gnu::always_inline]] inline double logfact_stirling3_scalar(double n) noexcept {
    if (n < 10.0) {
        return std::lgamma(n + 1.0);
    }
    const double x = n + 0.5;
    const double inv_x = 1.0 / x;
    const double inv_x2 = inv_x * inv_x;
    const double corr = inv_x * (-1.0 / 24.0 + inv_x2 * (7.0 / 2880.0 - (31.0 / 40320.0) * inv_x2));
    return std::fma(x, std::log(x), -x + kHalfLog2Pi + corr);
}

// Scalar ln(C(n, k)) = ln(n!) - ln(k!) - ln((n-k)!)
[[gnu::always_inline]] inline double log_binom_scalar(double n, double k) noexcept {
    if (k < 0.0 || k > n) return -std::numeric_limits<double>::infinity();
    if (k == 0.0 || k == n) return 0.0;
    return logfact_stirling3_scalar(n)
         - logfact_stirling3_scalar(k)
         - logfact_stirling3_scalar(n - k);
}

// Scalar ln(P(K = k | lambda)) = k * ln(lambda) - lambda - ln(k!)
// For k >= 10, uses cancellation-free identity with x = k + 0.5:
//   k * ln(lambda / x) + (x - lambda) - 0.5 * ln(x) - 0.5 * ln(2*pi) - corr(x)
[[gnu::always_inline]] inline double log_poisson_pmf_scalar(double k, double lambda) noexcept {
    if (k < 0.0 || lambda < 0.0) return -std::numeric_limits<double>::infinity();
    if (lambda == 0.0) return (k == 0.0) ? 0.0 : -std::numeric_limits<double>::infinity();
    if (k < 10.0) {
        return std::fma(k, std::log(lambda), -lambda - std::lgamma(k + 1.0));
    }
    const double x = k + 0.5;
    const double inv_x = 1.0 / x;
    const double inv_x2 = inv_x * inv_x;
    const double corr = inv_x * (-1.0 / 24.0 + inv_x2 * (7.0 / 2880.0 - (31.0 / 40320.0) * inv_x2));
    return std::fma(k, std::log(lambda * inv_x), (x - lambda) - 0.5 * std::log(x) - kHalfLog2Pi - corr);
}

// Scalar ln(B(a, b)) = ln(Gamma(a)) + ln(Gamma(b)) - ln(Gamma(a + b))
[[gnu::always_inline]] inline double log_beta_scalar(double a, double b) noexcept {
    if (a <= 0.0 || b <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    return logfact_stirling3_scalar(a - 1.0)
         + logfact_stirling3_scalar(b - 1.0)
         - logfact_stirling3_scalar(a + b - 1.0);
}

#if defined(__AVX2__) && defined(__FMA__)

namespace detail {

// Fast vectorized natural logarithm for positive finite IEEE-754 doubles.
// Range reduction x = 2^e * m, m in [sqrt(0.5), sqrt(2)],
// t = (m - 1) / (m + 1), ln(m) = 2 * t * sum_{k=0}^{9} t^{2k} / (2k + 1).
[[gnu::always_inline]] inline __m256d fast_log_avx2(__m256d x) noexcept {
    const __m256i exp_mask  = _mm256_set1_epi64x(0x7FF0000000000000LL);
    const __m256i mant_mask = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
    const __m256i half_bits = _mm256_set1_epi64x(0x3FE0000000000000LL);
    const __m256i bias      = _mm256_set1_epi64x(1022);

    const __m256i xi      = _mm256_castpd_si256(x);
    const __m256i raw_exp = _mm256_srli_epi64(_mm256_and_si256(xi, exp_mask), 52);
    __m256i e_int         = _mm256_sub_epi64(raw_exp, bias);

    __m256d m = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(xi, mant_mask), half_bits));

    const __m256d v_sqrt05 = _mm256_set1_pd(0.70710678118654752440);
    const __m256d lt       = _mm256_cmp_pd(m, v_sqrt05, _CMP_LT_OQ);
    m     = _mm256_blendv_pd(m, _mm256_add_pd(m, m), lt);
    e_int = _mm256_sub_epi64(e_int, _mm256_and_si256(_mm256_castpd_si256(lt), _mm256_set1_epi64x(1)));

    const __m256i magic_i = _mm256_set1_epi64x(0x4338000000000000LL);
    const __m256d magic_d = _mm256_set1_pd(6755399441055744.0);
    const __m256d e_dbl   = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(e_int, magic_i)), magic_d);

    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d t    = _mm256_div_pd(_mm256_sub_pd(m, vone), _mm256_add_pd(m, vone));
    const __m256d t2   = _mm256_mul_pd(t, t);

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

// Core AVX2 Stirling-3 for 4 lanes of vn >= 10.0: computes ln(Gamma(vn + 1)).
[[gnu::always_inline]] inline __m256d logfact_stirling3_core_avx2(__m256d vn) noexcept {
    const __m256d vhalf = _mm256_set1_pd(0.5);
    const __m256d vone  = _mm256_set1_pd(1.0);
    const __m256d vhl2p = _mm256_set1_pd(kHalfLog2Pi);
    const __m256d vc1   = _mm256_set1_pd(-1.0 / 24.0);
    const __m256d vc2   = _mm256_set1_pd(7.0 / 2880.0);
    const __m256d vc3   = _mm256_set1_pd(-31.0 / 40320.0);

    const __m256d vx     = _mm256_add_pd(vn, vhalf);
    const __m256d vlogx  = fast_log_avx2(vx);
    const __m256d vinvx  = _mm256_div_pd(vone, vx);
    const __m256d vinvx2 = _mm256_mul_pd(vinvx, vinvx);
    __m256d vcorr        = _mm256_fmadd_pd(vc3, vinvx2, vc2);
    vcorr                = _mm256_fmadd_pd(vcorr, vinvx2, vc1);
    vcorr                = _mm256_mul_pd(vcorr, vinvx);
    __m256d vres         = _mm256_fmsub_pd(vx, vlogx, vx);
    return _mm256_add_pd(vres, _mm256_add_pd(vhl2p, vcorr));
}

} // namespace detail

// 1. Batch AVX2 evaluation of ln(n!) = ln(Gamma(n + 1)).
// Fast path: inputs >= 10.0. Any lane < 10.0 falls back to std::lgamma.
inline void logfact_stirling3_batch_avx2(const double* __restrict xs,
                                         double* __restrict out,
                                         std::size_t n_elem) noexcept {
    const __m256d vmin = _mm256_set1_pd(10.0);
    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vn = _mm256_loadu_pd(xs + i);
        const int small_mask = _mm256_movemask_pd(_mm256_cmp_pd(vn, vmin, _CMP_LT_OQ));
        if (__builtin_expect(small_mask != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                out[i + lane] = logfact_stirling3_scalar(xs[i + lane]);
            }
            continue;
        }
        _mm256_storeu_pd(out + i, detail::logfact_stirling3_core_avx2(vn));
    }
    for (; i < n_elem; ++i) {
        out[i] = logfact_stirling3_scalar(xs[i]);
    }
}

// 2. Fused Batch AVX2 evaluation of ln(C(n, k)) = ln(n!) - ln(k!) - ln((n-k)!).
// Single pass over memory with zero intermediate buffer writes.
// Fast path: k >= 10.0 and (n - k) >= 10.0. Falls back per-lane otherwise.
inline void log_binom_batch_avx2(const double* __restrict ns,
                                 const double* __restrict ks,
                                 double* __restrict out,
                                 std::size_t n_elem) noexcept {
    const __m256d vmin = _mm256_set1_pd(10.0);
    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vn  = _mm256_loadu_pd(ns + i);
        const __m256d vk  = _mm256_loadu_pd(ks + i);
        const __m256d vnk = _mm256_sub_pd(vn, vk);

        // If k >= 10 and (n - k) >= 10, then n >= 20 automatically.
        const __m256d bad_k  = _mm256_cmp_pd(vk, vmin, _CMP_LT_OQ);
        const __m256d bad_nk = _mm256_cmp_pd(vnk, vmin, _CMP_LT_OQ);
        const int fallback   = _mm256_movemask_pd(_mm256_or_pd(bad_k, bad_nk));
        if (__builtin_expect(fallback != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                out[i + lane] = log_binom_scalar(ns[i + lane], ks[i + lane]);
            }
            continue;
        }

        const __m256d lfn  = detail::logfact_stirling3_core_avx2(vn);
        const __m256d lfk  = detail::logfact_stirling3_core_avx2(vk);
        const __m256d lfnk = detail::logfact_stirling3_core_avx2(vnk);
        const __m256d vres = _mm256_sub_pd(lfn, _mm256_add_pd(lfk, lfnk));
        _mm256_storeu_pd(out + i, vres);
    }
    for (; i < n_elem; ++i) {
        out[i] = log_binom_scalar(ns[i], ks[i]);
    }
}

// 3. Fused Batch AVX2 evaluation of ln(P(K = k | lambda)) = k * ln(lambda) - lambda - ln(k!).
// Uses cancellation-free form around the mode (lambda ~= k):
//   k * ln(lambda / x) + (x - lambda) - 0.5 * ln(x) - 0.5 * ln(2*pi) - corr(x), x = k + 0.5
// Fast path: k >= 10.0 and lambda > 0.0. Falls back per-lane otherwise.
inline void log_poisson_pmf_batch_avx2(const double* __restrict ks,
                                       const double* __restrict lambdas,
                                       double* __restrict out,
                                       std::size_t n_elem) noexcept {
    const __m256d vmin_k = _mm256_set1_pd(10.0);
    const __m256d vzero  = _mm256_set1_pd(0.0);
    const __m256d vhalf  = _mm256_set1_pd(0.5);
    const __m256d vone   = _mm256_set1_pd(1.0);
    const __m256d vhl2p  = _mm256_set1_pd(kHalfLog2Pi);
    const __m256d vc1    = _mm256_set1_pd(-1.0 / 24.0);
    const __m256d vc2    = _mm256_set1_pd(7.0 / 2880.0);
    const __m256d vc3    = _mm256_set1_pd(-31.0 / 40320.0);

    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vk   = _mm256_loadu_pd(ks + i);
        const __m256d vlam = _mm256_loadu_pd(lambdas + i);

        const __m256d bad_k   = _mm256_cmp_pd(vk, vmin_k, _CMP_LT_OQ);
        const __m256d bad_lam = _mm256_cmp_pd(vlam, vzero, _CMP_LE_OQ);
        const int fallback    = _mm256_movemask_pd(_mm256_or_pd(bad_k, bad_lam));
        if (__builtin_expect(fallback != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                out[i + lane] = log_poisson_pmf_scalar(ks[i + lane], lambdas[i + lane]);
            }
            continue;
        }

        const __m256d vx       = _mm256_add_pd(vk, vhalf);
        const __m256d vinvx    = _mm256_div_pd(vone, vx);
        const __m256d vinvx2   = _mm256_mul_pd(vinvx, vinvx);
        __m256d vcorr          = _mm256_fmadd_pd(vc3, vinvx2, vc2);
        vcorr                  = _mm256_fmadd_pd(vcorr, vinvx2, vc1);
        vcorr                  = _mm256_mul_pd(vcorr, vinvx);

        const __m256d vlog_rat = detail::fast_log_avx2(_mm256_mul_pd(vlam, vinvx));
        const __m256d vlog_x   = detail::fast_log_avx2(vx);

        // k * ln(lambda/x) + (x - lambda) - (0.5 * ln(x) + 0.5*ln(2pi) + corr)
        const __m256d vtail = _mm256_add_pd(_mm256_fmadd_pd(vhalf, vlog_x, vhl2p), vcorr);
        const __m256d vres  = _mm256_fmadd_pd(vk, vlog_rat, _mm256_sub_pd(_mm256_sub_pd(vx, vlam), vtail));
        _mm256_storeu_pd(out + i, vres);
    }
    for (; i < n_elem; ++i) {
        out[i] = log_poisson_pmf_scalar(ks[i], lambdas[i]);
    }
}

// 4. Fused Batch AVX2 evaluation of ln(B(a, b)) = ln(Gamma(a)) + ln(Gamma(b)) - ln(Gamma(a + b)).
// Fast path: a >= 11.0 and b >= 11.0 (so a-1 >= 10, b-1 >= 10, a+b-1 >= 21).
inline void log_beta_batch_avx2(const double* __restrict as,
                                const double* __restrict bs,
                                double* __restrict out,
                                std::size_t n_elem) noexcept {
    const __m256d vmin = _mm256_set1_pd(11.0);
    const __m256d vone = _mm256_set1_pd(1.0);
    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d va = _mm256_loadu_pd(as + i);
        const __m256d vb = _mm256_loadu_pd(bs + i);

        const __m256d bad_a = _mm256_cmp_pd(va, vmin, _CMP_LT_OQ);
        const __m256d bad_b = _mm256_cmp_pd(vb, vmin, _CMP_LT_OQ);
        const int fallback  = _mm256_movemask_pd(_mm256_or_pd(bad_a, bad_b));
        if (__builtin_expect(fallback != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                out[i + lane] = log_beta_scalar(as[i + lane], bs[i + lane]);
            }
            continue;
        }

        const __m256d vam1  = _mm256_sub_pd(va, vone);
        const __m256d vbm1  = _mm256_sub_pd(vb, vone);
        const __m256d vabm1 = _mm256_add_pd(va, vbm1); // a + b - 1

        const __m256d lga  = detail::logfact_stirling3_core_avx2(vam1);
        const __m256d lgb  = detail::logfact_stirling3_core_avx2(vbm1);
        const __m256d lgab = detail::logfact_stirling3_core_avx2(vabm1);
        const __m256d vres = _mm256_sub_pd(_mm256_add_pd(lga, lgb), lgab);
        _mm256_storeu_pd(out + i, vres);
    }
    for (; i < n_elem; ++i) {
        out[i] = log_beta_scalar(as[i], bs[i]);
    }
}

#else

inline void logfact_stirling3_batch_avx2(const double* __restrict xs,
                                         double* __restrict out,
                                         std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = logfact_stirling3_scalar(xs[i]);
}

inline void log_binom_batch_avx2(const double* __restrict ns,
                                 const double* __restrict ks,
                                 double* __restrict out,
                                 std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = log_binom_scalar(ns[i], ks[i]);
}

inline void log_poisson_pmf_batch_avx2(const double* __restrict ks,
                                       const double* __restrict lambdas,
                                       double* __restrict out,
                                       std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = log_poisson_pmf_scalar(ks[i], lambdas[i]);
}

inline void log_beta_batch_avx2(const double* __restrict as,
                                const double* __restrict bs,
                                double* __restrict out,
                                std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = log_beta_scalar(as[i], bs[i]);
}

#endif

} // namespace jiju
