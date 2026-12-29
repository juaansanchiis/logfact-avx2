#pragma once

#include <algorithm>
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

namespace detail {

[[gnu::always_inline]] inline double stirling3_corr_scalar(double inv_x) noexcept {
    const double inv_x2 = inv_x * inv_x;
    return inv_x * (-1.0 / 24.0 + inv_x2 * (7.0 / 2880.0 - (31.0 / 40320.0) * inv_x2));
}

// Evaluates S(t^2) = sum_{m=1}^{16} t^{2(m-1)} / (2m + 1) = (artanh(t)/t - 1) / t^2.
// Machine precision (< 2e-17) for all |t| <= 1/3.
[[gnu::always_inline]] inline double artanh_tail_scalar(double t2) noexcept {
    double s = 1.0 / 33.0;
    s = std::fma(s, t2, 1.0 / 31.0);
    s = std::fma(s, t2, 1.0 / 29.0);
    s = std::fma(s, t2, 1.0 / 27.0);
    s = std::fma(s, t2, 1.0 / 25.0);
    s = std::fma(s, t2, 1.0 / 23.0);
    s = std::fma(s, t2, 1.0 / 21.0);
    s = std::fma(s, t2, 1.0 / 19.0);
    s = std::fma(s, t2, 1.0 / 17.0);
    s = std::fma(s, t2, 1.0 / 15.0);
    s = std::fma(s, t2, 1.0 / 13.0);
    s = std::fma(s, t2, 1.0 / 11.0);
    s = std::fma(s, t2, 1.0 / 9.0);
    s = std::fma(s, t2, 1.0 / 7.0);
    s = std::fma(s, t2, 1.0 / 5.0);
    s = std::fma(s, t2, 1.0 / 3.0);
    return s;
}

// Cancellation-free ln(Gamma(A + 1)) - ln(Gamma(B + 1)) for A = B + delta,
// B >= 10, 0 <= delta <= B (so t = delta / (xA + xB) <= 1/3).
[[gnu::always_inline]] inline double logfact_diff_scalar(double B, double delta) noexcept {
    const double xB = B + 0.5;
    const double xA = xB + delta;
    const double t  = delta / (xA + xB);
    const double t2 = t * t;
    const double poly = std::fma((1.0 - t) * t2, artanh_tail_scalar(t2), -t);
    const double corr = stirling3_corr_scalar(1.0 / xA) - stirling3_corr_scalar(1.0 / xB);
    return std::fma(delta, std::log(xA) + poly, corr);
}

} // namespace detail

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
    const double corr = detail::stirling3_corr_scalar(1.0 / x);
    return std::fma(x, std::log(x), -x + kHalfLog2Pi + corr);
}

// Scalar ln(C(n, k)) = ln(n!) - ln(k!) - ln((n-k)!)
// Uses symmetry k' = min(k, n-k) and cancellation-free diff when (n - k') >= 10.
[[gnu::always_inline]] inline double log_binom_scalar(double n, double k) noexcept {
    if (k < 0.0 || k > n) return -std::numeric_limits<double>::infinity();
    if (k == 0.0 || k == n) return 0.0;
    const double ks = std::min(k, n - k);
    const double B  = n - ks;
    if (B >= 10.0) {
        return detail::logfact_diff_scalar(B, ks) - logfact_stirling3_scalar(ks);
    }
    return std::lgamma(n + 1.0) - std::lgamma(ks + 1.0) - std::lgamma(B + 1.0);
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
    const double corr = detail::stirling3_corr_scalar(inv_x);
    return std::fma(k, std::log(lambda * inv_x), (x - lambda) - 0.5 * std::log(x) - kHalfLog2Pi - corr);
}

// Scalar ln(B(a, b)) = ln(Gamma(a)) + ln(Gamma(b)) - ln(Gamma(a + b))
// Uses symmetry u = min(a, b), v = max(a, b) and cancellation-free diff when v >= 11.
[[gnu::always_inline]] inline double log_beta_scalar(double a, double b) noexcept {
    if (a <= 0.0 || b <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    const double u = std::min(a, b);
    const double v = std::max(a, b);
    if (v >= 11.0) {
        return logfact_stirling3_scalar(u - 1.0) - detail::logfact_diff_scalar(v - 1.0, u);
    }
    return std::lgamma(u) + std::lgamma(v) - std::lgamma(u + v);
}

// Scalar ln(P(X = k | N, K, n)) for Hypergeometric distribution:
//   ln C(K, k) + ln C(N - K, n - k) - ln C(N, n)
[[gnu::always_inline]] inline double log_hypergeom_pmf_scalar(double N, double K, double n, double k) noexcept {
    if (N < 0.0 || K < 0.0 || K > N || n < 0.0 || n > N) return -std::numeric_limits<double>::infinity();
    const double nk = n - k;
    const double NK = N - K;
    if (k < 0.0 || k > K || nk < 0.0 || nk > NK) return -std::numeric_limits<double>::infinity();
    return log_binom_scalar(K, k) + log_binom_scalar(NK, nk) - log_binom_scalar(N, n);
}

// Scalar ln(P(X = k | r, p)) for Negative Binomial distribution:
//   ln Gamma(k + r) - ln Gamma(k + 1) - ln Gamma(r) + r * ln(p) + k * ln(1 - p)
[[gnu::always_inline]] inline double log_negbinom_pmf_scalar(double k, double r, double p) noexcept {
    if (k < 0.0 || r <= 0.0 || p < 0.0 || p > 1.0) return -std::numeric_limits<double>::infinity();
    if (p == 1.0) return (k == 0.0) ? 0.0 : -std::numeric_limits<double>::infinity();
    if (p == 0.0) return -std::numeric_limits<double>::infinity();
    // ln(Gamma(k+r) / (Gamma(k+1) * Gamma(r))) = ln C(k + r - 1, k)
    const double comb = log_binom_scalar(k + r - 1.0, k);
    return comb + std::fma(r, std::log(p), k * std::log1p(-p));
}

// Scalar ln(P(X = k | n, alpha, beta)) for Beta-Binomial distribution:
//   ln C(n, k) + ln B(k + alpha, n - k + beta) - ln B(alpha, beta)
[[gnu::always_inline]] inline double log_betabinom_pmf_scalar(double n, double k, double alpha, double beta) noexcept {
    if (k < 0.0 || k > n || alpha <= 0.0 || beta <= 0.0) return -std::numeric_limits<double>::infinity();
    return log_binom_scalar(n, k) + log_beta_scalar(k + alpha, (n - k) + beta) - log_beta_scalar(alpha, beta);
}

#if defined(__AVX2__) && defined(__FMA__)

namespace detail {

// Fast vectorized natural logarithm for positive finite IEEE-754 doubles.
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

[[gnu::always_inline]] inline __m256d stirling3_corr_avx2(__m256d vinvx) noexcept {
    const __m256d vc1 = _mm256_set1_pd(-1.0 / 24.0);
    const __m256d vc2 = _mm256_set1_pd(7.0 / 2880.0);
    const __m256d vc3 = _mm256_set1_pd(-31.0 / 40320.0);
    const __m256d vinvx2 = _mm256_mul_pd(vinvx, vinvx);
    __m256d vcorr = _mm256_fmadd_pd(vc3, vinvx2, vc2);
    vcorr         = _mm256_fmadd_pd(vcorr, vinvx2, vc1);
    return _mm256_mul_pd(vcorr, vinvx);
}

// Core AVX2 Stirling-3 for 4 lanes of vn >= 10.0: computes ln(Gamma(vn + 1)).
[[gnu::always_inline]] inline __m256d logfact_stirling3_core_avx2(__m256d vn) noexcept {
    const __m256d vhalf = _mm256_set1_pd(0.5);
    const __m256d vone  = _mm256_set1_pd(1.0);
    const __m256d vhl2p = _mm256_set1_pd(kHalfLog2Pi);

    const __m256d vx    = _mm256_add_pd(vn, vhalf);
    const __m256d vlogx = fast_log_avx2(vx);
    const __m256d vcorr = stirling3_corr_avx2(_mm256_div_pd(vone, vx));
    const __m256d vres  = _mm256_fmsub_pd(vx, vlogx, vx);
    return _mm256_add_pd(vres, _mm256_add_pd(vhl2p, vcorr));
}

// Cancellation-free AVX2 evaluation of ln(Gamma(B + delta + 1)) - ln(Gamma(B + 1))
// for B >= 10 and 0 <= delta <= B (so t = delta / (xA + xB) <= 1/3).
// Uses only 1 fast_log_avx2 instead of 2 and eliminates linear cancellation analytically.
[[gnu::always_inline]] inline __m256d logfact_diff_avx2(__m256d vB, __m256d vdelta) noexcept {
    const __m256d vhalf = _mm256_set1_pd(0.5);
    const __m256d vone  = _mm256_set1_pd(1.0);

    const __m256d vxB = _mm256_add_pd(vB, vhalf);
    const __m256d vxA = _mm256_add_pd(vxB, vdelta);
    const __m256d vt  = _mm256_div_pd(vdelta, _mm256_add_pd(vxA, vxB));
    const __m256d vt2 = _mm256_mul_pd(vt, vt);

    __m256d s = _mm256_set1_pd(1.0 / 33.0);
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 31.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 29.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 27.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 25.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 23.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 21.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 19.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 17.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 15.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 13.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 11.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 9.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 7.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 5.0));
    s = _mm256_fmadd_pd(s, vt2, _mm256_set1_pd(1.0 / 3.0));

    // poly = -t + (1 - t) * t^2 * S(t^2)
    const __m256d vpoly = _mm256_fmsub_pd(_mm256_mul_pd(_mm256_sub_pd(vone, vt), vt2), s, vt);
    const __m256d vlogA = fast_log_avx2(vxA);
    const __m256d vcorr = _mm256_sub_pd(stirling3_corr_avx2(_mm256_div_pd(vone, vxA)),
                                        stirling3_corr_avx2(_mm256_div_pd(vone, vxB)));
    return _mm256_fmadd_pd(vdelta, _mm256_add_pd(vlogA, vpoly), vcorr);
}

// Core AVX2 cancellation-free ln C(n, k) assuming min(k, n - k) >= 10.
[[gnu::always_inline]] inline __m256d log_binom_core_avx2(__m256d vn, __m256d vk) noexcept {
    const __m256d vnk = _mm256_sub_pd(vn, vk);
    const __m256d vks = _mm256_min_pd(vk, vnk);
    const __m256d vB  = _mm256_max_pd(vk, vnk);
    return _mm256_sub_pd(logfact_diff_avx2(vB, vks), logfact_stirling3_core_avx2(vks));
}

// Core AVX2 cancellation-free ln B(a, b) assuming min(a, b) >= 11.
[[gnu::always_inline]] inline __m256d log_beta_core_avx2(__m256d va, __m256d vb) noexcept {
    const __m256d vone = _mm256_set1_pd(1.0);
    const __m256d vu   = _mm256_min_pd(va, vb);
    const __m256d vv   = _mm256_max_pd(va, vb);
    const __m256d lgu  = logfact_stirling3_core_avx2(_mm256_sub_pd(vu, vone));
    const __m256d diff = logfact_diff_avx2(_mm256_sub_pd(vv, vone), vu);
    return _mm256_sub_pd(lgu, diff);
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

// 2. Fused, cancellation-free Batch AVX2 evaluation of ln(C(n, k)).
// Uses symmetry k' = min(k, n-k) and analytic cancellation of ln(n!) - ln((n-k')!).
// Fast path: k' >= 10.0 (which implies n - k' >= 10.0). Falls back per-lane otherwise.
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
        const __m256d vks = _mm256_min_pd(vk, vnk); // min(k, n - k)
        const __m256d vB  = _mm256_max_pd(vk, vnk); // max(k, n - k) = n - ks

        // If min(k, n-k) >= 10, then k >= 10, n-k >= 10, and ks <= B automatically.
        const int fallback = _mm256_movemask_pd(_mm256_cmp_pd(vks, vmin, _CMP_LT_OQ));
        if (__builtin_expect(fallback != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                out[i + lane] = log_binom_scalar(ns[i + lane], ks[i + lane]);
            }
            continue;
        }

        const __m256d vdiff = detail::logfact_diff_avx2(vB, vks);
        const __m256d lfk   = detail::logfact_stirling3_core_avx2(vks);
        _mm256_storeu_pd(out + i, _mm256_sub_pd(vdiff, lfk));
    }
    for (; i < n_elem; ++i) {
        out[i] = log_binom_scalar(ns[i], ks[i]);
    }
}

// 3. Fused, cancellation-free Batch AVX2 evaluation of ln(P(K = k | lambda)).
// Around the mode (lambda ~= k), computes:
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
        const __m256d vcorr    = detail::stirling3_corr_avx2(vinvx);
        const __m256d vlog_rat = detail::fast_log_avx2(_mm256_mul_pd(vlam, vinvx));
        const __m256d vlog_x   = detail::fast_log_avx2(vx);

        const __m256d vtail = _mm256_add_pd(_mm256_fmadd_pd(vhalf, vlog_x, vhl2p), vcorr);
        const __m256d vres  = _mm256_fmadd_pd(vk, vlog_rat, _mm256_sub_pd(_mm256_sub_pd(vx, vlam), vtail));
        _mm256_storeu_pd(out + i, vres);
    }
    for (; i < n_elem; ++i) {
        out[i] = log_poisson_pmf_scalar(ks[i], lambdas[i]);
    }
}

// 4. Fused, cancellation-free Batch AVX2 evaluation of ln(B(a, b)).
// Uses symmetry u = min(a, b), v = max(a, b) and analytic cancellation of ln(Gamma(u+v)) - ln(Gamma(v)).
// Fast path: min(a, b) >= 11.0. Falls back per-lane otherwise.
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
        const __m256d vu = _mm256_min_pd(va, vb);
        const __m256d vv = _mm256_max_pd(va, vb);

        const int fallback = _mm256_movemask_pd(_mm256_cmp_pd(vu, vmin, _CMP_LT_OQ));
        if (__builtin_expect(fallback != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                out[i + lane] = log_beta_scalar(as[i + lane], bs[i + lane]);
            }
            continue;
        }

        const __m256d lgu   = detail::logfact_stirling3_core_avx2(_mm256_sub_pd(vu, vone));
        const __m256d vdiff = detail::logfact_diff_avx2(_mm256_sub_pd(vv, vone), vu);
        _mm256_storeu_pd(out + i, _mm256_sub_pd(lgu, vdiff));
    }
    for (; i < n_elem; ++i) {
        out[i] = log_beta_scalar(as[i], bs[i]);
    }
}

// 5. Fused, cancellation-free Batch AVX2 evaluation of Hypergeometric log-PMF:
//    ln P(X = k | N, K, n) = ln C(K, k) + ln C(N - K, n - k) - ln C(N, n).
// Fast path: all 6 half-terms (k, K-k, n-k, (N-K)-(n-k), n, N-n) >= 10.0.
inline void log_hypergeom_pmf_batch_avx2(const double* __restrict Ns,
                                         const double* __restrict Ks,
                                         const double* __restrict ns,
                                         const double* __restrict ks,
                                         double* __restrict out,
                                         std::size_t n_elem) noexcept {
    const __m256d vmin = _mm256_set1_pd(10.0);
    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vN  = _mm256_loadu_pd(Ns + i);
        const __m256d vK  = _mm256_loadu_pd(Ks + i);
        const __m256d vn  = _mm256_loadu_pd(ns + i);
        const __m256d vk  = _mm256_loadu_pd(ks + i);

        const __m256d vNK   = _mm256_sub_pd(vN, vK);
        const __m256d vnk   = _mm256_sub_pd(vn, vk);
        const __m256d vKk   = _mm256_sub_pd(vK, vk);
        const __m256d vNK_nk = _mm256_sub_pd(vNK, vnk);
        const __m256d vNn   = _mm256_sub_pd(vN, vn);

        // Minimum across all 6 binomial legs must be >= 10.0
        __m256d m = _mm256_min_pd(_mm256_min_pd(vk, vKk), _mm256_min_pd(vnk, vNK_nk));
        m = _mm256_min_pd(m, _mm256_min_pd(vn, vNn));

        const int fallback = _mm256_movemask_pd(_mm256_cmp_pd(m, vmin, _CMP_LT_OQ));
        if (__builtin_expect(fallback != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                out[i + lane] = log_hypergeom_pmf_scalar(Ns[i + lane], Ks[i + lane], ns[i + lane], ks[i + lane]);
            }
            continue;
        }

        const __m256d c1 = detail::log_binom_core_avx2(vK, vk);
        const __m256d c2 = detail::log_binom_core_avx2(vNK, vnk);
        const __m256d c3 = detail::log_binom_core_avx2(vN, vn);
        _mm256_storeu_pd(out + i, _mm256_sub_pd(_mm256_add_pd(c1, c2), c3));
    }
    for (; i < n_elem; ++i) {
        out[i] = log_hypergeom_pmf_scalar(Ns[i], Ks[i], ns[i], ks[i]);
    }
}

// 6. Fused, cancellation-free Batch AVX2 evaluation of Negative Binomial log-PMF:
//    ln P(X = k | r, p) = ln C(k + r - 1, k) + r * ln(p) + k * ln(1 - p).
// Fast path: k >= 10.0, r >= 11.0, 0 < p < 1.
inline void log_negbinom_pmf_batch_avx2(const double* __restrict ks,
                                        const double* __restrict rs,
                                        const double* __restrict ps,
                                        double* __restrict out,
                                        std::size_t n_elem) noexcept {
    const __m256d vmin_k = _mm256_set1_pd(10.0);
    const __m256d vmin_r = _mm256_set1_pd(11.0);
    const __m256d vzero  = _mm256_set1_pd(0.0);
    const __m256d vone   = _mm256_set1_pd(1.0);

    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vk = _mm256_loadu_pd(ks + i);
        const __m256d vr = _mm256_loadu_pd(rs + i);
        const __m256d vp = _mm256_loadu_pd(ps + i);

        const __m256d bad1 = _mm256_or_pd(_mm256_cmp_pd(vk, vmin_k, _CMP_LT_OQ),
                                          _mm256_cmp_pd(vr, vmin_r, _CMP_LT_OQ));
        const __m256d bad2 = _mm256_or_pd(_mm256_cmp_pd(vp, vzero, _CMP_LE_OQ),
                                          _mm256_cmp_pd(vp, vone, _CMP_GE_OQ));
        const int fallback = _mm256_movemask_pd(_mm256_or_pd(bad1, bad2));
        if (__builtin_expect(fallback != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                out[i + lane] = log_negbinom_pmf_scalar(ks[i + lane], rs[i + lane], ps[i + lane]);
            }
            continue;
        }

        const __m256d vn    = _mm256_add_pd(vk, _mm256_sub_pd(vr, vone));
        const __m256d vcomb = detail::log_binom_core_avx2(vn, vk);
        const __m256d vlp   = detail::fast_log_avx2(vp);
        const __m256d vl1mp = detail::fast_log_avx2(_mm256_sub_pd(vone, vp));
        const __m256d vres  = _mm256_add_pd(vcomb, _mm256_fmadd_pd(vr, vlp, _mm256_mul_pd(vk, vl1mp)));
        _mm256_storeu_pd(out + i, vres);
    }
    for (; i < n_elem; ++i) {
        out[i] = log_negbinom_pmf_scalar(ks[i], rs[i], ps[i]);
    }
}

// 7. Fused, cancellation-free Batch AVX2 evaluation of Beta-Binomial log-PMF:
//    ln P(X = k | n, alpha, beta) = ln C(n, k) + ln B(k + alpha, n - k + beta) - ln B(alpha, beta).
// Fast path: k >= 10, (n - k) >= 10, alpha >= 11, beta >= 11.
inline void log_betabinom_pmf_batch_avx2(const double* __restrict ns,
                                         const double* __restrict ks,
                                         const double* __restrict alphas,
                                         const double* __restrict betas,
                                         double* __restrict out,
                                         std::size_t n_elem) noexcept {
    const __m256d vmin_k = _mm256_set1_pd(10.0);
    const __m256d vmin_a = _mm256_set1_pd(11.0);
    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vn  = _mm256_loadu_pd(ns + i);
        const __m256d vk  = _mm256_loadu_pd(ks + i);
        const __m256d va  = _mm256_loadu_pd(alphas + i);
        const __m256d vb  = _mm256_loadu_pd(betas + i);
        const __m256d vnk = _mm256_sub_pd(vn, vk);

        const __m256d bad_k = _mm256_cmp_pd(_mm256_min_pd(vk, vnk), vmin_k, _CMP_LT_OQ);
        const __m256d bad_a = _mm256_cmp_pd(_mm256_min_pd(va, vb), vmin_a, _CMP_LT_OQ);
        const int fallback  = _mm256_movemask_pd(_mm256_or_pd(bad_k, bad_a));
        if (__builtin_expect(fallback != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) {
                out[i + lane] = log_betabinom_pmf_scalar(ns[i + lane], ks[i + lane], alphas[i + lane], betas[i + lane]);
            }
            continue;
        }

        const __m256d c_bin = detail::log_binom_core_avx2(vn, vk);
        const __m256d b_num = detail::log_beta_core_avx2(_mm256_add_pd(vk, va), _mm256_add_pd(vnk, vb));
        const __m256d b_den = detail::log_beta_core_avx2(va, vb);
        _mm256_storeu_pd(out + i, _mm256_add_pd(c_bin, _mm256_sub_pd(b_num, b_den)));
    }
    for (; i < n_elem; ++i) {
        out[i] = log_betabinom_pmf_scalar(ns[i], ks[i], alphas[i], betas[i]);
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

inline void log_hypergeom_pmf_batch_avx2(const double* __restrict Ns,
                                         const double* __restrict Ks,
                                         const double* __restrict ns,
                                         const double* __restrict ks,
                                         double* __restrict out,
                                         std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = log_hypergeom_pmf_scalar(Ns[i], Ks[i], ns[i], ks[i]);
}

inline void log_negbinom_pmf_batch_avx2(const double* __restrict ks,
                                        const double* __restrict rs,
                                        const double* __restrict ps,
                                        double* __restrict out,
                                        std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = log_negbinom_pmf_scalar(ks[i], rs[i], ps[i]);
}

inline void log_betabinom_pmf_batch_avx2(const double* __restrict ns,
                                         const double* __restrict ks,
                                         const double* __restrict alphas,
                                         const double* __restrict betas,
                                         double* __restrict out,
                                         std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = log_betabinom_pmf_scalar(ns[i], ks[i], alphas[i], betas[i]);
}

#endif

} // namespace jiju
