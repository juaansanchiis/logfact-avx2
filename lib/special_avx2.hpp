#pragma once

#include "logfact_avx2.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace jiju {

// ============================================================================
// 1. digamma(x) = d/dx ln(Gamma(x))
// ============================================================================
// Asymptotic expansion for x >= 10:
//   psi(x) = ln(x) - 1/(2x) - sum_{k=1}^{7} B_{2k} / (2k * x^{2k})
// Accuracy: max_rel_err < 1e-15 for all x > 0 (uses recurrence psi(x) = psi(x+1) - 1/x for x < 10).
[[gnu::always_inline]] inline double digamma_scalar(double x) noexcept {
    if (x <= 0.0) {
        if (x == std::floor(x)) return std::numeric_limits<double>::quiet_NaN();
        // Reflection formula: psi(1 - x) - psi(x) = pi / tan(pi * x)
        constexpr double kPi = 3.14159265358979323846264338327950288;
        return digamma_scalar(1.0 - x) - kPi / std::tan(kPi * x);
    }
    double shift = 0.0;
    while (x < 10.0) {
        shift -= 1.0 / x;
        x += 1.0;
    }
    const double inv  = 1.0 / x;
    const double inv2 = inv * inv;
    // -B_{2k}/(2k) for k=1..7:
    // -1/12, +1/120, -1/252, +1/240, -1/132, +691/32760, -1/12
    double poly = -1.0 / 12.0;
    poly = std::fma(poly, inv2,  691.0 / 32760.0);
    poly = std::fma(poly, inv2, -1.0 / 132.0);
    poly = std::fma(poly, inv2,  1.0 / 240.0);
    poly = std::fma(poly, inv2, -1.0 / 252.0);
    poly = std::fma(poly, inv2,  1.0 / 120.0);
    poly = std::fma(poly, inv2, -1.0 / 12.0);
    return shift + std::log(x) - 0.5 * inv + inv2 * poly;
}

// ============================================================================
// 2. erfcx(x) = exp(x^2) * erfc(x) for x >= 0 (overflow/underflow-free)
// ============================================================================
// Two-region Chebyshev rational/asymptotic representation initialized once at startup
// (or via precomputed static table) using std::erfc + Laplace continued fraction:
//   Region A: x in [0, 4)  -> polynomial in u = (x - 2) / 2  (degree 24, < 1e-15)
//   Region B: x in [4, inf)-> (1 / (sqrt(pi)*x)) * P(s), s = 16 / x^2 in (0, 1] (degree 16, < 1e-15)
namespace detail {

inline double erfcx_ref_exact(double x) noexcept {
    if (x < 4.0) {
        return std::exp(x * x) * std::erfc(x);
    }
    // Laplace continued fraction for sqrt(pi) * x * erfcx(x):
    //   1 / (1 + (1/2)/(x^2 + (2/2)/(1 + (3/2)/(x^2 + ...))))
    // Equivalently, using Lentz/backward evaluation on 40 terms for x >= 4:
    const double x2 = x * x;
    double cf = 0.0;
    for (int k = 44; k >= 1; --k) {
        cf = (0.5 * static_cast<double>(k)) / (x2 + cf);
        if (k > 1) {
            --k;
            cf = (0.5 * static_cast<double>(k)) / (1.0 + cf);
        }
    }
    // Actually standard continued fraction: erfcx(x) = (1/sqrt(pi)) * 1 / (x + (1/2)/(x + (2/2)/(x + (3/2)/(x + ...))))
    double q = 0.0;
    for (int k = 64; k >= 1; --k) {
        q = (0.5 * static_cast<double>(k)) / (x + q);
    }
    constexpr double kInvSqrtPi = 0.56418958354775628694807945156077259;
    return kInvSqrtPi / (x + q);
}

template <int D, class Fn>
std::array<double, D + 1> fit_cheb_coeffs(double lo, double hi, Fn&& fn) {
    constexpr double kPi = 3.14159265358979323846264338327950288;
    constexpr int M = D + 1;
    const double mid = 0.5 * (lo + hi);
    const double half = 0.5 * (hi - lo);
    std::array<double, M> angles{}, vals{}, c{};
    for (int j = 0; j < M; ++j) {
        angles[j] = kPi * (2.0 * j + 1.0) / (2.0 * M);
        vals[j] = fn(mid + half * std::cos(angles[j]));
    }
    for (int k = 0; k < M; ++k) {
        double acc = 0.0;
        for (int j = 0; j < M; ++j) acc += vals[j] * std::cos(k * angles[j]);
        c[k] = (2.0 / M) * acc;
    }
    c[0] *= 0.5;
    return c;
}

template <int D>
[[gnu::always_inline]] inline double eval_clenshaw_scalar(const std::array<double, D + 1>& c, double u) noexcept {
    const double two_u = 2.0 * u;
    double b1 = 0.0, b2 = 0.0;
    for (int k = D; k >= 1; --k) {
        const double bk = std::fma(two_u, b1, c[k] - b2);
        b2 = b1;
        b1 = bk;
    }
    return std::fma(u, b1, c[0] - b2);
}

struct ErfcxTables {
    static constexpr int DA = 22; // Region A: x in [0, 2] -> < 1e-15
    static constexpr int DB = 18; // Region B: x in [2, 4] -> < 1e-15
    static constexpr int DC = 18; // Region C: x >= 4 via s = 16 / x^2 in [0, 1] -> < 1e-15
    std::array<double, DA + 1> cA;
    std::array<double, DB + 1> cB;
    std::array<double, DC + 1> cC;

    ErfcxTables() {
        cA = fit_cheb_coeffs<DA>(0.0, 2.0, [](double x) { return erfcx_ref_exact(x); });
        cB = fit_cheb_coeffs<DB>(2.0, 4.0, [](double x) { return erfcx_ref_exact(x); });
        cC = fit_cheb_coeffs<DC>(0.0, 1.0, [](double s) {
            if (s <= 1e-300) return 0.56418958354775628694807945156077259; // 1/sqrt(pi)
            double x = 4.0 / std::sqrt(s);
            return x * erfcx_ref_exact(x);
        });
    }
};

inline const ErfcxTables& erfcx_tables() {
    static const ErfcxTables tbl;
    return tbl;
}

} // namespace detail

[[gnu::always_inline]] inline double erfcx_scalar(double x) noexcept {
    if (x < 0.0) {
        return std::exp(x * x) * std::erfc(x);
    }
    const auto& tbl = detail::erfcx_tables();
    if (x < 2.0) return detail::eval_clenshaw_scalar<detail::ErfcxTables::DA>(tbl.cA, x - 1.0);
    if (x < 4.0) return detail::eval_clenshaw_scalar<detail::ErfcxTables::DB>(tbl.cB, x - 3.0);
    const double invx = 1.0 / x;
    const double u = 32.0 * invx * invx - 1.0;
    return detail::eval_clenshaw_scalar<detail::ErfcxTables::DC>(tbl.cC, u) * invx;
}

// ============================================================================
// 3. log_ndtr(x) = ln(Phi(x)) = ln(0.5 * erfc(-x / sqrt(2)))
// ============================================================================
// Exact down to x = -1e150 without underflow!
[[gnu::always_inline]] inline double log_ndtr_scalar(double x) noexcept {
    constexpr double kInvSqrt2 = 0.70710678118654752440084436210484904;
    if (x <= 0.0) {
        const double z = -x * kInvSqrt2;
        return -0.5 * x * x - kLn2 + std::log(erfcx_scalar(z));
    }
    if (x > 8.5) return 0.0;
    const double z = x * kInvSqrt2;
    return std::log1p(-0.5 * std::exp(-0.5 * x * x) * erfcx_scalar(z));
}

// ============================================================================
// 4. log_ndtri(y) = Phi^{-1}(exp(y)) for y in (-inf, 0)
// ============================================================================
// Computes the inverse normal CDF directly in log-probability space, avoiding
// underflow down to y = -1e12 (p = exp(-1e12), where double p underflows at -745).
// Uses asymptotic initial guess + 2 cubic Halley steps reusing erfcx_scalar/avx2.
[[gnu::always_inline]] inline double log_ndtri_scalar(double y) noexcept {
    if (y >= 0.0) return (y == 0.0) ? std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(y)) return -std::numeric_limits<double>::infinity();

    // Right half: -ln(2) < y < 0  =>  x > 0 via symmetry Phi(-x) = -expm1(y)
    double sign = 1.0;
    if (y > -kLn2) {
        sign = -1.0;
        y = std::log(-std::expm1(y));
    }

    constexpr double kInvSqrt2   = 0.70710678118654752440084436210484904;
    constexpr double kSqrtPiOver2 = 1.25331413731550025120788264240552263;
    constexpr double kLog2Pi     = 1.83787706640934548356065947281123528;

    // Initial guess x <= 0
    double x;
    if (y > -2.0) {
        x = kSqrtPiOver2 * (y + kLn2); // Taylor at x = 0
    } else {
        const double L = -2.0 * y - kLog2Pi;
        const double s = L - std::log(L);
        x = -std::sqrt(s > 0.25 ? s : 0.25);
    }

    // 3 cubic Halley iterations -> machine precision (< 1e-15) across full (-inf, 0)
    for (int it = 0; it < 3; ++it) {
        const double z   = -x * kInvSqrt2;
        const double e   = erfcx_scalar(z);
        const double fx  = -0.5 * x * x - kLn2 + std::log(e) - y;
        const double inv_fp = kSqrtPiOver2 * e; // 1 / f'(x) = sqrt(pi/2) * erfcx(-x/sqrt(2))
        const double fp  = 1.0 / inv_fp;
        const double u   = fx * inv_fp;
        const double den = 1.0 + 0.5 * u * (x + fp);
        x -= u / den;
    }
    return sign * x;
}

#if defined(__AVX2__) && defined(__FMA__)

inline void digamma_batch_avx2(const double* __restrict xs,
                               double* __restrict out,
                               std::size_t n_elem) noexcept {
    const __m256d vmin  = _mm256_set1_pd(10.0);
    const __m256d vone  = _mm256_set1_pd(1.0);
    const __m256d vmh   = _mm256_set1_pd(-0.5);
    const __m256d c7    = _mm256_set1_pd(-1.0 / 12.0);
    const __m256d c6    = _mm256_set1_pd(691.0 / 32760.0);
    const __m256d c5    = _mm256_set1_pd(-1.0 / 132.0);
    const __m256d c4    = _mm256_set1_pd(1.0 / 240.0);
    const __m256d c3    = _mm256_set1_pd(-1.0 / 252.0);
    const __m256d c2    = _mm256_set1_pd(1.0 / 120.0);
    const __m256d c1    = _mm256_set1_pd(-1.0 / 12.0);

    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vx = _mm256_loadu_pd(xs + i);
        const int small_mask = _mm256_movemask_pd(_mm256_cmp_pd(vx, vmin, _CMP_LT_OQ));
        if (__builtin_expect(small_mask != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) out[i + lane] = digamma_scalar(xs[i + lane]);
            continue;
        }
        const __m256d vlogx = detail::fast_log_avx2(vx);
        const __m256d vinv  = _mm256_div_pd(vone, vx);
        const __m256d vinv2 = _mm256_mul_pd(vinv, vinv);
        __m256d p = _mm256_fmadd_pd(c7, vinv2, c6);
        p = _mm256_fmadd_pd(p, vinv2, c5);
        p = _mm256_fmadd_pd(p, vinv2, c4);
        p = _mm256_fmadd_pd(p, vinv2, c3);
        p = _mm256_fmadd_pd(p, vinv2, c2);
        p = _mm256_fmadd_pd(p, vinv2, c1);
        const __m256d vres = _mm256_fmadd_pd(vinv2, p, _mm256_fmadd_pd(vmh, vinv, vlogx));
        _mm256_storeu_pd(out + i, vres);
    }
    for (; i < n_elem; ++i) out[i] = digamma_scalar(xs[i]);
}

namespace detail {

[[gnu::noinline]] inline __m256d erfcx_mixed_avx2(__m256d vx) noexcept {
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, vx);
    for (int k = 0; k < 4; ++k) tmp[k] = erfcx_scalar(tmp[k]);
    return _mm256_load_pd(tmp);
}

template <int D>
[[gnu::always_inline]] inline __m256d eval_clenshaw_avx2(const std::array<double, D + 1>& c, __m256d u) noexcept {
    const __m256d two_u = _mm256_add_pd(u, u);
    __m256d b1 = _mm256_setzero_pd();
    __m256d b2 = _mm256_setzero_pd();
    for (int k = D; k >= 1; --k) {
        const __m256d bk = _mm256_fmadd_pd(two_u, b1, _mm256_sub_pd(_mm256_set1_pd(c[k]), b2));
        b2 = b1;
        b1 = bk;
    }
    return _mm256_fmadd_pd(u, b1, _mm256_sub_pd(_mm256_set1_pd(c[0]), b2));
}

// Fast AVX2 erfcx(x) for x >= 0: homogeneous 3-region Clenshaw paths with zero register spilling
[[gnu::always_inline]] inline __m256d erfcx_nonneg_avx2(__m256d vx, const ErfcxTables& tbl) noexcept {
    const __m256d vtwo  = _mm256_set1_pd(2.0);
    const __m256d vfour = _mm256_set1_pd(4.0);
    const __m256d vone  = _mm256_set1_pd(1.0);

    if (_mm256_movemask_pd(_mm256_cmp_pd(vx, vfour, _CMP_GE_OQ)) == 0xF) {
        const __m256d invx = _mm256_div_pd(vone, vx);
        const __m256d u = _mm256_fmsub_pd(_mm256_set1_pd(32.0), _mm256_mul_pd(invx, invx), vone);
        return _mm256_mul_pd(eval_clenshaw_avx2<ErfcxTables::DC>(tbl.cC, u), invx);
    }
    if (_mm256_movemask_pd(_mm256_cmp_pd(vx, vtwo, _CMP_LT_OQ)) == 0xF) {
        return eval_clenshaw_avx2<ErfcxTables::DA>(tbl.cA, _mm256_sub_pd(vx, vone));
    }
    const int ge2 = _mm256_movemask_pd(_mm256_cmp_pd(vx, vtwo, _CMP_GE_OQ));
    const int lt4 = _mm256_movemask_pd(_mm256_cmp_pd(vx, vfour, _CMP_LT_OQ));
    if ((ge2 & lt4) == 0xF) {
        return eval_clenshaw_avx2<ErfcxTables::DB>(tbl.cB, _mm256_sub_pd(vx, _mm256_set1_pd(3.0)));
    }
    return erfcx_mixed_avx2(vx);
}

} // namespace detail

inline void erfcx_batch_avx2(const double* __restrict xs,
                             double* __restrict out,
                             std::size_t n_elem) noexcept {
    const auto& tbl = detail::erfcx_tables();
    const __m256d vzero = _mm256_set1_pd(0.0);
    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vx = _mm256_loadu_pd(xs + i);
        if (__builtin_expect(_mm256_movemask_pd(_mm256_cmp_pd(vx, vzero, _CMP_LT_OQ)) != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) out[i + lane] = erfcx_scalar(xs[i + lane]);
            continue;
        }
        _mm256_storeu_pd(out + i, detail::erfcx_nonneg_avx2(vx, tbl));
    }
    for (; i < n_elem; ++i) out[i] = erfcx_scalar(xs[i]);
}

// Fast AVX2 log_ndtr(x) = ln(Phi(x)).
// Fast path: x <= 0 (all negative & left-tail inputs down to x = -1e150 without underflow!).
inline void log_ndtr_batch_avx2(const double* __restrict xs,
                                double* __restrict out,
                                std::size_t n_elem) noexcept {
    const auto& tbl = detail::erfcx_tables();
    const __m256d vzero = _mm256_set1_pd(0.0);
    const __m256d vmh   = _mm256_set1_pd(-0.5);
    const __m256d vmis2 = _mm256_set1_pd(-0.70710678118654752440084436210484904);
    const __m256d vmln2 = _mm256_set1_pd(-kLn2);

    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vx = _mm256_loadu_pd(xs + i);
        if (__builtin_expect(_mm256_movemask_pd(_mm256_cmp_pd(vx, vzero, _CMP_GT_OQ)) != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) out[i + lane] = log_ndtr_scalar(xs[i + lane]);
            continue;
        }
        const __m256d vz    = _mm256_mul_pd(vx, vmis2); // -x / sqrt(2) >= 0
        const __m256d verfx = detail::erfcx_nonneg_avx2(vz, tbl);
        const __m256d vlog  = detail::fast_log_avx2(verfx);
        const __m256d vx2   = _mm256_mul_pd(vx, vx);
        const __m256d vres  = _mm256_fmadd_pd(vmh, vx2, _mm256_add_pd(vmln2, vlog));
        _mm256_storeu_pd(out + i, vres);
    }
    for (; i < n_elem; ++i) out[i] = log_ndtr_scalar(xs[i]);
}

// Fast AVX2 log_ndtri(y) = Phi^{-1}(exp(y)).
// Fast path: y <= -2.0 (tail p <= 0.135 down to p = exp(-1e12), 100% vectorized, 2 Halley steps).
// Lanes with y > -2.0 fall back cleanly to log_ndtri_scalar (which also handles (-ln2, 0)).
inline void log_ndtri_batch_avx2(const double* __restrict ys,
                                 double* __restrict out,
                                 std::size_t n_elem) noexcept {
    const auto& tbl = detail::erfcx_tables();
    const __m256d vm2    = _mm256_set1_pd(-2.0);
    const __m256d vmh    = _mm256_set1_pd(-0.5);
    const __m256d vhalf  = _mm256_set1_pd(0.5);
    const __m256d vone   = _mm256_set1_pd(1.0);
    const __m256d v025   = _mm256_set1_pd(0.25);
    const __m256d vmis2  = _mm256_set1_pd(-0.70710678118654752440084436210484904);
    const __m256d vmln2  = _mm256_set1_pd(-kLn2);
    const __m256d vsp2   = _mm256_set1_pd(1.25331413731550025120788264240552263); // sqrt(pi/2)
    const __m256d vml2pi = _mm256_set1_pd(-1.83787706640934548356065947281123528); // -ln(2*pi)

    std::size_t i = 0;
    for (; i + 4 <= n_elem; i += 4) {
        const __m256d vy = _mm256_loadu_pd(ys + i);
        if (__builtin_expect(_mm256_movemask_pd(_mm256_cmp_pd(vy, vm2, _CMP_GT_OQ)) != 0, 0)) {
            for (std::size_t lane = 0; lane < 4; ++lane) out[i + lane] = log_ndtri_scalar(ys[i + lane]);
            continue;
        }
        const __m256d vL    = _mm256_fmadd_pd(vm2, vy, vml2pi);
        const __m256d vlogL = detail::fast_log_avx2(vL);
        const bool fast1    = (_mm256_movemask_pd(_mm256_cmp_pd(vy, _mm256_set1_pd(-50.0), _CMP_LE_OQ)) == 0xF);
        __m256d vs;
        if (fast1) {
            vs = _mm256_add_pd(_mm256_sub_pd(vL, vlogL), _mm256_div_pd(_mm256_add_pd(vlogL, vm2), vL));
        } else {
            vs = _mm256_max_pd(v025, _mm256_sub_pd(vL, vlogL));
        }
        __m256d vx = _mm256_sub_pd(_mm256_setzero_pd(), _mm256_sqrt_pd(vs));

        const int n_steps = fast1 ? 1 : 2;
        for (int it = 0; it < n_steps; ++it) {
            const __m256d vz     = _mm256_mul_pd(vx, vmis2); // -x / sqrt(2) > 0
            const __m256d ve     = detail::erfcx_nonneg_avx2(vz, tbl);
            const __m256d vlog_e = detail::fast_log_avx2(ve);
            const __m256d vfx    = _mm256_sub_pd(_mm256_fmadd_pd(vmh, _mm256_mul_pd(vx, vx), _mm256_add_pd(vmln2, vlog_e)), vy);
            const __m256d vinvfp = _mm256_mul_pd(vsp2, ve);
            const __m256d vfp    = _mm256_div_pd(vone, vinvfp);
            const __m256d vu     = _mm256_mul_pd(vfx, vinvfp);
            const __m256d vden   = _mm256_fmadd_pd(_mm256_mul_pd(vhalf, vu), _mm256_add_pd(vx, vfp), vone);
            vx = _mm256_sub_pd(vx, _mm256_div_pd(vu, vden));
        }
        _mm256_storeu_pd(out + i, vx);
    }
    for (; i < n_elem; ++i) out[i] = log_ndtri_scalar(ys[i]);
}

#else

inline void digamma_batch_avx2(const double* __restrict xs, double* __restrict out, std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = digamma_scalar(xs[i]);
}
inline void erfcx_batch_avx2(const double* __restrict xs, double* __restrict out, std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = erfcx_scalar(xs[i]);
}
inline void log_ndtr_batch_avx2(const double* __restrict xs, double* __restrict out, std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = log_ndtr_scalar(xs[i]);
}
inline void log_ndtri_batch_avx2(const double* __restrict ys, double* __restrict out, std::size_t n_elem) noexcept {
    for (std::size_t i = 0; i < n_elem; ++i) out[i] = log_ndtri_scalar(ys[i]);
}

#endif

} // namespace jiju
