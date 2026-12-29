#include "../lib/logfact_avx2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <immintrin.h>
#include <iostream>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

// Estrin-evaluated fast_log_avx2 (breaks 10-FMA serial chain into 4-level tree!)
[[gnu::always_inline]] inline __m256d fast_log_estrin_avx2(__m256d x) noexcept {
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
    const __m256d t4   = _mm256_mul_pd(t2, t2);
    const __m256d t8   = _mm256_mul_pd(t4, t4);

    // 10 terms c0..c9 in t2 via Estrin tree
    __m256d p01 = _mm256_fmadd_pd(_mm256_set1_pd(2.0 / 3.0),  t2, _mm256_set1_pd(2.0));
    __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(2.0 / 7.0),  t2, _mm256_set1_pd(2.0 / 5.0));
    __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(2.0 / 11.0), t2, _mm256_set1_pd(2.0 / 9.0));
    __m256d p67 = _mm256_fmadd_pd(_mm256_set1_pd(2.0 / 15.0), t2, _mm256_set1_pd(2.0 / 13.0));
    __m256d p89 = _mm256_fmadd_pd(_mm256_set1_pd(2.0 / 19.0), t2, _mm256_set1_pd(2.0 / 17.0));

    __m256d q03 = _mm256_fmadd_pd(p23, t4, p01);
    __m256d q47 = _mm256_fmadd_pd(p67, t4, p45);
    __m256d p   = _mm256_fmadd_pd(_mm256_fmadd_pd(p89, t8, q47), t8, q03); // wait: t^8 * (q47 + t^8 * p89)

    return _mm256_fmadd_pd(e_dbl, _mm256_set1_pd(jiju::kLn2), _mm256_mul_pd(t, p));
}

// Estrin-evaluated artanh_tail (16 terms c0..c15 -> 4-level binary tree!)
[[gnu::always_inline]] inline __m256d artanh_tail_estrin_avx2(__m256d t2) noexcept {
    const __m256d t4  = _mm256_mul_pd(t2, t2);
    const __m256d t8  = _mm256_mul_pd(t4, t4);
    const __m256d t16 = _mm256_mul_pd(t8, t8);

    __m256d a0 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 5.0),  t2, _mm256_set1_pd(1.0 / 3.0));
    __m256d a1 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 9.0),  t2, _mm256_set1_pd(1.0 / 7.0));
    __m256d a2 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 13.0), t2, _mm256_set1_pd(1.0 / 11.0));
    __m256d a3 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 17.0), t2, _mm256_set1_pd(1.0 / 15.0));
    __m256d a4 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 21.0), t2, _mm256_set1_pd(1.0 / 19.0));
    __m256d a5 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 25.0), t2, _mm256_set1_pd(1.0 / 23.0));
    __m256d a6 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 29.0), t2, _mm256_set1_pd(1.0 / 27.0));
    __m256d a7 = _mm256_fmadd_pd(_mm256_set1_pd(1.0 / 33.0), t2, _mm256_set1_pd(1.0 / 31.0));

    __m256d b0 = _mm256_fmadd_pd(a1, t4, a0);
    __m256d b1 = _mm256_fmadd_pd(a3, t4, a2);
    __m256d b2 = _mm256_fmadd_pd(a5, t4, a4);
    __m256d b3 = _mm256_fmadd_pd(a7, t4, a6);

    __m256d c0 = _mm256_fmadd_pd(b1, t8, b0);
    __m256d c1 = _mm256_fmadd_pd(b3, t8, b2);
    return _mm256_fmadd_pd(c1, t16, c0);
}

void logfact_estrin_batch(const double* __restrict xs, double* __restrict out, std::size_t n) noexcept {
    const __m256d vhalf = _mm256_set1_pd(0.5);
    const __m256d vone  = _mm256_set1_pd(1.0);
    const __m256d vhl2p = _mm256_set1_pd(jiju::kHalfLog2Pi);
    for (std::size_t i = 0; i + 4 <= n; i += 4) {
        __m256d vn = _mm256_loadu_pd(xs + i);
        __m256d vx = _mm256_add_pd(vn, vhalf);
        __m256d vl = fast_log_estrin_avx2(vx);
        __m256d vc = jiju::detail::stirling3_corr_avx2(_mm256_div_pd(vone, vx));
        __m256d vr = _mm256_add_pd(_mm256_fmsub_pd(vx, vl, vx), _mm256_add_pd(vhl2p, vc));
        _mm256_storeu_pd(out + i, vr);
    }
}

void log_binom_estrin_batch(const double* __restrict ns, const double* __restrict ks, double* __restrict out, std::size_t n) noexcept {
    const __m256d vhalf = _mm256_set1_pd(0.5);
    const __m256d vone  = _mm256_set1_pd(1.0);
    const __m256d vhl2p = _mm256_set1_pd(jiju::kHalfLog2Pi);
    for (std::size_t i = 0; i + 4 <= n; i += 4) {
        __m256d vn  = _mm256_loadu_pd(ns + i);
        __m256d vk  = _mm256_loadu_pd(ks + i);
        __m256d vnk = _mm256_sub_pd(vn, vk);
        __m256d vks = _mm256_min_pd(vk, vnk);
        __m256d vB  = _mm256_max_pd(vk, vnk);

        __m256d vxB = _mm256_add_pd(vB, vhalf);
        __m256d vxA = _mm256_add_pd(vxB, vks);
        __m256d vt  = _mm256_div_pd(vks, _mm256_add_pd(vxA, vxB));
        __m256d vt2 = _mm256_mul_pd(vt, vt);
        __m256d vs  = artanh_tail_estrin_avx2(vt2);
        __m256d vpoly = _mm256_fmsub_pd(_mm256_mul_pd(_mm256_sub_pd(vone, vt), vt2), vs, vt);
        __m256d vlogA = fast_log_estrin_avx2(vxA);
        __m256d vcorr = _mm256_sub_pd(jiju::detail::stirling3_corr_avx2(_mm256_div_pd(vone, vxA)),
                                      jiju::detail::stirling3_corr_avx2(_mm256_div_pd(vone, vxB)));
        __m256d vdiff = _mm256_fmadd_pd(vks, _mm256_add_pd(vlogA, vpoly), vcorr);

        __m256d vxK = _mm256_add_pd(vks, vhalf);
        __m256d vlK = fast_log_estrin_avx2(vxK);
        __m256d vcK = jiju::detail::stirling3_corr_avx2(_mm256_div_pd(vone, vxK));
        __m256d lfk = _mm256_add_pd(_mm256_fmsub_pd(vxK, vlK, vxK), _mm256_add_pd(vhl2p, vcK));
        _mm256_storeu_pd(out + i, _mm256_sub_pd(vdiff, lfk));
    }
}

template <class Fn>
double bench_ns(std::size_t n, int reps, double* out, Fn&& fn) {
    fn();
    double sink = 0.0;
    auto t0 = Clock::now();
    for (int r = 0; r < reps; ++r) { fn(); sink += out[r & (n - 1)]; }
    auto t1 = Clock::now();
    volatile double keep = sink; (void)keep;
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(reps) * static_cast<double>(n));
}

} // namespace

int main() {
    constexpr std::size_t N = 4096;
    std::vector<double> xs(N), ks(N), out_h(N), out_e(N);
    for (std::size_t i = 0; i < N; ++i) {
        xs[i] = 1000.0 + 1000.0 * (static_cast<double>(i) / (N - 1));
        ks[i] = xs[i] * (0.25 + 0.5 * std::fmod(static_cast<double>(i) * 0.0041, 1.0));
    }

    double lf_h = bench_ns(N, 500, out_h.data(), [&]() { jiju::logfact_stirling3_batch_avx2(xs.data(), out_h.data(), N); });
    double lf_e = bench_ns(N, 500, out_e.data(), [&]() { logfact_estrin_batch(xs.data(), out_e.data(), N); });
    double max_diff_lf = 0.0;
    for (std::size_t i = 0; i < N; ++i) max_diff_lf = std::max(max_diff_lf, std::abs(out_h[i] - out_e[i]) / std::abs(out_h[i]));

    double lb_h = bench_ns(N, 500, out_h.data(), [&]() { jiju::log_binom_batch_avx2(xs.data(), ks.data(), out_h.data(), N); });
    double lb_e = bench_ns(N, 500, out_e.data(), [&]() { log_binom_estrin_batch(xs.data(), ks.data(), out_e.data(), N); });
    double max_diff_lb = 0.0;
    for (std::size_t i = 0; i < N; ++i) max_diff_lb = std::max(max_diff_lb, std::abs(out_h[i] - out_e[i]) / std::abs(out_h[i]));

    std::cout << std::fixed << std::setprecision(3)
              << "logfact : Horner=" << lf_h << " ns/op | Estrin=" << lf_e << " ns/op | gain=" << (100.0 * (lf_h - lf_e) / lf_h) << "% | max_rel_diff=" << std::scientific << max_diff_lf << "\n"
              << std::fixed
              << "log_binom: Horner=" << lb_h << " ns/op | Estrin=" << lb_e << " ns/op | gain=" << (100.0 * (lb_h - lb_e) / lb_h) << "% | max_rel_diff=" << std::scientific << max_diff_lb << "\n";
    return 0;
}
