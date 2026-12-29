#include "../lib/logfact_avx2.hpp"
#include "../lib/special_avx2.hpp"

#include <cstddef>

#if defined(_WIN32)
#define JIJU_API extern "C" __declspec(dllexport)
#else
#define JIJU_API extern "C" __attribute__((visibility("default")))
#endif

JIJU_API void jiju_logfact(const double* x, double* out, std::size_t n) noexcept {
    jiju::logfact_stirling3_batch_avx2(x, out, n);
}

JIJU_API void jiju_log_binom(const double* n_arr, const double* k_arr, double* out, std::size_t n) noexcept {
    jiju::log_binom_batch_avx2(n_arr, k_arr, out, n);
}

JIJU_API void jiju_log_beta(const double* a, const double* b, double* out, std::size_t n) noexcept {
    jiju::log_beta_batch_avx2(a, b, out, n);
}

JIJU_API void jiju_log_poisson_pmf(const double* k, const double* lam, double* out, std::size_t n) noexcept {
    jiju::log_poisson_pmf_batch_avx2(k, lam, out, n);
}

JIJU_API void jiju_log_hypergeom_pmf(const double* N, const double* K, const double* n_draw, const double* k,
                                     double* out, std::size_t n) noexcept {
    jiju::log_hypergeom_pmf_batch_avx2(N, K, n_draw, k, out, n);
}

JIJU_API void jiju_log_negbinom_pmf(const double* k, const double* r, const double* p, double* out, std::size_t n) noexcept {
    jiju::log_negbinom_pmf_batch_avx2(k, r, p, out, n);
}

JIJU_API void jiju_log_betabinom_pmf(const double* n_tr, const double* k, const double* a, const double* b,
                                     double* out, std::size_t n) noexcept {
    jiju::log_betabinom_pmf_batch_avx2(n_tr, k, a, b, out, n);
}

JIJU_API void jiju_digamma(const double* x, double* out, std::size_t n) noexcept {
    jiju::digamma_batch_avx2(x, out, n);
}

JIJU_API void jiju_erfcx(const double* x, double* out, std::size_t n) noexcept {
    jiju::erfcx_batch_avx2(x, out, n);
}

JIJU_API void jiju_log_ndtr(const double* x, double* out, std::size_t n) noexcept {
    jiju::log_ndtr_batch_avx2(x, out, n);
}

JIJU_API void jiju_log_ndtri(const double* y, double* out, std::size_t n) noexcept {
    jiju::log_ndtri_batch_avx2(y, out, n);
}
