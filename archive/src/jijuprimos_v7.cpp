#include <boost/math/constants/constants.hpp>
#include <boost/multiprecision/cpp_int.hpp>
#include <boost/multiprecision/mpfr.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

using boost::multiprecision::mpfr_float;
using BigInt = boost::multiprecision::cpp_int;

namespace {

using Clock = std::chrono::high_resolution_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int estimate_digits(int n_max, int m, int guard = 180) {
    double log10_fact = std::lgamma(static_cast<double>(n_max) + 1.0) / std::log(10.0);
    return static_cast<int>(std::ceil(log10_fact)) + m + guard;
}

unsigned digits_to_bits(int digits) {
    return static_cast<unsigned>(std::ceil(digits * 3.3219280948873626)) + 64U;
}

bool is_prime_audit(int n) {
    if (n < 2) return false;
    if (n == 2 || n == 3) return true;
    if (n % 2 == 0 || n % 3 == 0) return false;
    for (int i = 5; i * i <= n; i += 6) {
        if (n % i == 0 || n % (i + 2) == 0) return false;
    }
    return true;
}

struct ChebWindowModel {
    int m, n_min, n_max;
    unsigned digits;
    mpfr_float mid, half, half_log_2pi, max_node_residual;
    std::vector<mpfr_float> c;
    double ms_lgamma = 0.0, ms_proj = 0.0;

    ChebWindowModel(int m_terms, int lo, int hi, unsigned prec_digits)
        : m(m_terms), n_min(lo), n_max(hi), digits(prec_digits), c(m_terms) {
        mpfr_float::default_precision(digits_to_bits(static_cast<int>(digits)));

        const mpfr_float pi = boost::math::constants::pi<mpfr_float>();
        const mpfr_float two = 2;
        const mpfr_float half_c = mpfr_float("0.5");
        half_log_2pi = half_c * log(two * pi);

        mpfr_float x_min = mpfr_float(n_min) + half_c;
        mpfr_float x_max = mpfr_float(n_max) + half_c;
        mpfr_float s_min = mpfr_float(1) / (x_max * x_max);
        mpfr_float s_max = mpfr_float(1) / (x_min * x_min);

        mid = (s_min + s_max) * half_c;
        half = (s_max - s_min) * half_c;

        std::vector<mpfr_float> angles(m), cos_a(m), vals(m);

        auto t0 = Clock::now();
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < m; ++j) {
            mpfr_float theta = pi * mpfr_float(2 * j + 1) / mpfr_float(2 * m);
            angles[j] = theta;
            cos_a[j] = cos(theta);
            mpfr_float s = mid + half * cos_a[j];
            mpfr_float x = mpfr_float(1) / sqrt(s);
            mpfr_float n = x - half_c;
            mpfr_float R = lgamma(n + mpfr_float(1)) - (x * log(x) - x + half_log_2pi);
            vals[j] = x * R;
        }
        auto t1 = Clock::now();
        ms_lgamma = elapsed_ms(t0, t1);

        std::vector<mpfr_float> acc(m, mpfr_float(0));
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < m; ++j) {
            mpfr_float t_prev2 = mpfr_float(1);
            mpfr_float t_prev1 = cos_a[j];
            mpfr_float two_cos = two * cos_a[j];
            mpfr_float vj = vals[j];

            std::vector<mpfr_float> local(m, mpfr_float(0));
            local[0] = vj * t_prev2;
            if (m > 1) local[1] = vj * t_prev1;

            for (int k = 2; k < m; ++k) {
                mpfr_float t_curr = two_cos * t_prev1 - t_prev2;
                local[k] = vj * t_curr;
                t_prev2 = t_prev1;
                t_prev1 = t_curr;
            }

            #pragma omp critical
            {
                for (int k = 0; k < m; ++k) acc[k] += local[k];
            }
        }

        const mpfr_float scale = two / mpfr_float(m);
        for (int k = 0; k < m; ++k) c[k] = scale * acc[k];
        c[0] *= half_c;

        max_node_residual = 0;
        for (int n_chk : {n_min, (n_min + n_max) / 2, n_max}) {
            mpfr_float x = mpfr_float(n_chk) + half_c;
            mpfr_float r_exact = lgamma(mpfr_float(n_chk + 1)) - (x * log(x) - x + half_log_2pi);
            mpfr_float r_model = eval_fs(n_chk) / x;
            mpfr_float diff = abs(r_exact - r_model);
            if (diff > max_node_residual) max_node_residual = diff;
        }
        auto t2 = Clock::now();
        ms_proj = elapsed_ms(t1, t2);
    }

    mpfr_float eval_fs(int n_int) const {
        const mpfr_float half_c = mpfr_float("0.5");
        mpfr_float x = mpfr_float(n_int) + half_c;
        mpfr_float s = mpfr_float(1) / (x * x);
        mpfr_float u = (s - mid) / half;
        mpfr_float two_u = mpfr_float(2) * u;

        mpfr_float b1 = 0, b2 = 0;
        for (int k = m - 1; k >= 1; --k) {
            mpfr_float bk = c[k] + two_u * b1 - b2;
            b2 = b1;
            b1 = bk;
        }
        return c[0] + u * b1 - b2;
    }

    mpfr_float eval_log_factorial(int n_int) const {
        const mpfr_float half_c = mpfr_float("0.5");
        mpfr_float x = mpfr_float(n_int) + half_c;
        return x * log(x) - x + half_log_2pi + (eval_fs(n_int) / x);
    }

    bool has_safe_rounding_margin(int n_int, mpfr_float& est_abs_err) const {
        mpfr_float log_f = eval_log_factorial(n_int);
        mpfr_float rel_bound = max_node_residual * mpfr_float(10);
        if (rel_bound <= 0) rel_bound = pow(mpfr_float(10), -static_cast<long>(digits) + 20);
        mpfr_float log10_abs = log_f / log(mpfr_float(10)) + log10(rel_bound);
        est_abs_err = log10_abs;
        return log10_abs < mpfr_float("-0.30103");
    }

    mpfr_float eval_factorial(int n_int) const {
        return exp(eval_log_factorial(n_int));
    }
};

void benchmark_window(int n_min, int n_max, int m, int guard = 200) {
    int digits = estimate_digits(n_max, m, guard);
    auto t0 = Clock::now();
    ChebWindowModel model(m, n_min, n_max, static_cast<unsigned>(digits));
    auto t1 = Clock::now();

    std::vector<int> wilson_primes, expected_primes;
    int unsafe_count = 0;

    for (int p = n_min + 1; p <= n_max + 1; ++p) {
        if (is_prime_audit(p)) expected_primes.push_back(p);
        mpfr_float log10_abs_err;
        if (!model.has_safe_rounding_margin(p - 1, log10_abs_err)) ++unsafe_count;
        mpfr_float approx = model.eval_factorial(p - 1);
        BigInt approx_int = static_cast<BigInt>(floor(approx + mpfr_float("0.5")));
        if ((approx_int + 1) % p == 0) wilson_primes.push_back(p);
    }
    auto t2 = Clock::now();

    int hits = 0;
    for (int p : expected_primes) {
        for (int q : wilson_primes) {
            if (p == q) { ++hits; break; }
        }
    }

    std::cout << "Ventana [" << (n_min + 1) << ", " << (n_max + 1) << "] "
              << "| M=" << m << " | prec=" << digits << " dig\n"
              << "  Tiempos: total_train=" << elapsed_ms(t0, t1) << " ms "
              << "(lgamma=" << model.ms_lgamma << " ms, proj=" << model.ms_proj << " ms) "
              << "| eval+wilson=" << elapsed_ms(t1, t2) << " ms\n"
              << "  Residuo max en nodos: " << model.max_node_residual
              << " | Sin margen <0.5: " << unsafe_count << "/" << (n_max - n_min + 1) << "\n"
              << "  Recall Wilson: " << hits << "/" << expected_primes.size() << "\n\n";
}

} // namespace

int main() {
    benchmark_window(300, 350, 260, 220);
    benchmark_window(350, 420, 320, 260);
    benchmark_window(500, 560, 380, 320);
    return 0;
}
