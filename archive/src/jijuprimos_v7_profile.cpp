#include <boost/math/constants/constants.hpp>
#include <boost/multiprecision/cpp_int.hpp>
#include <boost/multiprecision/mpfr.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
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

struct WindowResult {
    std::string mode;
    int n_min, n_max, m, digits, threads;
    double ms_lgamma, ms_proj, ms_train, ms_eval;
    std::string max_res_str;
    int unsafe_count, total_pts, hits, expected;
};

struct ChebWindowModelOpt {
    int m, n_min, n_max;
    unsigned digits;
    mpfr_float mid, half, half_log_2pi, max_node_residual;
    std::vector<mpfr_float> c;
    double ms_lgamma = 0.0, ms_proj = 0.0;

    ChebWindowModelOpt(int m_terms, int lo, int hi, unsigned prec_digits, int num_threads, bool use_dynamic)
        : m(m_terms), n_min(lo), n_max(hi), digits(prec_digits), c(m_terms) {
        const unsigned bits = digits_to_bits(static_cast<int>(digits));
        mpfr_float::default_precision(bits);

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

        std::vector<mpfr_float> cos_a(m), vals(m);

        auto t0 = Clock::now();
        if (use_dynamic) {
            #pragma omp parallel num_threads(num_threads)
            {
                mpfr_float::default_precision(bits);
                #pragma omp for schedule(dynamic, 1)
                for (int j = 0; j < m; ++j) {
                    mpfr_float theta = pi * mpfr_float(2 * j + 1) / mpfr_float(2 * m);
                    mpfr_float ca = cos(theta);
                    cos_a[j] = ca;
                    mpfr_float s = mid + half * ca;
                    mpfr_float x = mpfr_float(1) / sqrt(s);
                    mpfr_float n = x - half_c;
                    mpfr_float R = lgamma(n + mpfr_float(1)) - (x * log(x) - x + half_log_2pi);
                    vals[j] = x * R;
                }
            }
        } else {
            #pragma omp parallel num_threads(num_threads)
            {
                mpfr_float::default_precision(bits);
                #pragma omp for schedule(static)
                for (int j = 0; j < m; ++j) {
                    mpfr_float theta = pi * mpfr_float(2 * j + 1) / mpfr_float(2 * m);
                    mpfr_float ca = cos(theta);
                    cos_a[j] = ca;
                    mpfr_float s = mid + half * ca;
                    mpfr_float x = mpfr_float(1) / sqrt(s);
                    mpfr_float n = x - half_c;
                    mpfr_float R = lgamma(n + mpfr_float(1)) - (x * log(x) - x + half_log_2pi);
                    vals[j] = x * R;
                }
            }
        }
        auto t1 = Clock::now();
        ms_lgamma = elapsed_ms(t0, t1);

        // Thread-local accumulator (allocated once per thread, NOT once per j!)
        std::vector<mpfr_float> acc(m, mpfr_float(0));
        #pragma omp parallel num_threads(num_threads)
        {
            mpfr_float::default_precision(bits);
            std::vector<mpfr_float> local(m, mpfr_float(0));

            #pragma omp for schedule(dynamic, 4)
            for (int j = 0; j < m; ++j) {
                mpfr_float t_prev2 = mpfr_float(1);
                mpfr_float t_prev1 = cos_a[j];
                mpfr_float two_cos = two * cos_a[j];
                mpfr_float vj = vals[j];

                local[0] += vj * t_prev2;
                if (m > 1) local[1] += vj * t_prev1;

                for (int k = 2; k < m; ++k) {
                    mpfr_float t_curr = two_cos * t_prev1 - t_prev2;
                    local[k] += vj * t_curr;
                    t_prev2 = t_prev1;
                    t_prev1 = t_curr;
                }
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

WindowResult run_window(const std::string& mode, int n_min, int n_max, int m, int guard, int threads, bool use_dynamic, bool par_eval) {
    int digits = estimate_digits(n_max, m, guard);
    const unsigned bits = digits_to_bits(digits);

    auto t0 = Clock::now();
    ChebWindowModelOpt model(m, n_min, n_max, static_cast<unsigned>(digits), threads, use_dynamic);
    auto t1 = Clock::now();

    const int total_pts = n_max - n_min + 1;
    std::vector<int> is_wilson(total_pts, 0);
    std::vector<int> is_exp(total_pts, 0);
    int unsafe_count = 0;

    if (par_eval) {
        #pragma omp parallel num_threads(threads) reduction(+:unsafe_count)
        {
            mpfr_float::default_precision(bits);
            #pragma omp for schedule(dynamic, 1)
            for (int idx = 0; idx < total_pts; ++idx) {
                int p = n_min + 1 + idx;
                if (is_prime_audit(p)) is_exp[idx] = 1;
                mpfr_float log10_abs_err;
                if (!model.has_safe_rounding_margin(p - 1, log10_abs_err)) ++unsafe_count;
                mpfr_float approx = model.eval_factorial(p - 1);
                BigInt approx_int = static_cast<BigInt>(floor(approx + mpfr_float("0.5")));
                if ((approx_int + 1) % p == 0) is_wilson[idx] = 1;
            }
        }
    } else {
        for (int idx = 0; idx < total_pts; ++idx) {
            int p = n_min + 1 + idx;
            if (is_prime_audit(p)) is_exp[idx] = 1;
            mpfr_float log10_abs_err;
            if (!model.has_safe_rounding_margin(p - 1, log10_abs_err)) ++unsafe_count;
            mpfr_float approx = model.eval_factorial(p - 1);
            BigInt approx_int = static_cast<BigInt>(floor(approx + mpfr_float("0.5")));
            if ((approx_int + 1) % p == 0) is_wilson[idx] = 1;
        }
    }
    auto t2 = Clock::now();

    int hits = 0, expected = 0, fp = 0;
    for (int idx = 0; idx < total_pts; ++idx) {
        if (is_exp[idx]) {
            ++expected;
            if (is_wilson[idx]) ++hits;
        } else if (is_wilson[idx]) {
            ++fp;
        }
    }

    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << model.max_node_residual;

    WindowResult r{
        mode, n_min + 1, n_max + 1, m, digits, threads,
        model.ms_lgamma, model.ms_proj, elapsed_ms(t0, t1), elapsed_ms(t1, t2),
        oss.str(), unsafe_count, total_pts, hits, expected
    };

    std::cout << "[" << mode << "] [" << r.n_min << ", " << r.n_max << "] "
              << "M=" << m << " prec=" << digits << " T=" << threads
              << " | lgamma=" << std::fixed << std::setprecision(1) << r.ms_lgamma << " ms"
              << " proj=" << r.ms_proj << " ms"
              << " eval=" << r.ms_eval << " ms"
              << " | res=" << r.max_res_str
              << " unsafe=" << unsafe_count << "/" << total_pts
              << " recall=" << hits << "/" << expected << " fp=" << fp << "\n";
    return r;
}

} // namespace

int main() {
    std::vector<WindowResult> results;

    std::cout << "=== 1. Contention & scheduling audit on [501, 561] (M=380, prec=1998) ===\n";
    for (int th : {1, 4, 8, 16}) {
        results.push_back(run_window("dynamic_opt", 500, 560, 380, 320, th, true, true));
    }

    std::cout << "\n=== 2. Window [701, 801] test (n in [700, 800], M=620, guard=280) ===\n";
    results.push_back(run_window("win700_800", 700, 800, 620, 280, 8, true, true));
    results.push_back(run_window("win700_800", 700, 800, 620, 280, 16, true, true));

    std::ofstream csv("benchmarks/rama_c_mpfr_opt.csv");
    csv << "mode,p_lo,p_hi,M,digits,threads,ms_lgamma,ms_proj,ms_train,ms_eval,max_residual,unsafe,total_pts,hits,expected\n";
    for (const auto& r : results) {
        csv << r.mode << "," << r.n_min << "," << r.n_max << "," << r.m << "," << r.digits << ","
            << r.threads << "," << std::fixed << std::setprecision(2)
            << r.ms_lgamma << "," << r.ms_proj << "," << r.ms_train << "," << r.ms_eval << ","
            << r.max_res_str << "," << r.unsafe_count << "," << r.total_pts << ","
            << r.hits << "," << r.expected << "\n";
    }
    return 0;
}
