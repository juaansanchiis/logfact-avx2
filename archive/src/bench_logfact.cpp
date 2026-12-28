#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double log_fact_std(double n) noexcept {
    return std::lgamma(n + 1.0);
}

struct BandLogFactCheb {
    static constexpr int M = 8;
    double n_lo = 0.0, n_hi = 0.0, mid = 0.0, half = 0.0, half_log_2pi = 0.0;
    std::array<double, M> c{};

    BandLogFactCheb(double lo, double hi) : n_lo(lo), n_hi(hi) {
        constexpr double pi = 3.14159265358979323846264338327950288;
        half_log_2pi = 0.5 * std::log(2.0 * pi);

        const double x_lo = n_lo + 0.5;
        const double x_hi = n_hi + 0.5;
        const double s_min = 1.0 / (x_hi * x_hi);
        const double s_max = 1.0 / (x_lo * x_lo);
        mid = 0.5 * (s_min + s_max);
        half = 0.5 * (s_max - s_min);

        std::array<double, M> angles{}, vals{};
        for (int j = 0; j < M; ++j) {
            angles[j] = pi * (2.0 * j + 1.0) / (2.0 * M);
            const double s = mid + half * std::cos(angles[j]);
            const double x = 1.0 / std::sqrt(s);
            const double n = x - 0.5;
            const double r = std::lgamma(n + 1.0) - (x * std::log(x) - x + half_log_2pi);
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
        return x * std::log(x) - x + half_log_2pi + (fs / x);
    }
};

template <class Fn>
double bench_ns_per_op(const std::vector<double>& xs, Fn&& fn, double& sink) {
    double acc = 0.0;
    for (double x : xs) acc += fn(x);

    const auto t0 = Clock::now();
    constexpr int reps = 200;
    for (int r = 0; r < reps; ++r) {
        for (double x : xs) acc += fn(x);
    }
    const auto t1 = Clock::now();
    sink = acc;

    const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return total_ns / (static_cast<double>(reps) * static_cast<double>(xs.size()));
}

} // namespace

int main() {
    constexpr double n_lo = 1000.0, n_hi = 2000.0;
    constexpr int N = 4096;

    std::vector<double> xs(N);
    for (int i = 0; i < N; ++i) {
        xs[i] = n_lo + (n_hi - n_lo) * (static_cast<double>(i) / (N - 1));
    }

    BandLogFactCheb model(n_lo, n_hi);

    double max_rel_err = 0.0;
    for (double x : xs) {
        const double ref = log_fact_std(x);
        const double ap = model.eval(x);
        max_rel_err = std::max(max_rel_err, std::abs(ap - ref) / std::abs(ref));
    }

    double sink_std = 0.0, sink_cheb = 0.0;
    const double ns_std = bench_ns_per_op(xs, log_fact_std, sink_std);
    const double ns_cheb = bench_ns_per_op(xs, [&](double x) { return model.eval(x); }, sink_cheb);

    std::cout << "std::lgamma: " << ns_std << " ns/op (sink=" << sink_std << ")\n"
              << "Cheb M=" << BandLogFactCheb::M << ": " << ns_cheb << " ns/op "
              << "| max_rel_err=" << max_rel_err << " (sink=" << sink_cheb << ")\n";
    return 0;
}
