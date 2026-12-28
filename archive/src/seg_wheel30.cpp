#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using u64 = uint64_t;
using u128 = unsigned __int128;

namespace {

using Clock = std::chrono::steady_clock;

[[gnu::always_inline]] inline u64 mul_mod(u64 a, u64 b, u64 m) noexcept {
    return static_cast<u64>((static_cast<u128>(a) * b) % m);
}

inline u64 pow_mod(u64 base, u64 exp, u64 mod) noexcept {
    u64 res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod(res, base, mod);
        base = mul_mod(base, base, mod);
        exp >>= 1;
    }
    return res;
}

inline bool mr_witness(u64 n, u64 a) noexcept {
    if (n < 2) return false;
    if (n == a) return true;
    if (n % a == 0) return false;

    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;

    u64 x = pow_mod(a, d, n);
    if (x == 1 || x == n - 1) return true;
    for (int r = 1; r < s; ++r) {
        x = mul_mod(x, x, n);
        if (x == n - 1) return true;
    }
    return false;
}

constexpr std::array<u64, 7> kDetBases = {
    2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
};

bool is_prime_from_state_u64(u64 n, uint32_t checked_mask, u64& extra_pow_ops) noexcept {
    if (n < 2) return false;
    if (n == 2 || n == 3) return true;
    if ((n & 1ULL) == 0 || n % 3 == 0) return false;

    for (size_t i = 0; i < kDetBases.size(); ++i) {
        if ((checked_mask >> i) & 1U) continue;
        ++extra_pow_ops;
        if (!mr_witness(n, kDetBases[i])) return false;
    }
    return true;
}

std::vector<u64> sieve_base_primes(u64 limit) {
    std::vector<uint8_t> is_comp(limit + 1, 0);
    std::vector<u64> primes;
    for (u64 i = 2; i <= limit; ++i) {
        if (!is_comp[i]) {
            primes.push_back(i);
            if (i * i <= limit) {
                for (u64 j = i * i; j <= limit; j += i) is_comp[j] = 1;
            }
        }
    }
    return primes;
}

struct SegStats {
    u64 odds_total = 0;
    u64 wheel30_passed = 0;
    u64 sieve_passed = 0;
    u64 veto_mr2 = 0;
    u64 oracle_calls = 0;
    u64 extra_pow_ops = 0;
    u64 primes_found = 0;
    double ms = 0.0;
};

constexpr std::array<u64, 8> kWheel30Res = {1, 7, 11, 13, 17, 19, 23, 29};

SegStats run_segmented_range(u64 start, u64 span, u64 seg_span = 1'000'000ULL) {
    SegStats st;
    const u64 end = start + span;
    const u64 sqrt_end = static_cast<u64>(std::sqrt(static_cast<double>(end))) + 1ULL;
    const std::vector<u64> base_primes = sieve_base_primes(sqrt_end);

    const auto t0 = Clock::now();
    for (u64 seg_lo = start; seg_lo < end; seg_lo += seg_span) {
        const u64 seg_hi = std::min(end, seg_lo + seg_span);
        const u64 len = seg_hi - seg_lo;
        const size_t n_odds = (len + 1) / 2;
        std::vector<uint8_t> is_comp(n_odds, 0);

        for (u64 p : base_primes) {
            if (p <= 5) continue;
            u64 first = ((seg_lo + p - 1) / p) * p;
            if ((first & 1ULL) == 0) first += p;
            if (first == p) first += 2 * p;
            for (u64 x = first; x < seg_hi; x += 2 * p) {
                is_comp[(x - seg_lo) / 2] = 1;
            }
        }

        u64 base30 = (seg_lo / 30ULL) * 30ULL;
        for (; base30 < seg_hi; base30 += 30ULL) {
            for (u64 r : kWheel30Res) {
                u64 n = base30 + r;
                if (n < seg_lo || n >= seg_hi) continue;
                if ((n & 1ULL) == 0) continue;
                ++st.odds_total;
                ++st.wheel30_passed;

                if (is_comp[(n - seg_lo) / 2]) continue;
                ++st.sieve_passed;

                if (n < 2) continue;
                if (n == 7 || n == 11 || n == 13 || n == 17 || n == 19 || n == 23 || n == 29) {
                    ++st.primes_found;
                    continue;
                }

                if (!mr_witness(n, 2ULL)) {
                    ++st.veto_mr2;
                    continue;
                }
                const uint32_t checked_mask = (1U << 0);
                ++st.oracle_calls;
                if (is_prime_from_state_u64(n, checked_mask, st.extra_pow_ops)) {
                    ++st.primes_found;
                }
            }
        }
    }
    const auto t1 = Clock::now();
    st.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return st;
}

} // namespace

int main() {
    const u64 start = 1'000'000'000'003ULL;
    const u64 span = 200'000ULL;

    SegStats st = run_segmented_range(start, span);
    std::cout << "[Seg+Wheel30] odds=" << st.odds_total
              << " | wheel30_pass=" << st.wheel30_passed
              << " | sieve_pass=" << st.sieve_passed
              << " | primes=" << st.primes_found
              << " | veto_mr2=" << st.veto_mr2
              << " | oracle=" << st.oracle_calls
              << " | extra_pow_ops=" << st.extra_pow_ops
              << " | ms=" << st.ms << "\n";
    return 0;
}
