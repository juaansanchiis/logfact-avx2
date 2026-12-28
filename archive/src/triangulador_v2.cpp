#include <algorithm>
#include <array>
#include <chrono>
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

int jacobi_u64(u64 a, u64 n) noexcept {
    a %= n;
    int t = 1;
    while (a != 0) {
        while ((a & 1ULL) == 0) {
            a >>= 1;
            u64 r = n & 7ULL;
            if (r == 3 || r == 5) t = -t;
        }
        std::swap(a, n);
        if ((a & 3ULL) == 3 && (n & 3ULL) == 3) t = -t;
        a %= n;
    }
    return (n == 1) ? t : 0;
}

bool euler_jacobi_check(u64 n, u64 a) noexcept {
    if (n % a == 0) return (n == a);
    int j = jacobi_u64(a, n);
    if (j == 0) return false;
    u64 mod_j = (j == -1) ? (n - 1) : 1ULL;
    return pow_mod(a, (n - 1) >> 1, n) == mod_j;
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

struct TriangulationStats {
    u64 total = 0;
    u64 veto_wheel = 0;
    u64 veto_mr2 = 0;
    u64 veto_extra = 0;
    u64 oracle_calls = 0;
    u64 extra_pow_ops = 0;
    u64 primes_found = 0;
    double ms = 0.0;
};

std::vector<uint8_t> build_odd_wheel_mask(u64 start, u64 span) {
    const size_t n_odds = (span + 1) / 2;
    std::vector<uint8_t> pass(n_odds, 1);

    constexpr std::array<u64, 4> small_primes = {3ULL, 5ULL, 7ULL, 11ULL};
    for (u64 p : small_primes) {
        u64 first = ((start + p - 1) / p) * p;
        if ((first & 1ULL) == 0) first += p;
        if (first < start) first += p;
        for (u64 x = first; x < start + span; x += 2 * p) {
            if (x != p) pass[(x - start) / 2] = 0;
        }
    }
    return pass;
}

bool sprt_triangulate_candidate(u64 n, bool wheel_passed, TriangulationStats& st) noexcept {
    ++st.total;
    if (!wheel_passed) {
        ++st.veto_wheel;
        return false;
    }
    if (n < 2) return false;
    if (n == 2 || n == 3 || n == 5 || n == 7 || n == 11) {
        ++st.primes_found;
        return true;
    }

    uint32_t checked_mask = 0;
    if (!mr_witness(n, 2ULL)) {
        ++st.veto_mr2;
        return false;
    }
    checked_mask |= (1U << 0);

    double llr = 1.6;
    constexpr double k_accept_early = 3.2;

    if (!euler_jacobi_check(n, 3ULL)) {
        ++st.veto_extra;
        return false;
    }
    llr += 1.0;

    constexpr std::array<u64, 3> extra_mr = {5ULL, 11ULL, 13ULL};
    for (u64 a : extra_mr) {
        if (llr >= k_accept_early) break;
        if (!mr_witness(n, a)) {
            ++st.veto_extra;
            return false;
        }
        llr += 1.0;
    }

    ++st.oracle_calls;
    if (is_prime_from_state_u64(n, checked_mask, st.extra_pow_ops)) {
        ++st.primes_found;
        return true;
    }
    return false;
}

} // namespace

int main() {
    const u64 start = 1'000'000'000'003ULL;
    const u64 span = 200'000ULL;
    auto wheel_pass = build_odd_wheel_mask(start, span);

    TriangulationStats st;
    const auto t0 = Clock::now();
    for (u64 n = start, idx = 0; n < start + span; n += 2, ++idx) {
        (void)sprt_triangulate_candidate(n, wheel_pass[idx] != 0, st);
    }
    const auto t1 = Clock::now();
    st.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "[Rango] Total=" << st.total
              << " | Primos=" << st.primes_found
              << " | ms=" << st.ms << "\n"
              << "  Vetos -> rueda=" << st.veto_wheel
              << ", MR(2)=" << st.veto_mr2
              << ", extra=" << st.veto_extra
              << ", oraculo=" << st.oracle_calls
              << ", extra_pow_ops=" << st.extra_pow_ops << "\n\n";

    std::vector<u64> traps;
    for (u64 p = 100003ULL; traps.size() < 200; p += 2) {
        u64 dummy_ops = 0;
        if (is_prime_from_state_u64(p, 0, dummy_ops)) {
            traps.push_back(p * p);
        }
    }
    for (u64 k = 1; k < 2000 && traps.size() < 500; ++k) {
        u64 p1 = 6 * k + 1, p2 = 12 * k + 1, p3 = 18 * k + 1;
        u64 dummy_ops = 0;
        if (is_prime_from_state_u64(p1, 0, dummy_ops) &&
            is_prime_from_state_u64(p2, 0, dummy_ops) &&
            is_prime_from_state_u64(p3, 0, dummy_ops)) {
            u128 c = static_cast<u128>(p1) * p2 * p3;
            if (c < (1ULL << 62)) traps.push_back(static_cast<u64>(c));
        }
    }

    TriangulationStats st_trap;
    for (u64 n : traps) {
        (void)sprt_triangulate_candidate(n, true, st_trap);
    }
    std::cout << "[Trampas] Total=" << st_trap.total
              << " | Falsos positivos=" << st_trap.primes_found
              << " | Vetos MR(2)=" << st_trap.veto_mr2
              << ", extra=" << st_trap.veto_extra
              << ", oraculo=" << st_trap.oracle_calls << "\n";
    return 0;
}
