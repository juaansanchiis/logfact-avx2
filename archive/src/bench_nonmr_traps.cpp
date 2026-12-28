#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;

namespace {

using Clock = std::chrono::steady_clock;

struct OpCounters {
    u64 mul_mods = 0;
    u64 veto_mr2 = 0;
    u64 veto_stage2 = 0;
    u64 veto_rest = 0;
    u64 primes = 0;
};

[[gnu::always_inline]] inline u64 mul_mod(u64 a, u64 b, u64 m) noexcept {
    return static_cast<u64>((static_cast<u128>(a) * b) % m);
}

[[gnu::always_inline]] inline u64 mul_mod_c(u64 a, u64 b, u64 m, u64& cnt) noexcept {
    ++cnt;
    return static_cast<u64>((static_cast<u128>(a) * b) % m);
}

inline u64 pow_mod_c(u64 base, u64 exp, u64 mod, u64& cnt) noexcept {
    u64 res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod_c(res, base, mod, cnt);
        base = mul_mod_c(base, base, mod, cnt);
        exp >>= 1;
    }
    return res;
}

inline bool mr_witness_c(u64 n, u64 a, u64& cnt) noexcept {
    if (n < 2) return false;
    a %= n;
    if (a == 0) return true;
    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;
    u64 x = pow_mod_c(a, d, n, cnt);
    if (x == 1 || x == n - 1) return true;
    for (int r = 1; r < s; ++r) {
        x = mul_mod_c(x, x, n, cnt);
        if (x == n - 1) return true;
    }
    return false;
}

int jacobi_i64(i64 a_in, u64 n) noexcept {
    if (n == 0 || (n & 1ULL) == 0) return 0;
    u64 a = (a_in >= 0) ? (static_cast<u64>(a_in) % n)
                        : (n - (static_cast<u64>(-a_in) % n)) % n;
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

bool euler_jacobi_c(u64 n, u64 a, u64& cnt) noexcept {
    if (n % a == 0) return (n == a);
    int j = jacobi_i64(static_cast<i64>(a), n);
    if (j == 0) return false;
    u64 mod_j = (j == -1) ? (n - 1) : 1ULL;
    return pow_mod_c(a, (n - 1) >> 1, n, cnt) == mod_j;
}

// Strong Lucas PRP (Selfridge method A) for Baillie-PSW
// Assumes n > 2 is odd and already passed MR(2) (and we reject perfect squares).
bool strong_lucas_prp_c(u64 n, u64& cnt) noexcept {
    // Reject perfect squares first
    u64 r = static_cast<u64>(std::sqrt(static_cast<long double>(n)));
    while ((r + 1) * (r + 1) <= n) ++r;
    while (r * r > n) --r;
    if (r * r == n) return false;

    // Find first D in 5, -7, 9, -11, 13, -15, ... with jacobi(D, n) == -1
    i64 D = 5;
    int sign = 1;
    for (int iter = 0; iter < 1000; ++iter) {
        int j = jacobi_i64(D, n);
        if (j == -1) break;
        if (j == 0) {
            u64 absD = static_cast<u64>(D > 0 ? D : -D);
            if (absD < n) return false;
        }
        D = (D > 0) ? -(D + 2) : (-D + 2);
        sign = -sign;
    }

    // Q = (1 - D) / 4 mod n
    i64 Q_signed = (1 - D) / 4;
    u64 Q = (Q_signed >= 0) ? (static_cast<u64>(Q_signed) % n)
                            : (n - (static_cast<u64>(-Q_signed) % n)) % n;
    u64 D_mod = (D >= 0) ? (static_cast<u64>(D) % n)
                         : (n - (static_cast<u64>(-D) % n)) % n;

    // Write n + 1 = d * 2^s
    u64 d = n + 1;
    int s = __builtin_ctzll(d);
    d >>= s;

    auto div2_mod = [n](u64 x) noexcept -> u64 {
        if (x & 1ULL) return (x >> 1) + ((n >> 1) + 1);
        return x >> 1;
    };

    // Lucas chain for (U_d, V_d, Q^d) with P = 1
    u64 U = 1, V = 1;
    u64 Qk = Q;
    int top_bit = 63 - __builtin_clzll(d);
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        // Double: U_{2k} = U_k * V_k, V_{2k} = V_k^2 - 2*Q^k
        U = mul_mod_c(U, V, n, cnt);
        u64 V2 = mul_mod_c(V, V, n, cnt);
        u64 twoQk = (Qk << 1);
        if (twoQk >= n) twoQk -= n;
        V = (V2 >= twoQk) ? (V2 - twoQk) : (V2 + n - twoQk);
        Qk = mul_mod_c(Qk, Qk, n, cnt);

        if ((d >> bit) & 1ULL) {
            // Step k -> k + 1 with P = 1:
            // U_{k+1} = (U + V) / 2
            // V_{k+1} = (D*U + V) / 2
            u64 sumUV = U + V;
            if (sumUV >= n) sumUV -= n;
            u64 U_next = div2_mod(sumUV);

            u64 DU = mul_mod_c(D_mod, U, n, cnt);
            u64 sumDUV = DU + V;
            if (sumDUV >= n) sumDUV -= n;
            u64 V_next = div2_mod(sumDUV);

            U = U_next;
            V = V_next;
            Qk = mul_mod_c(Qk, Q, n, cnt);
        }
    }

    if (U == 0 || V == 0) return true;
    for (int r_step = 1; r_step < s; ++r_step) {
        // V_{2k} = V_k^2 - 2*Q^k
        u64 V2 = mul_mod_c(V, V, n, cnt);
        u64 twoQk = (Qk << 1);
        if (twoQk >= n) twoQk -= n;
        V = (V2 >= twoQk) ? (V2 - twoQk) : (V2 + n - twoQk);
        if (V == 0) return true;
        Qk = mul_mod_c(Qk, Qk, n, cnt);
    }
    return false;
}

constexpr std::array<u64, 7> kDetBases = {
    2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
};

bool is_prime_det7_exact(u64 n) noexcept {
    if (n < 2) return false;
    if (n == 2 || n == 3) return true;
    if ((n & 1ULL) == 0 || n % 3 == 0) return false;
    u64 dummy = 0;
    for (u64 a : kDetBases) {
        if (!mr_witness_c(n, a, dummy)) return false;
    }
    return true;
}

// Pipeline 1: MR_Det7 directly
bool pipe_mr_det7(u64 n, OpCounters& st) noexcept {
    if (!mr_witness_c(n, kDetBases[0], st.mul_mods)) { ++st.veto_mr2; return false; }
    if (!mr_witness_c(n, kDetBases[1], st.mul_mods)) { ++st.veto_stage2; return false; }
    for (size_t i = 2; i < kDetBases.size(); ++i) {
        if (!mr_witness_c(n, kDetBases[i], st.mul_mods)) { ++st.veto_rest; return false; }
    }
    ++st.primes;
    return true;
}

// Pipeline 2: MR(2) -> MR(3) -> Det7[1..6]
bool pipe_mr2_mr3_det7(u64 n, OpCounters& st) noexcept {
    if (!mr_witness_c(n, 2ULL, st.mul_mods)) { ++st.veto_mr2; return false; }
    if (!mr_witness_c(n, 3ULL, st.mul_mods)) { ++st.veto_stage2; return false; }
    for (size_t i = 1; i < kDetBases.size(); ++i) {
        if (!mr_witness_c(n, kDetBases[i], st.mul_mods)) { ++st.veto_rest; return false; }
    }
    ++st.primes;
    return true;
}

// Pipeline 3: MR(2) -> Euler-Jacobi(3) -> Det7[1..6] (triangulador_v2 non-MR signal)
bool pipe_mr2_euler3_det7(u64 n, OpCounters& st) noexcept {
    if (!mr_witness_c(n, 2ULL, st.mul_mods)) { ++st.veto_mr2; return false; }
    if (!euler_jacobi_c(n, 3ULL, st.mul_mods)) { ++st.veto_stage2; return false; }
    for (size_t i = 1; i < kDetBases.size(); ++i) {
        if (!mr_witness_c(n, kDetBases[i], st.mul_mods)) { ++st.veto_rest; return false; }
    }
    ++st.primes;
    return true;
}

// Pipeline 4: Baillie-PSW = MR(2) -> Strong Lucas PRP (exact for all u64!)
bool pipe_bpsw(u64 n, OpCounters& st) noexcept {
    if (!mr_witness_c(n, 2ULL, st.mul_mods)) { ++st.veto_mr2; return false; }
    if (!strong_lucas_prp_c(n, st.mul_mods)) { ++st.veto_stage2; return false; }
    ++st.primes;
    return true;
}

// Generate all odd strong base-2 pseudoprimes up to limit
std::vector<u64> generate_spsp2(u64 limit) {
    std::vector<uint8_t> is_comp(limit + 1, 0);
    for (u64 i = 2; i * i <= limit; ++i) {
        if (!is_comp[i]) {
            for (u64 j = i * i; j <= limit; j += i) is_comp[j] = 1;
        }
    }
    std::vector<u64> res;
    u64 dummy = 0;
    for (u64 n = 9; n <= limit; n += 2) {
        if (is_comp[n] && mr_witness_c(n, 2ULL, dummy)) {
            res.push_back(n);
        }
    }
    // Add famous high-order multi-base strong pseudoprimes < 2^64
    const std::array<u64, 7> famous = {
        3215031751ULL,            // spsp(2,3,5,7)
        4759123141ULL,            // spsp(2,7,61)
        1122004669633ULL,         // spsp(2,13,23,1662803)
        2152302898747ULL,         // spsp(2,3,5,7,11)
        3474749660383ULL,         // spsp(2,3,5,7,11,13)
        341550071728321ULL,       // spsp(2,3,5,7,11,13,17)
        3825123056546413051ULL    // spsp(2,3,5,7,11,13,17,19,23)
    };
    for (u64 x : famous) res.push_back(x);
    return res;
}

std::vector<u64> generate_carmichaels() {
    std::vector<u64> res = {
        561, 1105, 1729, 2465, 2821, 6601, 8911, 10585, 15841, 29341,
        41041, 46657, 52633, 62745, 63973, 75361, 101101, 115921, 126217,
        162401, 172081, 188461, 252601, 278545, 294409, 314821, 334153,
        340561, 399001, 410041, 449065, 488881, 512461
    };
    // Chernick Carmichael numbers (6k+1)(12k+1)(18k+1)
    for (u64 k = 1; k <= 8000; ++k) {
        u64 p1 = 6 * k + 1, p2 = 12 * k + 1, p3 = 18 * k + 1;
        if (is_prime_det7_exact(p1) && is_prime_det7_exact(p2) && is_prime_det7_exact(p3)) {
            u128 c = static_cast<u128>(p1) * p2 * p3;
            if (c < (1ULL << 62)) res.push_back(static_cast<u64>(c));
        }
    }
    std::sort(res.begin(), res.end());
    res.erase(std::unique(res.begin(), res.end()), res.end());
    return res;
}

} // namespace

int main() {
    std::cout << "Building stress datasets...\n";
    auto spsp2 = generate_spsp2(10'000'000ULL);
    auto carm = generate_carmichaels();

    std::vector<u64> primes_1e12;
    primes_1e12.reserve(10000);
    for (u64 n = 1'000'000'000'003ULL; primes_1e12.size() < 10000; n += 2) {
        if (is_prime_det7_exact(n)) primes_1e12.push_back(n);
    }

    std::vector<u64> natural_wheel;
    natural_wheel.reserve(100000);
    for (u64 n = 1'000'000'000'003ULL; natural_wheel.size() < 100000; n += 2) {
        if (n % 3 && n % 5 && n % 7 && n % 11) natural_wheel.push_back(n);
    }

    struct Dataset { std::string name; std::vector<u64> data; u64 expected_primes; int reps; };
    std::vector<Dataset> datasets = {
        {"spsp2_all<=1e7+famous", spsp2, 0ULL, 200},
        {"carmichael_set", carm, 0ULL, 200},
        {"primes_1e12_10k", primes_1e12, 10000ULL, 5},
        {"natural_wheel_1e12_100k", natural_wheel, 0ULL, 2}
    };
    // Count exact primes in natural_wheel
    u64 nw_p = 0;
    for (u64 x : natural_wheel) if (is_prime_det7_exact(x)) ++nw_p;
    datasets[3].expected_primes = nw_p;

    struct Pipe {
        std::string name;
        bool (*fn)(u64, OpCounters&) noexcept;
    };
    std::vector<Pipe> pipes = {
        {"MR_Det7", pipe_mr_det7},
        {"MR2_MR3_Det7", pipe_mr2_mr3_det7},
        {"MR2_Euler3_Det7", pipe_mr2_euler3_det7},
        {"BPSW_StrongLucas", pipe_bpsw}
    };

    std::ofstream csv("benchmarks/rama_b_nonmr_traps.csv");
    csv << "dataset,n_items,pipeline,primes_found,fp_or_fn,ns_per_item,mul_mods_per_item,veto_mr2,veto_stage2,veto_rest\n";

    std::cout << std::left << std::setw(24) << "Dataset"
              << std::setw(18) << "Pipeline"
              << std::right << std::setw(8) << "Items"
              << std::setw(10) << "ns/item"
              << std::setw(10) << "mul/item"
              << std::setw(8) << "v_MR2"
              << std::setw(8) << "v_Stg2"
              << std::setw(8) << "v_Rest"
              << std::setw(8) << "Primes" << "\n";
    std::cout << std::string(102, '-') << "\n";

    for (const auto& ds : datasets) {
        for (const auto& p : pipes) {
            OpCounters st_once;
            for (u64 x : ds.data) (void)p.fn(x, st_once);

            // Timed run
            OpCounters st_bench;
            const auto t0 = Clock::now();
            for (int r = 0; r < ds.reps; ++r) {
                for (u64 x : ds.data) (void)p.fn(x, st_bench);
            }
            const auto t1 = Clock::now();
            volatile u64 sink = st_bench.primes + st_bench.mul_mods;
            (void)sink;

            double ns_item = std::chrono::duration<double, std::nano>(t1 - t0).count() /
                             (static_cast<double>(ds.reps) * static_cast<double>(ds.data.size()));
            double mul_item = static_cast<double>(st_once.mul_mods) / static_cast<double>(ds.data.size());
            i64 err = static_cast<i64>(st_once.primes) - static_cast<i64>(ds.expected_primes);

            std::cout << std::left << std::setw(24) << ds.name
                      << std::setw(18) << p.name
                      << std::right << std::setw(8) << ds.data.size()
                      << std::fixed << std::setprecision(1) << std::setw(10) << ns_item
                      << std::setprecision(1) << std::setw(10) << mul_item
                      << std::setw(8) << st_once.veto_mr2
                      << std::setw(8) << st_once.veto_stage2
                      << std::setw(8) << st_once.veto_rest
                      << std::setw(8) << st_once.primes
                      << (err != 0 ? " [ERR!]" : "") << "\n";

            csv << ds.name << "," << ds.data.size() << "," << p.name << ","
                << st_once.primes << "," << err << ","
                << std::fixed << std::setprecision(2) << ns_item << ","
                << std::setprecision(2) << mul_item << ","
                << st_once.veto_mr2 << "," << st_once.veto_stage2 << ","
                << st_once.veto_rest << "\n";
        }
    }
    return 0;
}
