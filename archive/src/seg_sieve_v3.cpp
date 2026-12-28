#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

using u64 = uint64_t;

namespace {

using Clock = std::chrono::steady_clock;

// Simple odd-only sieve up to limit
std::vector<u64> sieve_base_primes(u64 limit) {
    if (limit < 2) return {};
    const size_t n_odds = (limit >= 3) ? ((limit - 1) / 2) : 0; // represents 3, 5, 7, ...
    std::vector<uint8_t> comp(n_odds + 1, 0);
    std::vector<u64> primes;
    primes.reserve(static_cast<size_t>(limit / std::max(1.0, std::log(static_cast<double>(limit)) - 1.1)));
    primes.push_back(2);
    for (u64 p = 3; p * p <= limit; p += 2) {
        if (!comp[(p - 3) >> 1]) {
            for (u64 m = p * p; m <= limit; m += 2 * p) {
                comp[(m - 3) >> 1] = 1;
            }
        }
    }
    for (u64 p = 3; p <= limit; p += 2) {
        if (!comp[(p - 3) >> 1]) primes.push_back(p);
    }
    return primes;
}

struct SieveResult {
    u64 primes_found = 0;
    double ms_base = 0.0;
    double ms_seg = 0.0;
    double ms_total = 0.0;
    size_t block_kb = 0;
    int threads = 1;
};

// Bitpacked uint64_t segmented sieve covering [start, start + span)
// NO redundant MR oracle: mathematically exact whenever base_primes covers sqrt(end).
// Each bit i in buf represents odd number (seg_lo + 2*i), where seg_lo is odd.
// Bit = 1 means composite, 0 means prime.
SieveResult run_bitpacked_sieve(u64 start, u64 span, size_t block_kb, int num_threads) {
    SieveResult res;
    res.block_kb = block_kb;
    res.threads = num_threads;

    const u64 end = start + span;
    if (end <= 2 || span == 0) return res;

    const auto t0 = Clock::now();
    const u64 sqrt_end = static_cast<u64>(std::sqrt(static_cast<long double>(end))) + 1ULL;
    const std::vector<u64> base_primes = sieve_base_primes(sqrt_end);
    const auto t1 = Clock::now();

    u64 small_count = 0;
    if (start <= 2 && 2 < end) ++small_count;

    // First odd >= max(start, 3)
    u64 odd_start = std::max<u64>(start, 3ULL);
    if ((odd_start & 1ULL) == 0) ++odd_start;
    if (odd_start >= end) {
        res.primes_found = small_count;
        res.ms_base = std::chrono::duration<double, std::milli>(t1 - t0).count();
        res.ms_total = res.ms_base;
        return res;
    }

    const u64 total_odds = ((end - 1 - odd_start) >> 1) + 1;
    const size_t words_per_block = (block_kb * 1024ULL) / sizeof(u64);
    const u64 odds_per_block = static_cast<u64>(words_per_block) * 64ULL;
    const u64 num_blocks = (total_odds + odds_per_block - 1) / odds_per_block;

    // Filter out p=2 from base_primes
    std::vector<u64> odd_primes;
    odd_primes.reserve(base_primes.size());
    for (u64 p : base_primes) {
        if (p >= 3) odd_primes.push_back(p);
    }

    u64 total_primes = small_count;

    #pragma omp parallel num_threads(num_threads) reduction(+:total_primes)
    {
        // Thread-local L1-sized buffer, 64-byte aligned
        std::vector<u64> buf(words_per_block);

        #pragma omp for schedule(dynamic, 1)
        for (u64 b = 0; b < num_blocks; ++b) {
            const u64 block_odd_idx = b * odds_per_block;
            const u64 seg_lo = odd_start + 2ULL * block_odd_idx;
            const u64 rem_odds = std::min(odds_per_block, total_odds - block_odd_idx);
            const u64 seg_hi = seg_lo + 2ULL * rem_odds; // exclusive upper bound on odd numbers
            const size_t n_words = static_cast<size_t>((rem_odds + 63ULL) >> 6);

            std::memset(buf.data(), 0, n_words * sizeof(u64));

            for (u64 p : odd_primes) {
                const u64 p2 = p * p;
                if (p2 >= seg_hi) break;

                u64 first;
                if (p2 >= seg_lo) {
                    first = p2;
                } else {
                    const u64 rem = seg_lo % p;
                    first = (rem == 0) ? seg_lo : (seg_lo + (p - rem));
                    if ((first & 1ULL) == 0) first += p;
                }

                // Mark multiples starting at odd index (first - seg_lo) >> 1, stride = p
                u64 idx = (first - seg_lo) >> 1;
                const u64 limit_idx = rem_odds;
                u64* __restrict ptr = buf.data();
                for (; idx < limit_idx; idx += p) {
                    ptr[idx >> 6] |= (1ULL << (idx & 63ULL));
                }
            }

            // Mask trailing unused bits in the last word as composite (1)
            const u64 tail_bits = rem_odds & 63ULL;
            if (tail_bits != 0) {
                buf[n_words - 1] |= (~0ULL << tail_bits);
            }

            // Count zeros (primes) via hardware POPCNT
            u64 local_primes = 0;
            for (size_t w = 0; w < n_words; ++w) {
                local_primes += static_cast<u64>(std::popcount(~buf[w]));
            }
            total_primes += local_primes;
        }
    }

    const auto t2 = Clock::now();
    res.primes_found = total_primes;
    res.ms_base = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.ms_seg = std::chrono::duration<double, std::milli>(t2 - t1).count();
    res.ms_total = std::chrono::duration<double, std::milli>(t2 - t0).count();
    return res;
}

} // namespace

int main() {
    std::ofstream csv("benchmarks/rama_b_sieve.csv");
    csv << "case,start,span,block_kb,threads,primes_found,ms_base,ms_seg,ms_total,ns_per_int\n";

    auto report = [&](const std::string& name, u64 start, u64 span, size_t kb, int th, u64 expected = 0) {
        // Warmup for short spans
        if (span <= 1'000'000ULL) (void)run_bitpacked_sieve(start, span, kb, th);
        auto r = run_bitpacked_sieve(start, span, kb, th);
        const double ns_int = (r.ms_seg * 1e6) / static_cast<double>(span);
        const bool ok = (expected == 0 || r.primes_found == expected);
        std::cout << std::left << std::setw(22) << name
                  << " | L1=" << std::setw(2) << kb << "KB"
                  << " | T=" << std::setw(2) << th
                  << " | primes=" << std::setw(10) << r.primes_found
                  << (ok ? " [OK]" : " [MISMATCH!]")
                  << " | base=" << std::fixed << std::setprecision(2) << std::setw(6) << r.ms_base << " ms"
                  << " | seg=" << std::setw(7) << r.ms_seg << " ms"
                  << " | total=" << std::setw(7) << r.ms_total << " ms"
                  << " | " << std::setprecision(3) << ns_int << " ns/int\n";
        csv << name << "," << start << "," << span << "," << kb << "," << th << ","
            << r.primes_found << "," << r.ms_base << "," << r.ms_seg << ","
            << r.ms_total << "," << ns_int << "\n";
    };

    std::cout << "=== 1. Correctness validation: pi(10^8) and [10^12+3, +200k] ===\n";
    report("pi(1e8)", 2ULL, 99'999'999ULL, 32, 8, 5'761'455ULL);
    report("1e12_span200k", 1'000'000'000'003ULL, 200'000ULL, 32, 1, 7243ULL);

    std::cout << "\n=== 2. L1 block size sweep on [10^12+3, +100M] (T=1) ===\n";
    const u64 s12 = 1'000'000'000'003ULL;
    const u64 span100m = 100'000'000ULL;
    for (size_t kb : {16ULL, 32ULL, 48ULL, 64ULL, 128ULL}) {
        report("1e12_100M_L1sweep", s12, span100m, kb, 1);
    }

    std::cout << "\n=== 3. OpenMP scaling on [10^12+3, +100M] (32KB L1) ===\n";
    for (int th : {1, 2, 4, 8, 16}) {
        report("1e12_100M_OMP", s12, span100m, 32, th);
    }

    std::cout << "\n=== 4. pi(10^9) stress check (32KB L1, T=8,16) ===\n";
    report("pi(1e9)", 2ULL, 999'999'999ULL, 32, 8, 50'847'534ULL);
    report("pi(1e9)", 2ULL, 999'999'999ULL, 32, 16, 50'847'534ULL);

    return 0;
}
