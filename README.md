# logfact-avx2 (Jiju Lab)

Header-only C++20 library for fast batch evaluation of $\ln(n!) = \ln\Gamma(n + 1)$ and fused combinatorial/statistical primitives (`log_binom`, `log_poisson_pmf`, `log_beta`) in IEEE-754 `double` using AVX2/FMA and a centered 3-term Stirling expansion at $x = n + 0.5$, with exact fallback to `std::lgamma` for small arguments.

Measured on Intel Core i7-14700HX (Windows 11, MSYS2 UCRT64 `g++ 16.2.0`, `-O3 -march=native -std=c++20`):
- **`logfact_stirling3_batch_avx2`**: **4.4x–5.4x** faster than `std::lgamma` from $N = 4$ up to $64\text{ MiB}$ (DRAM), `max_rel_err < 5e-16` for $n \ge 100$.
- **Fused primitives (`log_binom`, `log_beta`, `log_poisson_pmf`)**: **3.9x–6.9x** faster than `std::lgamma` even in DRAM (`48 MiB`), with **zero intermediate array writes** and a cancellation-free Poisson formulation that is **11.5x more accurate** than naive `k*std::log(lambda) - lambda - std::lgamma(k+1)` around the mode ($\lambda \approx k$).

---

## Repository Layout

```text
lib/
  logfact_avx2.hpp              # Header-only library (AVX2/FMA + scalar fallback)
tests/
  test_logfact_avx2.cpp         # Regression suite vs std::lgamma
src/
  bench_logfact_suite.cpp       # Branch A benchmark suite (all methods & ranges)
  bench_stat_primitives.cpp     # Fused log_binom / log_poisson_pmf / log_beta benchmark (L1 -> DRAM)
  exp_frontier_batch_cache.cpp  # L1 -> L2 -> L3 -> DRAM & batch-size frontier benchmark
benchmarks/
  rama_a_logfact.csv            # Full Branch A results
  stat_primitives_avx2.csv      # Fused statistical primitives benchmark (L1/L2, L3, DRAM)
  exp_frontier_batch_cache.csv  # L1 -> DRAM sweep results
  test_logfact_avx2.txt         # Regression test log (14/14 PASS)
  RESUMEN_DECISION.md           # Keep vs. archive engineering summary
archive/                        # Archived experiments (Wilson/MPFR, sieves, non-MR traps)
```

---

## Build & Run

Requires a C++20 compiler with AVX2 + FMA (`-O3 -march=native`).

### 1. Regression Tests
```bash
mkdir -p build
g++ -O3 -march=native -std=c++20 tests/test_logfact_avx2.cpp -o build/test_logfact_avx2.exe
./build/test_logfact_avx2.exe
```

### 2. Benchmarks
```bash
# Branch A comparison vs std::lgamma
g++ -O3 -march=native -std=c++20 src/bench_logfact_suite.cpp -o build/bench_logfact_suite.exe
./build/bench_logfact_suite.exe

# Batch-size & cache-hierarchy frontier (N = 1 .. 4,194,304)
g++ -O3 -march=native -std=c++20 src/exp_frontier_batch_cache.cpp -o build/exp_frontier_batch_cache.exe
./build/exp_frontier_batch_cache.exe
```

---

## Usage

```cpp
#include "lib/logfact_avx2.hpp"
#include <vector>

std::vector<double> xs = {1000.0, 1250.5, 1500.0, 2000.0};
std::vector<double> out(xs.size());

// Batch AVX2/FMA (falls back to std::lgamma on any lane with x < 10.0)
jiju::logfact_stirling3_batch_avx2(xs.data(), out.data(), xs.size());

// Fused statistical / combinatorial primitives (single pass, zero intermediate buffers)
jiju::log_binom_batch_avx2(ns.data(), ks.data(), out.data(), n_elem);
jiju::log_poisson_pmf_batch_avx2(ks.data(), lambdas.data(), out.data(), n_elem);
jiju::log_beta_batch_avx2(as.data(), bs.data(), out.data(), n_elem);

// Single value
double y = jiju::logfact_stirling3_scalar(1500.0);
```

---

## Benchmark Summary vs. `std::lgamma`

Data from `benchmarks/rama_a_logfact.csv` ($N = 4096$, 400 reps, single core):

| Range | Method | ns/op | Speedup | `max_rel_err` | Notes |
|---|---|---:|---:|---:|---|
| `[10, 100]` | `std::lgamma` | 8.891 | 1.00x | `0.00e+00` | Baseline |
| `[10, 100]` | **`Stirling3_AVX2`** | **1.234** | **7.20x** | `2.74e-12` | General-purpose |
| `[1000, 2000]` | `std::lgamma` | 6.571 | 1.00x | `0.00e+00` | Baseline |
| `[1000, 2000]` | `BandCheb_Orig_M8` | 7.379 | 0.89x | `5.64e-16` | Discarded (slower than `lgamma`) |
| `[1000, 2000]` | `Stirling_x_2term` (scalar) | 4.289 | 1.53x | `4.27e-16` | Scalar baseline |
| `[1000, 2000]` | **`Stirling3_AVX2`** | **1.208** | **5.44x** | **`4.27e-16`** | **Winner (general, machine precision)** |
| `[1000, 2000]` | `DirectPoly_D14_AVX2` | 0.521 | 12.60x | `8.97e-15` | Narrow fixed band only ($b/a \le 2$) |
| `[1e5, 1e6]` | `std::lgamma` | 7.801 | 1.00x | `0.00e+00` | Baseline |
| `[1e5, 1e6]` | **`Stirling3_AVX2`** | **1.598** | **4.88x** | **`4.36e-16`** | **Winner (general, machine precision)** |
| `[1e5, 1e6]` | `DirectPoly_D14_AVX2` | 0.724 | 10.78x | `4.35e-07` | Degrades on 10x-wide bands |

---

## Why `Stirling3_AVX2` Wins Over `Poly14_AVX2` Outside L3 (DRAM Frontier)

Data from `benchmarks/exp_frontier_batch_cache.csv` (`[1000, 2000]`, single thread, sweeping $N = 1 \dots 4{,}194{,}304$):

| `N` | R+W KiB | `std::lgamma` (ns) | `Stirling3_AVX2` (ns) | `Poly14_AVX2` (ns) | `Stir / lgam` | `Poly / Stir` | Regime |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.0 | 5.579 | 3.842 | 2.207 | 1.45x | 1.74x | Scalar tail |
| **4** | 0.1 | 7.734 | **1.746** | 0.898 | **4.43x** | 1.94x | **SIMD onset (1 YMM)** |
| **8** | 0.1 | 7.013 | **1.429** | 0.619 | **4.91x** | 2.31x | L1 steady-state |
| 65,536 | 1,024.0 | 6.464 | 1.321 | 0.528 | 4.89x | 2.50x | L2 |
| 1,048,576 | 16,384.0 | 6.392 | 1.391 | 0.516 | 4.60x | 2.70x | L3 |
| **4,194,304** | **65,536.0** | 6.360 | **1.351** | **0.754** | **4.71x** | **1.79x** | **DRAM (~21.2 GB/s)** |

1. **Batch-size onset:** `Stirling3_AVX2` already beats `std::lgamma` at $N=1$ via scalar Stirling (`1.45x`), jumps to **`4.43x`** at $N=4$ (one 256-bit YMM register), and saturates at **`4.91x`** by $N=8$.
2. **DRAM bandwidth wall:** Inside L1/L2/L3, a fixed-band degree-14 Horner polynomial (`Poly14_AVX2`) avoids `log(x)` and runs `2.3x–2.7x` faster than `Stirling3_AVX2`. Once arrays exceed the 33 MiB L3 cache (`64 MiB` R+W), `Poly14_AVX2` slows down by **+46%** (`0.516 → 0.754 ns/op`, hitting the ~21.2 GB/s single-core DDR5 streaming ceiling), while `Stirling3_AVX2` stays flat at **`1.351 ns/op`** (`4.71x` over `std::lgamma`, compute-bound at 11.8 GB/s). Because `Poly14_AVX2` also breaks down on wide bands (10x range → `4.35e-7` rel error), **`Stirling3_AVX2` is the only practical general-purpose kernel**.

---

## Fused Statistical Primitives (`L1/L2` → `L3` → `DRAM`)

Data from `benchmarks/stat_primitives_avx2.csv` (single core, 3 arrays = 24 B/op):

| Primitive | Regime | R+W MiB | `std::lgamma` (ns/op) | `AVX2 fused` (ns/op) | Speedup | `max_rel_err` |
|---|---|---:|---:|---:|---:|---:|
| `log_binom(n, k)` | L1/L2 (4K) | 0.09 | 17.211 | **2.912** | **5.91x** | `5.46e-15` |
| `log_binom(n, k)` | L3 (262K) | 6.00 | 18.559 | **2.752** | **6.75x** | `8.27e-15` |
| `log_binom(n, k)` | **DRAM (2.1M)** | **48.00** | 19.364 | **2.797** | **6.92x** | `8.32e-15` |
| `log_beta(a, b)` | L1/L2 (4K) | 0.09 | 16.091 | **2.774** | **5.80x** | `1.34e-14` |
| `log_beta(a, b)` | **DRAM (2.1M)** | **48.00** | 20.374 | **3.580** | **5.69x** | `1.87e-14` |
| `log_poisson_pmf(k, λ)` | L1/L2 (4K) | 0.09 | 8.466 | **2.152** | **3.93x** | `6.89e-14`* |
| `log_poisson_pmf(k, λ)` | **DRAM (2.1M)** | **48.00** | 9.165 | **2.086** | **4.39x** | `6.89e-14`* |

*\*For `log_poisson_pmf` around the mode ($\lambda \approx k$), naive `k*std::log(lambda) - lambda - std::lgamma(k+1)` suffers catastrophic cancellation (`7.92e-13` error vs. `long double`). Rewriting with $x = k + 0.5$ as $k\ln(\lambda/x) + (x-\lambda) - \tfrac{1}{2}\ln x - \tfrac{1}{2}\ln(2\pi) - \text{corr}(x)$ cuts error to **`6.89e-14`** (11.5x more accurate than the naive `double` baseline) while reusing `1/x` from Stirling at zero extra division cost.*

---

## Archive

Historical experiments that were either closed or superseded live under `archive/`:
- **Wilson + MPFR/GMP (`archive/src/jijuprimos_v7*.cpp`)**: closed after exact 14/14 recall on `[701, 801]` (2877 digits); confirmed $O(p \log p)$ bit scaling and MPFR `lgamma` contention past 8 threads.
- **Segmented Sieve & Non-MR Traps (`archive/src/seg_sieve_v3.cpp`, `archive/src/bench_nonmr_traps.cpp`, `archive/src/triangulador_v2.cpp`)**: bitpacked OpenMP sieve (`49.6 ms` for $\pi(10^9)$) and Baillie-PSW vs. deterministic MR-7 / Euler-Jacobi(3) benchmarks.
