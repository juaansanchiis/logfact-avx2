# logfact-avx2 (Jiju Lab)

Header-only C++20 library for fast batch evaluation of $\ln(n!) = \ln\Gamma(n + 1)$ and fused combinatorial/statistical primitives (`log_binom`, `log_poisson_pmf`, `log_beta`) in IEEE-754 `double` using AVX2/FMA and a centered 3-term Stirling expansion at $x = n + 0.5$, with exact fallback to `std::lgamma` for small arguments.

Measured on Intel Core i7-14700HX (Windows 11, MSYS2 UCRT64 `g++ 16.2.0`, `-O3 -march=native -std=c++20`):
- **`logfact_stirling3_batch_avx2`**: **4.4x–5.4x** faster than `std::lgamma` from $N = 4$ up to $64\text{ MiB}$ (DRAM), `max_rel_err < 5e-16` for $n \ge 100$.
- **Fused primitives (`log_binom`, `log_beta`, `log_poisson_pmf`)**: **4.0x–6.0x** faster than `std::lgamma` even in DRAM (`48 MiB`), with **zero intermediate array writes** and analytic cancellation-free identities that are **559x–777x more accurate** than naive `std::lgamma` in `double` on asymmetric tails ($k \ll n$, $a \ll b$) and **11.5x more accurate** on modal Poisson ($\lambda \approx k$).

---

## Repository Layout

```text
lib/
  logfact_avx2.hpp              # Header-only: ln(n!), log_binom, log_beta, log_poisson, log_hypergeom, log_negbinom, log_betabinom
  special_avx2.hpp              # Header-only: digamma, erfcx, log_ndtr, log_ndtri (overflow/underflow-free AVX2)
src/
  jiju_capi.cpp                 # C ABI shared library bridge (build/libjiju_avx2.dll)
  bench_logfact_suite.cpp       # Branch A benchmark suite
  bench_stat_primitives.cpp     # log_binom / log_poisson_pmf / log_beta (L1 -> DRAM)
  bench_linea1_discrete.cpp     # log_hypergeom / log_negbinom / log_betabinom (L1 -> DRAM)
  bench_linea2_special.cpp      # digamma / erfcx / log_ndtr / log_ndtri vs Boost.Math & std::erfc
  exp_frontier_batch_cache.cpp  # L1 -> L2 -> L3 -> DRAM & batch-size frontier benchmark
python/
  jiju_avx2.py                  # Zero-copy NumPy ctypes wrapper
  bench_vs_scipy.py             # Direct benchmark vs SciPy 1.15.3 (N = 100,000)
tests/
  test_logfact_avx2.cpp         # Regression suite vs std::lgamma & long double (15/15 PASS)
  test_special_avx2.cpp         # Regression suite for digamma, erfcx, log_ndtr, log_ndtri (9/9 PASS)
benchmarks/
  python_vs_scipy.csv           # Direct Python benchmark vs SciPy 1.15.3
  rama_a_logfact.csv            # Branch A results
  stat_primitives_avx2.csv      # log_binom / log_beta / log_poisson_pmf
  linea1_discrete_avx2.csv      # log_hypergeom / log_negbinom / log_betabinom
  linea2_special_avx2.csv       # digamma / erfcx / log_ndtr / log_ndtri
  exp_frontier_batch_cache.csv  # L1 -> DRAM sweep results
  test_logfact_avx2.txt         # Regression log (15/15 PASS)
  test_special_avx2.txt         # Regression log (9/9 PASS)
  RESUMEN_DECISION.md           # Keep vs. archive engineering summary
archive/                        # Archived/cut experiments (Wilson/MPFR, sieves, non-MR traps, Estrin cut)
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

## Fused Statistical Primitives (`L1/L2` → `L3` → `DRAM`) & Cancellation Resistance

Speed data from `benchmarks/stat_primitives_avx2.csv` (single core, 3 arrays = 24 B/op):

| Primitive | Regime | R+W MiB | `std::lgamma` (ns/op) | `AVX2 fused` (ns/op) | Speedup |
|---|---|---:|---:|---:|---:|
| `log_binom(n, k)` | L1/L2 (4K) | 0.09 | 18.589 | **3.121** | **5.96x** |
| `log_binom(n, k)` | **DRAM (2.1M)** | **48.00** | 25.905 | **4.346** | **5.96x** |
| `log_beta(a, b)` | L1/L2 (4K) | 0.09 | 17.681 | **3.000** | **5.89x** |
| `log_beta(a, b)` | **DRAM (2.1M)** | **48.00** | 19.499 | **3.357** | **5.81x** |
| `log_poisson_pmf(k, λ)` | L1/L2 (4K) | 0.09 | 8.790 | **2.222** | **3.96x** |
| `log_poisson_pmf(k, λ)` | **DRAM (2.1M)** | **48.00** | 13.124 | **3.160** | **4.15x** |

Accuracy vs. `long double` (`std::lgammal`, `benchmarks/test_logfact_avx2.txt`, **15/15 PASS**):

| Regime (prone to catastrophic cancellation) | Naive `double` (`std::lgamma`) | **`jiju` AVX2** | Precision gain |
|---|---:|---:|---:|
| `log_binom` asymmetric ($n \in [10^5, 10^6],\, k \in [15, 100]$) | `1.542e-11` | **`1.985e-14`** | **777x more accurate** |
| `log_beta` asymmetric ($a \in [15, 100],\, b \in [10^5, 10^6]$) | `1.692e-11` | **`3.025e-14`** | **559x more accurate** |
| `log_poisson_pmf` modal ($k \in [100, 2000],\, \lambda \approx k$) | `7.916e-13` | **`6.892e-14`** | **11.5x more accurate** |

*How it works:* Using symmetry ($k' = \min(k, n-k)$ for `log_binom`, $u = \min(a, b)$ for `log_beta`), the difference $\ln\Gamma(B+\delta+1) - \ln\Gamma(B+1)$ always satisfies $t = \delta / (x_A + x_B) \le \tfrac{1}{3}$. Writing $x_B \cdot 2\operatorname{artanh}(t) - \delta = \delta\big[-t + (1-t)t^2 S(t^2)\big]$ cancels the linear $\delta$ term analytically before summation and replaces one `fast_log_avx2` call with a branchless 15-FMA Horner tail $S(t^2)$.

---

## Discrete Log-Likelihoods (`log_hypergeom`, `log_negbinom`, `log_betabinom`)

Data from `benchmarks/linea1_discrete_avx2.csv` (single core, genomic/Bayesian asymmetric tails, error vs. `long double`):

| Primitive | Regime | `std::lgamma` (ns/op) | `AVX2 fused` (ns/op) | Speedup | `AVX2 err` | `Naive double err` | Precision gain |
|---|---|---:|---:|---:|---:|---:|---:|
| `log_hypergeom_pmf` | DRAM (60 MiB) | 72.52 | **11.64** | **6.23x** | `9.63e-14` | `5.19e-12` | **53.9x** |
| `log_negbinom_pmf` | L1/L2 (4K) | 33.89 | **4.42** | **7.66x** | `1.14e-13` | `8.43e-11` | **738.7x** |
| `log_negbinom_pmf` | DRAM (60 MiB) | 31.88 | **6.03** | **5.28x** | `4.68e-14` | `9.93e-13` | **21.2x** |
| `log_betabinom_pmf` | L1/L2 (4K) | 54.05 | **8.21** | **6.58x** | `2.48e-13` | `1.25e-11` | **50.5x** |
| `log_betabinom_pmf` | DRAM (60 MiB) | 59.78 | **11.87** | **5.04x** | `2.49e-13` | `2.35e-12` | **9.4x** |

---

## Special Functions (`lib/special_avx2.hpp`: `digamma`, `erfcx`, `log_ndtr`)

Data from `benchmarks/linea2_special_avx2.csv` (P-core 0 pinned, $N = 4096$):

| Function | Range | Reference (ns/op) | `AVX2` (ns/op) | Speedup | `max_rel_err` | Notes |
|---|---|---:|---:|---:|---:|---|
| `digamma` | `[10, 1000]` | 5.34 (`boost::math`) | **1.20** | **4.44x** | `4.36e-16` | Exact recurrence for $x < 10$ |
| `erfcx` | `[0, 4)` | 17.25 (`exp*erfc`) | **2.00** | **8.63x** | `8.25e-15` | 2-region Clenshaw Chebyshev |
| `erfcx` | `[4, 25]` | 23.65 (`exp*erfc`) | **2.09** | **11.31x** | `5.90e-14` | Asymptotic $s = 16/x^2$ |
| `erfcx` | `[30, 1000]` | 115.52 (Laplace CF) | **1.86** | **62.17x** | `2.18e-15` | Naive `exp*erfc` gives **4096/4096 NaN** |
| `log_ndtr` | `[-35, 0]` | 23.44 (`log(0.5*erfc)`) | **4.18** | **5.60x** | `3.33e-15` | Uses $-\tfrac{x^2}{2}-\ln 2+\ln\operatorname{erfcx}(-x/\sqrt{2})$ |
| `log_ndtr` | `[-500, -40]` | 20.84 | **3.42** | **6.10x** | **`2.22e-16`** | Naive `log(0.5*erfc)` gives **4096/4096 `-inf`** |
| `log_ndtri` | `[-500, -2]` | 16.05 (`boost::erfc_inv`) | **8.15** | **1.97x** | `2.42e-15` | Cubic Halley in log-prob space |
| `log_ndtri` | `[-1e6, -800]` | 16.05 | **7.81** | **2.06x** | **`4.30e-16`** | `exp(y) == 0` for **4096/4096**; works down to $y = -10^{12}$ |

---

## Python Zero-Copy Wrapper vs. SciPy 1.15.3 (`N = 100,000`)

Build standalone shared library and run benchmark:
```bash
g++ -O3 -march=native -std=c++20 -shared -static src/jiju_capi.cpp -o build/libjiju_avx2.dll
python python/bench_vs_scipy.py
```

Data from `benchmarks/python_vs_scipy.csv` (end-to-end Python→C→Python, NumPy `float64`):

| Function | SciPy 1.15.3 (ns/op) | `jiju_avx2` (ns/op) | Speedup | Notes |
|---|---:|---:|---:|---|
| `hypergeom.logpmf` | 586.92 | **8.18** | **71.77x** | Fused + cancellation-free |
| `betabinom.logpmf` | 269.86 | **9.47** | **28.49x** | Fused + cancellation-free |
| `poisson.logpmf` | 60.88 | **2.19** | **27.84x** | Cancellation-free around mode |
| `gammaln(n+1)` | 23.94 | **1.02** | **23.46x** | `5.74e-16` max rel diff |
| `betaln` | 78.22 | **3.76** | **20.79x** | `1.29e-14` max rel diff |
| `digamma` | 34.73 | **1.83** | **18.93x** | `2.82e-16` max rel diff |
| `log_binom` (asym) | 82.10 | **7.60** | **10.80x** | vs `3x special.gammaln` |
| `log_ndtri` `[-500, -2]` | 56.42 | **8.61** | **6.55x** | vs `ndtri(exp(y))` |
| `log_ndtri` `[-1e6, -800]` | 9.63 (`-inf`) | **7.94** | — | SciPy gives **`-inf` on 100,000/100,000** |
| `log_ndtr` `[-500, -40]` | 27.64 | **4.67** | **5.92x** | `4.74e-16` max rel diff |
| `erfcx` `[4, 1k]` | **2.67** | 2.95 | **0.91x** | SciPy's asymptotic `erfcx` is ~9% faster here |

---

## Archive

Historical or cut experiments live under `archive/`:
- **Estrin vs. Horner cut experiment (`archive/src/exp_linea3_estrin_cut.cpp`)**: cut — on Raptor Lake OoO, Estrin only gained +4%–11% over Horner (below the 25% threshold to justify a Remez/Estrin code generator).
- **Wilson + MPFR/GMP (`archive/src/jijuprimos_v7*.cpp`)**: closed after exact 14/14 recall on `[701, 801]` (2877 digits); confirmed $O(p \log p)$ bit scaling and MPFR `lgamma` contention past 8 threads.
- **Segmented Sieve & Non-MR Traps (`archive/src/seg_sieve_v3.cpp`, `archive/src/bench_nonmr_traps.cpp`, `archive/src/triangulador_v2.cpp`)**: bitpacked OpenMP sieve (`49.6 ms` for $\pi(10^9)$) and Baillie-PSW vs. deterministic MR-7 / Euler-Jacobi(3) benchmarks.
