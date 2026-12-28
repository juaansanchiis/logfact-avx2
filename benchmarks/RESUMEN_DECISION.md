# Resumen de Decisiones — Jiju Lab Pack

**Fecha:** 2026-12-28  
**Hardware / Entorno:** Intel Core i7-14700HX (8P+12E, 28T), Windows 11, MSYS2 UCRT64 `g++ 16.2.0` (`-O3 -march=native -std=c++20`).

---

## 1. Qué se queda (Código reutilizable y verificado)

| Componente | Ubicación | Evidencia / Por qué se queda |
|---|---|---|
| **`jiju::logfact_stirling3_batch_avx2`** (+ escalar) | `lib/logfact_avx2.hpp` | **4.4x–5.4x** más rápido que `std::lgamma` (`1.21–1.52 ns/op` vs `6.36–7.80 ns/op`), sin banda fija, precisión máquina `max_rel_err < 5e-16` para $n \ge 100$ y `< 3e-12` para $n \ge 10$, con fallback automático exacto a `std::lgamma` para $n < 10$. |
| **Test de regresión `logfact_avx2`** | `tests/test_logfact_avx2.cpp` | 7/7 suites en verde (`[0,10)`, `[10,100]`, `[100,1000]`, `[1000,2000]`, `[1e5,1e6]`, `[1e6,1e9]`, colas no múltiplo de 4, punteros desalineados y carriles mixtos). |
| **Criba segmentada bitpack + OpenMP sin oráculo redundante** | `src/seg_sieve_v3.cpp` | **35.1x** más rápida que `seg_wheel30` en `[10^12+3, +200k]` (`0.67 ms` vs `23.50 ms`), exactitud verificada en $\pi(10^8)=5{,}761{,}455$ (`8.38 ms`, T=8) y $\pi(10^9)=50{,}847{,}534$ (`49.62 ms`, T=16, `0.050 ns/int`). |
| **Baillie-PSW (`MR(2) + Strong Lucas PRP`)** | `src/bench_nonmr_traps.cpp` | Para primalidad puntual en `u64` (cuando no hay criba contigua), ahorra trabajo real frente a `MR_Det7`: **2.44x** en primos (`1378` vs `3363 ns/item`) y **1.55x** en flujo natural (`617` vs `955 ns/item`) con 0 FP/FN. |

---

## 2. Qué se archiva o cierra definitivamente

| Componente | Ubicación | Motivo de archivo / descarte |
|---|---|---|
| **Frente Wilson + `exp(log)` + MPFR** | `src/jijuprimos_v7.cpp`, `src/jijuprimos_v7_profile.cpp` | **CERRADO.** Cumplió su objetivo de laboratorio (recall exacto hasta `[701, 801]`, 14/14, residuo `1.089e-2004`), pero confirma el muro estructural $O(p \log p)$ en bits (`lgamma` = 91–93% del tiempo, satura en `OMP_NUM_THREADS=8` por contención en heap/Bernoulli de MPFR). Sin más ventanas ni iteraciones. |
| **`BandLogFactCheb` (M=8, Clenshaw)** | `src/bench_logfact.cpp` | **DESCARTADO en `double`.** Es más lento que `std::lgamma` (`0.89x` en `[1000, 2000]` y `[1e5, 1e6]`) por pagar `std::log` + 2 divisiones + 8 pasos Clenshaw innecesarios. |
| **`DirectPoly_D14_AVX2` (banda fija sin `log`)** | `src/bench_logfact_suite.cpp` | **ARCHIVADO (nicho extremo).** Solo alcanza `~9e-15` en bandas estrechas ($b/a \le 2$) y falla en bandas anchas 10x (`4.35e-7`); además sufre el techo de ancho de banda DRAM al superar L3 (ver Sección 3). |
| **`Inc_log_AVX2` (incremental consecutivo)** | `src/bench_logfact_suite.cpp` | **DESCARTADO.** La dependencia secuencial de la suma acumulada lo hace más lento (`1.78 ns/op`) que `Stirling3_AVX2` (`1.21–1.60 ns/op`). |
| **`Euler-Jacobi(3)` aditivo antes de `Det7`** | `src/triangulador_v2.cpp` | **DESCARTADO.** Pierde contra `MR_Det7` directo en todos los sets (`spsp2`, Carmichael — donde solo caza 1/18 tras MR(2) —, primos y flujo natural). |
| **Oráculo MR tras criba hasta $\sqrt{\text{end}}$** | `src/seg_wheel30.cpp` | **DESCARTADO.** Matemáticamente redundante (`veto_mr2=0`, `sieve_pass == primes`); eliminarlo dio 35x de ganancia. |

---

## 3. Experimento Corto de Frontera: Tamaño de Lote y Jerarquía de Caché (L1 → L2 → L3 → DRAM)

Fuente: `src/exp_frontier_batch_cache.cpp` | CSV: `benchmarks/exp_frontier_batch_cache.csv` | Log: `benchmarks/exp_frontier_batch_cache.txt`

### Hipótesis falsable
1. Existe un tamaño de lote mínimo $N_{\min}$ donde `Stirling3_AVX2` despega frente a `std::lgamma` por encima del coste de cola escalar.
2. Al superar la caché L3 (`33 MiB` en i7-14700HX, probando hasta `N = 4,194,304` doubles = `64 MiB` R+W), el ancho de banda de DRAM colapsará la ventaja aritmética de `DirectPoly_D14_AVX2` (0.52 ns/op en L1) sobre `Stirling3_AVX2` por debajo de `2.0x`.

### Criterio de refutación
- Si en `N = 4,194,304` (`64 MiB` R+W) `Poly14_AVX2 / Stirling3_AVX2` sigue siendo `>= 2.0x`, la hipótesis de colapso por DRAM queda refutada.

### Resultados medidos (`[1000, 2000]`, 1 hilo)
| `N` | R+W (KiB) | `std::lgamma` (ns/op) | `Stirling3_AVX2` (ns/op) | `Poly14_AVX2` (ns/op) | `Stir / lgam` | `Poly / Stir` | Régimen |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.0 | 5.579 | 3.842 | 2.207 | 1.45x | 1.74x | Cola escalar |
| 3 | 0.0 | 9.987 | 6.434 | 2.013 | 1.55x | 3.20x | Cola escalar |
| **4** | 0.1 | 7.734 | **1.746** | 0.898 | **4.43x** | 1.94x | **Frontera SIMD (1 YMM)** |
| **8** | 0.1 | 7.013 | **1.429** | 0.619 | **4.91x** | 2.31x | Estacionario L1 |
| 64 | 1.0 | 6.528 | 1.317 | 0.535 | 4.96x | 2.46x | L1d |
| 4,096 | 64.0 | 6.467 | 1.471 | 0.558 | 4.39x | 2.64x | L1d / L2 |
| 65,536 | 1,024.0 | 6.464 | 1.321 | 0.528 | 4.89x | 2.50x | L2 |
| 1,048,576 | 16,384.0 | 6.392 | 1.391 | 0.516 | 4.60x | 2.70x | L3 |
| **4,194,304** | **65,536.0** | 6.360 | **1.351** | **0.754** | **4.71x** | **1.79x** | **DRAM (~21.2 GB/s)** |

### Veredicto del experimento
- **Frontera de lote:** `Stirling3_AVX2` ya gana `1.45x` en `N=1` (vía escalar), pero el salto real ocurre exactamente en **`N = 4`** (`4.43x`, `1.75 ns/op`) y satura en **`N = 8`** (`4.91x`, `1.43 ns/op`).
- **Frontera de caché/DRAM (hipótesis CONFIRMADA):** al cruzar la L3 hacia DRAM (`64 MiB` R+W), `Poly14_AVX2` se frena un **+46%** (`0.516 -> 0.754 ns/op`, tocando el techo single-core DDR5 de `~21.2 GB/s`), mientras `Stirling3_AVX2` permanece imperturbable (`1.351 ns/op`, compute-bound a `11.8 GB/s`), reduciendo la ventaja de `Poly14` de `2.70x` a **`1.79x`** (por debajo del umbral `2.0x`).
- **Decisión práctica:** `lib/logfact_avx2.hpp` (`Stirling3_AVX2`) es el único núcleo que merece mantenerse: domina desde `N=4` hasta `64 MiB` (`4.4x–5.4x` sobre `std::lgamma`) sin depender de bandas fijas y sin degradarse al salir de L3.
