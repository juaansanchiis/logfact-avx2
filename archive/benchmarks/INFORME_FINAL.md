# Jiju Lab Pack — Informe Técnico Local (Línea Base + Ramas A, B y C)

**Fecha:** 2026-12-28  
**Hardware:** Intel Core i7-14700HX (20 cores: 8 P-cores + 12 E-cores, 28 hilos)  
**Entorno:** Windows 11 + MSYS2 UCRT64 (`C:\msys64\ucrt64`), `g++ 16.2.0` (`-O3 -march=native -std=c++20`), Boost 1.93.0, MPFR 4.2.2, GMP 6.3.0.

---

## 0. Auditoría del Entorno y Línea Base (`run_all`)

### Incidencia de entorno detectada y resuelta
- `seg_wheel30.cpp`, `triangulador_v2.cpp` y `bench_logfact.cpp` compilaron a la primera.
- `jijuprimos_v7.cpp` falló al enlazar `-fopenmp` (`ld.exe: cannot find -lgomp`): en MSYS2 GCC 16.2.0, `libgomp` viene en el paquete separado `mingw-w64-ucrt-x86_64-libgomp` (16.2.0-7). Se instaló con `pacman -S --noconfirm --needed mingw-w64-ucrt-x86_64-libgomp` y enlazó sin errores.

### Resultados de Línea Base
| Binario | Configuración | Resultado medido | Log |
|---|---|---|---|
| `seg_wheel30` | `[10^12+3, +200k]` | `23.50 ms` \| `sieve_pass=7243 == primes=7243`, `veto_mr2=0`, `oracle=7243`, `extra_pow_ops=43458` | `benchmarks/seg_wheel30.txt` |
| `triangulador_v2` | `[10^12+3, +200k]` + 248 trampas | `44.72 ms` \| `Primos=7243`, `rueda=58441`, `MR(2)=34316`, `extra=0`, `oraculo=7243`. Trampas: `MR(2)=244`, `extra=4`, `FP=0` | `benchmarks/triangulador_v2.txt` |
| `bench_logfact` | `[1000, 2000]`, N=4096 | `std::lgamma = 6.07 ns/op` vs `Cheb M=8 = 6.99 ns/op` (`max_rel_err = 5.64e-16`) | `benchmarks/bench_logfact.txt` |
| `jijuprimos_v7` | 3 ventanas (`[301,351]`, `[351,421]`, `[501,561]`) | Recall exacto `8/8`, `12/12`, `7/7` (`unsafe=0`). Wall total: `T=1: 91.15s`, `T=4: 33.22s`, `T=8: 24.00s`, `T=16: 22.81s` | `benchmarks/jijuprimos_v7_t*.txt` |

---

## 1. Rama A — Utilidad Numérica (`log_factorial` vs `std::lgamma`)

Fuente: `src/bench_logfact_suite.cpp` | CSV: `benchmarks/rama_a_logfact.csv` | Log: `benchmarks/rama_a_logfact.txt`  
Flags: `g++ -O3 -march=native -std=c++20` (N=4096 puntos, 400 repeticiones por método).

### Tabla comparativa clave
| Rango | Método | ns/op | Speedup vs `lgamma` | `max_rel_err` | Veredicto |
|---|---|---:|---:|---:|---|
| `[10, 100]` | `std::lgamma` | 8.891 | 1.00x | `0.00e+00` | Baseline |
| `[10, 100]` | `BandCheb_Orig_M8` | 7.901 | 1.13x | `6.90e-16` | Marginal (paga `std::log` + 2 div) |
| `[10, 100]` | `Stirling3_AVX2` | **1.234** | **7.20x** | `2.74e-12` | **Gana** si umbral ≥ `1e-11` |
| `[10, 100]` | `DirectPoly_D14_AVX2` | 0.520 | 17.10x | `2.39e-06` | Descartado para alta precisión |
| `[1000, 2000]` | `std::lgamma` | 6.571 | 1.00x | `0.00e+00` | Baseline |
| `[1000, 2000]` | `BandCheb_Orig_M8` | 7.379 | **0.89x** | `5.64e-16` | **DESCARTADO** (más lento que `lgamma`) |
| `[1000, 2000]` | `Stirling_x_2term` (escalar) | 4.289 | 1.53x | `4.27e-16` | **Gana** en escalar suelto |
| `[1000, 2000]` | `Stirling3_AVX2` | **1.208** | **5.44x** | **`4.27e-16`** | **GANADOR GENERAL** (precisión máquina) |
| `[1000, 2000]` | `DirectPoly_D14_AVX2` | **0.521** | **12.60x** | **`8.97e-15`** | **GANADOR BANDA ESTRECHA** (sin `log`) |
| `[1000, 2000]` | `DirectPoly_D10_AVX2` | 0.384 | 17.11x | `2.20e-11` | Gana si umbral ≥ `1e-10` |
| `[1e5, 1e6]` | `std::lgamma` | 7.801 | 1.00x | `0.00e+00` | Baseline |
| `[1e5, 1e6]` | `BandCheb_Orig_M8` | 8.747 | **0.89x** | `6.37e-16` | **DESCARTADO** |
| `[1e5, 1e6]` | `Stirling3_AVX2` | **1.598** | **4.88x** | **`4.36e-16`** | **GANADOR GENERAL** |
| `[1e5, 1e6]` | `DirectPoly_D14_AVX2` | 0.724 | 10.78x | `4.35e-07` | **DESCARTADO** en bandas anchas 10x |
| `[1000, 2000]_int` | `Inc_log_AVX2` | 1.784 | 3.68x | `2.22e-15` | Más lento que `Stirling3_AVX2` (dependencia secuencial) |

### Conclusión Rama A
1. **`BandLogFactCheb` (M=8, Clenshaw) no sobrevive en `double`:** es 11% más lento que `std::lgamma` en `[1000, 2000]` y `[1e5, 1e6]` porque paga `std::log(x)` + divisiones + 8 pasos Clenshaw innecesarios.
2. **Para uso general ($n \ge 100$, precisión máquina `~4e-16`):** **`Stirling3_AVX2`** (reducción IEEE-754 + polinomio minimax `log` en AVX2 + 3 términos de Stirling en $x=n+1/2$) logra **4.88x–5.44x** sobre `std::lgamma` sin depender de ninguna banda.
3. **Para banda estrecha fija ($b/a \le 2$):** **`DirectPoly_D14_AVX2`** (Chebyshev→Horner directo de `lgamma(n+1)` sin `std::log`) alcanza **`0.52 ns/op` (12.60x)** con `max_rel_err = 8.97e-15`. En bandas anchas (ratio 10x) se descarta por pérdida de precisión.

---

## 2. Rama B — Criba Segmentada Bitpack/L1/OpenMP y Señal No-MR

### 2.1 Criba segmentada sin oráculo (`src/seg_sieve_v3.cpp`)
CSV: `benchmarks/rama_b_sieve.csv` | Log: `benchmarks/rama_b_sieve.txt`  
Flags: `g++ -O3 -march=native -fopenmp -std=c++20`

- **Comparativa directa en `[10^12+3, +200k]` (7,243 primos exactos):**
  - `triangulador_v2` (baseline): `44.72 ms`
  - `seg_wheel30` (baseline con oráculo redundante): `23.50 ms`
  - **`seg_sieve_v3` (T=1, bitpack `uint64_t`, sin oráculo, `std::popcount`):** **`0.67 ms`** de segmento (`2.34 ms` total con `base_primes`) → **35.1x más rápido** en segmento (**10.0x** total).
- **Sweep de tamaño de bloque en `[10^12+3, +100M]` (T=1, 3,618,282 primos):**
  - `16 KB`: `213.71 ms` | `32 KB`: `145.15 ms` | `48 KB`: `115.80 ms` | `64 KB`: `97.67 ms` | **`128 KB`: `83.23 ms`** (`0.832 ns/int`).
  - En $10^{12}$ ($\sqrt{\text{end}} = 10^6$, 78,498 primos base), bloques de 128 KB (que caben en la L2 privada de 2 MB de cada P-core) amortizan mucho mejor el coste de división `seg_lo % p` por bloque que bloques de 16–32 KB.
- **Escalado OpenMP en `[10^12+3, +100M]` (32 KB):**
  - `T=1`: `140.95 ms` (`1.00x`) → `T=2`: `70.86 ms` (`1.99x`) → `T=4`: `40.55 ms` (`3.48x`) → `T=8`: `21.31 ms` (`6.61x`) → **`T=16`: `13.80 ms` (`10.21x`, `0.138 ns/int`)**.
- **Validación exacta a gran escala:**
  - $\pi(10^8) = 5,761,455$ [OK]: **`8.38 ms`** (`T=8`).
  - $\pi(10^9) = 50,847,534$ [OK]: **`49.62 ms`** (`T=16`, **`0.050 ns/int`**).

### 2.2 Evaluación de señal no-MR en trampas y flujo natural (`src/bench_nonmr_traps.cpp`)
CSV: `benchmarks/rama_b_nonmr_traps.csv` | Log: `benchmarks/rama_b_nonmr_traps.txt`

| Dataset | Items | `MR_Det7` (ns / mul) | `MR2_MR3_Det7` (ns / mul) | `MR2_Euler3_Det7` (ns / mul) | `BPSW_StrongLucas` (ns / mul) |
|---|---:|---:|---:|---:|---:|
| `spsp2_all<=1e7+famous` | 169 | **490.4** / 66.1 (159 stg2) | 523.7 / 68.4 (156 stg2) | 539.7 / 70.5 (144 stg2) | 729.0 / 103.1 (**169/169** stg2) |
| `carmichael_set` | 161 | **506.1** / 61.9 (16/18 stg2) | 505.4 / 61.4 (17/18 stg2) | 544.4 / 67.8 (**1/18** stg2) | 527.7 / 70.1 (**18/18** stg2) |
| `primes_1e12_10k` | 10,000 | 3363.4 / 406.8 | 3645.7 / 465.0 | 3671.4 / 465.3 | **1378.0** / **207.2** (**2.44x**) |
| `natural_wheel_1e12_100k` | 100,000 | 955.5 / 119.7 | 1036.1 / 129.9 | 1009.0 / 129.9 | **617.3** / **84.7** (**1.55x**) |

*Todos los pipelines obtuvieron **0 falsos positivos** y **0 falsos negativos**.*

### Conclusión Rama B (sin humo)
1. **`Euler-Jacobi(3)` como filtro aditivo antes de `Det7` NO ahorra trabajo real** en ningún escenario: pierde contra `MR_Det7` directo en `spsp2` (`539.7` vs `490.4 ns`), en Carmichael (`544.4` vs `506.1 ns`, cazando solo 1/18 de los que pasan MR(2)), en primos (`3671` vs `3363 ns`) y en flujo natural (`1009` vs `955 ns`).
2. **Baillie-PSW (`MR(2) + Strong Lucas PRP`) como señal no-MR sustitutiva SÍ ahorra trabajo real:** en `u64` (sin contraejemplos) reemplaza las 6 bases MR restantes, cortando las multiplicaciones modulares a la mitad en primos (**2.44x** más rápido) y dando **1.55x** en flujo natural de candidatos a $10^{12}$, además de cazar 100% de los `spsp2` (incluido `3825123056546413051`) y Carmichael en etapa 2.

---

## 3. Rama C — Perfilado `MPFR` + OpenMP y Ventana `[700, 800]`

CSVs: `benchmarks/rama_c_mpfr_baseline.csv`, `benchmarks/rama_c_mpfr_opt.csv` | Logs: `benchmarks/jijuprimos_v7_t*.txt`, `benchmarks/rama_c_mpfr_opt.txt`

### 3.1 Escalado OpenMP en `[501, 561]` (`M=380`, `1998` dig = `6696` bits)
| Variante | Hilos | `lgamma` (ms) | Speedup `lgamma` | `proj` (ms) | `eval+wilson` (ms) | Recall |
|---|---:|---:|---:|---:|---:|---|
| `jijuprimos_v7` (`static`) | 1 | 48,587 | 1.00x | 5,493 | 1,260 | 7/7 |
| `jijuprimos_v7` (`static`) | 4 | 16,735 | 2.90x | 1,787 | 1,292 | 7/7 |
| `jijuprimos_v7` (`static`) | 8 | 11,442 | **4.25x** | 1,202 | 1,272 | 7/7 |
| `jijuprimos_v7` (`static`) | 16 | 10,325 | **4.71x** | 1,078 | 1,475 | 7/7 |
| `v7_profile` (`dynamic,1` + `par_eval`) | 1 | 53,682 | 1.00x | 6,264 | 1,287 | 7/7 |
| `v7_profile` (`dynamic,1` + `par_eval`) | 4 | 20,676 | 2.60x | 2,042 | 388 (3.32x) | 7/7 |
| `v7_profile` (`dynamic,1` + `par_eval`) | 8 | 13,542 | 3.96x | 1,406 | **229 (5.63x)** | 7/7 |
| `v7_profile` (`dynamic,1` + `par_eval`) | 16 | 16,222 | **3.31x** (regresión) | 1,234 | **184 (7.00x)** | 7/7 |

### 3.2 Prueba en ventana `[701, 801]` (`n in [700, 800]`, `M=620`, `guard=280`, `prec=2877` dig = `9622` bits)
| Hilos | `lgamma` (ms) | `proj` (ms) | `eval+wilson` (ms) | Residuo máx | Sin margen `<0.5` | Recall Wilson | FP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 67,425.7 | 5,591.8 | 986.7 | `1.089e-2004` | `0/101` | **14/14** | 0 |
| 16 | 66,008.0 | 4,381.6 | 738.1 | `1.089e-2004` | `0/101` | **14/14** | 0 |

### Conclusión Rama C
1. **Contención real en `MPFR::lgamma`:** satura alrededor de **`OMP_NUM_THREADS=8`** (~4.25x de speedup en `static` frente a 8 P-cores físicos). Subir a 16 hilos aporta solo +5% en `[501, 561]` y +2.1% en `[701, 801]` (y empeora con `schedule(dynamic,1)` por mayor contención en el heap de Windows UCRT / cachés internas de Bernoulli en `mpfr_lngamma`).
2. **`eval+wilson` sí escala limpio** al paralelizarse con OpenMP (**5.63x** en 8 hilos, **7.00x** en 16 hilos).
3. **Ventana `[701, 801]` certificada 14/14 (0 FP, residuo `1.089e-2004`)**, pero confirma el muro $O(p \log p)$: `lgamma` consume el **91.1%–92.8%** del tiempo total y escala casi 6x al subir de `n=560` a `n=800`.

---

## 4. Índice de Artefactos Generados
- `src/bench_logfact_suite.cpp` → `benchmarks/rama_a_logfact.csv`, `benchmarks/rama_a_logfact.txt`
- `src/seg_sieve_v3.cpp` → `benchmarks/rama_b_sieve.csv`, `benchmarks/rama_b_sieve.txt`
- `src/bench_nonmr_traps.cpp` → `benchmarks/rama_b_nonmr_traps.csv`, `benchmarks/rama_b_nonmr_traps.txt`
- `src/jijuprimos_v7_profile.cpp` → `benchmarks/rama_c_mpfr_opt.csv`, `benchmarks/rama_c_mpfr_opt.txt`, `benchmarks/rama_c_mpfr_baseline.csv`
- Logs de línea base: `benchmarks/seg_wheel30.txt`, `benchmarks/triangulador_v2.txt`, `benchmarks/bench_logfact.txt`, `benchmarks/jijuprimos_v7_t{1,4,8,16}.txt`
- Informe consolidado: `benchmarks/INFORME_FINAL.md`
