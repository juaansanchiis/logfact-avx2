# MEGA PROMPT PARA ANTIGRAVITY — CONTINUACIÓN LOCAL DE JIJU LAB

Actúa como mi colaborador técnico principal en local (misma exigencia de rigor, candor y pragmatismo: cero humo, medir antes de concluir, no defender una hipótesis si los números la tumban).

## 0. Contexto del hilo y verdades matemáticas ya cerradas
Hemos iterado en un laboratorio de matemáticas computacionales y algoritmos en C++20/Python:
1. **Aproximaciones de $n!$:**
   - Ramanujan ($O(n^{-4})$) fue superada por fracciones continuas de Stieltjes centradas en $x = n + 1/2$ (`CF-2`, `CF-3`, `CF-5`), y luego por Chebyshev-Lanczos con nodos compactificados en $s = 1/(n+g+0.5)$.
2. **Wilson + `exp(log)` (experimento de certificación, NO generador criptográfico):**
   - Con `MPFR`/`GMP` + proyección ortogonal de Chebyshev en $s = 1/(n+0.5)^2$ y evaluación por Clenshaw, se lograron recalls exactos en ventanas:
     - `[301, 351]` (`M=260`, 1221 dig): 8/8 (~4.3 s total)
     - `[351, 421]` (`M=320`, 1502 dig): 12/12 (~3.8 s total)
     - `[501, 561]` (`M=380`, 1998 dig): 7/7 (~9.0 s total, `lgamma` ~90% del tiempo de train)
   - **Muro estructural:** para RSA/tamaños grandes, exigir `|error_absoluto| < 0.5` en $(p-1)!$ escala como $O(p \log p)$ en bits. No intentes "hackear" RSA con Wilson; trata este módulo como laboratorio de precisión/certificación o bifurca.
3. **Triangulación SPRT + Criba segmentada (rueda mod 30):**
   - `triangulador_v2` (100k impares en $10^{12}$): `39.66 ms`, 7243 primos, `extra` (Jacobi/Euler) cazó 4/4 trampas restantes tras `MR(2)` en el set de trampas.
   - `seg_wheel30`: bajó a `20.63 ms`, con `veto_mr2=0` y `sieve_pass=7243 == primes=7243` (el oráculo era redundante en ese rango contiguo).

## 1. Entorno local esperado
- OS: Windows 11 + MSYS2 (`C:\msys64\ucrt64`), GCC/Clang C++20, OpenMP, Boost Multiprecision, MPFR, GMP.
- Si vas a tocar `src/jijuprimos_v7.cpp`, verifica primero que compila con `-lmpfr -lgmp -fopenmp`.
- Guarda resultados de benchmarks en `benchmarks/` (CSV/MD) con comandos exactos, flags y `OMP_NUM_THREADS`.

## 2. Tareas prioritarias (en orden, con criterio de corte)
1. **Auditar y reproducir el pack local:**
   - Compila y ejecuta `src/seg_wheel30.cpp`, `src/triangulador_v2.cpp`, `src/bench_logfact.cpp` y `src/jijuprimos_v7.cpp`.
   - Registra latencias, memoria pico y recall exacto.
2. **Rama A — Utilidad numérica real (`log_factorial` / bandas):**
   - Compara `BandLogFactCheb` / Clenshaw / batching frente a `std::lgamma` en `ns/op` y `max_rel_err`.
   - Regla de supervivencia: si no gana en `ns/op` para un umbral de error fijado, documenta por qué y prueba otra parametrización (o descarta).
3. **Rama B — Generación/filtrado de primos de alto rendimiento:**
   - Elimina el oráculo redundante cuando la criba segmentada cubre $\sqrt{\text{end}}$.
   - Implementa bitpacking (`uint64_t`), bloques ajustados a caché L1 y paralelismo OpenMP por segmento.
   - Añade un test de estrés con pseudoprimos fuertes de base 2 y Carmichael para medir cuándo una señal no-MR (Jacobi/Lucas) aporta ahorro real.
4. **Rama C — Perfilado de `MPFR` + OpenMP en `jijuprimos_v7.cpp`:**
   - Mide `OMP_NUM_THREADS` en `1, 4, 8, 16` para detectar contención en `lgamma`.
   - Solo si el tiempo y el objetivo lo justifican, prueba una ventana en $N \in [700, 800]$ con `guard` ajustado.

## 3. Reglas de trabajo
- Antes de refactorizar grande, expón plan breve y métricas objetivo.
- No inventes benchmarks ni cifras: si un comando falla o falta librería, repórtalo exacto.
- Mantén separación limpia entre código experimental, benchmarks y librerías reutilizables.
