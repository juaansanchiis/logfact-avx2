"""Benchmark jiju_avx2 (C ABI + AVX2) directly against scipy.special / scipy.stats."""
import csv
import time
from pathlib import Path
import numpy as np
from scipy import special, stats

import jiju_avx2 as jiju


def bench_ns(fn, n_elem, reps=20):
    fn()  # warmup
    best = 1e30
    for _ in range(3):
        t0 = time.perf_counter_ns()
        for _ in range(reps):
            out = fn()
        t1 = time.perf_counter_ns()
        ns = (t1 - t0) / (reps * n_elem)
        if ns < best:
            best = ns
    return best, out


def main():
    N = 100_000
    t = np.linspace(0.0, 1.0, N, dtype=np.float64)
    out_buf = np.empty(N, dtype=np.float64)
    rows = []

    def run(name, sp_fn, jj_fn, note=""):
        t_sp, y_sp = bench_ns(sp_fn, N)
        t_jj, y_jj = bench_ns(jj_fn, N)
        finite_sp = np.isfinite(y_sp)
        if np.all(finite_sp):
            denom = np.maximum(1.0, np.abs(y_sp))
            max_rel = float(np.max(np.abs(y_jj - y_sp) / denom))
        else:
            max_rel = float("nan")
        sp_speedup = t_sp / t_jj
        rows.append((name, t_sp, t_jj, sp_speedup, max_rel, note))

    # 1. gammaln(n+1)
    x = 1000.0 + 1000.0 * t
    run("logfact [1k,2k]", lambda: special.gammaln(x + 1.0), lambda: jiju.logfact(x, out_buf))

    # 2. log_binom (asymmetric k << n)
    n_arr = 100_000.0 + 900_000.0 * t
    k_arr = 15.0 + 85.0 * np.mod(t * 13.0, 1.0)
    run(
        "log_binom asym",
        lambda: special.gammaln(n_arr + 1.0) - special.gammaln(k_arr + 1.0) - special.gammaln(n_arr - k_arr + 1.0),
        lambda: jiju.log_binom(n_arr, k_arr, out_buf),
        "vs 3x special.gammaln",
    )

    # 3. betaln
    a_arr = 101.0 + 1900.0 * t
    b_arr = 101.0 + 1900.0 * np.mod(t * 31.0, 1.0)
    run("log_beta [101,2k]", lambda: special.betaln(a_arr, b_arr), lambda: jiju.log_beta(a_arr, b_arr, out_buf))

    # 4. poisson.logpmf
    kp = np.floor(100.0 + 1900.0 * t)
    lamp = kp * (0.7 + 0.6 * np.mod(t * 23.0, 1.0))
    run("poisson.logpmf", lambda: stats.poisson.logpmf(kp, lamp), lambda: jiju.log_poisson_pmf(kp, lamp, out_buf))

    # 5. hypergeom.logpmf (genomic enrichment)
    Nh = np.floor(20_000.0 + 80_000.0 * t)
    Kh = np.floor(200.0 + 800.0 * np.mod(t * 17.0, 1.0))
    nh = np.floor(100.0 + 400.0 * np.mod(t * 29.0, 1.0))
    kh = np.floor(15.0 + 65.0 * np.mod(t * 43.0, 1.0))
    run(
        "hypergeom.logpmf",
        lambda: stats.hypergeom.logpmf(kh, Nh, Kh, nh),
        lambda: jiju.log_hypergeom_pmf(Nh, Kh, nh, kh, out_buf),
    )

    # 6. betabinom.logpmf
    nb = np.floor(500.0 + 1500.0 * t)
    kb = np.floor(15.0 + 65.0 * np.mod(t * 19.0, 1.0))
    ab = 15.0 + 35.0 * np.mod(t * 23.0, 1.0)
    bb = 10_000.0 + 90_000.0 * t
    run(
        "betabinom.logpmf",
        lambda: stats.betabinom.logpmf(kb, nb, ab, bb),
        lambda: jiju.log_betabinom_pmf(nb, kb, ab, bb, out_buf),
    )

    # 7. digamma
    xd = 10.0 + 990.0 * t
    run("digamma [10,1k]", lambda: special.digamma(xd), lambda: jiju.digamma(xd, out_buf))

    # 8. erfcx
    xe = 4.0 + 996.0 * t
    run("erfcx [4,1k]", lambda: special.erfcx(xe), lambda: jiju.erfcx(xe, out_buf))

    # 9. log_ndtr (extreme tail [-500, -40])
    xn = -500.0 + 460.0 * t
    run("log_ndtr [-500,-40]", lambda: special.log_ndtr(xn), lambda: jiju.log_ndtr(xn, out_buf))

    # 10. log_ndtri vs ndtri(exp(y)) on [-500, -2] and extreme [-1e6, -800]
    yn = -500.0 + 498.0 * t
    run("log_ndtri [-500,-2]", lambda: special.ndtri(np.exp(yn)), lambda: jiju.log_ndtri(yn, out_buf))

    y_ext = -800.0 * np.power(1250.0, t)
    t_sp_ext, y_sp_ext = bench_ns(lambda: special.ndtri(np.exp(y_ext)), N)
    t_jj_ext, y_jj_ext = bench_ns(lambda: jiju.log_ndtri(y_ext, out_buf), N)
    n_bad_sp = int(np.sum(~np.isfinite(y_sp_ext)))
    rows.append(("log_ndtri [-1e6,-800]", t_sp_ext, t_jj_ext, t_sp_ext / t_jj_ext, 0.0, f"scipy -inf={n_bad_sp}/{N}"))

    out_csv = Path(__file__).resolve().parent.parent / "benchmarks" / "python_vs_scipy.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["function", "scipy_ns", "jiju_avx2_ns", "speedup", "max_rel_diff", "note"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.3f}", f"{r[2]:.3f}", f"{r[3]:.2f}", f"{r[4]:.3e}", r[5]])

    print(f"{'Function':<22} {'SciPy(ns)':>10} {'Jiju(ns)':>10} {'Speedup':>9} {'MaxRelDiff':>12}  Note")
    print("-" * 86)
    for name, tsp, tjj, sp, err, note in rows:
        print(f"{name:<22} {tsp:10.2f} {tjj:10.2f} {sp:8.2f}x {err:12.2e}  {note}")


if __name__ == "__main__":
    main()
