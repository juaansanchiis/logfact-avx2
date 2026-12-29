"""Zero-copy Python ctypes wrapper for libjiju_avx2 (C++20 AVX2/FMA)."""
import ctypes
from pathlib import Path
import numpy as np

_DBL_P = ctypes.POINTER(ctypes.c_double)
_SZ = ctypes.c_size_t


def _load_lib():
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "build" / "libjiju_avx2.dll",
        root / "build" / "libjiju_avx2.so",
        root / "build" / "libjiju_avx2.dylib",
    ]
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            break
    else:
        raise FileNotFoundError(
            "Shared library not found. Build it with: "
            "g++ -O3 -march=native -std=c++20 -shared -static-libgcc -static-libstdc++ "
            "src/jiju_capi.cpp -o build/libjiju_avx2.dll"
        )

    for fn in ("jiju_logfact", "jiju_digamma", "jiju_erfcx", "jiju_log_ndtr", "jiju_log_ndtri"):
        getattr(lib, fn).argtypes = [_DBL_P, _DBL_P, _SZ]
        getattr(lib, fn).restype = None

    for fn in ("jiju_log_binom", "jiju_log_beta", "jiju_log_poisson_pmf"):
        getattr(lib, fn).argtypes = [_DBL_P, _DBL_P, _DBL_P, _SZ]
        getattr(lib, fn).restype = None

    lib.jiju_log_negbinom_pmf.argtypes = [_DBL_P, _DBL_P, _DBL_P, _DBL_P, _SZ]
    lib.jiju_log_negbinom_pmf.restype = None

    for fn in ("jiju_log_hypergeom_pmf", "jiju_log_betabinom_pmf"):
        getattr(lib, fn).argtypes = [_DBL_P, _DBL_P, _DBL_P, _DBL_P, _DBL_P, _SZ]
        getattr(lib, fn).restype = None

    return lib


_LIB = _load_lib()


def _as_c_f64(arr):
    return np.ascontiguousarray(arr, dtype=np.float64)


def _ptr(arr):
    return arr.ctypes.data_as(_DBL_P)


def _unary(fn, x, out=None):
    x = _as_c_f64(x)
    if out is None:
        out = np.empty_like(x)
    fn(_ptr(x), _ptr(out), x.size)
    return out


def _binary(fn, a, b, out=None):
    a, b = _as_c_f64(a), _as_c_f64(b)
    if out is None:
        out = np.empty_like(a)
    fn(_ptr(a), _ptr(b), _ptr(out), a.size)
    return out


def logfact(x, out=None):
    return _unary(_LIB.jiju_logfact, x, out)


def digamma(x, out=None):
    return _unary(_LIB.jiju_digamma, x, out)


def erfcx(x, out=None):
    return _unary(_LIB.jiju_erfcx, x, out)


def log_ndtr(x, out=None):
    return _unary(_LIB.jiju_log_ndtr, x, out)


def log_ndtri(y, out=None):
    return _unary(_LIB.jiju_log_ndtri, y, out)


def log_binom(n, k, out=None):
    return _binary(_LIB.jiju_log_binom, n, k, out)


def log_beta(a, b, out=None):
    return _binary(_LIB.jiju_log_beta, a, b, out)


def log_poisson_pmf(k, lam, out=None):
    return _binary(_LIB.jiju_log_poisson_pmf, k, lam, out)


def log_negbinom_pmf(k, r, p, out=None):
    k, r, p = _as_c_f64(k), _as_c_f64(r), _as_c_f64(p)
    if out is None:
        out = np.empty_like(k)
    _LIB.jiju_log_negbinom_pmf(_ptr(k), _ptr(r), _ptr(p), _ptr(out), k.size)
    return out


def log_hypergeom_pmf(N, K, n, k, out=None):
    N, K, n, k = _as_c_f64(N), _as_c_f64(K), _as_c_f64(n), _as_c_f64(k)
    if out is None:
        out = np.empty_like(N)
    _LIB.jiju_log_hypergeom_pmf(_ptr(N), _ptr(K), _ptr(n), _ptr(k), _ptr(out), N.size)
    return out


def log_betabinom_pmf(n, k, alpha, beta, out=None):
    n, k, alpha, beta = _as_c_f64(n), _as_c_f64(k), _as_c_f64(alpha), _as_c_f64(beta)
    if out is None:
        out = np.empty_like(n)
    _LIB.jiju_log_betabinom_pmf(_ptr(n), _ptr(k), _ptr(alpha), _ptr(beta), _ptr(out), n.size)
    return out
