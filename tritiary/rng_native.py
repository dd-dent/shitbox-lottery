# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import ctypes, ctypes.util, math, sys

import numpy as np

from tritiary import libm_apple_f32

_F32 = np.float32


class NativeRngUnavailable(NotImplementedError):
    pass


class _SC(ctypes.Structure):
    _fields_ = [("sin", ctypes.c_float), ("cos", ctypes.c_float)]


_LIBM = None


def _libm():
    global _LIBM
    if _LIBM is None:
        if sys.platform != "darwin":
            raise NativeRngUnavailable(NativeRngUnavailable.__doc__)
        m = ctypes.CDLL(ctypes.util.find_library("m"))
        for n in ("logf", "cosf", "sinf"):
            f = getattr(m, n); f.restype = ctypes.c_float; f.argtypes = [ctypes.c_float]
        m.__sincosf_stret.restype = _SC; m.__sincosf_stret.argtypes = [ctypes.c_float]
        _LIBM = m
    return _LIBM


def _vlog(x):
    return libm_apple_f32.logf_u1(np.asarray(x, dtype=_F32))


def _sincos(theta):
    return libm_apple_f32.sincosf_theta(np.asarray(theta, dtype=_F32))


def _vlog_libm(x):
    m = _libm(); return np.array([m.logf(float(v)) for v in np.asarray(x).reshape(-1)], dtype=_F32).reshape(np.shape(x))


def _sincos_libm(theta):
    m = _libm(); out = [m.__sincosf_stret(float(t)) for t in theta]
    return np.array([o.sin for o in out], dtype=_F32), np.array([o.cos for o in out], dtype=_F32)
CALLS = {"rand": 0, "normal": 0}


def _mt(subkey):
    bg = np.random.MT19937(); bg._legacy_seeding(int(subkey) & 0xFFFFFFFF); return bg


def _unif32(bg, n):
    r = bg.random_raw(n).astype(np.uint64)
    return ((r & ((1 << 24) - 1)).astype(np.float64) * 2.0 ** -24).astype(_F32)


def rand_f32(subkey, shape):
    CALLS["rand"] += 1
    n = int(np.prod(shape, dtype=np.int64)); return _unif32(_mt(subkey), n).reshape(tuple(shape))


def _fill16(d, mean, std):
    u1 = _F32(1) - d[:8]; u2 = d[8:].astype(np.float64)
    radius = np.sqrt(_F32(-2) * _vlog(u1)).astype(_F32); theta = (2.0 * math.pi * u2).astype(_F32)
    sn, cs = _sincos(theta)
    d[:8] = ((radius * cs).astype(_F32) * _F32(std) + _F32(mean)).astype(_F32)
    d[8:] = ((radius * sn).astype(_F32) * _F32(std) + _F32(mean)).astype(_F32)


def _small_normal(bg, n, mean, std):
    out = np.empty(n, dtype=np.float64); cache = None
    def u53():
        hi = int(bg.random_raw(1)[0]); lo = int(bg.random_raw(1)[0]); x = (hi << 32) | lo
        return (x & ((1 << 53) - 1)) * 2.0 ** -53
    for i in range(n):
        if cache is not None:
            out[i] = cache * std + mean; cache = None; continue
        u1 = u53(); u2 = u53(); r = math.sqrt(-2.0 * math.log1p(-u2)); th = 2.0 * math.pi * u1
        cache = r * math.sin(th); out[i] = r * math.cos(th) * std + mean
    return out.astype(_F32)


def normal_f32(subkey, shape, mean=0.0, std=1.0):
    n = int(np.prod(shape, dtype=np.int64))
    if n < 16 and sys.platform != "darwin": raise NativeRngUnavailable(NativeRngUnavailable.__doc__)
    CALLS["normal"] += 1
    bg = _mt(subkey)
    if n < 16:
        return _small_normal(bg, n, mean, std).reshape(tuple(shape))
    d = _unif32(bg, n)
    for i in range(0, n - 15, 16):
        _fill16(d[i:i + 16], mean, std)
    if n % 16:
        d[n - 16:] = _unif32(bg, 16); _fill16(d[n - 16:], mean, std)
    return d.reshape(tuple(shape))
