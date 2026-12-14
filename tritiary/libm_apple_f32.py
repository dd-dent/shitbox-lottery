# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

_F32 = np.float32
_TABLE = None
_DATA = Path(__file__).with_name("data") / "apple_libm_f32_exceptions.npz"
_TWO_PI = 2.0 * math.pi


def _table():
    global _TABLE
    if _TABLE is None:
        z = np.load(_DATA)
        _TABLE = {nm: (z[f"{nm}_in"], z[f"{nm}_out"]) for nm in ("log", "sin", "cos")}
    return _TABLE


def _patch(nm, x, y):
    keys, vals = _table()[nm]
    xb = x.view(np.uint32); pos = np.searchsorted(keys, xb); pos[pos == len(keys)] = 0
    hit = keys[pos] == xb
    yb = y.view(np.uint32).copy(); yb[hit] = vals[pos[hit]]
    return yb.view(_F32)


def logf_u1(u1):
    x = np.ascontiguousarray(u1, dtype=_F32).reshape(-1)
    k = (1.0 - x.astype(np.float64)) * 2.0 ** 24
    if not ((k >= 0) & (k < 2 ** 24) & (k == np.floor(k))).all():
        raise ValueError("logf_u1: input outside rng_native's u1 domain (1 - k*2**-24); no bit-exactness is claimed there")
    with np.errstate(divide="ignore"):
        y = np.log(x.astype(np.float64)).astype(_F32)
    return _patch("log", x, y).reshape(np.shape(u1))


def sincosf_theta(theta):
    x = np.ascontiguousarray(theta, dtype=_F32).reshape(-1)
    k0 = np.rint(x.astype(np.float64) / _TWO_PI * 2.0 ** 24)
    ok = np.zeros(x.shape, dtype=bool)
    for dk in (-2, -1, 0, 1, 2):
        k = k0 + dk
        ok |= (k >= 0) & (k < 2 ** 24) & ((_TWO_PI * (k * 2.0 ** -24)).astype(_F32) == x)
    if not ok.all():
        raise ValueError("sincosf_theta: input outside rng_native's theta domain (float32(2*pi*k*2**-24)); no bit-exactness is claimed there")
    t = x.astype(np.float64)
    s = _patch("sin", x, np.sin(t).astype(_F32)); c = _patch("cos", x, np.cos(t).astype(_F32))
    return s.reshape(np.shape(theta)), c.reshape(np.shape(theta))
