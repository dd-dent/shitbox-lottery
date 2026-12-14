# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import os

import numpy as np

CODEC = "fp16_ulp_delta_v1"
ESCAPE = np.int16(-32768)
ENV_FP16_LO = "TRITIARY_FP16_LO"


def fp16_lo_from_env() -> bool:
    return os.environ.get(ENV_FP16_LO, "").strip().lower() in ("1", "true", "yes")


def split(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.ascontiguousarray(x, dtype=np.float32)
    hi = x.astype(np.float16)
    xb = x.view(np.int32).astype(np.int64)
    hb = hi.astype(np.float32).view(np.int32).astype(np.int64)
    d = xb - hb
    hi_abs = np.abs(hi)
    esc = ~(np.isfinite(hi) & (hi_abs >= np.float16(6.103515625e-05))) | (d < -32767) | (d > 32767)
    lo = np.where(esc, np.int64(ESCAPE), d).astype(np.int16)
    idx = np.flatnonzero(esc.reshape(-1)).astype(np.int64)
    bits = x.reshape(-1).view(np.uint32)[idx].copy()
    return hi, lo, idx, bits


def join(hi: np.ndarray, lo: np.ndarray, exc_idx: np.ndarray, exc_bits: np.ndarray) -> np.ndarray:
    hb = np.asarray(hi, dtype=np.float16).astype(np.float32).view(np.int32).astype(np.int64)
    lo64 = np.asarray(lo, dtype=np.int16).astype(np.int64)
    out = (hb + np.where(lo64 == int(ESCAPE), 0, lo64)).astype(np.int32).view(np.float32).copy()
    flat = out.reshape(-1).view(np.uint32)
    flat[np.asarray(exc_idx, dtype=np.int64)] = np.asarray(exc_bits, dtype=np.uint32)
    return out


def adam_counters(b1: float, b2: float, n_steps: int) -> tuple[np.float32, np.float32]:
    f1, f2 = np.float32(b1), np.float32(b2)
    t1 = t2 = np.float32(1.0)
    for _ in range(int(n_steps)):
        t1 = np.float32(t1 * f1)
        t2 = np.float32(t2 * f2)
    return t1, t2


COUNTER_LAW = "f32_leftfold_from_1_one_mul_per_step_v1"


def counter_replay_manifest(b1, b2) -> dict:
    import importlib.metadata as _m
    try:
        ver = _m.version("tinygrad")
    except Exception:
        ver = "unknown"
    return {"law": COUNTER_LAW, "impl": "tinygrad.nn.optim.LAMB(adam=True)", "impl_version": ver, "dtype": "float32",
            "b1": None if b1 is None else float(b1), "b2": None if b2 is None else float(b2)}


def counter_replay_mismatch(stored: dict, b1, b2) -> list[str]:
    here = counter_replay_manifest(b1, b2)
    return [k for k in ("law", "impl", "impl_version", "dtype", "b1", "b2") if stored.get(k) != here[k]]
