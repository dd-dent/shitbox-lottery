# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import numpy as np

_F32 = np.float32


def _ceil_log2(x: int) -> int:
    return 0 if x <= 1 else int(x - 1).bit_length()


def _multi_row_sum(rows: np.ndarray) -> np.ndarray:
    size = rows.shape[0]
    num_levels = 4
    level_power = max(4, _ceil_log2(size) // num_levels)
    level_step = 1 << level_power
    level_mask = level_step - 1
    acc = np.zeros((num_levels,) + rows.shape[1:], _F32)
    i = 0
    while i + level_step <= size:
        for _ in range(level_step):
            acc[0] = (acc[0] + rows[i]).astype(_F32)
            i += 1
        for j in range(1, num_levels):
            acc[j] = (acc[j] + acc[j - 1]).astype(_F32)
            acc[j - 1] = 0
            if (i & (level_mask << (j * level_power))) != 0:
                break
    while i < size:
        acc[0] = (acc[0] + rows[i]).astype(_F32)
        i += 1
    for j in range(1, num_levels):
        acc[0] = (acc[0] + acc[j]).astype(_F32)
    return acc[0]


def _row_sum(units: np.ndarray, ilp: int = 4) -> np.ndarray:
    size = units.shape[0]
    size_ilp = size // ilp
    ps = _multi_row_sum(units[: size_ilp * ilp].reshape((size_ilp, ilp) + units.shape[1:]))
    for i in range(size_ilp * ilp, size):
        ps[0] = (ps[0] + units[i]).astype(_F32)
    for k in range(1, ilp):
        ps[0] = (ps[0] + ps[k]).astype(_F32)
    return ps[0]


def torch_cpu_sum_1d(row: np.ndarray, v: int = 4) -> np.float32:
    row = np.asarray(row, _F32)
    n = len(row)
    if n < v:
        return _F32(_row_sum(row.reshape(n)))
    vs = n // v
    vec = _row_sum(row[: vs * v].reshape(vs, v))
    tot = _F32(0)
    for k in range(vs * v, n):
        tot = _F32(tot + row[k])
    for k in range(v):
        tot = _F32(tot + vec[k])
    return tot


def torch_cpu_row_absmean_clamp(weight: np.ndarray, clamp_min: float = 1e-8) -> np.ndarray:
    weight = np.asarray(weight, _F32)
    n = weight.shape[1]
    out = np.empty((weight.shape[0], 1), _F32)
    for i in range(weight.shape[0]):
        s = torch_cpu_sum_1d(np.abs(weight[i]), 4)
        out[i, 0] = np.maximum(_F32(s / _F32(n)), _F32(clamp_min))
    return out
