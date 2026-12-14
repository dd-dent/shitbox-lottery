# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import hashlib
import math

import numpy as np

from .. import rng_native
from ._torch_cpu_sum import torch_cpu_row_absmean_clamp
from .ttsm_spec import ttsm_param_spec

_MASK64 = (1 << 64) - 1


def _log_arange_f32(n: int) -> np.ndarray:
    return np.array([math.log(i) for i in range(1, n + 1)], dtype=np.float64).astype(np.float32)


def _subkey(master_seed: int, domain: str, step: int = 0, idx: int = 0) -> int:
    payload = f"{int(master_seed)}/{domain}/{int(step)}/{int(idx)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") & _MASK64


def ttsm_keyed_init_np(cfg) -> dict[str, np.ndarray]:
    spec = ttsm_param_spec(cfg)

    ds_modules = {fqn.removesuffix(".ds_scale") for fqn, (_, _, k) in spec.items() if k == "scale_derived"}

    out: dict[str, np.ndarray] = {}
    pre_snap: dict[str, np.ndarray] = {}
    shadow_of: list[str] = []

    for fqn, (shape, dtype, init_kind) in spec.items():
        assert dtype == "float32"
        if init_kind == "shadow_of_weight":
            shadow_of.append(fqn.removesuffix(".shadow"))
            out[fqn] = None
            continue
        if init_kind == "keyed":
            module_name = fqn.removesuffix(".weight")
            val = rng_native.normal_f32(
                _subkey(cfg.seed, f"init/{module_name}.weight"), shape, 0.0, 0.02
            ).astype(np.float32)
            out[fqn] = val
            if module_name in ds_modules:
                pre_snap[module_name] = val
        elif init_kind == "scale_derived":
            module_name = fqn.removesuffix(".ds_scale")
            w = pre_snap[module_name]
            out[fqn] = torch_cpu_row_absmean_clamp(w, clamp_min=1e-8)
        elif init_kind == "deterministic":
            if fqn.endswith(".A_log"):
                d_inner, d_state = shape
                row = (cfg.a_log_zipf_alpha * _log_arange_f32(d_state)).astype(np.float32)
                out[fqn] = np.broadcast_to(row, (d_inner, d_state)).copy()
            elif fqn.endswith(".D") or fqn.endswith(".norm.weight") or fqn == "norm_f.weight":
                out[fqn] = np.ones(shape, dtype=np.float32)
            elif fqn.endswith(".norm.bias") or fqn == "norm_f.bias":
                out[fqn] = np.zeros(shape, dtype=np.float32)
            else:
                raise ValueError(f"ttsm_keyed_init_np: unrecognised deterministic fqn {fqn!r}")
        elif init_kind == "zero":
            out[fqn] = np.zeros(shape, dtype=np.float32)
        else:
            raise ValueError(f"ttsm_keyed_init_np: unrecognised init_kind {init_kind!r} for {fqn!r}")

    for module_name, w in pre_snap.items():
        out[f"{module_name}.weight"] = np.sign(w).astype(np.float32)

    for module_name in shadow_of:
        out[f"{module_name}.shadow"] = out[f"{module_name}.weight"].copy()

    return out
