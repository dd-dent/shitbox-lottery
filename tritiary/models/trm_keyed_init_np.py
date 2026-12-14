# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import hashlib

import numpy as np

from .. import rng_native
from ._torch_cpu_sum import torch_cpu_row_absmean_clamp
from .trm_spec import trm_param_spec

_MASK64 = (1 << 64) - 1


def _subkey(master_seed: int, domain: str, step: int = 0, idx: int = 0) -> int:
    payload = f"{int(master_seed)}/{domain}/{int(step)}/{int(idx)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") & _MASK64


def trm_keyed_init_np(cfg) -> dict[str, np.ndarray]:
    spec = trm_param_spec(cfg)

    ds_modules = {fqn.removesuffix(".ds_scale") for fqn, (_, _, k) in spec.items() if k == "scale_derived"}

    out: dict[str, np.ndarray] = {}
    pre_snap: dict[str, np.ndarray] = {}
    for fqn, (shape, dtype, init_kind) in spec.items():
        assert dtype == "float32"
        if init_kind == "keyed":
            val = rng_native.normal_f32(
                _subkey(cfg.seed, f"init/{fqn}"), shape, 0.0, 0.02
            ).astype(np.float32)
            out[fqn] = val
            module_name = fqn.removesuffix(".weight")
            if module_name in ds_modules:
                pre_snap[module_name] = val
        elif init_kind == "zero":
            out[fqn] = np.zeros(shape, dtype=np.float32)
        elif init_kind == "scale_derived":
            module_name = fqn.removesuffix(".ds_scale")
            out[fqn] = torch_cpu_row_absmean_clamp(pre_snap[module_name], clamp_min=1e-8)
        else:
            raise ValueError(f"trm_keyed_init_np: unrecognised init_kind {init_kind!r} for {fqn!r}")

    for module_name, w in pre_snap.items():
        out[f"{module_name}.weight"] = np.sign(w).astype(np.float32)

    return out
