# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
from __future__ import annotations

import hashlib
import os

import numpy as np

NATIVE = os.environ.get("TRITIARY_NATIVE_RNG", "1") != "0"
_MASK64 = (1 << 64) - 1


def subkey(master_seed: int, domain: str, step: int = 0, idx: int = 0) -> int:
    payload = f"{int(master_seed)}/{domain}/{int(step)}/{int(idx)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") & _MASK64


class KeyedRNG:

    __slots__ = ("master_seed",)

    def __init__(self, master_seed: int) -> None:
        self.master_seed = int(master_seed)


    def subkey(self, domain: str, step: int = 0, idx: int = 0) -> int:
        return subkey(self.master_seed, domain, step, idx)

    def torch_gen(self, domain: str, step: int = 0, idx: int = 0) -> "torch.Generator":
        try:
            import torch
        except ModuleNotFoundError as e:
            raise NotImplementedError(
                "KeyedRNG.torch_gen() is retired with torch -- "
                "TRITIARY_NATIVE_RNG=0 has no fallback RNG anymore; use the "
                "native path (TRITIARY_NATIVE_RNG unset or =1)."
            ) from e
        g = torch.Generator()
        g.manual_seed(self.subkey(domain, step, idx))
        return g

    def np_rng(self, domain: str, step: int = 0, idx: int = 0) -> np.random.Generator:
        return np.random.Generator(np.random.Philox(key=self.subkey(domain, step, idx)))

