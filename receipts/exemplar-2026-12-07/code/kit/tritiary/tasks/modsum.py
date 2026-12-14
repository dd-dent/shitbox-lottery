# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_DATASET_MAX = 1 << 17


@dataclass
class ModSumTask:

    base: int = 2
    n_positions: int = 8
    train_frac: float = 0.5
    seed: int = 0
    split_seed: int | None = None
    lsb_first: bool = True

    def __post_init__(self) -> None:
        if self.base < 2:
            raise ValueError("base must be at least 2")
        if self.n_positions < 1:
            raise ValueError("n_positions must be at least 1")
        n = self.base ** self.n_positions
        if n > _DATASET_MAX:
            raise ValueError(
                f"base^n_positions = {n} > 2^17; too large for the bestiary"
            )
        self.vocab_size = self.base + 1
        self.eq_token = self.base
        self.seq_len = self.n_positions + 1
        self.output_size = self.base

        effective_split_seed = self.seed if self.split_seed is None else self.split_seed
        rng = np.random.default_rng(effective_split_seed)
        perm = rng.permutation(n)
        train_n = int(n * self.train_frac)
        self._train_idx = np.sort(perm[:train_n])
        self._test_idx = np.sort(perm[train_n:])


    def _make_np(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        digits = np.empty((idx.size, self.n_positions), dtype=np.int64)
        x = idx.astype(np.int64).copy()
        for i in range(self.n_positions):
            digits[:, i] = x % self.base
            x //= self.base
        if not self.lsb_first:
            digits = digits[:, ::-1]
        y = digits.sum(axis=1) % self.base
        eq_col = np.full((idx.size, 1), self.eq_token, dtype=np.int64)
        x_out = np.concatenate([digits, eq_col], axis=1)
        return x_out, y.astype(np.int64)

    def train_set_np(self) -> tuple[np.ndarray, np.ndarray]:
        return self._make_np(self._train_idx)

    def test_set_np(self) -> tuple[np.ndarray, np.ndarray]:
        return self._make_np(self._test_idx)


    def to_dict(self) -> dict:
        return {
            "task": "modsum",
            "base": int(self.base),
            "n_positions": int(self.n_positions),
            "train_frac": float(self.train_frac),
            "seed": int(self.seed),
            "vocab_size": int(self.vocab_size),
            "seq_len": int(self.seq_len),
            "output_size": int(self.output_size),
            "train_size": int(self._train_idx.size),
            "test_size": int(self._test_idx.size),
        }
