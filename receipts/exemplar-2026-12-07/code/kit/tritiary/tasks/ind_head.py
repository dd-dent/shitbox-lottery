# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class IndHeadTask:

    vocab_size: int = 32
    seq_len: int = 64
    batch_size: int = 256
    eval_batch_size: int = 256
    eval_seed: int = 42
    planted_eval_seed: int = 43
    planted_eval_size: int = 64
    seed: int = 0
    zipf_alpha: float = 0.0

    targets_per_position: bool = field(default=True, init=False, repr=False)
    eq_token: None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.seq_len % 2 != 0:
            raise ValueError(f"seq_len must be even; got {self.seq_len}")
        if self.zipf_alpha < 0:
            raise ValueError(f"zipf_alpha must be >= 0; got {self.zipf_alpha}")
        self.output_size: int = self.vocab_size
        self._rng = np.random.default_rng(self.seed)
        if self.zipf_alpha > 0:
            ranks = np.arange(1, self.vocab_size + 1, dtype=np.float64)
            weights = ranks ** (-self.zipf_alpha)
            self._token_pmf: np.ndarray | None = weights / weights.sum()
        else:
            self._token_pmf = None


    def _make_repeated(
        self, rng: np.random.Generator, n: int
    ) -> tuple[np.ndarray, np.ndarray]:
        half = self.seq_len // 2
        if self._token_pmf is not None:
            prefix_ext = rng.choice(self.vocab_size, size=(n, half + 1), p=self._token_pmf)
        else:
            prefix_ext = rng.integers(0, self.vocab_size, size=(n, half + 1))
        x_half = prefix_ext[:, :-1]
        y_half = prefix_ext[:, 1:]
        x = np.concatenate([x_half, x_half], axis=1)
        y = np.concatenate([y_half, y_half], axis=1)
        return x, y


    def next_batch_np(
        self, rng: np.random.Generator | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        x, y = self._make_repeated(rng if rng is not None else self._rng, self.batch_size)
        return x.copy(), y.copy()


    def eval_set_np(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.eval_seed)
        x, y = self._make_repeated(rng, self.eval_batch_size)
        return x.copy(), y.copy()

    def planted_eval_set_np(self) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        rng = np.random.default_rng(self.planted_eval_seed)
        n = self.planted_eval_size
        half = self.seq_len // 2
        x, _y = self._make_repeated(rng, n)
        planted: list[tuple[int, int, int]] = []
        for i in range(n):
            k = int(rng.integers(0, half - 1))
            q = half + k
            kp = k + 1
            token = int(x[i, q])
            planted.append((q, kp, token))
        return x.copy(), planted


    def train_set_np(self) -> tuple[np.ndarray, np.ndarray]:
        return self.eval_set_np()

    def test_set_np(self) -> tuple[np.ndarray, np.ndarray]:
        return self.eval_set_np()

    def to_dict(self) -> dict:
        return {
            "task": "ind_head",
            "vocab_size": int(self.vocab_size),
            "seq_len": int(self.seq_len),
            "batch_size": int(self.batch_size),
            "eval_batch_size": int(self.eval_batch_size),
            "eval_seed": int(self.eval_seed),
            "planted_eval_seed": int(self.planted_eval_seed),
            "planted_eval_size": int(self.planted_eval_size),
            "seed": int(self.seed),
            "output_size": int(self.output_size),
            "zipf_alpha": float(self.zipf_alpha),
        }
