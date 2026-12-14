# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

from dataclasses import dataclass

from .modsum import ModSumTask


@dataclass
class ParityTask:

    n_bits: int = 8
    train_frac: float = 0.5
    seed: int = 0
    split_seed: int | None = None

    def __post_init__(self) -> None:
        if self.n_bits < 2:
            raise ValueError("n_bits must be at least 2")
        if self.n_bits > 16:
            raise ValueError("n_bits > 16 would generate >65K examples; out of scope")
        self._inner = ModSumTask(
            base=2,
            n_positions=self.n_bits,
            train_frac=self.train_frac,
            seed=self.seed,
            split_seed=self.split_seed,
            lsb_first=True,
        )
        self.vocab_size = self._inner.vocab_size
        self.eq_token = self._inner.eq_token
        self.seq_len = self._inner.seq_len
        self.output_size = self._inner.output_size
        self._train_idx = self._inner._train_idx
        self._test_idx = self._inner._test_idx

    def train_set_np(self) -> tuple["np.ndarray", "np.ndarray"]:
        return self._inner.train_set_np()

    def test_set_np(self) -> tuple["np.ndarray", "np.ndarray"]:
        return self._inner.test_set_np()

    def to_dict(self) -> dict:
        return {
            "task": "parity",
            "n_bits": int(self.n_bits),
            "train_frac": float(self.train_frac),
            "seed": int(self.seed),
            "split_seed": self.split_seed,
            "vocab_size": int(self.vocab_size),
            "seq_len": int(self.seq_len),
            "output_size": int(self.output_size),
            "train_size": int(self._train_idx.size),
            "test_size": int(self._test_idx.size),
        }
