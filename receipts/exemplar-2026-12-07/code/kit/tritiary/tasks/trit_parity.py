# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

from dataclasses import dataclass

from .modsum import ModSumTask


_N_TRITS_MAX = 10


@dataclass
class TritParityTask:

    n_trits: int = 8
    train_frac: float = 0.5
    seed: int = 0
    split_seed: int | None = None

    def __post_init__(self) -> None:
        if self.n_trits < 2:
            raise ValueError("n_trits must be at least 2")
        if self.n_trits > _N_TRITS_MAX:
            raise ValueError(
                f"n_trits > {_N_TRITS_MAX} would generate >2^17 examples; out of scope"
            )
        self._inner = ModSumTask(
            base=3,
            n_positions=self.n_trits,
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
            "task": "trit_parity",
            "n_trits": int(self.n_trits),
            "train_frac": float(self.train_frac),
            "seed": int(self.seed),
            "split_seed": self.split_seed,
            "vocab_size": int(self.vocab_size),
            "seq_len": int(self.seq_len),
            "output_size": int(self.output_size),
            "train_size": int(self._train_idx.size),
            "test_size": int(self._test_idx.size),
        }
