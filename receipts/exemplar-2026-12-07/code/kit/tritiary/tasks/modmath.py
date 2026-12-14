# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

from dataclasses import dataclass

from .modsum import ModSumTask


@dataclass
class ModAddTask:

    p: int = 67
    train_frac: float = 0.3
    seed: int = 0
    split_seed: int | None = None
    extra_vocab: int = 0
    aux_logits: int = 0

    def __post_init__(self) -> None:
        if self.p < 2:
            raise ValueError("p must be at least 2")
        if self.extra_vocab < 0:
            raise ValueError("extra_vocab must be >= 0")
        if self.aux_logits < 0:
            raise ValueError("aux_logits must be >= 0")
        self._inner = ModSumTask(
            base=self.p,
            n_positions=2,
            train_frac=self.train_frac,
            seed=self.seed,
            split_seed=self.split_seed,
            lsb_first=False,
        )
        self.vocab_size = self._inner.vocab_size + self.extra_vocab
        self.eq_token = self._inner.eq_token
        self.seq_len = self._inner.seq_len
        self.output_size = self._inner.output_size + self.aux_logits
        self.loss_slice = (0, int(self._inner.output_size)) if self.aux_logits else None
        self._train_idx = self._inner._train_idx
        self._test_idx = self._inner._test_idx

    def train_set_np(self) -> tuple["np.ndarray", "np.ndarray"]:
        return self._inner.train_set_np()

    def test_set_np(self) -> tuple["np.ndarray", "np.ndarray"]:
        return self._inner.test_set_np()

    def to_dict(self) -> dict:
        d = {
            "task": "modadd",
            "p": int(self.p),
            "train_frac": float(self.train_frac),
            "seed": int(self.seed),
            "split_seed": self.split_seed,
            "vocab_size": int(self.vocab_size),
            "seq_len": int(self.seq_len),
            "output_size": int(self.output_size),
            "train_size": int(self._train_idx.size),
            "test_size": int(self._test_idx.size),
        }
        if self.extra_vocab:
            d["extra_vocab"] = int(self.extra_vocab)
        if self.aux_logits:
            d["aux_logits"] = int(self.aux_logits)
        return d
