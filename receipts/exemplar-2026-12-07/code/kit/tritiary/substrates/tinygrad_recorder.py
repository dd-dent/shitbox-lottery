# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

from typing import Any

import numpy as np

from ..fingerprint import (
    ParamAnatomy,
    _Hashers,
    _param_payload_np,
)
from ..optim.state_schema import SlotSpec


def _delta_sigma_optimizer_meta_np(hyper: dict, order: list[str], cfg) -> dict[str, Any]:
    from ..optim.state_schema import (
        SEM_INTEGRATOR_BUFFER, SEM_INTEGRATOR_SCALE, SEM_INTEGRATOR_TRITS,
        SEM_LATTICE_DEPTH, SEM_LATTICE_SCALE, SEM_MOMENT1, SEM_MOMENT2,
        SEM_PROPOSAL_HISTORY, SEM_STEP)
    stages = getattr(cfg, "ds_stages", ()) or None
    dsm_compose = str(getattr(cfg, "ds_compose", "additive"))
    use_adam_shaper = True
    slots: dict[str, SlotSpec] = {"scale": SlotSpec(SEM_LATTICE_SCALE), "half": SlotSpec(SEM_LATTICE_DEPTH)}
    if stages is None:
        slots["buffer"] = SlotSpec(SEM_INTEGRATOR_BUFFER)
        slots["buffer_scale"] = SlotSpec(SEM_INTEGRATOR_SCALE)
        slots["buffer_trits"] = SlotSpec(SEM_INTEGRATOR_TRITS)
    else:
        is_ncf = dsm_compose == "ncf"
        for i in range(len(stages)):
            slots[f"stage_{i}_buffer_scale"] = SlotSpec(SEM_INTEGRATOR_SCALE)
            slots[f"stage_{i}_buffer_trits"] = SlotSpec(SEM_INTEGRATOR_TRITS)
            if is_ncf and i > 0:
                slots[f"stage_{i}_nhist"] = SlotSpec(SEM_PROPOSAL_HISTORY)
    if use_adam_shaper:
        slots["exp_avg"] = SlotSpec(SEM_MOMENT1)
        slots["exp_avg_sq"] = SlotSpec(SEM_MOMENT2)
        slots["step"] = SlotSpec(SEM_STEP)
    stages_out = (
        None if stages is None
        else [{"k": k, "dither": d, "buffer_leak": lk, "weight": w} for (k, d, lk, w) in stages]
    )
    hyper_out = dict(
        lr=hyper["lr"], betas=(hyper["b1"], hyper["b2"]), weight_decay=hyper["weight_decay"],
        use_adam_shaper=use_adam_shaper, shaper_kind="adam",
        buffer_leak=float(getattr(cfg, "ds_leak", 1.0)),
        buffer_type=("k5_dither" if getattr(cfg, "ds_dither", False) else "k5_nodither"),
        dsm_stages=stages_out, dsm_compose=dsm_compose, eps=1e-8,
    )
    return {"family": "delta_sigma", "kind": "DeltaSigmaTernary", "hyper": hyper_out,
            "param_names": list(order), "schema": slots}


class TinySource:

    def __init__(self, trainer: Any, *, lr: float, betas: tuple[float, float],
                 eps: float, weight_decay: float) -> None:
        self.trainer = trainer
        cfg = trainer.cfg
        self._ds = bool(getattr(cfg, "ds", False))
        from ..specimen_source import classify_ternary_and_shadow
        self._ternary_track, self._shadow_names = classify_ternary_and_shadow(
            ternary=bool(cfg.ternary), k_storage=cfg.k_storage, ds=self._ds,
            ternary_weights=set(cfg.ternary_weights),
            all_names=set(trainer.model.p),
        )
        self._hyper = {
            "lr": lr, "b1": betas[0], "b2": betas[1],
            "eps": eps, "weight_decay": weight_decay,
        }
        from ..optim.state_schema import exact_resume_from_env
        self.exact_resume = exact_resume_from_env()

    def _track(self, name: str) -> str:
        return "ternary" if name in self._ternary_track else "continuous"

    def param_meta(self) -> dict[str, dict[str, Any]]:
        meta: dict[str, dict[str, Any]] = {}
        for name, t in self.trainer.model.p.items():
            meta[name] = {
                "track": self._track(name),
                "shape": tuple(t.shape),
                "ternary_shadow": name in self._ternary_track or name in self._shadow_names,
            }
        return meta

    def optimizer_meta(self) -> dict[str, Any] | None:
        if self._ds:
            return _delta_sigma_optimizer_meta_np(self._hyper, list(self.trainer.order), self.trainer.cfg)
        schema = {
            "moment1": SlotSpec(semantic="moment1"),
            "moment2": SlotSpec(semantic="moment2"),
        }
        if self.exact_resume:
            from ..optim.state_schema import SEM_BIAS_COUNTER
            schema["b1_t"] = SlotSpec(semantic=SEM_BIAS_COUNTER)
            schema["b2_t"] = SlotSpec(semantic=SEM_BIAS_COUNTER)
        return {
            "family": "adamw",
            "kind": "AdamW",
            "hyper": dict(self._hyper),
            "param_names": list(self.trainer.order),
            "schema": schema,
        }

    def snapshot(self) -> dict[str, Any]:
        snap = self.trainer.specimen_source()
        if self.exact_resume and not self._ds:
            bits = {k: np.asarray(getattr(self.trainer.opt, k).numpy(), dtype=np.float32).reshape(1).copy() for k in ("b1_t", "b2_t")}
            for entry in snap["params"].values():
                entry["opt_slots"] = {**entry["opt_slots"], **{k: v.copy() for k, v in bits.items()}}
        for name, entry in snap["params"].items():
            entry["track"] = self._track(name)
        return snap

    def tracks(self) -> dict[str, str]:
        return {name: self._track(name) for name in self.trainer.model.p}


class ArrayFingerprintAccumulator:

    def __init__(self, tracks: dict[str, str], checkpoints: list[int]) -> None:
        self._tracks = dict(tracks)
        self._checkpoints = set(int(s) for s in checkpoints)
        self._folded: set[int] = set()
        self._hashers = _Hashers()

    @property
    def checkpoints(self) -> list[int]:
        return sorted(self._checkpoints)

    def observe(self, step: int, weights: dict[str, np.ndarray]) -> None:
        if step not in self._checkpoints or step in self._folded:
            return
        self._folded.add(step)
        for name in sorted(weights):
            arr = np.ascontiguousarray(weights[name])
            track = self._tracks.get(name, "continuous")
            payload = _param_payload_np(name, arr, track, continuous_dtype="<f4")
            self._hashers.fold(step, name, track, tuple(arr.shape), payload)

    def digest(self) -> dict[str, str]:
        return self._hashers.digest()


def _array_cardinalities(w: np.ndarray) -> tuple[int, int, int, int, float]:
    w = np.asarray(w, dtype=np.float32)
    if w.ndim == 1:
        w = w.reshape(1, -1)
    elif w.ndim > 2:
        w = w.reshape(w.shape[0], -1)
    measured = int(np.unique(w).size)
    per_row = [int(np.unique(w[r]).size) for r in range(w.shape[0])]
    max_abs = float(np.abs(w).max()) if w.size else 0.0
    return measured, max(per_row), min(per_row), sum(1 for c in per_row if c <= 1), max_abs


def compute_anatomy_arrays(
    weights: dict[str, np.ndarray],
    tracks: dict[str, str],
    lattice: dict[str, tuple[int, int]],
) -> dict[str, ParamAnatomy]:
    out: dict[str, ParamAnatomy] = {}
    for name, w in weights.items():
        measured, max_row, min_row, dead_rows, max_abs = _array_cardinalities(w)
        declared_k: int | None = None
        n_scales = 1
        occupancy: float | None = None
        if name in lattice:
            declared_k, n_scales = lattice[name]
            denom = (3 ** declared_k) * max(1, n_scales)
            occupancy = measured / denom if denom else None
        out[name] = ParamAnatomy(
            name=name,
            track=tracks.get(name, "continuous"),
            declared_lattice_k=declared_k,
            n_scales=n_scales,
            measured_cardinality=measured,
            max_row_cardinality=max_row,
            lattice_occupancy=occupancy,
            commit_gate=None,
            min_row_cardinality=min_row,
            n_dead_rows=dead_rows,
            max_abs=max_abs,
        )
    return out


def build_tinygrad_fingerprint(**kw: Any) -> dict[str, Any]:
    from ..fingerprint import build_fingerprint
    if kw.setdefault("framework", "tinygrad") != "tinygrad":
        raise ValueError(f"tinygrad writer must stamp framework='tinygrad', got {kw['framework']!r}")
    return build_fingerprint(**kw)
