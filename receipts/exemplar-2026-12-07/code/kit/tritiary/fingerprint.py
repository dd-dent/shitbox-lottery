# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import hashlib
import struct
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .packing import pack_trits_np
from .tape import _TRACK1_FLOOR, _safe_name

FINGERPRINT_VERSION = 1

CHECKPOINT_FRACTIONS: tuple[float, ...] = (0.0, 0.01, 0.10, 0.50, 0.90, 1.0)

ANATOMY_EPS = 1e-3

LATTICE_EXTINCTION_FLOOR = float(_TRACK1_FLOOR)

_ERA3_SCALE_CLAMP = 1e-8


def normalize_substrate(device: torch.device | str) -> str:
    s = str(device).lower()
    if s.startswith("mps"):
        return "mps"
    if s.startswith("cuda"):
        return "cuda"
    return "cpu"


def substrate_tier(substrate: str) -> int:
    return 1 if substrate == "cpu" else 2


def fingerprint_checkpoints(steps: int, keyframe_interval: int) -> list[int]:
    if steps <= 0:
        return []
    keyframe_interval = max(1, int(keyframe_interval))
    last = steps - 1
    grid = list(range(0, steps, keyframe_interval))
    if not grid:
        grid = [0]
    chosen: set[int] = set()
    for frac in CHECKPOINT_FRACTIONS:
        target = frac * last
        nearest = min(grid, key=lambda g: (abs(g - target), g))
        chosen.add(nearest)
    return sorted(chosen)


def _frame(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


def _ternary_payload_np(w: np.ndarray) -> bytes:
    w = np.asarray(w, dtype=np.float32)
    if w.ndim == 1:
        w = w.reshape(1, -1)
    scale = np.clip(np.abs(w).max(axis=1, keepdims=True), 1e-8, None)
    t_int = np.clip(np.round(w / scale), -1, 1).astype(np.int8)
    packed, _shape, pad = pack_trits_np(t_int)
    scale_bytes = scale.squeeze(1).astype("<f4").tobytes()
    return bytes(packed.astype(np.uint8).tobytes()) + struct.pack("<i", pad) + scale_bytes


def _continuous_payload_np(arr: np.ndarray, dtype: str) -> bytes:
    return np.ascontiguousarray(arr).astype(dtype).tobytes()


def _param_payload_np(name: str, arr: np.ndarray, track: str, *, continuous_dtype: str) -> bytes:
    if track == "ternary":
        return _ternary_payload_np(arr)
    return _continuous_payload_np(arr, continuous_dtype)


@dataclass
class _Hashers:
    full: Any = field(default_factory=lambda: hashlib.blake2b(digest_size=32))
    ternary: Any = field(default_factory=lambda: hashlib.blake2b(digest_size=32))
    continuous: Any = field(default_factory=lambda: hashlib.blake2b(digest_size=32))

    def fold(self, step: int, name: str, track: str, shape: tuple[int, ...], payload: bytes) -> None:
        header = _frame(f"step:{step}".encode()) + _frame(name.encode()) + \
            _frame(track.encode()) + _frame(repr(tuple(int(x) for x in shape)).encode())
        block = header + _frame(payload)
        self.full.update(block)
        if track == "ternary":
            self.ternary.update(block)
        else:
            self.continuous.update(block)

    def digest(self) -> dict[str, str]:
        return {
            "full": self.full.hexdigest(),
            "ternary": self.ternary.hexdigest(),
            "continuous": self.continuous.hexdigest(),
        }


@dataclass
class ParamAnatomy:

    name: str
    track: str
    declared_lattice_k: int | None
    n_scales: int
    measured_cardinality: int
    max_row_cardinality: int
    lattice_occupancy: float | None
    commit_gate: dict[str, float] | None = None
    min_row_cardinality: int = 0
    n_dead_rows: int = 0
    max_abs: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SpeciesViolation(Exception):

    def __init__(self, violations: list[dict[str, Any]]):
        self.violations = violations
        head = violations[0] if violations else {}
        super().__init__(
            f"{len(violations)} species violation(s); "
            f"first: {head.get('name')} declared k={head.get('declared_lattice_k')} "
            f"but max_row_cardinality={head.get('max_row_cardinality')} "
            f"> bound {head.get('bound'):.3f}" if violations else "no violations"
        )


def anatomy_violations(
    anatomy: dict[str, ParamAnatomy], *, eps: float = ANATOMY_EPS
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a in anatomy.values():
        if a.declared_lattice_k is None:
            continue
        bound = (3 ** a.declared_lattice_k) * (1.0 + eps)
        if a.max_row_cardinality > bound:
            out.append({
                "name": a.name,
                "declared_lattice_k": a.declared_lattice_k,
                "max_row_cardinality": a.max_row_cardinality,
                "measured_cardinality": a.measured_cardinality,
                "lattice_occupancy": a.lattice_occupancy,
                "bound": bound,
            })
    return out


def verify_anatomy(anatomy: dict[str, ParamAnatomy], *, eps: float = ANATOMY_EPS) -> None:
    v = anatomy_violations(anatomy, eps=eps)
    if v:
        raise SpeciesViolation(v)


def lattice_extinctions(
    anatomy: dict[str, ParamAnatomy], *, floor: float = LATTICE_EXTINCTION_FLOOR
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a in anatomy.values():
        if a.declared_lattice_k is None:
            continue
        reasons: list[str] = []
        if a.max_row_cardinality <= 1:
            reasons.append("dead_cardinality")
        if a.max_abs < floor:
            reasons.append("below_recording_floor")
        if reasons:
            out.append({
                "name": a.name,
                "reasons": reasons,
                "declared_lattice_k": a.declared_lattice_k,
                "max_abs": a.max_abs,
                "floor": float(floor),
                "max_row_cardinality": a.max_row_cardinality,
                "min_row_cardinality": a.min_row_cardinality,
                "n_dead_rows": a.n_dead_rows,
                "n_scales": a.n_scales,
            })
    return out


def build_fingerprint(
    *,
    expr_id: str,
    substrate: str,
    checkpoints: list[int],
    hashes: dict[str, str],
    anatomy: dict[str, ParamAnatomy],
    rng_version: int,
    framework: str = "torch",
    libs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    violations = anatomy_violations(anatomy)
    extinctions = lattice_extinctions(anatomy)
    record: dict[str, Any] = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "tier": substrate_tier(substrate),
        "expr_id": expr_id,
        "substrate_id": substrate,
        "rng_version": int(rng_version),
        "checkpoints": list(checkpoints),
        "hash": hashes["full"],
        "ternary_hash": hashes["ternary"],
        "continuous_hash": hashes["continuous"],
        "anatomy": {name: a.to_dict() for name, a in anatomy.items()},
        "anatomy_ok": not violations,
        "species_violations": violations,
        "framework": framework,
        "lattice_alive": not extinctions,
        "lattice_extinctions": extinctions,
    }
    if record["tier"] == 2:
        record["role"] = "single_draw"
    if libs is not None:
        record["libs"] = libs
    return record


def capture_libs(framework: str) -> dict[str, Any]:
    import importlib.metadata as md
    import sys

    def ver(name: str) -> str | None:
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None
    out: dict[str, Any] = {"sys_executable": sys.executable, "python": ".".join(str(v) for v in sys.version_info[:3]),
                           "torch": ver("torch"), "tinygrad": ver("tinygrad"), "numpy": np.__version__}
    if framework == "tinygrad":
        from tinygrad.helpers import BEAM, CACHELEVEL, JIT
        out["tinygrad_knobs"] = {"BEAM": int(BEAM.value), "JIT": int(JIT.value), "CACHELEVEL": int(CACHELEVEL.value)}
    return out


class Era3IdentityAmbiguityWarning(UserWarning):
    pass


def era3_identity_ambiguity(tape_path: str) -> dict[str, Any]:
    import h5py

    out: dict[str, int] = {}
    rows_at_clamp = rows_total = 0
    with h5py.File(tape_path, "r") as f:
        t1 = f.get("track1_params")
        if t1 is not None:
            for key in t1:
                g = t1[key]
                if not hasattr(g, "keys") or "scales" not in g:
                    continue
                s = np.asarray(g["scales"][...], dtype=np.float32)
                rows_total += int(s.size)
                n = int((s == np.float32(_ERA3_SCALE_CLAMP)).sum())
                if n:
                    out[str(g.attrs.get("original_name", key))] = n
                rows_at_clamp += n
    return {
        "ambiguous": rows_at_clamp > 0,
        "rows_at_clamp": rows_at_clamp,
        "rows_total": rows_total,
        "params": out,
    }


def tier0_fingerprint_from_tape(
    tape_path: str, *, expr_id: str, checkpoints: list[int] | None = None
) -> dict[str, Any]:
    import h5py

    _amb = era3_identity_ambiguity(tape_path)
    if _amb["ambiguous"]:
        warnings.warn(
            f"tier-0 fingerprint of {tape_path!r} is IDENTITY-AMBIGUOUS: "
            f"{_amb['rows_at_clamp']} of {_amb['rows_total']} stored row-scales sit "
            f"exactly at era 3's clamp (1e-8), where a sub-floor row was recorded as "
            f"all-zero trits. tier-0 and tier-1 ternary_hash may disagree for those "
            f"rows and the discriminating information was destroyed at write time — "
            f"no repair recovers it. Do not cite this hash as a bare identity; cite it "
            f"with this bound. Params: {_amb['params']}",
            Era3IdentityAmbiguityWarning,
            stacklevel=2,
        )

    with h5py.File(tape_path, "r") as f:
        meta = f["meta"]
        cfg = None
        try:
            import json
            cfg = json.loads(meta.attrs["config"])
        except Exception:
            cfg = None
        step_count = int(meta.attrs["step_count"])
        t1 = f["track1_params"]
        tape_ckpts = np.asarray(t1["checkpoint_steps"][...], dtype=np.int64).tolist()
        keyframe_interval = _infer_keyframe_interval(tape_ckpts)
        if checkpoints is None:
            checkpoints = fingerprint_checkpoints(step_count, keyframe_interval)
        idx_for = {c: _nearest_prior_index(tape_ckpts, c) for c in checkpoints}

        groups: list[tuple[str, str, tuple[int, ...], Any]] = []
        for key in t1:
            if key == "checkpoint_steps":
                continue
            g = t1[key]
            name = str(g.attrs.get("original_name", key))
            track = str(g.attrs["track"])
            shape = tuple(int(x) for x in g.attrs["shape"])
            groups.append((name, track, shape, g))

        hashers = _Hashers()
        for step in checkpoints:
            idx = idx_for[step]
            if idx is None:
                continue
            for name, track, shape, g in sorted(groups, key=lambda x: x[0]):
                if track == "ternary":
                    packed = np.asarray(g["keyframes"][idx], dtype=np.uint8)
                    pad = int(np.asarray(g["pads"])[idx])
                    payload = bytes(packed.tobytes()) + struct.pack("<i", pad)
                    if "scales" in g:
                        scale = np.asarray(g["scales"][idx], dtype=np.float32)
                        payload += scale.astype("<f4").tobytes()
                    hashers.fold(step, name, track, shape, payload)
                else:
                    arr = np.asarray(g["keyframes"][idx])
                    payload = np.ascontiguousarray(arr).astype("<f2" if arr.dtype == np.float16 else arr.dtype.newbyteorder("<")).tobytes()
                    hashers.fold(step, name, track, shape, payload)

    hashes = hashers.digest()
    return {
        "fingerprint_version": FINGERPRINT_VERSION,
        "tier": 0,
        "expr_id": expr_id,
        "substrate_id": "cpu",
        "continuous_fidelity": "fp16",
        "checkpoints": list(checkpoints),
        "hash": hashes["full"],
        "ternary_hash": hashes["ternary"],
        "continuous_hash": hashes["continuous"],
    }


def _infer_keyframe_interval(checkpoint_steps: list[int]) -> int:
    if len(checkpoint_steps) >= 2:
        return max(1, int(checkpoint_steps[1] - checkpoint_steps[0]))
    return 1


def _nearest_prior_index(checkpoint_steps: list[int], step: int) -> int | None:
    idx = None
    for i, s in enumerate(checkpoint_steps):
        if s <= step:
            idx = i
        else:
            break
    return idx


def trit_agreement(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return float("nan")
    return float((a == b).mean())


def _majority_trit(vectors: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(vectors, axis=0)
    votes = np.stack([(stacked == v).sum(axis=0) for v in (-1, 0, 1)], axis=0)
    return np.array([-1, 0, 1], dtype=np.int8)[votes.argmax(axis=0)]


def build_tier2_calibration(
    draws: list[dict[str, np.ndarray]],
    *,
    expr_id: str,
    cpu_anchor_hash: str,
    rng_version: int,
    cpu_anchor_trits: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    if len(draws) < 3:
        raise ValueError(f"tier-2 calibration needs ≥ 3 MPS draws, got {len(draws)}")
    names = sorted(set().union(*[set(d) for d in draws]))
    mps_mean: dict[str, list[int]] = {}
    per_param_band: dict[str, dict[str, float]] = {}
    substrate_bias: dict[str, float] = {}
    all_pairwise: list[float] = []
    for name in names:
        vecs = [d[name] for d in draws if name in d]
        if len(vecs) < 2:
            continue
        mean = _majority_trit(vecs)
        mps_mean[name] = mean.astype(int).tolist()
        agrs_vs_mean = [trit_agreement(v, mean) for v in vecs]
        pairwise = [
            trit_agreement(vecs[i], vecs[j])
            for i in range(len(vecs)) for j in range(i + 1, len(vecs))
        ]
        per_param_band[name] = {
            "mean_vs_mean": float(np.mean(agrs_vs_mean)),
            "pairwise_min": float(np.min(pairwise)) if pairwise else float("nan"),
        }
        all_pairwise.extend(pairwise)
        if cpu_anchor_trits is not None and name in cpu_anchor_trits:
            substrate_bias[name] = trit_agreement(cpu_anchor_trits[name], mean)
    band_min = float(np.min(all_pairwise)) if all_pairwise else float("nan")
    band_mean = float(np.mean(all_pairwise)) if all_pairwise else float("nan")
    band_std = float(np.std(all_pairwise)) if all_pairwise else 0.0
    threshold = min(band_min, band_mean - 3.0 * band_std)
    return {
        "fingerprint_version": FINGERPRINT_VERSION,
        "tier": 2,
        "expr_id": expr_id,
        "substrate_id": "mps",
        "rng_version": int(rng_version),
        "cpu_anchor": cpu_anchor_hash,
        "n_draws": len(draws),
        "mps_mean": mps_mean,
        "calibration": {
            "per_param": per_param_band,
            "band_mean": band_mean,
            "band_min": band_min,
            "band_std": band_std,
            "substrate_bias": substrate_bias,
        },
        "thresholds": {"min_agreement_vs_mps_mean": threshold},
        "role": "calibration",
    }


def tier2_membership(
    candidate: dict[str, np.ndarray], tier2_record: dict[str, Any]
) -> tuple[bool, dict[str, float]]:
    mean = {k: np.asarray(v, dtype=np.int8) for k, v in tier2_record.get("mps_mean", {}).items()}
    threshold = float(tier2_record["thresholds"]["min_agreement_vs_mps_mean"])
    agreements: dict[str, float] = {}
    member = True
    for name, mvec in mean.items():
        if name not in candidate:
            member = False
            continue
        a = trit_agreement(candidate[name], mvec)
        agreements[name] = a
        if not (a >= threshold):
            member = False
    return member, agreements
