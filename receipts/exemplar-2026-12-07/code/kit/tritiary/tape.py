# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
from __future__ import annotations

import json
import os
import pickle
import shutil
import tempfile
import warnings
import weakref
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

_UNSERIALISABLE = object()

_TRACK1_SCALE_CLAMP = 1e-8
_TRACK1_FLOOR = 0.5 * _TRACK1_SCALE_CLAMP


class TapeFloorWarning(UserWarning):
    pass


class Track1LatticeWarning(UserWarning):
    pass


def _json_safe_default(v: Any) -> Any:
    def _convert(x: Any) -> Any:
        if is_dataclass(x) and not isinstance(x, type):
            return asdict(x)
        if isinstance(x, (list, tuple)):
            return [_convert(e) for e in x]
        return x

    converted = _convert(v)
    try:
        json.dumps(converted)
    except (TypeError, ValueError):
        return _UNSERIALISABLE
    return converted

import h5py
import numpy as np

from .datahome import resolve_or_raise
from .optim.state_schema import SCHEMA_VERSION_V2, SlotSpec, exact_resume_from_env
from .fp16_lo import CODEC as _FP16_LO_CODEC
from .packing import (
    apply_delta_np, gorilla_decode, gorilla_encode, pack_trits_np, sparse_delta_np, unpack_trits_np,
)
from .specimen_source import SpecimenSource

SCHEMA_VERSION = "1"
SCALAR_CODEC_DEFAULT = "gorilla-f32"

_SLOT_STR_TO_NP = {
    "float16": np.float16, "float32": np.float32,
    "int8": np.int8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
}


def _slot_frame(val: Any, spec: SlotSpec) -> np.ndarray:
    arr = np.array(val, copy=True)
    if spec.store_dtype is not None:
        arr = arr.astype(_SLOT_STR_TO_NP[spec.store_dtype])
    return np.ascontiguousarray(arr)


def _stack_slot_frames(frames: "list[np.ndarray | None]", spec: SlotSpec) -> np.ndarray:
    present = [fr for fr in frames if fr is not None]
    if not present:
        dtype = _SLOT_STR_TO_NP.get(spec.store_dtype, np.float32)
        return np.zeros((0,), dtype=dtype)
    template = present[0]
    if spec.semantic == "step_counter":
        frames = [
            fr.reshape(template.shape) if fr is not None and fr.size == 1 else fr
            for fr in frames
        ]
    filled = [
        fr if fr is not None else np.zeros(template.shape, dtype=template.dtype)
        for fr in frames
    ]
    return np.stack(filled, axis=0)


def _stream_stack_dataset(g, name: str, frames, *, gzip4: "bool | None", optimizer_slot: bool = False, compress: bool = True):
    n = len(frames)
    template = None
    for fr in frames:
        if fr is not None:
            template = fr
            break
    if template is None:
        return None
    if gzip4 is None:
        gzip4 = (1 + template.ndim) >= 2
    kw = {"compression": "gzip", "compression_opts": 4} if (gzip4 and compress) else {}
    ds = g.create_dataset(name, (n,) + tuple(template.shape), dtype=template.dtype, **kw)
    block = ds.chunks[0] if ds.chunks else 64
    buf: list = []
    i0 = 0
    for fr in frames:
        if fr is None:
            fr = np.zeros(template.shape, dtype=template.dtype)
        elif optimizer_slot and fr.shape != template.shape and fr.size == 1 and template.size == 1:
            fr = fr.reshape(template.shape)
        if fr.dtype != template.dtype or fr.shape != template.shape:
            raise ValueError(f"streaming finalize: frame {i0 + len(buf)} of {name!r} is {fr.dtype}{fr.shape}, template {template.dtype}{template.shape}")
        buf.append(fr)
        if len(buf) == block:
            ds[i0:i0 + len(buf)] = np.stack(buf, axis=0)
            i0 += len(buf)
            buf = []
    if buf:
        ds[i0:i0 + len(buf)] = np.stack(buf, axis=0)
    return ds


class _Spool:

    def __init__(self, directory: str | Path, stem: str) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=str(d), prefix=f"{stem}_", suffix=".spool")
        self.path = Path(name)
        self._f = os.fdopen(fd, "wb+")

    def put(self, obj: Any) -> int:
        self._f.seek(0, 2)
        off = self._f.tell()
        pickle.dump(obj, self._f, protocol=pickle.HIGHEST_PROTOCOL)
        return off

    def get(self, off: int) -> Any:
        self._f.flush()
        self._f.seek(off)
        return pickle.load(self._f)

    def close(self) -> None:
        try:
            self._f.close()
        finally:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass


class SpoolList:

    def __init__(self, spool: _Spool) -> None:
        self._spool = spool
        self._offs: list[int] = []

    def append(self, obj: Any) -> None:
        self._offs.append(self._spool.put(obj))

    def extend(self, objs: Any) -> None:
        for o in objs:
            self.append(o)

    def __len__(self) -> int:
        return len(self._offs)

    def __iter__(self):
        for off in self._offs:
            yield self._spool.get(off)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._spool.get(o) for o in self._offs[i]]
        return self._spool.get(self._offs[i])


_UNSET: Any = object()


class TapeRecorder:

    def __init__(
        self,
        path: str | Path,
        *,
        model: Any = None,
        source: SpecimenSource | None = None,
        config: dict[str, Any],
        keyframe_interval: int = 100,
        spool_dir: Any = _UNSET,
        stream_finalize: Any = _UNSET,
        stream: bool = True,
        compress: bool = True,
        exact_resume: Any = _UNSET,
        fp16_lo: Any = _UNSET,
        final_keyframe_step: int | None = None,
    ) -> None:
        for _name, _val in (("stream", stream), ("compress", compress)):
            if not isinstance(_val, bool):
                raise TypeError(f"TapeRecorder({_name}=...) must be a bool, got {type(_val).__name__} {_val!r}")
        if (model is None) == (source is None):
            raise ValueError("TapeRecorder needs exactly one of model= or source=")
        if model is not None:
            raise NotImplementedError(
                "TapeRecorder's model= convenience spelling is retired with torch "
                "-- it wrapped model= in TorchModelSource, now deleted "
                "(zero live callers passed model= instead of source= by the time "
                "this went). Pass source= -- any SpecimenSource works, "
                "and every live caller already does."
            )
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._source: SpecimenSource = source
        self.model = model
        self.config = dict(config)
        self.keyframe_interval = max(1, int(keyframe_interval))
        self.final_keyframe_step = None if final_keyframe_step is None else int(final_keyframe_step)
        if not stream:
            if (spool_dir is not _UNSET and spool_dir is not None) or (stream_finalize is not _UNSET and stream_finalize):
                raise ValueError("stream=False (the buffered opt-out) contradicts spool_dir=/stream_finalize=True")
            spool_dir, stream_finalize = None, False
        self._compress = compress
        if exact_resume is _UNSET or exact_resume is None:
            exact_resume = exact_resume_from_env()
        if not isinstance(exact_resume, bool):
            raise ValueError(f"exact_resume must be a bool, got {exact_resume!r}")
        self._exact_resume = exact_resume
        self._param_store_np = np.float32 if exact_resume else np.float16
        from .fp16_lo import fp16_lo_from_env
        if fp16_lo is _UNSET or fp16_lo is None:
            fp16_lo = fp16_lo_from_env()
        self._fp16_lo = bool(fp16_lo) and not exact_resume
        self._param_lo: dict[str, Any] = {}
        self._param_lo_exc: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self._lo_absent: set[str] = set()
        self._private_spool_dir: str | None = None
        if spool_dir is _UNSET:
            if stream_finalize is not _UNSET and stream_finalize:
                raise ValueError("stream_finalize=True needs spool_dir (it reads the keyframes back from the spool, one block at a time); drop it to get the default streaming recorder")
            if stream_finalize is not _UNSET and not stream_finalize:
                spool_dir, stream_finalize = None, False
            else:
                self._private_spool_dir = tempfile.mkdtemp(prefix=".spool_", dir=str(self.path.parent))
                weakref.finalize(self, shutil.rmtree, self._private_spool_dir, True)
                spool_dir = self._private_spool_dir
        if stream_finalize is _UNSET:
            stream_finalize = spool_dir is not None
        self._spool: _Spool | None = _Spool(spool_dir, self.path.parent.name or "tape") if spool_dir is not None else None
        if stream_finalize and spool_dir is None:
            raise ValueError("stream_finalize=True needs spool_dir (it reads the keyframes back from the spool, one block at a time)")
        self._stream_finalize = bool(stream_finalize)

        self._scalars: dict[str, list[float]] = {}
        self._scalar_steps: dict[str, list[int]] = {}
        self._checkpoint_steps: list[int] = []
        self._param_records: dict[str, list[np.ndarray]] = {}
        self._param_meta: dict[str, dict[str, Any]] = {}
        self._step_count = 0
        self.last_checkpoint_step: int | None = None

        self._last_ternary_packed: dict[str, tuple[np.ndarray, tuple[int, ...], int]] = {}

        self._ternary_scales: dict[str, list[np.ndarray]] = {}
        self._floor_warned: set[str] = set()
        self._lattice_warned: set[str] = set()

        self._optimizer_attached = False
        self._optimizer_kind: str | None = None
        self._optimizer_defaults: dict[str, Any] = {}
        self._optimizer_family: str = ""
        self._optimizer_schema: dict[str, SlotSpec] = {}
        self._optimizer_param_names: list[str] = []
        self._optimizer_records: dict[str, dict[str, "list[np.ndarray | None]"]] = {}
        self._optimizer_checkpoint_steps: list[int] = []

        self._init_param_meta()

    def _scales(self, name: str):
        if name not in self._ternary_scales:
            self._ternary_scales[name] = self._new_list()
        return self._ternary_scales[name]

    def _new_list(self):
        return SpoolList(self._spool) if self._spool is not None else []

    def _gz(self) -> dict:
        return {"compression": "gzip", "compression_opts": 4} if self._compress else {}

    def attach_optimizer(self, optimizer: Any = None) -> None:
        if self._checkpoint_steps:
            raise RuntimeError(
                "attach_optimizer must precede the first keyframe; "
                f"already have {len(self._checkpoint_steps)} checkpoint(s)."
            )
        if optimizer is not None:
            bind = getattr(self._source, "bind_optimizer", None)
            if bind is None:
                raise TypeError(
                    "attach_optimizer(optimizer) requires a source with "
                    "bind_optimizer (the torch adapter); this source binds its "
                    "optimizer itself — call attach_optimizer() with no argument."
                )
            bind(optimizer)
        if hasattr(self._source, "exact_resume"):
            self._source.exact_resume = self._exact_resume
        om = self._source.optimizer_meta()
        if om is None:
            raise RuntimeError(
                "attach_optimizer(): the source reports no optimizer bound"
            )
        self._optimizer_attached = True
        self._optimizer_kind = om["kind"]
        self._optimizer_family = om["family"]
        self._optimizer_schema = dict(om["schema"])
        self._optimizer_defaults = {
            k: v
            for k, v in (
                (k, _json_safe_default(v)) for k, v in om["hyper"].items()
            )
            if v is not _UNSERIALISABLE
        }
        self._optimizer_param_names = list(om["param_names"])
        for name in self._optimizer_param_names:
            self._optimizer_records[name] = {
                slot: self._new_list() for slot in self._optimizer_schema
            }

    def _init_param_meta(self) -> None:
        for name, meta in self._source.param_meta().items():
            self._param_meta[name] = {
                "track": meta["track"],
                "shape": tuple(meta["shape"]),
                "ternary_shadow": bool(meta.get("ternary_shadow", False)),
            }
            self._param_records[name] = self._new_list()
            if self._fp16_lo and meta["track"] != "ternary":
                self._param_lo[name] = self._new_list()
                self._param_lo_exc[name] = []


    def preload_prefix(self, parent: "TapeReader", up_to_step: int) -> None:
        if self._step_count > 0 or self._checkpoint_steps:
            raise RuntimeError(
                "preload_prefix must be called on a fresh recorder before any record_step"
            )

        for name in parent.scalar_names():
            steps = parent.scalar_steps(name)
            values = parent.scalar(name)
            mask = steps <= up_to_step
            if not mask.any():
                continue
            self._scalars[name] = [float(v) for v in values[mask].tolist()]
            self._scalar_steps[name] = [int(s) for s in steps[mask].tolist()]

        ck = parent.checkpoint_steps.tolist()
        keep_idx = [i for i, s in enumerate(ck) if int(s) <= up_to_step]
        if not keep_idx:
            return
        cross_track: list[str] = []
        with h5py.File(parent.path, "r") as f:
            for name in self._param_meta:
                safe = _safe_name(name)
                if safe not in f["track1_params"]:
                    continue
                g = f["track1_params"][safe]
                track = str(g.attrs["track"])
                child_track = self._param_meta[name]["track"]
                if track != child_track:
                    if track == "ternary" and child_track == "continuous":
                        cross_track.append(name)
                        continue
                    raise ValueError(
                        f"preload_prefix: param {name!r} is {track!r} in the "
                        f"parent tape but {child_track!r} in the child recorder; "
                        f"continuous->ternary prefix copy would trit-round real "
                        f"values. Branch this parent with a matching model."
                    )
                if track == "ternary":
                    pads = np.asarray(g["pads"][...], dtype=np.int32)
                    parent_scales = (
                        np.asarray(g["scales"][...], dtype=np.float32)
                        if "scales" in g
                        else None
                    )
                    for i in keep_idx:
                        packed = np.asarray(g["keyframes"][i], dtype=np.uint8)
                        rec = np.empty(1, dtype=np.dtype([
                            ("pad", "i4"),
                            ("packed", h5py.vlen_dtype(np.uint8)),
                        ]))
                        rec["pad"][0] = int(pads[i])
                        rec["packed"][0] = packed
                        self._param_records[name].append(rec)
                        if parent_scales is not None:
                            self._scales(name).append(
                                parent_scales[i]
                            )
                    last_i = keep_idx[-1]
                    self._last_ternary_packed[name] = (
                        np.asarray(g["keyframes"][last_i], dtype=np.uint8),
                        tuple(int(x) for x in g.attrs["shape"]),
                        int(pads[last_i]),
                    )
                else:
                    arr = np.asarray(g["keyframes"][...], dtype=self._param_store_np)
                    for i in keep_idx:
                        self._param_records[name].append(arr[i])
                    if name in self._param_lo:
                        if "keyframes_lo" in g and str(g.attrs.get("param_lo_codec", "")) == _FP16_LO_CODEC and arr.dtype == np.float16:
                            lo = np.asarray(g["keyframes_lo"][...], dtype=np.int16)
                            ptr = np.asarray(g["lo_exc_ptr"][...], dtype=np.int64)
                            eidx = np.asarray(g["lo_exc_idx"][...], dtype=np.int64)
                            ebits = np.asarray(g["lo_exc_bits"][...], dtype=np.uint32)
                            for i in keep_idx:
                                self._param_lo[name].append(lo[i])
                                self._param_lo_exc[name].append((eidx[ptr[i]:ptr[i + 1]].copy(), ebits[ptr[i]:ptr[i + 1]].copy()))
                        else:
                            self._lo_absent.add(name)

            if parent.has_optimizer and self._optimizer_param_names:
                opt_steps = parent._optimizer_checkpoint_steps
                parent_ck = parent.checkpoint_steps
                opt_keep: list[tuple[int, int]] = []
                for i in keep_idx:
                    step_val = int(parent_ck[i])
                    j = int(np.searchsorted(opt_steps, step_val))
                    if j < len(opt_steps) and int(opt_steps[j]) == step_val:
                        opt_keep.append((i, j))

                for _, j in opt_keep:
                    self._optimizer_checkpoint_steps.append(int(opt_steps[j]))

                t1o = f["track1_optimizer"]
                for name in self._optimizer_param_names:
                    safe = _safe_name(name)
                    if safe not in t1o:
                        continue
                    g = t1o[safe]
                    buf = self._optimizer_records[name]
                    for slot in self._optimizer_schema:
                        if slot in g and g[slot].shape and g[slot].shape[0] > 0:
                            arr = np.asarray(g[slot][...])
                            for _, j in opt_keep:
                                buf[slot].append(arr[j])
                        else:
                            for _ in opt_keep:
                                buf[slot].append(None)

        for i in keep_idx if cross_track else []:
            dense = parent.params_at(int(ck[i]))
            for name in cross_track:
                self._param_records[name].append(
                    np.asarray(dense[name], dtype=self._param_store_np)
                )

        self._checkpoint_steps.extend(int(ck[i]) for i in keep_idx)
        self.last_checkpoint_step = int(ck[keep_idx[-1]])
        self._step_count = up_to_step + 1


    def record_step(self, step: int, **scalars: float) -> None:
        for name, val in scalars.items():
            self._scalars.setdefault(name, []).append(float(val))
            self._scalar_steps.setdefault(name, []).append(int(step))
        self._step_count = max(self._step_count, step + 1)

        if step % self.keyframe_interval == 0 or (self.final_keyframe_step is not None and step == self.final_keyframe_step):
            self._snapshot_params(step)

    def _warn_if_below_floor(
        self, name: str, step: int, row_max: np.ndarray
    ) -> None:
        if name in self._floor_warned:
            return
        n_below = int((row_max < _TRACK1_FLOOR).sum())
        if not n_below:
            return
        self._floor_warned.add(name)
        warnings.warn(
            f"tape: {n_below} of {row_max.size} rows of {name!r} are below era "
            f"3's Track-1 recording floor ({_TRACK1_FLOOR:g}) at step {step}. "
            f"They are recorded FAITHFULLY here (era 4, from 2026-07-28: scale "
            f"is the true row max; a stored scale of 0.0 means genuinely "
            f"all-zero). A tape written before that date recorded these same "
            f"rows as all-zero trits with a scale of "
            f"{_TRACK1_SCALE_CLAMP:g}. Treat Track-1 density, sparsity and "
            f"flip_count__* for these rows as NOT comparable across that "
            f"boundary; everything at or above the floor is bit-identical "
            f"between eras.",
            TapeFloorWarning,
            stacklevel=3,
        )

    def _warn_if_off_lattice(
        self,
        name: str,
        step: int,
        w: np.ndarray,
        t_int: np.ndarray,
        scale: np.ndarray,
    ) -> None:
        if name in self._lattice_warned:
            return
        recon = t_int.astype(np.float32) * scale
        bad = recon != w
        n_bad = int(bad.sum())
        if not n_bad:
            return
        self._lattice_warned.add(name)
        n_rows_bad = int(bad.any(axis=1).sum())
        warnings.warn(
            f"tape: {name!r} is on the TERNARY track but was not on the ternary "
            f"lattice at step {step}: {n_bad} of {w.size} elements (in "
            f"{n_rows_bad} of {bad.shape[0]} rows) do not survive the round trip. "
            f"Track 1 keeps at most three values per row, so for this parameter "
            f"the tape is a LOSSY LATENT RECORD, not the model's weights — "
            f"params_at() will not return what the model held. This means no "
            f"snapping path held for it: a DeltaSigmaLinear at k_lattice > 1 "
            f"(ds_k_lattice / ds_k_schedule), or a commit_gate deferring the "
            f"snap. Record it on the continuous track instead if you need the "
            f"weights back.",
            Track1LatticeWarning,
            stacklevel=3,
        )

    def _snapshot_params(self, step: int) -> None:
        self._checkpoint_steps.append(step)
        self.last_checkpoint_step = step
        snap = self._source.snapshot()
        snap_params = snap["params"]
        for name in self._param_meta:
            meta = self._param_meta[name]
            arr = np.asarray(snap_params[name]["weight"])
            if meta["track"] == "ternary":
                w = arr.astype(np.float32, copy=False)
                row_max = np.abs(w).max(axis=1, keepdims=True)
                divisor = np.where(row_max > 0, row_max, np.float32(1.0))
                t_int = np.clip(np.rint(w / divisor), -1, 1).astype(np.int8)
                scale = np.where(row_max > 0, row_max, np.float32(0.0))
                self._warn_if_below_floor(name, step, row_max)
                self._warn_if_off_lattice(name, step, w, t_int, scale)
                packed_np, shape, pad = pack_trits_np(t_int)
                rec = np.empty(1, dtype=np.dtype([("pad", "i4"), ("packed", h5py.vlen_dtype(np.uint8))]))
                rec["pad"][0] = pad
                rec["packed"][0] = packed_np
                self._param_records[name].append(rec)
                self._scales(name).append(
                    scale.squeeze(1).astype(np.float32, copy=False)
                )

                prev = self._last_ternary_packed.get(name)
                if prev is not None:
                    prev_packed_np, prev_shape, prev_pad = prev
                    delta = sparse_delta_np(
                        prev_packed_np, packed_np, prev_shape, prev_pad,
                    )
                    flip_count = float(delta["positions"].size)
                    scalar_name = f"flip_count__{_safe_name(name)}"
                    self._scalars.setdefault(scalar_name, []).append(flip_count)
                    self._scalar_steps.setdefault(scalar_name, []).append(int(step))
                self._last_ternary_packed[name] = (packed_np, shape, pad)
            elif name in self._param_lo:
                from .fp16_lo import split
                hi, lo, eidx, ebits = split(arr)
                self._param_records[name].append(hi)
                self._param_lo[name].append(lo)
                self._param_lo_exc[name].append((eidx, ebits))
            else:
                self._param_records[name].append(arr.astype(self._param_store_np))

        if self._optimizer_attached:
            self._snapshot_optimizer(step, snap_params)

    def _snapshot_optimizer(self, step: int, snap_params: dict[str, Any]) -> None:
        self._optimizer_checkpoint_steps.append(step)
        for name in self._optimizer_param_names:
            entry = snap_params.get(name)
            if entry is None:
                continue
            buf = self._optimizer_records[name]
            slots = entry.get("opt_slots", {})
            for slot, spec in self._optimizer_schema.items():
                val = slots.get(slot)
                buf[slot].append(None if val is None else _slot_frame(val, spec))

    def finalize(self) -> None:
        with h5py.File(self.path, "w") as f:
            meta = f.create_group("meta")
            meta.attrs["config"] = json.dumps(self.config)
            meta.attrs["step_count"] = self._step_count
            meta.attrs["schema_version"] = SCHEMA_VERSION

            t2 = f.create_group("track2_continuous")
            for name, values in self._scalars.items():
                arr = np.asarray(values, dtype=np.float32)
                steps = np.asarray(self._scalar_steps[name], dtype=np.int32)
                blob = gorilla_encode(arr)
                g = t2.create_group(name)
                g.create_dataset("values", data=np.frombuffer(blob, dtype=np.uint8))
                g.create_dataset(
                    "steps", data=steps, **self._gz()
                )
                g.attrs["step_count"] = arr.size
                g.attrs["codec"] = SCALAR_CODEC_DEFAULT

            t1 = f.create_group("track1_params")
            t1.create_dataset(
                "checkpoint_steps",
                data=np.asarray(self._checkpoint_steps, dtype=np.int32),
            )
            for name, recs in self._param_records.items():
                g = t1.create_group(_safe_name(name))
                g.attrs["original_name"] = name
                g.attrs["track"] = self._param_meta[name]["track"]
                g.attrs["shape"] = list(self._param_meta[name]["shape"])
                g.attrs["ternary_shadow"] = bool(
                    self._param_meta[name].get("ternary_shadow", False)
                )
                if self._param_meta[name]["track"] == "ternary":
                    pads = np.array([r["pad"][0] for r in recs], dtype=np.int32)
                    g.create_dataset("pads", data=pads)
                    vlen = h5py.vlen_dtype(np.uint8)
                    packed_ds = g.create_dataset(
                        "keyframes", (len(recs),), dtype=vlen
                    )
                    for i, r in enumerate(recs):
                        packed_ds[i] = r["packed"][0]
                    if name in self._ternary_scales and self._ternary_scales[name]:
                        if self._stream_finalize:
                            _stream_stack_dataset(g, "scales", self._ternary_scales[name], gzip4=True, compress=self._compress)
                        else:
                            scales_arr = np.stack(self._ternary_scales[name], axis=0)
                            g.create_dataset(
                                "scales", data=scales_arr, **self._gz()
                            )
                else:
                    if recs and self._stream_finalize:
                        _stream_stack_dataset(g, "keyframes", recs, gzip4=True, compress=self._compress)
                    elif recs:
                        stacked = np.stack(recs, axis=0)
                        g.create_dataset(
                            "keyframes", data=stacked, **self._gz()
                        )
                    else:
                        g.create_dataset("keyframes", data=np.zeros((0,), dtype=self._param_store_np))
                    if self._exact_resume:
                        g.attrs["param_store_dtype"] = str(np.dtype(self._param_store_np))
                    los = self._param_lo.get(name)
                    if los is not None and name not in self._lo_absent and len(los) == len(recs) and len(los):
                        if self._stream_finalize:
                            _stream_stack_dataset(g, "keyframes_lo", los, gzip4=True, compress=self._compress)
                        else:
                            g.create_dataset("keyframes_lo", data=np.stack(list(los), axis=0), **self._gz())
                        exc = self._param_lo_exc[name]
                        ptr = np.zeros(len(exc) + 1, dtype=np.int64)
                        ptr[1:] = np.cumsum([e[0].size for e in exc])
                        g.create_dataset("lo_exc_ptr", data=ptr)
                        g.create_dataset("lo_exc_idx", data=np.concatenate([e[0] for e in exc]).astype(np.int64))
                        g.create_dataset("lo_exc_bits", data=np.concatenate([e[1] for e in exc]).astype(np.uint32))
                        g.attrs["param_lo_codec"] = _FP16_LO_CODEC

            if self._optimizer_param_names:
                t1o = f.create_group("track1_optimizer")
                t1o.attrs["schema_version"] = SCHEMA_VERSION_V2
                t1o.attrs["family"] = self._optimizer_family
                t1o.attrs["kind"] = self._optimizer_kind or ""
                hyper = json.dumps(self._optimizer_defaults)
                t1o.attrs["hyper"] = hyper
                t1o.attrs["defaults"] = hyper
                t1o.attrs["param_names"] = json.dumps(self._optimizer_param_names)
                if self._fp16_lo and self._optimizer_family == "adamw":
                    from .fp16_lo import counter_replay_manifest
                    t1o.attrs["adam_counter_replay"] = json.dumps(counter_replay_manifest(self._optimizer_defaults.get("b1"), self._optimizer_defaults.get("b2")))
                t1o.create_dataset(
                    "checkpoint_steps",
                    data=np.asarray(self._optimizer_checkpoint_steps, dtype=np.int32),
                )
                for name in self._optimizer_param_names:
                    buf = self._optimizer_records[name]
                    g = t1o.create_group(_safe_name(name))
                    g.attrs["original_name"] = name
                    for slot, spec in self._optimizer_schema.items():
                        if self._stream_finalize:
                            ds = _stream_stack_dataset(g, slot, buf.get(slot, []), gzip4=None, optimizer_slot=True, compress=self._compress)
                            if ds is not None:
                                ds.attrs["semantic"] = spec.semantic
                                ds.attrs["lossless_resume"] = bool(spec.lossless_resume)
                                ds.attrs["store_dtype"] = str(ds.dtype)
                                continue
                        arr = _stack_slot_frames(buf.get(slot, []), spec)
                        if arr.ndim >= 2:
                            ds = g.create_dataset(
                                slot, data=arr, **self._gz(),
                            )
                        else:
                            ds = g.create_dataset(slot, data=arr)
                        ds.attrs["semantic"] = spec.semantic
                        ds.attrs["lossless_resume"] = bool(spec.lossless_resume)
                        ds.attrs["store_dtype"] = str(arr.dtype)

            f.create_group("track3_probes")
        if self._spool is not None:
            self._spool.close()
            self._spool = None
        if self._private_spool_dir is not None:
            shutil.rmtree(self._private_spool_dir, ignore_errors=True)
            self._private_spool_dir = None


def _safe_name(name: str) -> str:
    return name.replace("/", "__").replace(".", "__")


class TapeReader:

    def __init__(self, path: str | Path) -> None:
        self.path = resolve_or_raise(path)
        with h5py.File(self.path, "r") as f:
            self.config: dict[str, Any] = json.loads(f["meta"].attrs["config"])
            self.step_count: int = int(f["meta"].attrs["step_count"])
            self.schema_version: str = str(f["meta"].attrs["schema_version"])
            self.checkpoint_steps: np.ndarray = np.asarray(
                f["track1_params"]["checkpoint_steps"][...], dtype=np.int32
            )
            self._param_names: list[str] = []
            for k in f["track1_params"]:
                if k == "checkpoint_steps":
                    continue
                grp = f["track1_params"][k]
                self._param_names.append(str(grp.attrs.get("original_name", k)))
            self.has_optimizer: bool = "track1_optimizer" in f
            self.optimizer_kind: str | None = None
            self.optimizer_defaults: dict[str, Any] = {}
            self.optimizer_schema_version: str | None = None
            self.optimizer_family: str | None = None
            self._optimizer_param_names: list[str] = []
            self._optimizer_checkpoint_steps: np.ndarray = np.zeros(0, dtype=np.int32)
            self._optimizer_slot_lossless: dict[str, bool] = {}
            self._optimizer_slot_semantic: dict[str, str] = {}
            if self.has_optimizer:
                t1o = f["track1_optimizer"]
                self.optimizer_kind = str(t1o.attrs.get("kind", "")) or None
                self.optimizer_schema_version = (
                    str(t1o.attrs["schema_version"])
                    if "schema_version" in t1o.attrs else None
                )
                self.optimizer_family = (
                    str(t1o.attrs["family"]) if "family" in t1o.attrs
                    else (self.optimizer_kind.lower() if self.optimizer_kind else None)
                )
                _hyper = t1o.attrs.get("hyper", t1o.attrs.get("defaults", "{}"))
                try:
                    self.optimizer_defaults = json.loads(_hyper)
                except (TypeError, json.JSONDecodeError):
                    self.optimizer_defaults = {}
                try:
                    self._optimizer_param_names = list(
                        json.loads(t1o.attrs.get("param_names", "[]"))
                    )
                except (TypeError, json.JSONDecodeError):
                    self._optimizer_param_names = []
                if "checkpoint_steps" in t1o:
                    self._optimizer_checkpoint_steps = np.asarray(
                        t1o["checkpoint_steps"][...], dtype=np.int32
                    )
                else:
                    m = 0
                    if self._optimizer_param_names:
                        first_safe = _safe_name(self._optimizer_param_names[0])
                        if first_safe in t1o and "exp_avg" in t1o[first_safe]:
                            m = int(t1o[first_safe]["exp_avg"].shape[0])
                    self._optimizer_checkpoint_steps = (
                        self.checkpoint_steps[-m:].copy() if m > 0
                        else self.checkpoint_steps.copy()
                    )
                if self._optimizer_param_names:
                    first_safe = _safe_name(self._optimizer_param_names[0])
                    if first_safe in t1o:
                        for slot, ds in t1o[first_safe].items():
                            self._optimizer_slot_semantic[slot] = str(
                                ds.attrs.get("semantic", slot)
                            )
                            self._optimizer_slot_lossless[slot] = bool(
                                ds.attrs["lossless_resume"]
                                if "lossless_resume" in ds.attrs
                                else (slot == "step")
                            )


    def scalar(self, name: str) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            t2 = f["track2_continuous"]
            if name not in t2:
                raise KeyError(f"scalar '{name}' not in tape; available: {list(t2)}")
            g = t2[name]
            codec = g.attrs.get("codec", SCALAR_CODEC_DEFAULT)
            codec = codec.decode() if isinstance(codec, bytes) else str(codec)
            if codec != SCALAR_CODEC_DEFAULT:
                raise ValueError(f"scalar '{name}': unknown codec {codec!r} (this reader decodes {SCALAR_CODEC_DEFAULT!r} only)")
            blob = bytes(g["values"][...].tobytes())
            return gorilla_decode(blob)

    def scalar_steps(self, name: str) -> np.ndarray:
        with h5py.File(self.path, "r") as f:
            t2 = f["track2_continuous"]
            if name not in t2:
                raise KeyError(f"scalar '{name}' not in tape; available: {list(t2)}")
            return np.asarray(t2[name]["steps"][...], dtype=np.int32)

    def scalar_names(self) -> list[str]:
        with h5py.File(self.path, "r") as f:
            return list(f["track2_continuous"].keys())


    @property
    def param_names(self) -> list[str]:
        return list(self._param_names)

    def param_info(self, name: str) -> dict[str, Any]:
        with h5py.File(self.path, "r") as f:
            g = f["track1_params"][_safe_name(name)]
            return {
                "track": str(g.attrs["track"]),
                "shape": tuple(int(x) for x in g.attrs["shape"]),
                "ternary_shadow": bool(g.attrs.get("ternary_shadow", False)),
            }

    def params_at(self, step: int) -> dict[str, np.ndarray]:
        idx = int(np.searchsorted(self.checkpoint_steps, step, side="right") - 1)
        if idx < 0:
            raise ValueError(f"no checkpoint at or before step {step}")
        out: dict[str, np.ndarray] = {}
        with h5py.File(self.path, "r") as f:
            for name in self._param_names:
                g = f["track1_params"][_safe_name(name)]
                shape = tuple(int(x) for x in g.attrs["shape"])
                if g.attrs["track"] == "ternary":
                    packed = np.asarray(g["keyframes"][idx], dtype=np.uint8)
                    pad = int(g["pads"][idx])
                    arr = unpack_trits_np(packed, shape, pad).astype(np.float32)
                    if "scales" in g:
                        scale = np.asarray(g["scales"][idx], dtype=np.float32)
                        arr = arr * scale.reshape(-1, 1)
                    out[name] = arr
                else:
                    out[name] = np.asarray(g["keyframes"][idx])
        return out

    def params_exact_at(self, step: int) -> dict[str, np.ndarray] | None:
        from .fp16_lo import join
        out = self.params_at(step)
        idx = int(np.searchsorted(self.checkpoint_steps, step, side="right") - 1)
        with h5py.File(self.path, "r") as f:
            for name in self._param_names:
                g = f["track1_params"][_safe_name(name)]
                if g.attrs["track"] == "ternary" or out[name].dtype != np.float16:
                    continue
                if "keyframes_lo" not in g or str(g.attrs.get("param_lo_codec", "")) != _FP16_LO_CODEC:
                    return None
                ptr = g["lo_exc_ptr"]
                a, b = int(ptr[idx]), int(ptr[idx + 1])
                out[name] = join(out[name], np.asarray(g["keyframes_lo"][idx]), np.asarray(g["lo_exc_idx"][a:b]), np.asarray(g["lo_exc_bits"][a:b]))
        return out


    def optimizer_param_names(self) -> list[str]:
        return list(self._optimizer_param_names)

    def optimizer_slot_lossless(self) -> dict[str, bool]:
        return dict(self._optimizer_slot_lossless)

    def optimizer_state_at(self, step: int) -> dict[str, dict[str, Any]]:
        if not self.has_optimizer:
            return {}
        opt_steps = self._optimizer_checkpoint_steps
        if len(opt_steps) == 0 or step < int(opt_steps[0]):
            return {}
        idx = int(np.searchsorted(opt_steps, step, side="right") - 1)
        out: dict[str, dict[str, Any]] = {}
        with h5py.File(self.path, "r") as f:
            t1o = f["track1_optimizer"]
            for name in self._optimizer_param_names:
                g = t1o[_safe_name(name)]
                slots: dict[str, Any] = {}
                for slot, ds in g.items():
                    if ds.ndim == 0 or ds.shape[0] <= idx:
                        continue
                    semantic = self._optimizer_slot_semantic.get(slot, slot)
                    if slot == "step" or semantic == "step_counter":
                        slots[slot] = int(np.asarray(ds[idx]).ravel()[0])
                    else:
                        slots[slot] = np.asarray(ds[idx])
                out[name] = slots
        return out

    def param_trajectory(self, name: str) -> np.ndarray:
        if name not in self._param_names:
            raise KeyError(f"unknown parameter {name!r}")
        with h5py.File(self.path, "r") as f:
            g = f["track1_params"][_safe_name(name)]
            shape = tuple(int(x) for x in g.attrs["shape"])
            if g.attrs["track"] == "ternary":
                packed_obj = g["keyframes"][...]
                pads = np.asarray(g["pads"][...], dtype=np.int32)
                scales_arr = (
                    np.asarray(g["scales"][...], dtype=np.float32)
                    if "scales" in g
                    else None
                )
                tensors = []
                for i in range(len(packed_obj)):
                    packed_i = np.asarray(packed_obj[i], dtype=np.uint8)
                    t = unpack_trits_np(packed_i, shape, int(pads[i])).astype(np.float32)
                    if scales_arr is not None:
                        t = t * scales_arr[i].reshape(-1, 1)
                    tensors.append(t)
                return np.stack(tensors, axis=0)
            return np.asarray(g["keyframes"][...], dtype=np.float32)
