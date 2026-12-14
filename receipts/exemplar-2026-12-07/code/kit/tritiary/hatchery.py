# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
from __future__ import annotations

import hashlib
import json
import warnings
import logging
import math
from dataclasses import MISSING, asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

from .datahome import list_subdirs, resolve_path
from .rng import KeyedRNG
from .specimen import (
    _SPECIMEN_PATTERN,
    SpecimenMeta,
    allocate_specimen,
    is_qualified_specimen_id,
    meta_backend,
    now_iso,
    qualify_specimen_id,
)
from .tape import TapeReader, TapeRecorder
from .tasks import IndHeadTask, ModAddTask, ParityTask, TritParityTask
from .config import (
    HatchConfig,
    _K_SCHEDULE_VALID_ROLES,
    _TTSM_K_SCHEDULE_VALID_ROLES,
    _ARCH_KEYS,
    _ARCH_WEIGHT_COMPATIBLE_KEYS,
    _TASK_KEYS,
    _TASK_SAFE_KEYS,
    _OPTIMIZER_KEYS,
    _OPTIMIZER_SAFE_KEYS,
    _OPTIMIZER_DIRECTIONAL_KEYS,
    _RECORDING_KEYS,
    _RECORDING_SAFE_KEYS,
    _TRAINER_KEYS,
    _TRAINER_SAFE_KEYS,
    _RUNTIME_KEYS,
    _BACKEND_KEYS,
    _META_KEYS,
    _ALL_CATEGORIZED_KEYS,
    _CONFIG_HASH_KEYS,
    _hatch_field_defaults,
    config_hash,
)


class UnknownDeclarationKeyError(ValueError):
    pass


def parse_hatch_declaration(raw: "str | dict[str, Any] | None") -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        if text.startswith("@"):
            path = Path(text[1:].strip()).expanduser()
            try:
                text = path.read_text()
            except OSError as exc:
                raise ValueError(
                    f"hatch declaration '@{path}': cannot read the file ({exc})"
                ) from exc
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"hatch declaration must be valid JSON (or '@path' to a JSON "
                f"file): {exc}"
            ) from exc
    if not isinstance(raw, dict):
        raise ValueError(
            "hatch declaration must be a JSON object / dict of HatchConfig "
            f"field names, got {type(raw).__name__}"
        )

    known = {f.name for f in fields(HatchConfig)}
    unknown = sorted(k for k in raw if k not in known)
    if unknown:
        import difflib

        hints = []
        for key in unknown:
            near = difflib.get_close_matches(key, sorted(known), n=3, cutoff=0.6)
            hints.append(f"{key!r}" + (f" (did you mean {', '.join(near)}?)" if near else ""))
        raise UnknownDeclarationKeyError(
            "hatch declaration names key(s) HatchConfig does not have: "
            + "; ".join(hints)
            + ". Refusing rather than dropping them — a declaration that is "
            "silently ignored is the exact defect the front-door ledger exists "
            "to catch."
        )
    return dict(raw)


class UnrestorableBufferError(RuntimeError):

    def __init__(self, module_names: list[str], buffers: list[str]) -> None:
        self.module_names = module_names
        self.buffers = buffers
        n = len(module_names)
        super().__init__(
            f"cannot branch: {n} DeltaSigmaLinear module(s) carry buffers the branch "
            f"path cannot restore ({', '.join(buffers)}). The parent's values were "
            f"never recorded to the tape, so the child would silently start from its "
            f"own fresh init — stamped as the parent's continuation and mechanically "
            f"not one. First affected: {', '.join(module_names[:3])}"
            + (f" (+{n - 3} more)" if n > 3 else "")
        )

    def __reduce__(self):
        return (self.__class__, (self.module_names, self.buffers))


class DuplicateSpecimenError(Exception):

    def __init__(self, cfg_hash: str, duplicates: list[tuple[str, dict[str, Any]]]):
        self.config_hash = cfg_hash
        self.duplicates = duplicates
        ids = ", ".join(qid for qid, _ in duplicates)
        super().__init__(f"config-hash {cfg_hash} already present in gallery: {ids}")


def find_duplicate_specimens(
    config: dict[str, Any], gallery_root: str | Path
) -> list[tuple[str, dict[str, Any]]]:
    target = config_hash(config)
    want_backend = meta_backend(config)
    root = Path(gallery_root)
    matches: list[tuple[str, dict[str, Any]]] = []
    for child in list_subdirs(root):
        if not _SPECIMEN_PATTERN.match(child.name):
            continue
        meta_path = resolve_path(child / "meta.json")
        if not meta_path.exists():
            continue
        try:
            meta = SpecimenMeta.read(meta_path)
        except Exception:
            continue
        if config_hash(meta.config) == target and meta_backend(meta.config) == want_backend:
            matches.append((qualify_specimen_id(child), meta.summary))
    return matches


def describe_duplicates(
    cfg_hash: str,
    duplicates: list[tuple[str, dict[str, Any]]],
    override_flag: str,
) -> str:
    lines = [f"⚠ this hatch would duplicate an existing run (config-hash {cfg_hash})"]
    for qid, summary in duplicates:
        best = summary.get("best_test_acc")
        grok = summary.get("grokking_step")
        best_s = f"{best:.3f}" if isinstance(best, (int, float)) else str(best)
        lines.append(
            f"    prior run: {qid}  best_test_acc={best_s}, grokking_step={grok}"
        )
    lines.append(f"  to proceed anyway, re-run with {override_flag} (a conscious choice)")
    return "\n".join(lines)


def _build_task(cfg: HatchConfig):
    if cfg.task == "modadd":
        return ModAddTask(
            p=cfg.p, train_frac=cfg.train_frac, seed=cfg.seed,
            split_seed=cfg.split_seed, extra_vocab=cfg.extra_vocab, aux_logits=cfg.aux_logits,
        )
    if cfg.task == "modaddsub":
        from .tasks.modaddsub import ModAddSubTask
        return ModAddSubTask(p=cfg.p, train_frac=cfg.train_frac, seed=cfg.seed, split_seed=cfg.split_seed)
    if cfg.task == "table_distill":
        from .tasks.table_distill import from_cfg
        return from_cfg(cfg)
    if cfg.task == "parity":
        return ParityTask(
            n_bits=cfg.n_bits, train_frac=cfg.train_frac, seed=cfg.seed,
            split_seed=cfg.split_seed,
        )
    if cfg.task == "trit_parity":
        return TritParityTask(
            n_trits=cfg.n_bits, train_frac=cfg.train_frac, seed=cfg.seed,
            split_seed=cfg.split_seed,
        )
    if cfg.task == "ind_head":
        return IndHeadTask(seed=cfg.seed, zipf_alpha=cfg.ind_head_zipf_alpha)
    raise ValueError(f"unknown task '{cfg.task}'")


def _build_ttsm(cfg: HatchConfig, task):
    raise NotImplementedError(
        "model_kind='ttsm' on the torch backend is retired with torch "
        "-- tritiary.models.ttsm is deleted. A tinygrad "
        "TTSM declaration must fall inside ttsm_np_init_scope() "
        "(substrates/tinygrad_hatch.py) to reach the torch-free numpy "
        "constructor instead."
    )


def _build_model(cfg: HatchConfig, task) -> TRM:
    if cfg.model_kind == "ttsm":
        return _build_ttsm(cfg, task)
    del task
    raise NotImplementedError(
        f"model_kind={cfg.model_kind!r} on the torch backend is retired "
        "with torch -- tritiary.models.trm is deleted. "
        "Use backend='tinygrad' (the front-door default) instead."
    )


def _model_tape_dict(cfg: HatchConfig, per_pos: bool, n_params: int) -> dict[str, Any]:
    if cfg.model_kind == "ttsm":
        return {
            "kind": "TTSM",
            "model_kind": "ttsm",
            "d_model": cfg.d_model,
            "d_state": cfg.d_state,
            "expand": cfg.expand,
            "n_layers": cfg.n_layers,
            "ternary_linear": cfg.ternary_linear,
            "normalize_bc": cfg.normalize_bc,
            "k_storage": cfg.k_storage,
            "ds_ema_alpha": cfg.ds_ema_alpha,
            "per_position_logits": per_pos,
            "n_params": n_params,
        }
    return {
        "kind": "TRM",
        "model_kind": "trm",
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "d_ff": cfg.d_ff,
        "n_layers": cfg.n_layers,
        "use_layernorm": cfg.use_layernorm,
        "ternary_linear": cfg.ternary_linear,
        "eq_budget": cfg.eq_budget,
        "attn_norm": cfg.attn_norm,
        "k_storage": cfg.k_storage,
        "k_storage_overrides": cfg.k_storage_overrides,
        "k_schedule": cfg.k_schedule,
        "k_current_schedule": cfg.k_current_schedule,
        "per_position_logits": per_pos,
        "causal": per_pos,
        "n_params": n_params,
    }


def _fp16_granularity_bound(param_vals: dict[str, Any], tape: TapeReader) -> dict[str, Any]:
    worst = 0.0
    worst_param: str | None = None
    worst_at: float | None = None
    residual_max = 0.0
    n_continuous = 0
    n_ternary = 0
    n_nonfinite = 0
    n_stored_wider = 0

    for name, arr in param_vals.items():
        try:
            track = str(tape.param_info(name)["track"])
        except (KeyError, OSError):
            continue
        if track == "ternary":
            n_ternary += 1
            continue
        n_continuous += 1
        a = np.asarray(arr)
        if a.dtype != np.float16:
            n_stored_wider += 1
            continue
        finite = np.isfinite(a)
        n_nonfinite += int(a.size - int(finite.sum()))
        mags = np.abs(a[finite])
        if mags.size == 0:
            continue
        wide = mags.astype(np.float32)
        residual_max = max(
            residual_max,
            float(np.max(np.abs(wide - wide.astype(np.float16).astype(np.float32)))),
        )
        peak = np.float16(mags.max())
        spacing = float(np.nextafter(peak, np.float16(np.inf)) - peak)
        bound = spacing / 2.0
        if bound > worst:
            worst, worst_param, worst_at = bound, name, float(peak)

    return {
        "dtype": "fp16" if n_stored_wider == 0 else ("float32" if n_stored_wider == n_continuous else "mixed"),
        "n_params_stored_wider_than_fp16": n_stored_wider,
        "granularity_max": worst,
        "granularity_basis": "half the fp16 ULP at the largest restored magnitude",
        "granularity_is_a_bound_not_a_measurement": True,
        "worst_param": worst_param,
        "worst_param_peak_abs": worst_at,
        "residual_max": residual_max,
        "residual_max_note": (
            "max|x - fp16(x)| over the RESTORED values. Structurally 0.0: params_at "
            "returns float16, so re-rounding is the identity. Reported so the zero "
            "is never mistaken for a closed seam."
        ),
        "n_params_continuous": n_continuous,
        "n_params_ternary_exact_path": n_ternary,
        "n_nonfinite_restored": n_nonfinite,
        "optimizer_slots_lossless": tape.optimizer_slot_lossless(),
        "defect": "D3",
        "cure": "compare against the null sibling, not against the parent",
    }


class ComparabilityWarning(UserWarning):
    pass


_ERA4_BOUNDARY = "2026-07-28"


_ERA_NOTICE_SEEN: set[str] = set()


def _warn_if_gallery_spans_recording_eras(gallery_root: Path | str) -> None:
    try:
        root = Path(gallery_root)
        older, total = 0, 0
        for meta in (resolve_path(d / "meta.json") for d in list_subdirs(root)):
            if not meta.exists():
                continue
            try:
                created = str(json.loads(meta.read_text()).get("created", ""))
            except Exception:
                continue
            total += 1
            if created and created[:10] < _ERA4_BOUNDARY:
                older += 1
        if not older:
            return
        key = str(root.resolve())
        if key in _ERA_NOTICE_SEEN:
            return
        _ERA_NOTICE_SEEN.add(key)
        warnings.warn(
            f"comparability: {older} of {total} specimens in {root} were "
            f"recorded before Track-1 era 4 ({_ERA4_BOUNDARY}, e86e500). Track-1 "
            f"density, sparsity and flip_count__* are NOT comparable across that "
            f"boundary for any row whose max fell below 5e-9, and which rows "
            f"those are is not determinable from the tape. Don't compare "
            f"those columns of this run with them.",
            ComparabilityWarning,
            stacklevel=3,
        )
    except (OSError, ValueError, TypeError):
        return


from .jobsidecar import (
    _JOB_ID_ENV,
    _JOB_COUNTER,
    _mint_job_id,
    _write_job_sidecar,
    _resolve_device_str,
    _begin_job_sidecar,
    _end_job_sidecar,
)
from .metallease import (
    _METAL_LEASE_SCRIPT,
    _METAL_LEASE_SCRIPT_ENV,
    _METAL_LEASE_SIGN_ENV,
    _METAL_LEASE_WAIT_S,
    _METAL_LEASE_POLL_S,
    MetalLeaseRefused,
    _metal_lease_sign,
    _metal_lease_script,
    _metal_lease_call,
    _acquire_metal_lease,
    _release_metal_lease,
)


def hatch(cfg: HatchConfig, *, progress_cb=None, allow_duplicate: bool = False) -> Path:
    if cfg.backend == "tinygrad" and cfg.arm_weight_decays is not None and len(cfg.arm_weight_decays) > 1:
        raise ValueError("hatch() returns one specimen; for a multi-arm tinygrad run call "
                          "tritiary.substrates.tinygrad_hatch.hatch_tinygrad(cfg) (returns one dir per arm)")
    if cfg.backend == "tinygrad":
        from .substrates.tinygrad_hatch import _check_torch_free_init_scope
        _check_torch_free_init_scope(cfg)
    if cfg.backend != "tinygrad":
        raise NotImplementedError(
            "backend='torch' hatching is retired with torch -- _build_model's own chokepoint refusal "
            "already made every input past this point unreachable-to-completion; this collapses "
            "the dead setup (duplicate check, profiler, seed, task/model/optimizer build, tape "
            "schema) that used to run before hitting that refusal. Use backend='tinygrad' "
            "(the front-door default) instead."
        )
    job = _begin_job_sidecar(cfg)
    lease_held = False
    try:
        lease_held = _acquire_metal_lease(_resolve_device_str(cfg), job=job, gallery=cfg.gallery_root)
        spec_dir = _hatch(cfg, progress_cb=progress_cb, allow_duplicate=allow_duplicate)
    except BaseException as exc:
        _end_job_sidecar(job, "failed", error=repr(exc))
        raise
    finally:
        if lease_held:
            _release_metal_lease(job=job, gallery=cfg.gallery_root)
    _end_job_sidecar(job, "succeeded", specimen=spec_dir.name)
    return spec_dir


def _hatch(cfg: HatchConfig, *, progress_cb=None, allow_duplicate: bool = False) -> Path:
    if cfg.backend == "tinygrad":
        from .substrates.tinygrad_hatch import hatch_tinygrad
        return hatch_tinygrad(cfg, progress_cb=progress_cb, allow_duplicate=allow_duplicate)[0]
    raise NotImplementedError(
        "backend='torch' hatching is retired with torch -- _build_model's own chokepoint refusal "
        "already made every input past this point unreachable-to-completion; this collapses "
        "the dead setup (duplicate check, profiler, seed, task/model/optimizer build, tape "
        "schema) that used to run before hitting that refusal. Use backend='tinygrad' "
        "(the front-door default) instead."
    )


class BranchFidelityWarning(UserWarning):
    pass


def _validate_intervention_cfg(
    intervention_cfg: dict[str, Any], extra_steps: int | None
) -> None:
    valid_keys = {f.name for f in fields(HatchConfig)}
    bad = set(intervention_cfg) - valid_keys
    if bad:
        raise ValueError(
            f"intervention_cfg has unknown HatchConfig keys: {sorted(bad)}"
        )
    if extra_steps is not None and "steps" in intervention_cfg:
        raise ValueError("pass either extra_steps or intervention_cfg['steps'], not both")
    backend_keys = set(intervention_cfg) & _BACKEND_KEYS
    if backend_keys:
        raise ValueError(
            f"intervention_cfg contains backend-routing keys: {sorted(backend_keys)}. The branch path has no "
            "tinygrad side yet (design 4.4), so these are refused by name rather than accepted and ignored: "
            "the child would train on torch while its stored config named another framework."
        )

    arch_breaking = (set(intervention_cfg) & _ARCH_KEYS) - _ARCH_WEIGHT_COMPATIBLE_KEYS
    if arch_breaking:
        raise ValueError(
            f"intervention_cfg contains shape-breaking architectural keys: "
            f"{sorted(arch_breaking)}. These cannot be varied on a pre-loaded "
            f"model without breaking weight compatibility. "
            f"Weight-compatible architectural keys (safe to vary): "
            f"{sorted(_ARCH_WEIGHT_COMPATIBLE_KEYS)}"
        )

    task_breaking = (set(intervention_cfg) & _TASK_KEYS) - _TASK_SAFE_KEYS
    if task_breaking:
        raise ValueError(
            f"intervention_cfg contains task-axis keys that break metric "
            f"comparability: {sorted(task_breaking)}. A branched child with "
            f"different {sorted(task_breaking)} evaluates on a different test "
            f"set; its test_acc cannot be compared against the parent's. "
            f"Task-axis interventions are not supported in v1. "
            f"(Safe task-axis keys: none in v1)"
        )

    opt_breaking = ((set(intervention_cfg) & _OPTIMIZER_KEYS)
                    - _OPTIMIZER_SAFE_KEYS - _OPTIMIZER_DIRECTIONAL_KEYS)
    if opt_breaking:
        raise ValueError(
            f"intervention_cfg contains optimizer-axis keys that break metric "
            f"comparability: {sorted(opt_breaking)}. Changing the optimizer "
            f"type mid-run alters moment structure and learning dynamics; the "
            f"child's test_acc is not comparable to the parent's. "
            f"Safe optimizer-axis keys: {sorted(_OPTIMIZER_SAFE_KEYS)}"
        )

    recording_breaking = (set(intervention_cfg) & _RECORDING_KEYS) - _RECORDING_SAFE_KEYS
    if recording_breaking:
        raise ValueError(
            f"intervention_cfg contains recording-axis keys that break tape "
            f"comparability: {sorted(recording_breaking)}. Mixed-cadence "
            f"tapes (different keyframe_interval or eval_every) have "
            f"misaligned step axes and cannot be queried together via the DSL. "
            f"Safe recording-axis keys: none in v1"
        )

    trainer_breaking = (set(intervention_cfg) & _TRAINER_KEYS) - _TRAINER_SAFE_KEYS
    if trainer_breaking:
        raise ValueError(
            f"intervention_cfg contains trainer-axis keys that break metric "
            f"comparability: {sorted(trainer_breaking)}. Changing batch_size "
            f"from full-batch to mini-batch (or vice-versa) alters gradient "
            f"noise and makes test_acc non-comparable. "
            f"Safe trainer-axis keys: none in v1"
        )

    uncategorized = (set(intervention_cfg) & valid_keys) - _ALL_CATEGORIZED_KEYS
    if uncategorized:
        raise ValueError(
            f"intervention_cfg contains HatchConfig keys not assigned to any "
            f"intervention category: {sorted(uncategorized)}. This indicates "
            f"a gap in the whitelist matrix in hatchery.py — add the field(s) "
            f"to the appropriate bucket (_ARCH_KEYS, _TASK_KEYS, "
            f"_OPTIMIZER_KEYS, _RECORDING_KEYS, _TRAINER_KEYS, _RUNTIME_KEYS, "
            f"_BACKEND_KEYS, _META_KEYS, or a new axis bucket) — and check "
            f"whether it belongs in _NULL_ENVELOPE_KEYS too (below), since "
            f"the bucket choice decides both at once."
        )


_NULL_ENVELOPE_KEYS: frozenset[str] = _META_KEYS | _RUNTIME_KEYS | _RECORDING_SAFE_KEYS


def hatch_from_tape(
    parent_spec_id: str,
    branch_step: int,
    *,
    intervention_cfg: dict[str, Any] | None = None,
    extra_steps: int | None = None,
    gallery_root: str | Path | None = None,
    project_root: str | Path | None = None,
    tags: list[str] | None = None,
    reset_optimizer: bool = False,
    null_sibling: bool = True,
    progress_cb=None,
) -> Path:
    intervention_cfg = dict(intervention_cfg or {})
    tags = list(tags or [])

    _validate_intervention_cfg(intervention_cfg, extra_steps)

    def _run(
        cfg: dict[str, Any],
        arm_tags: list[str],
        arm_reset: bool,
        decl: str | None,
        of: str | None,
        cb,
    ) -> Path:
        job: dict | None = None

        def _announce(child_cfg: HatchConfig) -> None:
            nonlocal job
            job = _begin_job_sidecar(
                child_cfg,
                prefix="branch",
                kind="branch",
                config_extra={
                    "parent_spec_id": parent_spec_id,
                    "branch_step": int(branch_step),
                    "null_sibling": decl,
                },
            )

        try:
            spec_dir = _hatch_from_tape(
                parent_spec_id, branch_step,
                intervention_cfg=cfg,
                extra_steps=extra_steps,
                gallery_root=gallery_root,
                project_root=project_root,
                tags=arm_tags,
                reset_optimizer=arm_reset,
                progress_cb=cb,
                _on_config=_announce,
                _null_sibling_decl=decl,
                _null_sibling_of=of,
            )
        except BaseException as exc:
            _end_job_sidecar(job, "failed", error=repr(exc))
            raise
        _end_job_sidecar(job, "succeeded", specimen=spec_dir.name)
        return spec_dir

    if not null_sibling:
        return _run(intervention_cfg, tags, reset_optimizer, "DECLINED", None, progress_cb)

    null_cfg = {k: v for k, v in intervention_cfg.items() if k in _NULL_ENVELOPE_KEYS}
    if null_cfg == intervention_cfg and not reset_optimizer:
        return _run(intervention_cfg, tags, reset_optimizer, "SELF", None, progress_cb)

    treated_dir = _run(
        intervention_cfg, tags, reset_optimizer, "PENDING", None, progress_cb
    )
    treated_qid = qualify_specimen_id(treated_dir)

    null_tags = [t for t in tags if t != "null-fork"] + ["null-fork"]
    null_dir = _run(null_cfg, null_tags, False, "SELF", treated_qid, progress_cb)
    null_qid = qualify_specimen_id(null_dir)

    treated_meta_path = treated_dir / "meta.json"
    try:
        treated_meta = SpecimenMeta.read(treated_meta_path)
        treated_meta.null_sibling = null_qid
        treated_meta.write(treated_meta_path)
    except (OSError, ValueError, TypeError) as exc:
        warnings.warn(
            f"branch fidelity: hatched null sibling {null_qid} but could NOT write "
            f"the cross-link into {treated_meta_path} ({exc!r}). The pair exists; "
            f"the treated fork still reads null_sibling='PENDING'. Repair it by "
            f"hand or the control will not be findable from the child.",
            BranchFidelityWarning,
            stacklevel=2,
        )

    return treated_dir


def _hatch_from_tape(
    parent_spec_id: str,
    branch_step: int,
    *,
    intervention_cfg: dict[str, Any] | None = None,
    extra_steps: int | None = None,
    gallery_root: str | Path | None = None,
    project_root: str | Path | None = None,
    tags: list[str] | None = None,
    reset_optimizer: bool = False,
    progress_cb=None,
    _on_config=None,
    _null_sibling_decl: str | None = None,
    _null_sibling_of: str | None = None,
) -> Path:
    from .profiling import HatchProfiler
    intervention_cfg = dict(intervention_cfg or {})
    tags = list(tags or [])

    parent_spec_dir = _resolve_specimen_path(
        parent_spec_id, gallery_root=gallery_root, project_root=project_root
    )
    parent_meta = SpecimenMeta.read(parent_spec_dir / "meta.json")
    parent_cfg = _config_from_meta(parent_meta)
    if parent_cfg.backend != "torch":
        raise ValueError(
            f"cannot branch {parent_spec_dir.name}: it was trained on backend={parent_cfg.backend!r} and the branch "
            "path has no tinygrad side yet (design 4.4; hatch_from_tape on tinygrad is a later chunk). Branching it "
            "would train the child on torch from a tinygrad tape and store a config naming the wrong framework."
        )
    raise NotImplementedError(
        f"cannot branch {parent_spec_dir.name} (model_kind={parent_cfg.model_kind!r}, backend='torch') "
        "via hatch_from_tape: torch training/branching is retired with torch -- "
        "model_from_tape called _build_model directly, which already made every input to "
        "this primitive unreachable-to-completion (same chokepoint as a fresh hatch). "
        "This historical specimen stays on disk as a record; its branch/fork "
        "capability was given up with that retirement."
    )


def _resolve_specimen_path(
    spec_id: str,
    *,
    gallery_root: str | Path | None = None,
    project_root: str | Path | None = None,
) -> Path:
    p = Path(spec_id)
    if p.is_absolute():
        if not resolve_path(p).is_dir() or not resolve_path(p / "meta.json").exists():
            raise FileNotFoundError(f"no such specimen: {spec_id}")
        return p

    if is_qualified_specimen_id(spec_id):
        base = Path(project_root) if project_root is not None else Path.cwd()
        cand = base / spec_id
        if resolve_path(cand).is_dir() and resolve_path(cand / "meta.json").exists():
            return cand
        raise FileNotFoundError(
            f"no such specimen: {spec_id!r} (looked under {base})"
        )

    if gallery_root is None:
        gallery_root = "gallery"
    cand = Path(gallery_root) / spec_id
    if resolve_path(cand).is_dir() and resolve_path(cand / "meta.json").exists():
        return cand
    raise FileNotFoundError(
        f"no such specimen: {spec_id!r} (looked under {gallery_root}); "
        f"prefer qualified <gallery>/<specimen_id> form"
    )


def _config_from_meta(meta: SpecimenMeta) -> HatchConfig:
    valid = {f.name for f in fields(HatchConfig)}
    filtered = {k: v for k, v in meta.config.items() if k in valid}
    filtered["backend"] = meta_backend(meta.config)
    return HatchConfig(**filtered)


__all__ = [
    "HatchConfig",
    "_ARCH_KEYS",
    "_ARCH_WEIGHT_COMPATIBLE_KEYS",
    "_TASK_KEYS",
    "_TASK_SAFE_KEYS",
    "_OPTIMIZER_KEYS",
    "_OPTIMIZER_SAFE_KEYS",
    "_RECORDING_KEYS",
    "_RECORDING_SAFE_KEYS",
    "_TRAINER_KEYS",
    "_TRAINER_SAFE_KEYS",
    "_RUNTIME_KEYS",
    "_BACKEND_KEYS",
    "_META_KEYS",
    "_NULL_ENVELOPE_KEYS",
    "_ALL_CATEGORIZED_KEYS",
    "_CONFIG_HASH_KEYS",
    "config_hash",
    "UnrestorableBufferError",
    "find_duplicate_specimens",
    "describe_duplicates",
    "DuplicateSpecimenError",
    "BranchFidelityWarning",
    "hatch",
    "hatch_from_tape",
]
