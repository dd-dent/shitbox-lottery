# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
from __future__ import annotations

import hashlib
import json
from dataclasses import MISSING, dataclass, field, fields
from typing import Any


_K_SCHEDULE_VALID_ROLES: frozenset[str] = frozenset(
    {"W_Q", "W_K", "W_V", "W_O", "W_in", "W_out"}
)

_TTSM_K_SCHEDULE_VALID_ROLES: frozenset[str] = frozenset({"in", "B", "C", "out"})


@dataclass
class HatchConfig:
    task: str = "modadd"
    p: int = 67
    n_bits: int = 8
    train_frac: float = 0.3
    ind_head_zipf_alpha: float = 0.0
    extra_vocab: int = 0
    distill_table: str | None = None
    distill_sha256: str | None = None
    distill_pairing: str = "matched"
    trait_eval: bool = False
    aux_logits: int = 0
    init_mix: float = 0.0
    init_mix_seed: int = 0

    model_kind: str = "trm"
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    n_layers: int = 1
    head_mode: str = "partition"
    head_dim: int | None = None
    overlap_stride: int = 1
    d_state: int = 16
    expand: int = 2
    normalize_bc: bool = True
    a_log_zipf_alpha: float = 1.0
    use_layernorm: bool = False
    ternary_linear: bool = False
    eq_budget: float | None = None
    k_storage: int | None = 10
    k_storage_overrides: dict[str, int | None] | None = None
    k_schedule: dict[str, list[tuple[int, int]]] | None = None
    k_current_schedule: list[tuple[int, int]] | None = None
    attn_norm: str = "softmax"
    quant_scheme: str = "absmean_row"
    scale_clamp_min: float = 1e-8

    def __post_init__(self) -> None:
        self._validate_k_schedule()
        self._validate_k_current_schedule()
        self._validate_model_kind()
        self._validate_quant_scheme()
        self._validate_scale_clamp_min()
        self._validate_commitment_knobs()
        self._validate_optimizer_schedules()
        self._validate_lattice_pull()
        self._validate_commit_gate()
        self._validate_ds_k_schedule()
        self._validate_backend()
        self._validate_delta_sigma_is_real()
        self._validate_init_mix()

    @classmethod
    def from_stored(cls, stored: dict[str, Any]) -> "HatchConfig":
        known = {f.name for f in fields(cls)}
        obj = cls.__new__(cls)
        for f in fields(cls):
            if f.name in stored:
                val = stored[f.name]
            elif f.default is not MISSING:
                val = f.default
            elif f.default_factory is not MISSING:
                val = f.default_factory()
            else:
                raise TypeError(f"HatchConfig.from_stored: stored config lacks the required field {f.name!r}")
            object.__setattr__(obj, f.name, val)
        return obj

    @classmethod
    def stored_unknown_keys(cls, stored: dict[str, Any]) -> list[str]:
        known = {f.name for f in fields(cls)}
        return sorted(k for k in stored if k not in known)

    def _validate_init_mix(self) -> None:
        a = float(self.init_mix)
        if not (0.0 <= a <= 1.0):
            raise ValueError(f"init_mix must be in [0, 1], got {self.init_mix!r}")
        if a == 0.0:
            return
        if self.model_kind != "trm" or self.backend != "tinygrad":
            raise ValueError("init_mix > 0 is implemented for model_kind='trm' on backend='tinygrad' only; refusing rather than silently ignoring it")
        if int(self.init_mix_seed) == int(self.seed):
            raise ValueError(f"init_mix_seed must differ from seed (both {self.seed}): mixing an init with itself returns a rescaled copy of it, not a different init")

    def _validate_delta_sigma_is_real(self) -> None:
        if self.optimizer == "delta_sigma" and not self.ternary_linear:
            raise ValueError("optimizer='delta_sigma' requires ternary_linear=True: without it no DeltaSigmaLinear is built, the weights are plain nn.Linear and the "
                             "specimen would be labelled delta_sigma while training as continuous AdamW (DS-label audit 2026-09-25). Set ternary_linear=True.")

    def _validate_backend(self) -> None:
        if self.backend not in ("torch", "tinygrad"):
            raise ValueError(f"backend must be 'torch' or 'tinygrad', got {self.backend!r}")
        if self.arm_weight_decays is not None:
            if self.backend != "tinygrad":
                raise ValueError("arm_weight_decays is a tinygrad-backend field (one batched run, one specimen per arm); "
                                 "the torch backend trains one arm per hatch")
            if not self.arm_weight_decays:
                raise ValueError("arm_weight_decays must list at least one weight_decay (or be None)")

    def _validate_ds_k_schedule(self) -> None:
        if not (1 <= int(self.ds_k_lattice) <= 10):
            raise ValueError(
                f"ds_k_lattice must be in [1, 10], got {self.ds_k_lattice}"
            )
        if self.ds_flush_mode not in ("carry", "zero"):
            raise ValueError(
                f"ds_flush_mode must be 'carry' or 'zero', got {self.ds_flush_mode!r}"
            )
        engaged = self.ds_k_schedule is not None or self.ds_k_lattice != 1
        if not engaged:
            return
        problems: list[str] = []
        if self.optimizer != "delta_sigma":
            problems.append(
                f"requires optimizer='delta_sigma' (got {self.optimizer!r}); the "
                "k-lattice is DeltaSigmaLinear's storage grid"
            )
        if not self.ternary_linear:
            problems.append("requires ternary_linear=True")
        if self.dsm_stages is not None:
            problems.append(
                "rejects dsm_stages: the cascade's per-stage buffers and NCF "
                "proposal history are expressed against a fixed τ"
            )
        if self.ds_k_schedule is not None:
            pairs = [(int(s), int(k)) for s, k in self.ds_k_schedule]
            if not pairs:
                raise ValueError("ds_k_schedule must be None or a non-empty list")
            steps = [s for s, _ in pairs]
            if steps != sorted(steps):
                problems.append(f"steps must be sorted ascending, got {steps}")
            if len(steps) != len(set(steps)):
                problems.append(f"has duplicate step values: {steps}")
            for step_kf, k in pairs:
                if step_kf < 0:
                    problems.append(f"step must be ≥ 0, got {step_kf}")
                if not (1 <= k <= 10):
                    problems.append(f"k must be in [1, 10], got {k}")
            self.ds_k_schedule = pairs
        if problems:
            raise ValueError("ds_k_schedule/ds_k_lattice: " + "; ".join(problems))

    def _validate_lattice_pull(self) -> None:
        if self.lattice_pull_lambda_max < 0.0:
            raise ValueError(
                f"lattice_pull_lambda_max must be ≥ 0, got {self.lattice_pull_lambda_max}"
            )
        if self.lattice_pull_target_k < 1:
            raise ValueError(
                f"lattice_pull_target_k must be ≥ 1, got {self.lattice_pull_target_k}"
            )
        if self.lattice_pull_schedule not in ("linear", "cosine"):
            raise ValueError(
                f"lattice_pull_schedule must be 'linear' or 'cosine', "
                f"got {self.lattice_pull_schedule!r}"
            )
        if self.lattice_pull_lambda_max > 0.0:
            target_k = self.lattice_pull_target_k
            k_values = self._effective_k_storage_values()
            boundary_mismatches = sorted(k for k in k_values if (target_k == 1) != (k == 1))
            if boundary_mismatches:
                raise ValueError(
                    f"lattice_pull_target_k={target_k} sits on the opposite side "
                    f"of KLinear's k=1 scale-convention boundary (absmean at k=1 "
                    f"vs max-abs at k>1) from reachable k_storage value(s) "
                    f"{boundary_mismatches} (via k_storage / k_storage_overrides / "
                    "k_schedule); the pull would fight the storage snap over where "
                    "zero sits, not just how coarse. Use a target_k on the same "
                    "side as every reachable k_storage value (all ==1 or all >1)."
                )
            if (
                self.k_storage is not None
                and self.k_storage > 1
                and target_k == self.k_storage
            ):
                raise ValueError(
                    f"lattice_pull_target_k={target_k} equals k_storage="
                    f"{self.k_storage}: the max-abs storage snap is idempotent at "
                    "k>1, so the pull's driving distance is bitwise 0.0 — a "
                    "provable no-op, not merely a weak one. Pick a target_k that "
                    "differs from k_storage."
                )

    def _effective_k_storage_values(self) -> set[int]:
        values: set[int] = set()
        if self.k_storage is not None:
            values.add(self.k_storage)
        if self.k_storage_overrides:
            values.update(v for v in self.k_storage_overrides.values() if v is not None)
        if self.k_schedule:
            for schedule in self.k_schedule.values():
                values.update(k for _step, k in schedule)
        return values

    def _validate_commit_gate(self) -> None:
        valid_modes = ("off", "commit_only", "backward_only", "full", "random_match")
        if self.commit_gate_mode not in valid_modes:
            raise ValueError(
                f"commit_gate_mode must be one of {valid_modes}, "
                f"got {self.commit_gate_mode!r}"
            )
        if self.commit_gate_mode == "random_match":
            sched = self.commit_gate_random_schedule
            if not sched:
                raise ValueError(
                    "commit_gate_mode='random_match' requires a non-empty "
                    "commit_gate_random_schedule keyframe list"
                )
            pairs = [(int(s), float(r)) for s, r in sched]
            steps = [s for s, _ in pairs]
            if steps != sorted(steps):
                raise ValueError(
                    f"commit_gate_random_schedule steps must be sorted ascending, "
                    f"got {steps}"
                )
            if len(steps) != len(set(steps)):
                raise ValueError(
                    f"commit_gate_random_schedule has duplicate step values: {steps}"
                )
            for step_kf, rate in pairs:
                if step_kf < 0:
                    raise ValueError(
                        f"commit_gate_random_schedule step must be ≥ 0, got {step_kf}"
                    )
                if not (0.0 <= rate <= 1.0):
                    raise ValueError(
                        f"commit_gate_random_schedule defer-rate must be in [0, 1], "
                        f"got {rate}"
                    )
            self.commit_gate_random_schedule = pairs
        elif self.commit_gate_random_schedule is not None:
            raise ValueError(
                "commit_gate_random_schedule is only valid with "
                "commit_gate_mode='random_match'"
            )
        if not (0.0 <= self.commit_gate_threshold <= 1.0):
            raise ValueError(
                f"commit_gate_threshold (ρ̂ fraction) must be in [0, 1], "
                f"got {self.commit_gate_threshold}"
            )
        if self.commit_gate_age_max < 1:
            raise ValueError(
                f"commit_gate_age_max must be ≥ 1, got {self.commit_gate_age_max}"
            )
        if not (0.0 <= self.commit_gate_backward_sat <= 1.0):
            raise ValueError(
                f"commit_gate_backward_sat (saturation fraction) must be in [0, 1], "
                f"got {self.commit_gate_backward_sat}"
            )

    def _validate_optimizer_schedules(self) -> None:
        valid_kinds = ("constant", "step", "cosine")
        for name, kind, schedule in (
            ("lr", self.lr_schedule_kind, self.lr_schedule),
            ("wd", self.wd_schedule_kind, self.wd_schedule),
        ):
            if kind not in valid_kinds:
                raise ValueError(
                    f"{name}_schedule_kind must be one of {valid_kinds}, got {kind!r}"
                )
            if kind == "constant":
                continue
            if not schedule:
                raise ValueError(
                    f"{name}_schedule_kind={kind!r} requires a non-empty "
                    f"{name}_schedule keyframe list"
                )
            pairs = [(int(s), float(v)) for s, v in schedule]
            steps = [s for s, _ in pairs]
            if steps != sorted(steps):
                raise ValueError(
                    f"{name}_schedule steps must be sorted ascending, got {steps}"
                )
            if len(steps) != len(set(steps)):
                raise ValueError(
                    f"{name}_schedule has duplicate step values: {steps}"
                )
            for s, v in pairs:
                if v < 0.0:
                    raise ValueError(
                        f"{name}_schedule at step {s}: value must be ≥ 0, got {v}"
                    )
            if name == "lr":
                self.lr_schedule = pairs
            else:
                self.wd_schedule = pairs

    def _validate_commitment_knobs(self) -> None:
        if self.lattice_freeze_interval is not None and self.lattice_freeze_interval <= 0:
            raise ValueError(
                f"lattice_freeze_interval must be > 0 or None, "
                f"got {self.lattice_freeze_interval}"
            )
        if self.lattice_freeze_duration < 0:
            raise ValueError(
                f"lattice_freeze_duration must be ≥ 0, got {self.lattice_freeze_duration}"
            )
        if self.temper_target_start is not None:
            if not (0.0 < self.temper_target_start <= 1.0):
                raise ValueError(
                    f"temper_target_start must be in (0, 1] or None, "
                    f"got {self.temper_target_start}"
                )
            if not (0.0 < self.temper_target_end <= 1.0):
                raise ValueError(
                    f"temper_target_end must be in (0, 1], got {self.temper_target_end}"
                )
        if not (0.0 < self.temper_leak_min <= 1.0):
            raise ValueError(
                f"temper_leak_min must be in (0, 1], got {self.temper_leak_min}"
            )

    def _validate_model_kind(self) -> None:
        if self.model_kind not in ("trm", "ttsm"):
            raise ValueError(
                f"model_kind must be 'trm' or 'ttsm', got {self.model_kind!r}"
            )
        if self.model_kind != "ttsm":
            return
        trm_only: list[str] = []
        if self.eq_budget is not None:
            trm_only.append("eq_budget")
        if self.attn_norm != "softmax":
            trm_only.append("attn_norm")
        if self.k_storage_overrides:
            trm_only.append("k_storage_overrides")
        if self.ds_k_lattice != 1:
            trm_only.append("ds_k_lattice")
        if self.ds_k_schedule:
            trm_only.append("ds_k_schedule")
        if self.k_current_schedule:
            trm_only.append("k_current_schedule")
        if trm_only:
            raise ValueError(
                f"model_kind='ttsm' does not support TRM-only knobs "
                f"{sorted(trm_only)}; these are attention/KLinear-frustum specific."
            )

    def _validate_quant_scheme(self) -> None:
        _quant_schemes = ("absmean_row", "absmean_pt", "sign_pt")
        if self.quant_scheme not in _quant_schemes:
            raise ValueError(
                f"quant_scheme must be one of {_quant_schemes}, "
                f"got {self.quant_scheme!r}"
            )
        if self.quant_scheme == "absmean_row":
            return
        problems: list[str] = []
        if not self.ternary_linear:
            problems.append("requires ternary_linear=True (it is a KLinear knob)")
        if self.model_kind != "trm":
            problems.append("requires model_kind='trm'")
        if self.k_storage is None or self.k_storage < 10:
            problems.append(
                f"requires k_storage ≥ 10 (got {self.k_storage!r}); the storage "
                "snap keeps the per-row absmean/maxabs convention — coarse "
                "snapping under a per-tensor forward scheme is a convention chimera"
            )
        if self.k_storage_overrides:
            problems.append("rejects k_storage_overrides (same chimera)")
        if self.k_schedule:
            problems.append("rejects k_schedule (same chimera)")
        if self.k_current_schedule:
            problems.append("rejects k_current_schedule (sign_pt ignores forward k; "
                            "absmean_pt frustum descent is untested)")
        if self.optimizer == "delta_sigma":
            problems.append("rejects optimizer='delta_sigma' (DSLinear has its own "
                            "quantisation; scheme would be silently ignored)")
        if problems:
            raise ValueError(
                f"quant_scheme={self.quant_scheme!r}: " + "; ".join(problems)
                + ". Relaxable later — reject loudly rather than mix conventions "
                  "silently."
            )

    def _validate_scale_clamp_min(self) -> None:
        if self.scale_clamp_min <= 0:
            raise ValueError(
                f"scale_clamp_min must be > 0, got {self.scale_clamp_min!r}"
            )

    def _validate_k_schedule(self) -> None:
        import warnings
        if not self.k_schedule:
            return
        valid_roles = (
            _TTSM_K_SCHEDULE_VALID_ROLES
            if self.model_kind == "ttsm" else _K_SCHEDULE_VALID_ROLES
        )
        coerced: dict[str, list[tuple[int, int]]] = {}
        for role, schedule in self.k_schedule.items():
            if role not in valid_roles:
                raise ValueError(
                    f"k_schedule: unknown role '{role}' for model_kind="
                    f"{self.model_kind!r}; valid roles: {sorted(valid_roles)}"
                )
            if not schedule:
                raise ValueError(
                    f"k_schedule: role '{role}' has an empty schedule list"
                )
            pairs = [(int(s), int(k)) for s, k in schedule]
            steps = [s for s, _ in pairs]
            if steps != sorted(steps):
                raise ValueError(
                    f"k_schedule: role '{role}' steps must be sorted ascending, "
                    f"got {steps}"
                )
            if len(steps) != len(set(steps)):
                raise ValueError(
                    f"k_schedule: role '{role}' has duplicate step values: {steps}"
                )
            for s, k in pairs:
                if k < 1:
                    raise ValueError(
                        f"k_schedule: role '{role}' at step {s}: k must be ≥ 1, "
                        f"got {k}"
                    )
            for (s0, k0), (s1, k1) in zip(pairs, pairs[1:]):
                if k1 > k0:
                    warnings.warn(
                        f"k_schedule: role '{role}' has ascending k_storage "
                        f"({k0}→{k1} at step {s1}). Ascending from a snapped "
                        f"shadow cannot recover lost precision — this is "
                        f"effectively a no-op headroom expansion.",
                        UserWarning, stacklevel=2,
                    )
            coerced[role] = pairs
        if self.model_kind == "ttsm" and len(coerced) > 1:
            step0_vals = {role: pairs[0][1] for role, pairs in coerced.items()}
            if len(set(step0_vals.values())) > 1:
                raise ValueError(
                    f"k_schedule for model_kind='ttsm': roles disagree at "
                    f"step 0 ({step0_vals}); TTSMConfig has no per-role "
                    f"k_storage_overrides, so construction can only honor "
                    f"one starting k for all roles. Give every role the "
                    f"same step-0 value (per-role divergent TTSM schedules "
                    f"are not supported)."
                )
        self.k_schedule = coerced

    def _validate_k_current_schedule(self) -> None:
        if not self.k_current_schedule:
            return
        pairs = [(int(s), int(k)) for s, k in self.k_current_schedule]
        steps = [s for s, _ in pairs]
        if steps != sorted(steps):
            raise ValueError(
                f"k_current_schedule: steps must be sorted ascending, got {steps}"
            )
        if len(steps) != len(set(steps)):
            raise ValueError(
                f"k_current_schedule: duplicate step values: {steps}"
            )
        for s, k in pairs:
            if k < 1:
                raise ValueError(
                    f"k_current_schedule: at step {s}: forward k must be ≥ 1, got {k}"
                )
            if self.k_storage is not None and k > self.k_storage:
                raise ValueError(
                    f"k_current_schedule: at step {s}: forward k={k} exceeds "
                    f"k_storage={self.k_storage}; the forward lattice cannot be "
                    f"finer than the stored shadow lattice"
                )
        self.k_current_schedule = pairs

    seed: int = 0
    split_seed: int | None = None
    steps: int = 2000
    batch_size: int = 0
    grad_accum_steps: int = 1
    embed_dropout: float = 0.0
    rng_version: int = 0
    lr: float = 1e-3
    weight_decay: float = 0.01
    lr_schedule_kind: str = "constant"
    lr_schedule: list[tuple[int, float]] | None = None
    wd_schedule_kind: str = "constant"
    wd_schedule: list[tuple[int, float]] | None = None
    beta1: float = 0.9
    beta2: float = 0.98
    buffer_leak: float = 1.0
    buffer_type: str = "k5_dither"
    use_adam_shaper: bool = True
    shaper_kind: str = "adam"
    dsm_stages: list[dict] | None = None
    dsm_compose: str = "additive"
    ds_ema_alpha: float | None = None
    ds_shadow_quantum: float | None = None
    ds_k_lattice: int = 1
    ds_k_schedule: list[tuple[int, int]] | None = None
    scale_trit_k_m: int | None = None
    scale_trit_k_e: int = 1
    scale_jitter_pct: float = 0.0
    scale_jitter_seed: int = 0
    ds_flush_mode: str = "carry"
    lattice_freeze_interval: int | None = None
    lattice_freeze_duration: int = 0
    temper_target_start: float | None = None
    temper_target_end: float = 0.05
    temper_leak_min: float = 0.5
    lattice_pull_lambda_max: float = 0.0
    lattice_pull_target_k: int = 1
    lattice_pull_schedule: str = "linear"
    commit_gate_mode: str = "off"
    commit_gate_threshold: float = 0.05
    commit_gate_age_max: int = 20
    commit_gate_backward_sat: float = 0.9
    commit_gate_random_schedule: list[tuple[int, float]] | None = None
    optimizer: str = "adamw"
    device: str = "auto"
    backend: str = "tinygrad"
    arm_weight_decays: list[float] | None = None

    keyframe_interval: int = 50
    eval_every: int = 25
    profile: bool = True
    flip_probe_every: int | None = None
    final_keyframe: bool = False

    gallery_root: str = "gallery"
    tags: list[str] = field(default_factory=list)
    allow_duplicate: bool = False

    def resolve_device(self) -> "torch.device":
        import torch
        if self.device != "auto":
            return torch.device(self.device)
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @classmethod
    def front_door(cls, **kwargs: Any) -> "HatchConfig":
        kwargs.setdefault("rng_version", 1)
        return cls(**kwargs)


_ARCH_KEYS: frozenset[str] = frozenset({
    "model_kind", "d_model", "n_heads", "d_ff", "n_layers", "use_layernorm",
    "head_mode", "head_dim", "overlap_stride",
    "ternary_linear", "k_storage", "k_storage_overrides", "k_schedule",
    "k_current_schedule", "quant_scheme", "scale_clamp_min",
    "ds_k_lattice", "ds_k_schedule",
    "scale_trit_k_m", "scale_trit_k_e",
    "scale_jitter_pct", "scale_jitter_seed",
    "d_state", "expand", "normalize_bc", "a_log_zipf_alpha",
    "task", "p", "n_bits",
    "eq_budget", "attn_norm",
})

_ARCH_WEIGHT_COMPATIBLE_KEYS: frozenset[str] = frozenset({"eq_budget", "attn_norm", "k_schedule", "k_current_schedule"})


_TASK_KEYS: frozenset[str] = frozenset(
    {"seed", "split_seed", "train_frac", "ind_head_zipf_alpha", "extra_vocab", "distill_sha256", "distill_pairing", "aux_logits", "init_mix", "init_mix_seed"}
)

_TASK_SAFE_KEYS: frozenset[str] = frozenset()


_OPTIMIZER_KEYS: frozenset[str] = frozenset({"optimizer", "lr", "weight_decay", "beta1", "beta2", "buffer_leak", "buffer_type", "use_adam_shaper", "shaper_kind", "dsm_stages", "dsm_compose", "ds_ema_alpha", "ds_shadow_quantum", "ds_flush_mode", "lattice_freeze_interval", "lattice_freeze_duration", "temper_target_start", "temper_target_end", "temper_leak_min", "lr_schedule_kind", "lr_schedule", "wd_schedule_kind", "wd_schedule", "lattice_pull_lambda_max", "lattice_pull_target_k", "lattice_pull_schedule", "commit_gate_mode", "commit_gate_threshold", "commit_gate_age_max", "commit_gate_backward_sat", "commit_gate_random_schedule"})

_OPTIMIZER_SAFE_KEYS: frozenset[str] = frozenset({"lr", "weight_decay", "beta1", "beta2", "buffer_leak"})

_OPTIMIZER_DIRECTIONAL_KEYS: frozenset[str] = frozenset({"ds_ema_alpha"})


_RECORDING_KEYS: frozenset[str] = frozenset(
    {"keyframe_interval", "eval_every", "profile", "flip_probe_every", "trait_eval", "final_keyframe"}
)

_RECORDING_SAFE_KEYS: frozenset[str] = frozenset({"profile"})


_TRAINER_KEYS: frozenset[str] = frozenset({"batch_size", "grad_accum_steps", "embed_dropout", "rng_version"})

_TRAINER_SAFE_KEYS: frozenset[str] = frozenset({"grad_accum_steps"})


_RUNTIME_KEYS: frozenset[str] = frozenset({"device", "distill_table"})

_BACKEND_KEYS: frozenset[str] = frozenset({"backend", "arm_weight_decays"})


_META_KEYS: frozenset[str] = frozenset({"steps", "gallery_root", "tags", "allow_duplicate"})

_ALL_CATEGORIZED_KEYS: frozenset[str] = (
    _ARCH_KEYS | _TASK_KEYS | _OPTIMIZER_KEYS
    | _RECORDING_KEYS | _TRAINER_KEYS | _RUNTIME_KEYS | _BACKEND_KEYS | _META_KEYS
)


_CONFIG_HASH_KEYS: frozenset[str] = (
    _ARCH_KEYS | _TASK_KEYS | _OPTIMIZER_KEYS | _TRAINER_KEYS | frozenset({"steps"})
)


_HASH_ELIDE_AT_DEFAULT: frozenset[str] = frozenset({"split_seed", "extra_vocab", "distill_sha256", "distill_pairing", "aux_logits", "init_mix", "init_mix_seed"})


def _hatch_field_defaults() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(HatchConfig):
        if f.default is not MISSING:
            out[f.name] = f.default
        elif f.default_factory is not MISSING:
            out[f.name] = f.default_factory()
    return out


def config_hash(config: dict[str, Any]) -> str:
    defaults = _hatch_field_defaults()
    canon = {k: config.get(k, defaults.get(k)) for k in sorted(_CONFIG_HASH_KEYS)}
    if canon.get("split_seed") == canon.get("seed"):
        canon["split_seed"] = defaults.get("split_seed")
    if canon.get("init_mix") == defaults.get("init_mix"):
        canon["init_mix_seed"] = defaults.get("init_mix_seed")
    for k in _HASH_ELIDE_AT_DEFAULT:
        if canon.get(k) == defaults.get(k):
            canon.pop(k, None)
    blob = json.dumps(canon, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
