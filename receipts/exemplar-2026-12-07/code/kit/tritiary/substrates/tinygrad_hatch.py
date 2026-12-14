# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
from __future__ import annotations

import hashlib
import json
import math
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

_HONOURED_BOTH = frozenset({
    "model_kind", "d_model", "p", "task", "seed", "split_seed", "train_frac", "lr", "beta1", "beta2", "weight_decay", "optimizer", "eval_every", "keyframe_interval",
    "profile", "rng_version", "n_layers", "ind_head_zipf_alpha", "n_bits",
    "extra_vocab", "distill_table", "distill_sha256", "distill_pairing", "trait_eval", "final_keyframe", "aux_logits", "init_mix", "init_mix_seed",
})
_HONOURED_TRM = frozenset({"n_heads", "d_ff", "ternary_linear", "k_storage", "flip_probe_every"})
_HONOURED_TTSM = frozenset({"d_state", "expand", "normalize_bc", "a_log_zipf_alpha", "ternary_linear", "k_storage", "flip_probe_every"})
_HONOURED_DS = frozenset({"buffer_type", "buffer_leak", "use_adam_shaper", "shaper_kind", "k_storage_overrides"})
_HONOURED_DSM = frozenset({"dsm_stages", "dsm_compose"})
_HONOURED_DS_SHADOW = frozenset({"ds_ema_alpha", "ds_shadow_quantum"})
_DSM_MAX_STAGES = 3
_TRM_MUST_BE_DEFAULT = ("n_layers", "eq_budget", "attn_norm", "use_layernorm", "head_mode", "quant_scheme")
_K_STORAGE_TTSM = frozenset(range(2, 13))
_K_STORAGE_TRM = tuple(range(1, 13))


def _bucket_keys():
    from ..hatchery import (
        _ARCH_KEYS, _OPTIMIZER_KEYS, _RECORDING_KEYS, _TASK_KEYS, _TRAINER_KEYS)
    return frozenset(_ARCH_KEYS | _OPTIMIZER_KEYS | _RECORDING_KEYS | _TASK_KEYS | _TRAINER_KEYS)


def _check_dsm_stages(cfg) -> list[str]:
    if not cfg.dsm_stages:
        return ["dsm_compose"] if cfg.dsm_compose != "additive" else []
    bad: list[str] = []
    if cfg.dsm_compose not in ("additive", "ncf"):
        bad.append("dsm_compose")
    stages = cfg.dsm_stages
    if not isinstance(stages, (list, tuple)) or not (1 <= len(stages) <= _DSM_MAX_STAGES):
        return bad + ["dsm_stages"]
    for st in stages:
        try:
            k, lk, w = int(st.get("k", 5)), float(st.get("buffer_leak", 1.0)), float(st.get("weight", 1.0))
            extra = set(st) - {"k", "dither", "buffer_leak", "weight"}
        except Exception:
            return bad + ["dsm_stages"]
        if extra or not (1 <= k <= 10) or not (0.0 < lk <= 1.0) or w <= 0.0:
            return bad + ["dsm_stages"]
        if bool(st.get("dither", True)) and cfg.rng_version < 1:
            bad.append("rng_version")
    return bad


_RETIRED_WITH_TORCH = (
    ("eq_budget", 231, "internal specimen archive", "retired with the torch backend"),
    ("attn_norm", 30, "internal specimen archive", "retired with the torch backend"),
    ("k_schedule", 162, "internal specimen archive", "retired with the torch backend"),
    ("k_current_schedule", 24, "internal specimen archive", "retired with the torch backend"),
    ("commit_gate_mode", 155, "internal specimen archive", "retired with the torch backend"),
    ("commit_gate_threshold", 122, "internal specimen archive", "retired with the torch backend"),
    ("commit_gate_age_max", 85, "internal specimen archive", "retired with the torch backend"),
    ("commit_gate_backward_sat", 0, "internal specimen archive", "retired with the torch backend"),
    ("commit_gate_random_schedule", 10, "internal specimen archive", "retired with the torch backend"),
    ("lr_schedule_kind", 103, "internal specimen archive", "retired with the torch backend"),
    ("lr_schedule", 103, "internal specimen archive", "retired with the torch backend"),
    ("wd_schedule_kind", 4, "internal specimen archive", "retired with the torch backend"),
    ("wd_schedule", 4, "internal specimen archive", "retired with the torch backend"),
    ("lattice_pull_lambda_max", 87, "internal specimen archive", "retired with the torch backend"),
    ("lattice_pull_target_k", 109, "internal specimen archive", "retired with the torch backend"),
    ("lattice_pull_schedule", 48, "internal specimen archive", "retired with the torch backend"),
    ("grad_accum_steps", 0, "internal specimen archive", "retired with the torch backend"),
    ("embed_dropout", 3, "internal specimen archive", "retired with the torch backend"),
    ("ds_k_lattice", 2, "internal specimen archive", "retired with the torch backend"),
    ("scale_trit_k_m", 17, "internal specimen archive", "retired with the torch backend"),
    ("head_mode", 6, "internal specimen archive", "retired with the torch backend"),
    ("k_storage_overrides", 833, "internal specimen archive", "retired with the torch backend"),
)


def _check_supported(cfg) -> None:
    from ..hatchery import HatchConfig
    dflt0 = HatchConfig()
    retired_hit = [(name, ruling) for name, _, _, ruling in _RETIRED_WITH_TORCH if getattr(cfg, name, None) != getattr(dflt0, name, None)]
    if retired_hit:
        census = ", ".join(f"{name}={count} (newest {newest})" for name, count, newest, _ in _RETIRED_WITH_TORCH)
        rulings = ", ".join(sorted({ruling for _, ruling in retired_hit}))
        raise NotImplementedError(
            f"tinygrad backend: {', '.join(name for name, _ in retired_hit)} retired with torch ({rulings}) -- "
            f"the repo-wide census across every retired key ({census}); those tapes are records, not rerunnable "
            "declarations, and stay untouched on disk. No parity leg is planned."
        )
    if getattr(cfg, "trait_eval", False) and not (cfg.model_kind == "trm" and cfg.task in ("modadd", "table_distill")):
        raise ValueError("trait_eval needs a trait task: model_kind='trm' with task='modadd' (its own task) or "
                         "task='table_distill' (the task recorded in the pinned table's provenance)")
    if cfg.model_kind not in ("ttsm", "trm"):
        raise NotImplementedError(f"tinygrad backend: model_kind={cfg.model_kind!r} is not wired (ttsm and trm only)")
    ds = cfg.optimizer == "delta_sigma"
    if cfg.optimizer != "adamw" and not ds:
        raise NotImplementedError(f"tinygrad backend: optimizer={cfg.optimizer!r} not wired (adamw; delta_sigma on model_kind='trm' (chunk C2) and on 'ttsm' at k5_nodither (C3a) or k5_dither with rng_version >= 1 (C3b), leak 1.0)")
    dflt = HatchConfig()
    honoured = (_HONOURED_BOTH | (_HONOURED_TRM if cfg.model_kind == "trm" else _HONOURED_TTSM) | (_HONOURED_DS if ds else frozenset())
                | (_HONOURED_DSM if (ds and cfg.model_kind == "ttsm") else frozenset())
                | (_HONOURED_DS_SHADOW if (ds and cfg.model_kind == "ttsm" and not cfg.dsm_stages) else frozenset()))
    bad = sorted(k for k in _bucket_keys() - honoured if getattr(cfg, k, None) != getattr(dflt, k, None))
    if ds:
        if not cfg.ternary_linear:
            bad.append("ternary_linear")
        if cfg.buffer_type != "k5_nodither" and not (cfg.buffer_type == "k5_dither" and cfg.model_kind == "ttsm"):
            bad.append("buffer_type")
        if cfg.buffer_type == "k5_dither" and cfg.rng_version < 1:
            bad.append("rng_version")
        if cfg.model_kind != "ttsm" and (cfg.dsm_stages or cfg.dsm_compose != "additive"):
            bad.append("dsm_stages")
        if cfg.ds_shadow_quantum is not None and cfg.ds_ema_alpha is None:
            bad.append("ds_shadow_quantum")
        if cfg.model_kind == "ttsm":
            bad += _check_dsm_stages(cfg)
        if cfg.model_kind == "ttsm" and cfg.buffer_leak != 1.0:
            bad.append("buffer_leak")
        if not (0.0 < cfg.buffer_leak <= 1.0):
            bad.append("buffer_leak")
        if not cfg.use_adam_shaper or cfg.shaper_kind != "adam":
            bad += ["use_adam_shaper", "shaper_kind"]
        from ..models.trm_config import _use_ds
        from types import SimpleNamespace
        probe = SimpleNamespace(use_delta_sigma=True, k_storage_overrides=cfg.k_storage_overrides)
        if not all(_use_ds(r, probe) for r in ("W_Q", "W_K", "W_V", "W_O", "W_in", "W_out")):
            bad.append("k_storage_overrides")
    if cfg.model_kind == "trm" and not ds:
        if not cfg.ternary_linear and cfg.k_storage != dflt.k_storage:
            bad.append("k_storage")
        if cfg.ternary_linear and cfg.k_storage is not None and cfg.k_storage not in _K_STORAGE_TRM:
            bad.append("k_storage")
    if cfg.model_kind == "ttsm":
        if not cfg.ternary_linear and cfg.k_storage != dflt.k_storage:
            bad.append("k_storage")
        if cfg.ternary_linear and (cfg.k_storage is None or cfg.k_storage not in _K_STORAGE_TTSM):
            bad.append("k_storage")
    if bad:
        raise NotImplementedError(f"tinygrad backend ({cfg.model_kind}): unsupported non-default field(s) {sorted(set(bad))}; the tinygrad path honours "
                                  f"an explicit allow-list of fields (see tinygrad_hatch._HONOURED_*); everything else must be at its default")
    if cfg.model_kind == "trm":
        if cfg.n_layers != 1:
            raise NotImplementedError(f"tinygrad backend (chunk B, TRM): unsupported n_layers={cfg.n_layers}; the tinygrad TRM is single-layer")
        if cfg.arm_weight_decays and len(cfg.arm_weight_decays) > 1:
            raise NotImplementedError("tinygrad backend (chunk B, TRM): arm_weight_decays with more than one arm needs a batched TRM trainer, which is not built")
    if cfg.model_kind == "ttsm" and cfg.task == "ind_head":
        raise NotImplementedError(
            "tinygrad backend (TTSM): task='ind_head' is not wired -- "
            "TinyTTSMBatched's one-hot data prep assumes one label per "
            "sequence, not per position (IndHeadTask.targets_per_position "
            "is True); it previously crashed with an IndexError mid-setup"
        )


def _substrate_of_tinygrad_device(cfg_device: str) -> str:
    from tinygrad import Device
    got = {"CPU": "cpu", "METAL": "mps", "CUDA": "cuda", "NV": "cuda"}.get(str(Device.DEFAULT).split(":")[0].upper())
    if got is None:
        raise RuntimeError(f"tinygrad default device {Device.DEFAULT!r} has no substrate class (cpu/mps/cuda)")
    if cfg_device not in ("auto", got):
        raise ValueError(f"cfg.device={cfg_device!r} but tinygrad runs on {Device.DEFAULT!r} ({got}); set DEV=... before the first tinygrad import")
    return got


def ttsm_np_init_scope(cfg) -> bool:
    if cfg.rng_version < 1:
        return False
    if cfg.optimizer == "delta_sigma":
        return bool(cfg.ternary_linear)
    return True


def trm_np_init_scope(cfg) -> bool:
    if cfg.rng_version < 1 or cfg.use_layernorm or cfg.head_mode != "partition":
        return False
    if cfg.optimizer == "delta_sigma":
        return bool(cfg.ternary_linear) and not cfg.k_storage_overrides
    return True


class TorchFenceViolation(ImportError):
    pass


class TorchImportFence:

    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise TorchFenceViolation(
                f"F3(i) torch fence: `import {fullname}` attempted on the "
                "tinygrad backend's default path -- this process must never "
                "load torch here."
            )
        return None


class TorchFreeInitScopeRefusal(ValueError):
    pass


def _check_torch_free_init_scope(cfg) -> None:
    in_scope = (cfg.model_kind == "ttsm" and ttsm_np_init_scope(cfg)) or (
        cfg.model_kind == "trm" and trm_np_init_scope(cfg)
    )
    if not in_scope:
        raise TorchFreeInitScopeRefusal(
            "this declaration on the tinygrad backend is torch-only until "
            "its own prereg -- outside both known torch-free init routes' "
            "own scope (TTSM: model_kind=\"ttsm\" + rng_version>=1 + "
            "ternary_linear + optimizer=\"delta_sigma\" (ds_ema_alpha/"
            "ds_shadow_quantum admitted); TRM: "
            "model_kind=\"trm\" + rng_version>=1 + ternary_linear=False + "
            "optimizer!=\"delta_sigma\" + use_layernorm=False + "
            "head_mode=\"partition\"), the tinygrad init route falls back "
            "to a torch-based constructor (tinygrad_init.py). Run this "
            "declaration with \"backend\": \"torch\" instead "
            "(no CLI flag reaches this "
            "message anymore -- tritiary.worker's own declaration carries "
            "the backend field directly). For TRM, rng_version<1 is RULED "
            "RETIRE WITH TORCH, not a build gap."
        )


def _pad_to(rows: int) -> int | None:
    return None if rows % 100 == 0 else int(math.ceil(rows / 100) * 100)


def init_hash(init: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(init):
        h.update(k.encode())
        h.update(np.ascontiguousarray(init[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def _percentile(sorted_vals: list, q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_vals[0]
    pos = (q / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class TinyHatchProfiler:

    def __init__(self) -> None:
        import os
        import resource
        import time

        t0 = time.perf_counter()
        for _ in range(1000):
            time.perf_counter()
        self.timer_overhead_ns_per_call = (time.perf_counter() - t0) * 1e9 / 1000.0

        self.t_start_unix = time.time()
        self._mono_start = time.perf_counter()
        ru_to_bytes = 1 if __import__("sys").platform == "darwin" else 1024
        self._ru_start_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * ru_to_bytes
        try:
            self._loadavg_start = os.getloadavg()
        except OSError:
            self._loadavg_start = None

        default_float = None
        try:
            from tinygrad import dtypes
            default_float = str(dtypes.default_float)
        except Exception:
            pass
        self.fp_env = {
            "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
            "mkl_num_threads_env": os.environ.get("MKL_NUM_THREADS"),
            "tinygrad_default_float": default_float,
            "float32_matmul_precision": None,
            "deterministic_algorithms_enabled": None,
        }

        self._phases = {"setup": 0.0, "train": 0.0, "record_eval": 0.0, "finalize": 0.0}
        self._step_ms: list[float] = []
        self._step_t0 = 0.0
        self._step_tmid = 0.0
        self._mono_last_step_end = None
        self._loop_entered = False

    def step_start(self) -> None:
        import time
        now = time.perf_counter()
        if not self._loop_entered:
            self._phases["setup"] = now - self._mono_start
            self._loop_entered = True
        self._step_t0 = now
        self._step_tmid = now

    def step_mid(self) -> None:
        import time
        self._step_tmid = time.perf_counter()

    def step_end(self) -> None:
        import time
        now = time.perf_counter()
        self._phases["train"] += self._step_tmid - self._step_t0
        self._phases["record_eval"] += now - self._step_tmid
        self._step_ms.append((now - self._step_t0) * 1000.0)
        self._mono_last_step_end = now

    def _step_stats(self) -> dict:
        ms = self._step_ms
        n = len(ms)
        if n == 0:
            return {"n_timed": 0, "ms_per_step": {"mean": None, "median": None, "p10": None,
                    "p90": None, "min": None, "max": None}, "steps_per_bucket": 0, "bucket_means_ms": []}
        s = sorted(ms)
        per_bucket = max(1, math.ceil(n / 200))
        buckets = [sum(chunk) / len(chunk) for chunk in (ms[i:i + per_bucket] for i in range(0, n, per_bucket))]
        return {"n_timed": n, "ms_per_step": {"mean": sum(ms) / n, "median": _percentile(s, 50),
                "p10": _percentile(s, 10), "p90": _percentile(s, 90), "min": s[0], "max": s[-1]},
                "steps_per_bucket": per_bucket, "bucket_means_ms": buckets}

    def assemble(self, device: str | None = None) -> dict:
        import os
        import resource
        import time
        from ..fingerprint import capture_libs
        SCHEMA, SCHEMA_VERSION, PROFILE_VERSION = "tritiary-profile", "0.2.0", 1

        mono_now = time.perf_counter()
        t_end_unix = time.time()
        phases = dict(self._phases)
        if self._mono_last_step_end is not None:
            phases["finalize"] = mono_now - self._mono_last_step_end
        duration_wall_s = t_end_unix - self.t_start_unix
        duration_monotonic_s = mono_now - self._mono_start
        ru_to_bytes = 1 if __import__("sys").platform == "darwin" else 1024
        try:
            loadavg_end = os.getloadavg()
        except OSError:
            loadavg_end = None

        import platform
        return {
            "schema": SCHEMA, "schema_version": SCHEMA_VERSION, "profile_version": PROFILE_VERSION,
            "wall": {"t_start_unix": self.t_start_unix, "t_end_unix": t_end_unix,
                     "duration_wall_s": duration_wall_s, "duration_monotonic_s": duration_monotonic_s,
                     "unaccounted_wall_s": duration_wall_s - duration_monotonic_s},
            "phases_s": phases,
            "steps": self._step_stats(),
            "memory": {"ru_maxrss_start_bytes": self._ru_start_bytes,
                       "ru_maxrss_end_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * ru_to_bytes,
                       "device_driver_allocated_bytes": None},
            "substrate": {"device_observed": device, "hostname": platform.node(), "os": platform.platform(),
                          "machine": platform.machine(), "cpu_count_logical": os.cpu_count(),
                          "python_version": platform.python_version(),
                          "tinygrad_version": capture_libs("tinygrad").get("tinygrad")},
            "fp_env": dict(self.fp_env),
            "load": {"loadavg_start_1m_5m_15m": list(self._loadavg_start) if self._loadavg_start else None,
                     "loadavg_end_1m_5m_15m": list(loadavg_end) if loadavg_end else None},
            "profiler": {"timer_overhead_ns_per_call": self.timer_overhead_ns_per_call, "impl": "tritiary.substrates.tinygrad_hatch"},
        }

    def finalize_and_write(self, spec_dir: Path, device: str | None = None) -> Path:
        import os
        import tempfile
        payload = self.assemble(device=device)
        target = Path(spec_dir) / "profile.json"
        fd, tmp = tempfile.mkstemp(dir=str(spec_dir), prefix=".profile-", suffix=".json.tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(payload, fh, indent=2, default=str)
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return target


def _backend_of(trainer) -> str:
    return getattr(trainer, "backend_tag", "tinygrad")


class _SingleArm:

    def __init__(self, trainer):
        self.t = trainer

    def train_step(self):
        return np.asarray([self.t.train_step()], dtype=np.float64)

    def eval_logits(self, x_ids):
        return self.t.eval_logits(x_ids)[None]

    def arm_view(self, i):
        assert i == 0
        return self.t

    def arm_params(self, i):
        return self.t.arm_params(i)


def _loss_slice_of(cfg):
    if getattr(cfg, "model_kind", "trm") != "trm":
        return None
    if cfg.task == "modadd":
        return (0, int(cfg.p)) if getattr(cfg, "aux_logits", 0) else None
    if cfg.task == "table_distill":
        from ..tasks.table_distill import from_cfg
        return getattr(from_cfg(cfg), "loss_slice", None)
    return None


def _trait_eval_sets(cfg):
    from ..tasks.modmath import ModAddTask
    from ..tasks.table_distill import from_cfg
    if cfg.task == "modadd":
        spec = {"p": cfg.p, "seed": cfg.seed, "split_seed": cfg.split_seed, "train_frac": cfg.train_frac, "extra_vocab": cfg.extra_vocab}
    else:
        spec = from_cfg(cfg).trait_task
        if spec is None:
            raise ValueError("trait_eval: the pinned table carries no trait_task (rebuild it with distill_table.build_teacher_table)")
    t = ModAddTask(p=int(spec["p"]), train_frac=float(spec["train_frac"]), seed=int(spec["seed"]),
                   split_seed=spec["split_seed"], extra_vocab=int(spec["extra_vocab"]))
    return t.train_set_np(), t.test_set_np(), int(spec["p"])


def _trait_scalars(trainer, i, trait):
    (x_a, y_a), (x_b, y_b), p_cls = trait
    la, lb = trainer.eval_logits(x_a)[i][:, :p_cls], trainer.eval_logits(x_b)[i][:, :p_cls]
    ok_a, ok_b = (la.argmax(-1) == y_a), (lb.argmax(-1) == y_b)

    def ce(lg, y):
        z = lg - lg.max(-1, keepdims=True)
        return -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(-1)))

    n_a, n_b = len(y_a), len(y_b)
    return {"trait_acc_teacher_train": float(ok_a.mean()), "trait_acc_teacher_test": float(ok_b.mean()),
            "trait_acc_all": float((ok_a.sum() + ok_b.sum()) / (n_a + n_b)),
            "trait_loss_all": float((ce(la, y_a).sum() + ce(lb, y_b).sum()) / (n_a + n_b))}


def run_tinygrad_training_loop(trainer, arms, x_tr, y_tr, x_te, y_te, cfg, ckpts, *,
                               start_step: int, end_step: int, progress_cb=None, profiler=None) -> None:
    last = cfg.steps - 1
    y_soft = np.issubdtype(np.asarray(y_tr).dtype, np.floating)
    q_te = np.asarray(y_te) if y_soft else None
    if y_soft:
        y_tr, y_te = np.asarray(y_tr).argmax(-1), np.asarray(y_te).argmax(-1)
    trait = _trait_eval_sets(cfg) if getattr(cfg, "trait_eval", False) else None
    loss_sl = _loss_slice_of(cfg)
    for step in range(start_step, end_step):
        if profiler is not None:
            profiler.step_start()
        losses = trainer.train_step()
        do_eval = step % cfg.eval_every == 0 or step == last
        if do_eval:
            tr_lg, te_lg = trainer.eval_logits(x_tr), trainer.eval_logits(x_te)
        if profiler is not None:
            profiler.step_mid()
        for i, a in enumerate(arms):
            scal = {"loss": float(losses[i])}
            arm_trainer = trainer.arm_view(i)
            is_trm_shaped = hasattr(arm_trainer, "grad_norm")
            if is_trm_shaped:
                scal["grad_norm"] = arm_trainer.grad_norm()
            if do_eval:
                tr_i, te_i = tr_lg[i], te_lg[i]
                if loss_sl is not None:
                    tr_i, te_i = tr_i[:, loss_sl[0]:loss_sl[1]], te_i[:, loss_sl[0]:loss_sl[1]]
                tr_acc = float((tr_i.argmax(-1) == y_tr).mean())
                te_acc = float((te_i.argmax(-1) == y_te).mean())
                z = te_i - te_i.max(-1, keepdims=True)
                if y_soft:
                    te_loss = float(-((q_te * (z - np.log(np.exp(z).sum(-1, keepdims=True)))).sum(-1)).mean())
                else:
                    te_loss = float(-(z[np.arange(len(y_te)), y_te] - np.log(np.exp(z).sum(-1))).mean())
                scal.update(train_acc=tr_acc, test_acc=te_acc, test_loss=te_loss)
                if trait is not None:
                    scal.update(_trait_scalars(trainer, i, trait))
                a["best"] = max(a["best"], te_acc)
                if a["grok"] is None and te_acc >= 0.99:
                    a["grok"] = step
                a["final_train"], a["final_test"] = tr_acc, te_acc
                if is_trm_shaped:
                    from .tinygrad_leg import tinygrad_circuit_scalars
                    scal.update(tinygrad_circuit_scalars(arm_trainer))
            probe = a.get("flip_probe")
            if probe is not None:
                if is_trm_shaped:
                    scal.update(probe.observe(step, arm_trainer))
                else:
                    scal.update(probe.observe(step, trainer, i))
            a["rec"].record_step(step, **scal)
            if step in ckpts:
                a["fp"].observe(step, trainer.arm_params(i))
        if profiler is not None:
            profiler.step_end()
        if progress_cb is not None and do_eval:
            progress_cb(step, float(losses[0]), arms[0]["final_train"], arms[0]["final_test"], float("nan"))


def hatch_tinygrad(cfg, *, progress_cb=None, allow_duplicate: bool = False, _sidecar: bool = False, stream: bool = True, compress: bool = True) -> list[Path]:
    from ..hatchery import _begin_job_sidecar, _end_job_sidecar

    _check_supported(cfg)
    wds = [float(w) for w in (cfg.arm_weight_decays or [cfg.weight_decay])]
    arm_cfgs = [replace(cfg, weight_decay=w, arm_weight_decays=None) for w in wds]
    n_arms = len(wds)
    batch_id = uuid.uuid4().hex[:12]
    job = _begin_job_sidecar(
        cfg, config_extra={"model_kind": cfg.model_kind, "n_arms": n_arms, "batch_id": batch_id,
                           "arm_weight_decays": wds}) if _sidecar else None
    try:
        out = _hatch_tinygrad_body(cfg, arm_cfgs, wds, n_arms, batch_id, progress_cb=progress_cb, allow_duplicate=allow_duplicate, stream=stream, compress=compress)
    except BaseException as exc:
        if job is not None:
            _end_job_sidecar(job, "failed", error=repr(exc))
        raise
    if job is not None:
        _end_job_sidecar(job, "succeeded", specimens=[p.name for p in out])
    return out


def _hatch_tinygrad_body(cfg, arm_cfgs, wds, n_arms, batch_id, *, progress_cb=None, allow_duplicate: bool = False, stream: bool = True, compress: bool = True) -> list[Path]:
    from ..fingerprint import capture_libs, fingerprint_checkpoints
    from ..hatchery import (
        DuplicateSpecimenError, _build_task, _model_tape_dict, config_hash, find_duplicate_specimens)
    from ..specimen import SpecimenMeta, allocate_specimen, now_iso
    from ..tape import TapeRecorder
    from .tinygrad_recorder import (
        ArrayFingerprintAccumulator, TinySource, build_tinygrad_fingerprint, compute_anatomy_arrays)
    from .tinygrad_ttsm import TinyTTSMBatchedTrainerJIT

    if not allow_duplicate:
        for c in arm_cfgs:
            dups = find_duplicate_specimens(asdict(c), c.gallery_root)
            if dups:
                raise DuplicateSpecimenError(config_hash(asdict(c)), dups)
    substrate = _substrate_of_tinygrad_device(cfg.device)

    if cfg.model_kind == "trm":
        from .tinygrad_leg import TinyTrainerJIT
        if trm_np_init_scope(cfg):
            from .tinygrad_init_np import trm_keyed_init_np_full
            init, order, leg, x_tr, y_tr, x_te, y_te = trm_keyed_init_np_full(cfg)
        else:
            from .tinygrad_init import trm_keyed_init
            init, order, leg, x_tr, y_tr, x_te, y_te = trm_keyed_init(cfg)
        from .np_fast_trm import make_fast_trm_trainer
        fast = make_fast_trm_trainer(cfg, leg, init, order, x_tr, y_tr, weight_decay=wds[0])
        trainer = _SingleArm(fast if fast is not None else TinyTrainerJIT(leg, init, x_tr, y_tr, lr=cfg.lr, b1=cfg.beta1, b2=cfg.beta2, eps=1e-8, weight_decay=wds[0],
                                            param_order=order, pad_to=_pad_to(int(x_tr.shape[0]))))
    else:
        if ttsm_np_init_scope(cfg):
            from .tinygrad_init_np import ttsm_keyed_init_np_full
            init, order, leg, x_tr, y_tr, x_te, y_te = ttsm_keyed_init_np_full(cfg)
        else:
            from .tinygrad_init import ttsm_keyed_init
            init, order, leg, x_tr, y_tr, x_te, y_te = ttsm_keyed_init(cfg)
        trainer = TinyTTSMBatchedTrainerJIT(leg, n_arms, init, wds, x_tr, y_tr, lr=cfg.lr, b1=cfg.beta1, b2=cfg.beta2, eps=1e-8,
                                            param_order=order, pad_to=_pad_to(int(x_tr.shape[0])))
    task = _build_task(cfg)
    n_params = int(sum(int(np.prod(init[n].shape)) for n in order))
    ih = init_hash(init)
    steps, ckpts = cfg.steps, fingerprint_checkpoints(cfg.steps, cfg.keyframe_interval)

    arms = []
    for i, c in enumerate(arm_cfgs):
        spec_dir = allocate_specimen(c.gallery_root)
        tape_cfg = {
            "task": task.to_dict(), "model": _model_tape_dict(c, False, n_params),
            "train": {"steps": c.steps, "batch_size": c.batch_size, "lr": c.lr, "weight_decay": c.weight_decay,
                      "beta1": c.beta1, "beta2": c.beta2, "optimizer": c.optimizer, "device": substrate, "seed": c.seed,
                      "backend": _backend_of(trainer.arm_view(i)), "batch_id": batch_id, "arm_index": i},
        }
        src = TinySource(trainer.arm_view(i), lr=c.lr, betas=(c.beta1, c.beta2), eps=1e-8, weight_decay=c.weight_decay)
        rec = TapeRecorder(spec_dir / "tape.h5", source=src, config=tape_cfg, keyframe_interval=c.keyframe_interval, stream=stream, compress=compress, final_keyframe_step=(cfg.steps - 1 if cfg.final_keyframe else None))
        rec.attach_optimizer()
        flip_probe = None
        if c.flip_probe_every:
            if c.model_kind == "trm":
                from .tinygrad_leg import TinyFlipProbe
                flip_probe = TinyFlipProbe(c.flip_probe_every)
            else:
                from .tinygrad_leg import TinyFlipProbeTTSM
                flip_probe = TinyFlipProbeTTSM(c.flip_probe_every)
        arms.append({"dir": spec_dir, "cfg": c, "src": src, "rec": rec, "tape_cfg": tape_cfg,
                     "fp": ArrayFingerprintAccumulator(src.tracks(), ckpts), "best": 0.0, "grok": None,
                     "final_train": float("nan"), "final_test": float("nan"), "flip_probe": flip_probe})

    profiler = TinyHatchProfiler() if cfg.profile else None
    run_tinygrad_training_loop(trainer, arms, x_tr, y_tr, x_te, y_te, cfg, ckpts,
                               start_step=0, end_step=steps, progress_cb=progress_cb, profiler=profiler)

    out = []
    for i, a in enumerate(arms):
        c, spec_dir, src = a["cfg"], a["dir"], a["src"]
        a["rec"].finalize()
        weights = trainer.arm_params(i)
        anatomy = compute_anatomy_arrays(weights, src.tracks(), {})
        fp_kw = dict(expr_id=config_hash(asdict(c)), substrate=substrate, checkpoints=a["fp"].checkpoints,
                     hashes=a["fp"].digest(), anatomy=anatomy, rng_version=c.rng_version, libs=capture_libs("tinygrad"))
        if _backend_of(trainer.arm_view(i)) != "tinygrad":
            from ..fingerprint import build_fingerprint
            fp = build_fingerprint(framework=_backend_of(trainer.arm_view(i)), **fp_kw)
        else:
            fp = build_tinygrad_fingerprint(**fp_kw)
        (spec_dir / "fingerprint.json").write_text(json.dumps(fp, indent=2, default=str))
        if profiler is not None:
            profiler.finalize_and_write(spec_dir, device=substrate)
        is_trm = c.model_kind == "trm"
        unrecorded = ["train_acc_off_eval_steps"]
        if not is_trm:
            unrecorded[:0] = ["grad_norm", "circuit_scalars"]
        if not c.flip_probe_every:
            unrecorded.insert(0, "flip_probe")
        if profiler is None:
            unrecorded.insert(0, "profile.json")
        SpecimenMeta(
            id=spec_dir.name, created=now_iso(), config=asdict(c), task=task.to_dict(), model=a["tape_cfg"]["model"],
            tags=list(c.tags) + ["tinygrad", f"batch:{batch_id}", f"arm:{i}"] + ([f"fastpath:{_backend_of(trainer.arm_view(i))}"] if _backend_of(trainer.arm_view(i)) != "tinygrad" else []),
            summary={"final_train_acc": a["final_train"], "final_test_acc": a["final_test"], "best_test_acc": a["best"],
                     "grokking_step": a["grok"], "tape_size_bytes": (spec_dir / "tape.h5").stat().st_size, "tape_steps": steps,
                     "fingerprint_hash": fp["hash"], "fingerprint_tier": fp["tier"], "fingerprint_substrate": substrate,
                     "anatomy_ok": fp["anatomy_ok"], "backend": _backend_of(trainer.arm_view(i)), "framework": fp["framework"],
                     "batch_id": batch_id, "arm_index": i, "n_arms": n_arms, "init_hash_sha256": ih,
                     "tinygrad_unrecorded": unrecorded},
        ).write(spec_dir / "meta.json")
        out.append(spec_dir)
    return out


class _NullFingerprintAccumulator:

    def observe(self, step: int, weights) -> None:
        pass


def _hatch_tinygrad_from_tape(
    parent_spec_id: str,
    branch_step: int,
    *,
    intervention_cfg: dict | None = None,
    extra_steps: int | None = None,
    gallery_root: str | Path | None = None,
    project_root: str | Path | None = None,
    tags: list[str] | None = None,
    reset_optimizer: bool = False,
    progress_cb=None,
    _null_sibling_decl: str | None = None,
    _null_sibling_of: str | None = None,
    _on_config=None,
    stream: bool = True,
    compress: bool = True,
) -> Path:
    from dataclasses import fields as dc_fields
    from ..fingerprint import fingerprint_checkpoints
    from ..hatchery import (
        HatchConfig, _build_task, _config_from_meta, _fp16_granularity_bound,
        _model_tape_dict, _resolve_specimen_path, _validate_intervention_cfg)
    from ..specimen import SpecimenMeta, allocate_specimen, now_iso, qualify_specimen_id
    from ..tape import TapeReader, TapeRecorder
    from .tinygrad_leg import TinyTrainerJIT, restore_adamw_moments, restore_delta_sigma_state
    from .tinygrad_recorder import TinySource

    intervention_cfg = dict(intervention_cfg or {})
    tags = list(tags or [])

    parent_spec_dir = _resolve_specimen_path(parent_spec_id, gallery_root=gallery_root, project_root=project_root)
    parent_meta = SpecimenMeta.read(parent_spec_dir / "meta.json")
    parent_cfg = _config_from_meta(parent_meta)
    if parent_cfg.backend != "tinygrad":
        raise ValueError(
            f"cannot tinygrad-branch {parent_spec_dir.name}: it was trained on backend={parent_cfg.backend!r}. "
            "Use hatchery.hatch_from_tape for a torch parent instead."
        )
    import os as _os
    from .np_fast_trm import fastpath_mode
    _parent_fast = str(parent_meta.summary.get("backend", "tinygrad")).startswith("numpy-fast")
    _mode = fastpath_mode()
    _follow_fast = _parent_fast if _mode == "auto" else None
    if _mode != "auto" and _parent_fast != (_mode == "np") and _os.environ.get("TRITIARY_FASTPATH_ALLOW_CROSS") != "1":
        raise ValueError(
            f"cannot branch {parent_spec_dir.name}: parent backend {parent_meta.summary.get('backend', 'tinygrad')!r} but "
            f"TRITIARY_FASTPATH is {_mode} here. Set TRITIARY_FASTPATH=auto (the child follows its parent) or np to match "
            "a fast parent (unset for a tinygrad one); TRITIARY_FASTPATH_ALLOW_CROSS=1 switches substrate on purpose."
        )
    if parent_cfg.model_kind not in ("trm", "ttsm"):
        raise NotImplementedError(f"tinygrad branch: model_kind={parent_cfg.model_kind!r} not wired (trm, ttsm only)")
    parent_qid = qualify_specimen_id(parent_spec_dir)

    _validate_intervention_cfg(intervention_cfg, extra_steps)

    from dataclasses import asdict as dc_asdict
    child_cfg_dict = dc_asdict(parent_cfg)
    child_cfg_dict.update(intervention_cfg)
    if extra_steps is not None:
        child_cfg_dict["steps"] = int(branch_step + 1 + extra_steps)
    if gallery_root is not None:
        child_cfg_dict["gallery_root"] = str(gallery_root)
    seen: set[str] = set()
    merged_tags: list[str] = []
    for t in list(parent_cfg.tags) + tags:
        if t not in seen:
            merged_tags.append(t)
            seen.add(t)
    if "branched" not in seen:
        merged_tags.append("branched")
    child_cfg_dict["tags"] = merged_tags
    child_cfg = HatchConfig(**child_cfg_dict)
    _check_supported(child_cfg)
    if _on_config is not None:
        _on_config(child_cfg)

    parent_tape = TapeReader(parent_spec_dir / "tape.h5")
    if parent_tape.checkpoint_steps.size == 0:
        raise ValueError(f"tape at {parent_spec_dir} has no keyframes")
    if branch_step < 0:
        raise ValueError(f"branch_step must be >= 0, got {branch_step}")
    if branch_step < int(parent_tape.checkpoint_steps[0]):
        raise ValueError(f"branch_step {branch_step} precedes first keyframe at {int(parent_tape.checkpoint_steps[0])}")
    if branch_step >= parent_tape.step_count:
        raise ValueError(f"branch_step {branch_step} is beyond parent's last recorded step ({parent_tape.step_count - 1})")
    idx = int(np.searchsorted(parent_tape.checkpoint_steps, branch_step, side="right") - 1)
    resolved_branch_step = int(parent_tape.checkpoint_steps[idx])
    if resolved_branch_step >= child_cfg.steps - 1:
        raise ValueError(
            f"branch_step={resolved_branch_step} leaves no room to train "
            f"(child cfg.steps={child_cfg.steps}); pass extra_steps or intervention_cfg['steps'] to extend"
        )

    param_vals = parent_tape.params_at(resolved_branch_step)
    branch_fidelity = _fp16_granularity_bound(param_vals, parent_tape)
    import os as _os
    if not _os.environ.get("_TRITIARY_FP16_LO_NO_JOIN"):
        _joined = parent_tape.params_exact_at(resolved_branch_step)
        if _joined is not None:
            param_vals = _joined

    task = _build_task(child_cfg)
    is_trm = child_cfg.model_kind == "trm"
    if is_trm:
        if trm_np_init_scope(child_cfg):
            from .tinygrad_init_np import trm_keyed_init_np_full
            fresh_init, order, leg, x_tr, y_tr, x_te, y_te = trm_keyed_init_np_full(child_cfg)
        else:
            from .tinygrad_init import trm_keyed_init
            fresh_init, order, leg, x_tr, y_tr, x_te, y_te = trm_keyed_init(child_cfg)
    else:
        if ttsm_np_init_scope(child_cfg):
            from .tinygrad_init_np import ttsm_keyed_init_np_full
            fresh_init, order, leg, x_tr, y_tr, x_te, y_te = ttsm_keyed_init_np_full(child_cfg)
        else:
            from .tinygrad_init import ttsm_keyed_init
            fresh_init, order, leg, x_tr, y_tr, x_te, y_te = ttsm_keyed_init(child_cfg)
    child_init = {**fresh_init, **param_vals}

    n = int(x_tr.shape[0])
    if is_trm:
        from .np_fast_trm import make_fast_trm_trainer
        trainer = make_fast_trm_trainer(child_cfg, leg, child_init, order, x_tr, y_tr, weight_decay=child_cfg.weight_decay,
                                        follow=_follow_fast)
        if trainer is None:
            trainer = TinyTrainerJIT(
                leg, child_init, x_tr, y_tr, lr=child_cfg.lr, b1=child_cfg.beta1, b2=child_cfg.beta2,
                eps=1e-8, weight_decay=child_cfg.weight_decay, param_order=order, pad_to=_pad_to(n),
            )
    else:
        from .tinygrad_ttsm import TinyTTSMBatchedTrainerJIT
        trainer = TinyTTSMBatchedTrainerJIT(
            leg, 1, child_init, [child_cfg.weight_decay], x_tr, y_tr, lr=child_cfg.lr, b1=child_cfg.beta1,
            b2=child_cfg.beta2, eps=1e-8, param_order=order, pad_to=_pad_to(n),
        )

    if not reset_optimizer:
        optimizer_state = parent_tape.optimizer_state_at(resolved_branch_step)
        if optimizer_state:
            if not is_trm:
                if child_cfg.optimizer == "delta_sigma":
                    trainer.restore_delta_sigma_state(optimizer_state, resolved_branch_step)
                else:
                    trainer.restore_adamw_moments(optimizer_state, resolved_branch_step)
            elif child_cfg.optimizer == "delta_sigma":
                restore_delta_sigma_state(trainer, optimizer_state, resolved_branch_step)
            else:
                import h5py as _h5
                import json as _json
                with _h5.File(parent_tape.path, "r") as _f:
                    _m = _f["track1_optimizer"].attrs.get("adam_counter_replay") if "track1_optimizer" in _f else None
                trainer._fp16_lo_counter_manifest = _json.loads(_m) if _m is not None else None
                restore_adamw_moments(trainer, optimizer_state, resolved_branch_step)

    spec_dir = allocate_specimen(child_cfg.gallery_root)
    substrate = _substrate_of_tinygrad_device(child_cfg.device)
    n_params = int(sum(int(np.prod(child_init[nm].shape)) for nm in order))
    tape_cfg = {
        "task": task.to_dict(), "model": _model_tape_dict(child_cfg, False, n_params),
        "train": {"steps": child_cfg.steps, "batch_size": child_cfg.batch_size, "lr": child_cfg.lr,
                  "weight_decay": child_cfg.weight_decay, "beta1": child_cfg.beta1, "beta2": child_cfg.beta2,
                  "optimizer": child_cfg.optimizer, "device": substrate, "seed": child_cfg.seed, "backend": _backend_of(trainer)},
        "branch": {"parent_tape_ids": [parent_qid], "branch_step": resolved_branch_step,
                  "requested_branch_step": int(branch_step), "intervention_cfg": intervention_cfg,
                  "reset_optimizer": reset_optimizer},
    }
    src = TinySource(trainer if is_trm else trainer.arm_view(0), lr=child_cfg.lr,
                     betas=(child_cfg.beta1, child_cfg.beta2), eps=1e-8, weight_decay=child_cfg.weight_decay)
    rec = TapeRecorder(spec_dir / "tape.h5", source=src, config=tape_cfg, keyframe_interval=child_cfg.keyframe_interval, stream=stream, compress=compress, final_keyframe_step=(child_cfg.steps - 1 if child_cfg.final_keyframe else None))
    rec.attach_optimizer()
    rec.preload_prefix(parent_tape, up_to_step=resolved_branch_step)

    flip_probe = None
    if is_trm and child_cfg.flip_probe_every:
        from .tinygrad_leg import TinyFlipProbe
        flip_probe = TinyFlipProbe(child_cfg.flip_probe_every)
    arm = {"rec": rec, "fp": _NullFingerprintAccumulator(), "best": 0.0, "grok": None,
          "final_train": float("nan"), "final_test": float("nan"), "flip_probe": flip_probe}

    profiler = TinyHatchProfiler() if child_cfg.profile else None
    trainer_wrapped = _SingleArm(trainer) if is_trm else trainer
    run_tinygrad_training_loop(
        trainer_wrapped, [arm], x_tr, y_tr, x_te, y_te, child_cfg, ckpts=set(),
        start_step=resolved_branch_step + 1, end_step=child_cfg.steps, progress_cb=progress_cb,
        profiler=profiler,
    )
    rec.finalize()
    if profiler is not None:
        profiler.finalize_and_write(spec_dir, device=substrate)

    unrecorded = ["train_acc_off_eval_steps"]
    if not is_trm:
        unrecorded[:0] = ["grad_norm", "circuit_scalars", "flip_probe"]
    elif not child_cfg.flip_probe_every:
        unrecorded.insert(0, "flip_probe")
    if profiler is None:
        unrecorded.insert(0, "profile.json")
    from ..resume import resume_qualification
    lossy_tag = [] if ("lineage:lossy_branch" in child_cfg.tags or resume_qualification(parent_tape, resolved_branch_step)["label"] == "exact_qualified") else ["lineage:lossy_branch"]
    meta = SpecimenMeta(
        id=spec_dir.name, created=now_iso(), config=dc_asdict(child_cfg), task=task.to_dict(),
        model=tape_cfg["model"], tags=list(child_cfg.tags) + lossy_tag + ([f"fastpath:{_backend_of(trainer)}"] if _backend_of(trainer) != "tinygrad" else []),
        parent_tape_ids=[parent_qid], branch_step=resolved_branch_step, requested_branch_step=int(branch_step),
        branch_config={**intervention_cfg, "reset_optimizer": reset_optimizer},
        branch_fidelity=branch_fidelity,
        null_sibling=_null_sibling_decl,
        null_sibling_of=_null_sibling_of,
        summary={"final_train_acc": arm["final_train"], "final_test_acc": arm["final_test"],
                 "best_test_acc": arm["best"], "grokking_step": arm["grok"],
                 "tape_size_bytes": (spec_dir / "tape.h5").stat().st_size, "tape_steps": child_cfg.steps,
                 "backend": _backend_of(trainer), "tinygrad_unrecorded": unrecorded},
    )
    meta.write(spec_dir / "meta.json")
    return spec_dir


def hatch_tinygrad_from_tape(
    parent_spec_id: str,
    branch_step: int,
    *,
    intervention_cfg: dict | None = None,
    extra_steps: int | None = None,
    gallery_root: str | Path | None = None,
    project_root: str | Path | None = None,
    tags: list[str] | None = None,
    reset_optimizer: bool = False,
    null_sibling: bool = True,
    progress_cb=None,
    stream: bool = True,
    compress: bool = True,
) -> Path:
    from ..hatchery import (
        _NULL_ENVELOPE_KEYS, _begin_job_sidecar, _end_job_sidecar, _validate_intervention_cfg)
    from ..specimen import SpecimenMeta, qualify_specimen_id

    intervention_cfg = dict(intervention_cfg or {})
    tags = list(tags or [])
    _validate_intervention_cfg(intervention_cfg, extra_steps)

    def _run(cfg, arm_tags, arm_reset, decl, of):
        job: dict | None = None

        def _announce(child_cfg) -> None:
            nonlocal job
            job = _begin_job_sidecar(
                child_cfg, prefix="branch", kind="branch",
                config_extra={"parent_spec_id": parent_spec_id, "branch_step": int(branch_step),
                              "null_sibling": decl},
            )

        try:
            spec_dir = _hatch_tinygrad_from_tape(
                parent_spec_id, branch_step, intervention_cfg=cfg, extra_steps=extra_steps,
                gallery_root=gallery_root, project_root=project_root, tags=arm_tags,
                reset_optimizer=arm_reset, progress_cb=progress_cb,
                _null_sibling_decl=decl, _null_sibling_of=of, _on_config=_announce, stream=stream, compress=compress,
            )
        except BaseException as exc:
            _end_job_sidecar(job, "failed", error=repr(exc))
            raise
        _end_job_sidecar(job, "succeeded", specimen=spec_dir.name)
        return spec_dir

    if not null_sibling:
        return _run(intervention_cfg, tags, reset_optimizer, "DECLINED", None)

    null_cfg = {k: v for k, v in intervention_cfg.items() if k in _NULL_ENVELOPE_KEYS}
    if null_cfg == intervention_cfg and not reset_optimizer:
        return _run(intervention_cfg, tags, reset_optimizer, "SELF", None)

    treated_dir = _run(intervention_cfg, tags, reset_optimizer, "PENDING", None)
    treated_qid = qualify_specimen_id(treated_dir)

    null_tags = [t for t in tags if t != "null-fork"] + ["null-fork"]
    null_dir = _run(null_cfg, null_tags, False, "SELF", treated_qid)
    null_qid = qualify_specimen_id(null_dir)

    treated_meta_path = treated_dir / "meta.json"
    try:
        treated_meta = SpecimenMeta.read(treated_meta_path)
        treated_meta.null_sibling = null_qid
        treated_meta.write(treated_meta_path)
    except (OSError, ValueError, TypeError) as exc:
        import warnings
        from ..hatchery import BranchFidelityWarning
        warnings.warn(
            f"branch fidelity: hatched null sibling {null_qid} but could NOT write "
            f"the cross-link into {treated_meta_path} ({exc!r}). The pair exists; "
            f"the treated fork still reads null_sibling='PENDING'.",
            BranchFidelityWarning, stacklevel=2,
        )

    return treated_dir
