# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..models.trm_keyed_init_np import trm_keyed_init_np
from ..models.trm_spec import trm_param_spec
from ..models.ttsm_keyed_init_np import ttsm_keyed_init_np
from ..models.ttsm_spec import ttsm_param_spec
from .tinygrad_leg import LegConfig, ternary_weight_names
from .tinygrad_ttsm import TTSMLegConfig


def _build_task_np(cfg):
    if cfg.task == "modadd":
        from ..tasks.modmath import ModAddTask

        return ModAddTask(
            p=cfg.p, train_frac=cfg.train_frac, seed=cfg.seed,
            split_seed=cfg.split_seed, extra_vocab=cfg.extra_vocab, aux_logits=cfg.aux_logits,
        )
    if cfg.task == "modaddsub":
        from ..tasks.modaddsub import ModAddSubTask

        return ModAddSubTask(p=cfg.p, train_frac=cfg.train_frac, seed=cfg.seed, split_seed=cfg.split_seed)
    if cfg.task == "table_distill":
        from ..tasks.table_distill import from_cfg

        return from_cfg(cfg)
    if cfg.task == "parity":
        from ..tasks.parity import ParityTask

        return ParityTask(
            n_bits=cfg.n_bits, train_frac=cfg.train_frac, seed=cfg.seed,
            split_seed=cfg.split_seed,
        )
    if cfg.task == "trit_parity":
        from ..tasks.trit_parity import TritParityTask

        return TritParityTask(
            n_trits=cfg.n_bits, train_frac=cfg.train_frac, seed=cfg.seed,
            split_seed=cfg.split_seed,
        )
    if cfg.task == "ind_head":
        from ..tasks.ind_head import IndHeadTask

        return IndHeadTask(seed=cfg.seed, zipf_alpha=cfg.ind_head_zipf_alpha)
    raise ValueError(f"_build_task_np: unknown task {cfg.task!r}")


def _ttsm_config_np(cfg, task):
    if cfg.k_schedule:
        raise ValueError(
            "ttsm_keyed_init_np_full: cfg.k_schedule is set -- out of scope "
            "(neither anchor uses it)"
        )
    construction_k = cfg.k_storage
    return SimpleNamespace(
        vocab_size=task.vocab_size,
        max_seq_len=task.seq_len,
        d_model=cfg.d_model,
        d_state=cfg.d_state,
        expand=cfg.expand,
        n_layers=cfg.n_layers,
        ternary_linear=cfg.ternary_linear,
        output_size=task.output_size,
        normalize_bc=cfg.normalize_bc,
        a_log_zipf_alpha=cfg.a_log_zipf_alpha,
        k_storage=construction_k,
        use_delta_sigma=(cfg.optimizer == "delta_sigma"),
        ds_ema_alpha=cfg.ds_ema_alpha,
        scale_clamp_min=cfg.scale_clamp_min,
        embed_dropout=cfg.embed_dropout,
        per_position_logits=getattr(task, "targets_per_position", False),
        seed=cfg.seed,
    )


def ttsm_keyed_init_np_full(cfg):
    if cfg.model_kind != "ttsm":
        raise ValueError(f"ttsm_keyed_init_np_full needs model_kind='ttsm', got {cfg.model_kind!r}")
    if cfg.rng_version < 1:
        raise ValueError(
            f"ttsm_keyed_init_np_full: cfg.rng_version={cfg.rng_version} -- "
            f"out of scope (this route targets the v1 keyed-init path only)"
        )

    task = _build_task_np(cfg)
    mcfg = _ttsm_config_np(cfg, task)
    ttsm_param_spec(mcfg)
    init = ttsm_keyed_init_np(mcfg)

    ds = cfg.optimizer == "delta_sigma"
    leg = TTSMLegConfig(
        vocab_size=task.vocab_size, output_size=task.output_size, seq_len=task.seq_len,
        d_model=cfg.d_model, d_state=cfg.d_state, expand=cfg.expand,
        n_layers=cfg.n_layers, normalize_bc=cfg.normalize_bc,
        ternary=bool(cfg.ternary_linear) and not ds,
        k_storage=(cfg.k_storage if (cfg.ternary_linear and not ds) else None), k_forward=1,
        ds=ds, ds_leak=(float(cfg.buffer_leak) if ds else 1.0),
        ds_dither=bool(ds and cfg.buffer_type == "k5_dither" and not cfg.dsm_stages),
        dither_seeds=(
            (int(cfg.seed),)
            if (ds and (any(bool(x.get("dither", True)) for x in cfg.dsm_stages) if cfg.dsm_stages else cfg.buffer_type == "k5_dither"))
            else ()
        ),
        ds_stages=(
            tuple((int(x.get("k", 5)), bool(x.get("dither", True)), float(x.get("buffer_leak", 1.0)), float(x.get("weight", 1.0))) for x in cfg.dsm_stages)
            if (ds and cfg.dsm_stages) else ()
        ),
        ds_compose=(cfg.dsm_compose if (ds and cfg.dsm_stages) else "additive"),
        ds_ema_alpha=(cfg.ds_ema_alpha if ds else None),
        ds_shadow_quantum=(cfg.ds_shadow_quantum if ds else None),
    )
    x_tr, y_tr = task.train_set_np()
    x_te, y_te = task.test_set_np()
    order = sorted(n for n in init if not (ds and (n.endswith(".ds_scale") or n.endswith(".shadow"))))
    return init, order, leg, x_tr, y_tr, x_te, y_te


def _trm_config_np(cfg, task):
    return SimpleNamespace(
        vocab_size=task.vocab_size,
        max_seq_len=task.seq_len,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_layers=cfg.n_layers,
        output_size=task.output_size,
        ternary_linear=cfg.ternary_linear,
        use_delta_sigma=(cfg.optimizer == "delta_sigma"),
        use_layernorm=cfg.use_layernorm,
        head_mode=cfg.head_mode,
        seed=cfg.seed,
        k_storage_overrides=cfg.k_storage_overrides,
    )


def mix_inits(a: dict, b: dict, alpha: float) -> dict:
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"init_mix must be in [0, 1], got {alpha!r}")
    if a.keys() != b.keys():
        raise ValueError("mix_inits: the two inits have different parameter names")
    if float(alpha) == 0.0:
        return a
    ca, cb = np.float32(np.sqrt(1.0 - float(alpha) ** 2)), np.float32(alpha)
    return {k: (ca * a[k] + cb * b[k]).astype(np.float32) for k in a}


def trm_keyed_init_np_full(cfg):
    if cfg.model_kind != "trm":
        raise ValueError(f"trm_keyed_init_np_full needs model_kind='trm', got {cfg.model_kind!r}")
    if cfg.rng_version < 1:
        raise ValueError(
            f"trm_keyed_init_np_full: cfg.rng_version={cfg.rng_version} -- "
            f"out of scope (this route targets the v1 keyed-init path only)"
        )

    task = _build_task_np(cfg)
    mcfg = _trm_config_np(cfg, task)
    trm_param_spec(mcfg)
    init = trm_keyed_init_np(mcfg)
    if float(cfg.init_mix) > 0.0:
        other_mcfg = SimpleNamespace(**{**vars(mcfg), "seed": int(cfg.init_mix_seed)})
        init = mix_inits(init, trm_keyed_init_np(other_mcfg), float(cfg.init_mix))

    ds = cfg.optimizer == "delta_sigma"
    leg = LegConfig(
        vocab_size=task.vocab_size, output_size=task.output_size, seq_len=task.seq_len,
        d_model=cfg.d_model, n_heads=cfg.n_heads, d_ff=cfg.d_ff, n_layers=cfg.n_layers,
        ternary=bool(cfg.ternary_linear) and not ds,
        k_storage=(cfg.k_storage if (cfg.ternary_linear and not ds) else None),
        k_forward=1, ds=ds, ds_leak=(float(cfg.buffer_leak) if ds else 1.0),
        loss_slice=getattr(task, "loss_slice", None),
        ternary_weights=ternary_weight_names(cfg.n_layers),
    )
    x_tr, y_tr = task.train_set_np()
    x_te, y_te = task.test_set_np()
    order = sorted(n for n in init if not (ds and n.endswith(".ds_scale")))
    return init, order, leg, x_tr, y_tr, x_te, y_te


def _wafer_ttsm_cell_config_np(seed: int, *, stages, compose, p: int = 67, d_model: int = 64,
                                 n_heads: int = 4, d_ff: int = 512, d_state: int = 16, expand: int = 2,
                                 n_layers: int = 2, train_frac: float = 0.3, lr: float = 1e-3,
                                 weight_decay: float = 1.0, steps: int = 5000, eval_every: int = 25,
                                 keyframe_interval: int = 50):
    from ..config import HatchConfig

    return HatchConfig(
        model_kind="ttsm", task="modadd", p=p, d_model=d_model, n_heads=n_heads, d_ff=d_ff,
        d_state=d_state, expand=expand, n_layers=n_layers, normalize_bc=True, train_frac=train_frac,
        ternary_linear=True, optimizer="delta_sigma", buffer_type="k5_dither", buffer_leak=1.0,
        lr=lr, beta1=0.9, beta2=0.98, weight_decay=weight_decay,
        dsm_stages=(None if stages is None else list(stages)), dsm_compose=compose,
        rng_version=1, steps=steps, eval_every=eval_every, keyframe_interval=keyframe_interval, seed=seed,
    )


def wafer_ttsm_setup_keyed_np(seeds, **cell):
    import dataclasses

    inits, X, Y, XT, YT, tasks, leg0, wds = [], [], [], [], [], [], None, []
    for s in seeds:
        cfg = _wafer_ttsm_cell_config_np(int(s), **cell)
        init, order, leg, x, y, xt, yt = ttsm_keyed_init_np_full(cfg)
        base = dataclasses.replace(leg, dither_seeds=())
        if leg0 is None:
            leg0 = base
        elif base != leg0:
            raise ValueError(f"seed {s}'s TTSMLegConfig differs from the first arm's; a wafer needs ONE cell")
        inits.append(init), X.append(x), Y.append(y), XT.append(xt), YT.append(yt)
        tasks.append(_build_task_np(cfg)), wds.append(float(np.float32(cfg.weight_decay)))
    leg = dataclasses.replace(leg0, dither_seeds=tuple(int(s) for s in seeds))
    return inits, wds, np.stack(X), np.stack(Y), np.stack(XT), np.stack(YT), leg, tasks
