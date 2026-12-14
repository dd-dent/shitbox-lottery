# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

ParamSpec = tuple[tuple[int, ...], str, str]


def ttsm_param_spec(cfg) -> dict[str, ParamSpec]:
    ds = bool(cfg.ternary_linear) and bool(cfg.use_delta_sigma)
    if cfg.use_delta_sigma and not cfg.ternary_linear:
        raise ValueError(
            "ttsm_param_spec: cfg.use_delta_sigma=True requires "
            "cfg.ternary_linear=True -- _linear() never builds a "
            "DeltaSigmaLinear otherwise"
        )
    d_model = cfg.d_model
    d_inner = cfg.expand * d_model
    d_state = cfg.d_state
    out_size = cfg.output_size if cfg.output_size is not None else cfg.vocab_size

    spec: dict[str, ParamSpec] = {}
    spec["token_embed.weight"] = ((cfg.vocab_size, d_model), "float32", "keyed")

    def _ds_linear(prefix: str, out_f: int, in_f: int) -> None:
        spec[f"{prefix}.weight"] = ((out_f, in_f), "float32", "keyed")
        if not ds:
            return
        spec[f"{prefix}.ds_scale"] = ((out_f, 1), "float32", "scale_derived")
        if cfg.ds_ema_alpha is not None:
            spec[f"{prefix}.shadow"] = ((out_f, in_f), "float32", "shadow_of_weight")

    for i in range(cfg.n_layers):
        b = f"blocks.{i}"
        spec[f"{b}.norm.weight"] = ((d_model,), "float32", "deterministic")
        spec[f"{b}.norm.bias"] = ((d_model,), "float32", "deterministic")
        _ds_linear(f"{b}.in_proj", d_inner * 2, d_model)
        spec[f"{b}.ssm.A_log"] = ((d_inner, d_state), "float32", "deterministic")
        spec[f"{b}.ssm.D"] = ((d_inner,), "float32", "deterministic")
        spec[f"{b}.ssm.dt_proj.weight"] = ((d_inner, d_inner), "float32", "keyed")
        spec[f"{b}.ssm.dt_proj.bias"] = ((d_inner,), "float32", "zero")
        _ds_linear(f"{b}.ssm.B_proj", d_state, d_inner)
        _ds_linear(f"{b}.ssm.C_proj", d_state, d_inner)
        _ds_linear(f"{b}.out_proj", d_model, d_inner)

    spec["norm_f.weight"] = ((d_model,), "float32", "deterministic")
    spec["norm_f.bias"] = ((d_model,), "float32", "deterministic")
    spec["unembed.weight"] = ((out_size, d_model), "float32", "keyed")

    return spec
