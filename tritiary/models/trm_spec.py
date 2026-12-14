# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

ParamSpec = tuple[tuple[int, ...], str, str]


def trm_param_spec(cfg) -> dict[str, ParamSpec]:
    ds = bool(cfg.ternary_linear) and bool(cfg.use_delta_sigma)
    if cfg.use_delta_sigma and not cfg.ternary_linear:
        raise ValueError(
            "trm_param_spec: cfg.use_delta_sigma=True requires "
            "cfg.ternary_linear=True -- out of scope otherwise "
            "(use_delta_sigma is meaningless without the ternary route)"
        )
    if ds and getattr(cfg, "k_storage_overrides", None):
        raise ValueError(
            "trm_param_spec: cfg.k_storage_overrides must be unset under "
            "use_delta_sigma=True -- a role routed to KLinear instead of "
            "DeltaSigmaLinear is out of scope (PREREG_TRM_DELTA_SIGMA_NUMPY_"
            "INIT.md's own declared uncertainty)"
        )
    if cfg.use_layernorm:
        raise ValueError(
            "trm_param_spec: cfg.use_layernorm must be False -- LayerNorm "
            "construction is out of scope (its own future prereg)"
        )
    if cfg.head_mode != "partition":
        raise ValueError(
            f"trm_param_spec: cfg.head_mode must be 'partition', got "
            f"{cfg.head_mode!r} -- overcomplete/overlap are moot for this "
            f"prereg (hatch_tinygrad's own _TRM_MUST_BE_DEFAULT already "
            f"refuses them on the tinygrad backend)"
        )
    if cfg.d_model % cfg.n_heads != 0:
        raise ValueError(
            f"trm_param_spec: d_model ({cfg.d_model}) must be divisible by "
            f"n_heads ({cfg.n_heads}) -- partition mode's own requirement"
        )

    d_model = cfg.d_model
    head_dim = d_model // cfg.n_heads
    qkv_out = d_model
    w_o_in = cfg.n_heads * head_dim
    out_size = cfg.output_size if cfg.output_size is not None else cfg.vocab_size

    spec: dict[str, ParamSpec] = {}
    spec["token_embed.weight"] = ((cfg.vocab_size, d_model), "float32", "keyed")
    spec["pos_embed.weight"] = ((cfg.max_seq_len, d_model), "float32", "keyed")

    for i in range(cfg.n_layers):
        b = f"layers.{i}"
        spec[f"{b}.attn.W_Q.weight"] = ((qkv_out, d_model), "float32", "keyed")
        if ds:
            spec[f"{b}.attn.W_Q.ds_scale"] = ((qkv_out, 1), "float32", "scale_derived")
        spec[f"{b}.attn.W_K.weight"] = ((qkv_out, d_model), "float32", "keyed")
        if ds:
            spec[f"{b}.attn.W_K.ds_scale"] = ((qkv_out, 1), "float32", "scale_derived")
        spec[f"{b}.attn.W_V.weight"] = ((qkv_out, d_model), "float32", "keyed")
        if ds:
            spec[f"{b}.attn.W_V.ds_scale"] = ((qkv_out, 1), "float32", "scale_derived")
        spec[f"{b}.attn.W_O.weight"] = ((d_model, w_o_in), "float32", "keyed")
        if ds:
            spec[f"{b}.attn.W_O.ds_scale"] = ((d_model, 1), "float32", "scale_derived")
        spec[f"{b}.ffn.W_in.weight"] = ((cfg.d_ff, d_model), "float32", "keyed")
        spec[f"{b}.ffn.W_in.bias"] = ((cfg.d_ff,), "float32", "zero")
        if ds:
            spec[f"{b}.ffn.W_in.ds_scale"] = ((cfg.d_ff, 1), "float32", "scale_derived")
        spec[f"{b}.ffn.W_out.weight"] = ((d_model, cfg.d_ff), "float32", "keyed")
        spec[f"{b}.ffn.W_out.bias"] = ((d_model,), "float32", "zero")
        if ds:
            spec[f"{b}.ffn.W_out.ds_scale"] = ((d_model, 1), "float32", "scale_derived")

    spec["unembed.weight"] = ((out_size, d_model), "float32", "keyed")

    return spec
