# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import re

import numpy as np

_NATIVE_DITHER_DEFAULT = os.environ.get("TRITIARY_NATIVE_RNG", "1") != "0"


@dataclass
class TTSMLegConfig:
    vocab_size: int
    output_size: int
    seq_len: int = 3
    d_model: int = 64
    d_state: int = 16
    expand: int = 2
    n_layers: int = 1
    normalize_bc: bool = True
    ternary: bool = False
    k_storage: int | None = None
    k_forward: int = 1
    ds: bool = False
    ds_clip: int = 121
    ds_leak: float = 1.0
    ds_dither: bool = False
    dither_seeds: tuple = ()
    ds_stages: tuple = ()
    ds_compose: str = "additive"
    ds_ema_alpha: float | None = None
    ds_shadow_quantum: float | None = None

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def stage_cfgs(self) -> list:
        return [((3 ** int(k) - 1) // 2, bool(d), float(lk), float(w)) for (k, d, lk, w) in self.ds_stages]

    @property
    def ternary_weights(self) -> frozenset:
        return frozenset(f"blocks.{i}.{m}.weight" for i in range(self.n_layers) for m in ("in_proj", "out_proj", "ssm.B_proj", "ssm.C_proj"))


def _tg():
    from tinygrad import Tensor, dtypes
    return Tensor, dtypes


def check_pre_mask_loss_finite(per_row_loss: np.ndarray) -> None:
    arr = np.asarray(per_row_loss)
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(
            f"pre-mask per-row loss is not finite ({n_bad} of {arr.size} entries): 0 x non-finite = nan would poison the "
            f"masked loss and gradient. Pad rows must be finite real data.")


def loss_reduce_kernel_is_unsplit(kernel_name: str, output_size: int, n_rows: int) -> bool:
    base = re.sub(r"n\d+$", "", kernel_name)
    return base.startswith("r_") and base.endswith(f"_{output_size}_{output_size}_{n_rows}")


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_DEBUG2_LINE = re.compile(r"\*\*\* METAL\s+(\d+)\s+(\S.*?)\s+arg\s+(\d+)\s+mem\s+([\d.]+)\s+GB\s+tm\s+([\d.]+)(us|ms)/")


def _linear(x, w, b=None):
    y = x.matmul(w.transpose(-2, -1))
    if b is not None:
        y = y + b
    return y


def _l2_normalize(x):
    norm = (x * x).sum(axis=-1, keepdim=True).sqrt()
    return x / norm.maximum(1e-12)


class TinyTTSM:

    def __init__(self, cfg: TTSMLegConfig, init: dict[str, np.ndarray], *,
                 requires_grad: bool = False):
        if cfg.n_layers != 1:
            raise NotImplementedError(
                f"tinygrad TTSM leg is single-layer only (baseline grokker "
                f"shape); got n_layers={cfg.n_layers}. Generalize "
                f"'blocks.0.*' param addressing first."
            )
        Tensor, dtypes = _tg()
        self.cfg = cfg
        self.T = Tensor
        self.dtypes = dtypes
        self.p: dict[str, Any] = {}
        for name, arr in init.items():
            t = Tensor(arr.astype(np.float32), dtype=dtypes.float32)
            t.requires_grad = requires_grad
            self.p[name] = t

    def _onehot(self, ids: np.ndarray, num: int):
        flat = ids.reshape(-1)
        oh = np.zeros((flat.shape[0], num), dtype=np.float32)
        oh[np.arange(flat.shape[0]), flat] = 1.0
        return self.T(oh, dtype=self.dtypes.float32)

    def _layernorm(self, x, wname, bname):
        y = x.layernorm(axis=-1, eps=1e-5)
        return y * self.p[wname] + self.p[bname]

    def _ssm(self, x_in):
        cfg = self.cfg
        b, s, d_inner = x_in.shape
        d_state = cfg.d_state
        p = self.p

        A = -(p["blocks.0.ssm.A_log"]).exp()
        dt = _linear(x_in, p["blocks.0.ssm.dt_proj.weight"],
                     p["blocks.0.ssm.dt_proj.bias"]).softplus()
        B = _linear(x_in, p["blocks.0.ssm.B_proj.weight"])
        C = _linear(x_in, p["blocks.0.ssm.C_proj.weight"])
        if cfg.normalize_bc:
            B = _l2_normalize(B)
            C = _l2_normalize(C)

        h = self.T.zeros(b, d_inner, d_state, dtype=self.dtypes.float32)
        A_b = A.reshape(1, d_inner, d_state)
        ys = []
        for t in range(s):
            dt_t = dt[:, t, :].reshape(b, d_inner, 1)
            dA = (dt_t * A_b).exp()
            B_t = B[:, t, :].reshape(b, 1, d_state)
            x_t = x_in[:, t, :].reshape(b, d_inner, 1)
            dBx = dt_t * B_t * x_t
            h = dA * h + dBx
            C_t = C[:, t, :].reshape(b, 1, d_state)
            y_t = (h * C_t).sum(axis=-1)
            ys.append(y_t.reshape(b, 1, d_inner))
        y = ys[0].cat(*ys[1:], dim=1) if len(ys) > 1 else ys[0]
        y = y + p["blocks.0.ssm.D"].reshape(1, 1, d_inner) * x_in
        return y

    def _block(self, x):
        p = self.p
        normed = self._layernorm(x, "blocks.0.norm.weight", "blocks.0.norm.bias")
        xz = _linear(normed, p["blocks.0.in_proj.weight"])
        d_inner = self.cfg.d_inner
        x_in = xz[:, :, :d_inner]
        gate = xz[:, :, d_inner:]
        ssm_out = self._ssm(x_in) * gate.silu()
        out = _linear(ssm_out, p["blocks.0.out_proj.weight"])
        return x + out

    def forward(self, x_ids: np.ndarray):
        cfg = self.cfg
        b, s = x_ids.shape
        d = cfg.d_model
        tok = self._onehot(x_ids, cfg.vocab_size).matmul(self.p["token_embed.weight"])
        h = tok.reshape(b, s, d)
        for _ in range(cfg.n_layers):
            h = self._block(h)
        h = self._layernorm(h, "norm_f.weight", "norm_f.bias")
        last = h[:, -1, :]
        return last.matmul(self.p["unembed.weight"].transpose(-2, -1))

    def cross_entropy(self, logits, y_ids: np.ndarray):
        y_oh = self._onehot(y_ids, self.cfg.output_size)
        m = logits.max(axis=-1, keepdim=True)
        lse = (logits - m).exp().sum(axis=-1, keepdim=True).log() + m
        picked = (logits * y_oh).sum(axis=-1, keepdim=True)
        return (lse - picked).mean()

    def named_params(self) -> dict[str, np.ndarray]:
        return {name: t.numpy() for name, t in self.p.items()}


class TinyTTSMTrainer:

    def __init__(self, cfg: TTSMLegConfig, init: dict[str, np.ndarray], *,
                 lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=1.0,
                 param_order: list[str] | None = None):
        from tinygrad.nn.optim import AdamW
        self.model = TinyTTSM(cfg, init, requires_grad=True)
        self.cfg = cfg
        self.T = self.model.T
        self.order = param_order or sorted(self.model.p.keys())
        params = [self.model.p[n] for n in self.order]
        self.opt = AdamW(params, lr=lr, b1=b1, b2=b2, eps=eps,
                         weight_decay=weight_decay)

    def train_step(self, x_ids: np.ndarray, y_ids: np.ndarray) -> float:
        self.T.training = True
        logits = self.model.forward(x_ids)
        loss = self.model.cross_entropy(logits, y_ids)
        self.opt.zero_grad()
        loss.backward()
        loss_val = float(loss.numpy())
        self.opt.step()
        self.T.training = False
        return loss_val

    def eval_loss(self, x_ids, y_ids) -> float:
        self.T.training = False
        logits = self.model.forward(x_ids)
        return float(self.model.cross_entropy(logits, y_ids).numpy())

    def named_params(self) -> dict[str, np.ndarray]:
        return self.model.named_params()

    def moment_state(self) -> dict[str, dict[str, np.ndarray]]:
        m_list = [t.numpy() for t in self.opt.m]
        v_list = [t.numpy() for t in self.opt.v]
        return {name: {"m": m_list[i], "v": v_list[i]}
                for i, name in enumerate(self.order)}


def forward_loss(cfg: TTSMLegConfig, init: dict[str, np.ndarray],
                 x_ids: np.ndarray, y_ids: np.ndarray) -> tuple[float, np.ndarray]:
    model = TinyTTSM(cfg, init, requires_grad=False)
    logits = model.forward(x_ids)
    loss = model.cross_entropy(logits, y_ids)
    return float(loss.numpy()), logits.numpy()


def _quantise_k_batched(w, k: int):
    scale = w.abs().mean(axis=2, keepdim=True).maximum(1e-8)
    half = (3 ** k - 1) / 2
    return (w / scale * half).round().clip(-half, half) / half * scale


def _linear_batched(x, w, k_forward: int | None = None):
    N, out_f, in_f = w.shape
    if k_forward is not None:
        w = w + (_quantise_k_batched(w, k_forward) - w).detach()
    w_r = w.reshape(N, 1, out_f, in_f)
    return x.matmul(w_r.transpose(-2, -1))


def _l2_normalize_batched(x):
    return _l2_normalize(x)


class TinyTTSMBatched:

    def __init__(self, cfg: TTSMLegConfig, n_arms: int,
                 init, *, requires_grad: bool = False):
        Tensor, dtypes = _tg()
        per_arm_init = None
        if isinstance(init, (list, tuple)):
            if len(init) != n_arms:
                raise ValueError(f"per-arm init needs {n_arms} dicts, got {len(init)}")
            per_arm_init, init = list(init), dict(init[0])
        self.cfg = cfg
        self.N = n_arms
        self.T = Tensor
        self.dtypes = dtypes
        self._kf = cfg.k_forward if cfg.ternary else None
        if cfg.ds and cfg.ternary:
            raise ValueError("TTSMLegConfig.ds and .ternary are exclusive: a DeltaSigmaLinear weight is a trit, not a KLinear shadow")
        self.p: dict[str, Any] = {}
        self.const: dict[str, Any] = {}
        for name, arr in init.items():
            stacked = np.broadcast_to(arr.astype(np.float32), (n_arms,) + arr.shape).copy()
            if per_arm_init is not None:
                stacked = np.stack([np.asarray(per_arm_init[k][name], dtype=np.float32) for k in range(n_arms)]).copy()
            t = Tensor(stacked, dtype=dtypes.float32)
            if cfg.ds and name.endswith(".ds_scale"):
                self.const[name] = t.realize()
                continue
            if cfg.ds and cfg.ds_ema_alpha is not None and name.endswith(".shadow"):
                continue
            t.requires_grad = requires_grad
            self.p[name] = t

        self.shadow: dict[str, Any] = {}
        if cfg.ds and cfg.ds_ema_alpha is not None:
            for wname in cfg.ternary_weights:
                if wname in self.p:
                    self.shadow[wname] = Tensor(self.p[wname].numpy(), dtype=dtypes.float32)

    def _w(self, wname: str):
        w = self.p[wname]
        if self.cfg.ds and wname in self.cfg.ternary_weights:
            scale = self.const[wname.rsplit(".", 1)[0] + ".ds_scale"]
            if self.cfg.ds_ema_alpha is None:
                return w * scale
            w_read = self.shadow[wname]
            if self.cfg.ds_shadow_quantum is not None:
                q = self.cfg.ds_shadow_quantum
                w_read = (w_read / q).round() * q
            w_ste = w + (w_read - w).detach()
            return w_ste * scale
        return w

    def _onehot(self, ids: np.ndarray, num: int):
        flat = ids.reshape(-1)
        oh = np.zeros((flat.shape[0], num), dtype=np.float32)
        oh[np.arange(flat.shape[0]), flat] = 1.0
        return self.T(oh, dtype=self.dtypes.float32)

    def _layernorm(self, x, wname, bname):
        y = x.layernorm(axis=-1, eps=1e-5)
        w = self.p[wname].reshape(self.N, 1, 1, -1)
        b = self.p[bname].reshape(self.N, 1, 1, -1)
        return y * w + b

    def _ssm(self, x_in, i: int = 0):
        cfg = self.cfg
        N, b, s, d_inner = x_in.shape
        d_state = cfg.d_state
        p = self.p
        pre = f"blocks.{i}."

        A = -(p[pre + "ssm.A_log"]).exp()
        dt = _linear_batched(x_in, p[pre + "ssm.dt_proj.weight"])
        dt = dt + p[pre + "ssm.dt_proj.bias"].reshape(N, 1, 1, -1)
        dt = dt.softplus()
        B = _linear_batched(x_in, self._w(pre + "ssm.B_proj.weight"), self._kf)
        C = _linear_batched(x_in, self._w(pre + "ssm.C_proj.weight"), self._kf)
        if cfg.normalize_bc:
            B = _l2_normalize_batched(B)
            C = _l2_normalize_batched(C)

        h = self.T.zeros(N, b, d_inner, d_state, dtype=self.dtypes.float32)
        A_b = A.reshape(N, 1, d_inner, d_state)
        ys = []
        for t in range(s):
            dt_t = dt[:, :, t, :].reshape(N, b, d_inner, 1)
            dA = (dt_t * A_b).exp()
            B_t = B[:, :, t, :].reshape(N, b, 1, d_state)
            x_t = x_in[:, :, t, :].reshape(N, b, d_inner, 1)
            dBx = dt_t * B_t * x_t
            h = dA * h + dBx
            C_t = C[:, :, t, :].reshape(N, b, 1, d_state)
            y_t = (h * C_t).sum(axis=-1)
            ys.append(y_t.reshape(N, b, 1, d_inner))
        y = ys[0].cat(*ys[1:], dim=2) if len(ys) > 1 else ys[0]
        y = y + p[pre + "ssm.D"].reshape(N, 1, 1, d_inner) * x_in
        return y

    def _block(self, x, i: int = 0):
        pre = f"blocks.{i}."
        p = self.p
        N = self.N
        normed = self._layernorm(x, pre + "norm.weight", pre + "norm.bias")
        xz = _linear_batched(normed, self._w(pre + "in_proj.weight"), self._kf)
        d_inner = self.cfg.d_inner
        x_in = xz[:, :, :, :d_inner]
        gate = xz[:, :, :, d_inner:]
        ssm_out = self._ssm(x_in, i) * gate.silu()
        out = _linear_batched(ssm_out, self._w(pre + "out_proj.weight"), self._kf)
        return x + out

    def forward(self, x_ids: np.ndarray):
        cfg = self.cfg
        N = self.N
        if x_ids.ndim == 3:
            n_, b, s = x_ids.shape
            assert n_ == N, (n_, N)
            oh = self._onehot(x_ids, cfg.vocab_size).reshape(N, b * s, cfg.vocab_size)
            return self.forward_from_oh(oh, b, s)
        b, s = x_ids.shape
        oh = self._onehot(x_ids, cfg.vocab_size).reshape(1, b * s, cfg.vocab_size)
        oh = oh.expand(N, b * s, cfg.vocab_size)
        return self.forward_from_oh(oh, b, s)

    def forward_from_oh(self, oh, b: int, s: int):
        cfg = self.cfg
        d = cfg.d_model
        N = self.N
        tok = oh.matmul(self.p["token_embed.weight"])
        h = tok.reshape(N, b, s, d)
        for i in range(cfg.n_layers):
            h = self._block(h, i)
        h = self._layernorm(h, "norm_f.weight", "norm_f.bias")
        last = h[:, :, -1, :]
        uw = self.p["unembed.weight"].reshape(N, 1, -1, d)
        logits = last.reshape(N, b, 1, d).matmul(uw.transpose(-2, -1))
        return logits.reshape(N, b, -1)

    def cross_entropy_per_arm(self, logits, y_ids: np.ndarray):
        N = self.N
        y_oh = self._onehot(y_ids, self.cfg.output_size).reshape(1, -1, self.cfg.output_size)
        y_oh = y_oh.expand(N, y_ids.shape[0], self.cfg.output_size)
        return self.cross_entropy_per_arm_from_oh(logits, y_oh)

    def per_row_loss_from_oh(self, logits, y_oh):
        m = logits.max(axis=-1, keepdim=True)
        lse = (logits - m).exp().sum(axis=-1, keepdim=True).log() + m
        picked = (logits * y_oh).sum(axis=-1, keepdim=True)
        return lse - picked

    def cross_entropy_per_arm_from_oh(self, logits, y_oh):
        return self.per_row_loss_from_oh(logits, y_oh).mean(axis=(1, 2))

    def named_params(self) -> dict[str, np.ndarray]:
        return {name: t.numpy() for name, t in self.p.items()}

    def _snap_ternary(self):
        cfg = self.cfg
        if not cfg.ternary or cfg.k_storage is None:
            return
        half = (3 ** cfg.k_storage - 1) / 2
        for name in sorted(cfg.ternary_weights):
            w = self.p[name].detach()
            scale = w.abs().max(axis=2, keepdim=True).maximum(1e-8)
            self.p[name].assign(((w / scale * half).round().clip(-half, half) / half * scale).detach())


class TinyTTSMBatchedTrainer:

    def __init__(self, cfg: TTSMLegConfig, n_arms: int, init: dict[str, np.ndarray],
                 wds: list[float], *, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8,
                 param_order: list[str] | None = None, realize_mode: str = "per_step"):
        assert len(wds) == n_arms, f"wds must have one entry per arm: {len(wds)} != {n_arms}"
        assert realize_mode in ("per_step", "per_window")
        Tensor, dtypes = _tg()
        self.model = TinyTTSMBatched(cfg, n_arms, init, requires_grad=True)
        self.cfg = cfg
        self.N = n_arms
        self.T = Tensor
        self.dtypes = dtypes
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.realize_mode = realize_mode
        self.order = param_order or sorted(self.model.p.keys())
        self.wd = Tensor(np.array(wds, dtype=np.float32), dtype=dtypes.float32)
        self.m_state = {n: self.T.zeros_like(self.model.p[n]) for n in self.order}
        self.v_state = {n: self.T.zeros_like(self.model.p[n]) for n in self.order}
        self.step_count = 0

    def train_step(self, x_ids: np.ndarray, y_ids: np.ndarray):
        self.step_count += 1
        step = self.step_count
        logits = self.model.forward(x_ids)
        loss_per_arm = self.model.cross_entropy_per_arm(logits, y_ids)
        loss_total = loss_per_arm.sum()

        for t in self.model.p.values():
            t.grad = None
        loss_total.backward()

        p = self.model.p
        N = self.N
        wd_r_cache: dict[int, Any] = {}
        for n in self.order:
            g = p[n].grad
            self.m_state[n] = self.b1 * self.m_state[n] + (1 - self.b1) * g
            self.v_state[n] = self.b2 * self.v_state[n] + (1 - self.b2) * g * g
            m_hat = self.m_state[n] / (1 - self.b1 ** step)
            v_hat = self.v_state[n] / (1 - self.b2 ** step)
            ndim = len(p[n].shape)
            if ndim not in wd_r_cache:
                wd_r_cache[ndim] = self.wd.reshape(N, *([1] * (ndim - 1)))
            wd_r = wd_r_cache[ndim]
            update = m_hat / (v_hat.sqrt() + self.eps) + wd_r * p[n]
            new_p = p[n] - self.lr * update
            new_p.requires_grad = True
            p[n] = new_p

        if self.realize_mode == "per_step":
            to_realize = list(p.values()) + list(self.m_state.values()) + list(self.v_state.values())
            self.T.realize(*to_realize)
            return loss_per_arm.numpy()
        else:
            return loss_per_arm

    def realize_all(self):
        to_realize = (list(self.model.p.values())
                      + list(self.m_state.values()) + list(self.v_state.values()))
        self.T.realize(*to_realize)

    def named_params(self) -> dict[str, np.ndarray]:
        return {n: t.numpy() for n, t in self.model.p.items()}

    def moment_state(self) -> dict[str, dict[str, np.ndarray]]:
        return {n: {"m": self.m_state[n].numpy(), "v": self.v_state[n].numpy()}
                for n in self.order}

    def arm_params(self, arm_idx: int) -> dict[str, np.ndarray]:
        full = self.named_params()
        return {n: full[n][arm_idx] for n in self.order}

    def arm_moments(self, arm_idx: int) -> dict[str, dict[str, np.ndarray]]:
        full = self.moment_state()
        return {n: {"m": full[n]["m"][arm_idx], "v": full[n]["v"][arm_idx]} for n in self.order}


class TinyTTSMBatchedTrainerJIT:

    def __init__(self, cfg: TTSMLegConfig, n_arms: int, init: dict[str, np.ndarray],
                 wds: list[float], x_ids: np.ndarray, y_ids: np.ndarray, *,
                 lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, param_order: list[str] | None = None,
                 pad_to: int | None = None, pad_source_rows: np.ndarray | None = None,
                 allow_unsplit_reduce: bool = False):
        assert len(wds) == n_arms, f"wds must have one entry per arm: {len(wds)} != {n_arms}"
        from tinygrad.engine.jit import TinyJit
        Tensor, dtypes = _tg()
        self._per_arm_data = (x_ids.ndim == 3)
        ra = 1 if self._per_arm_data else 0
        self.n_real = int(x_ids.shape[ra])
        self.pad_to = pad_to
        if pad_to is not None:
            if pad_to <= self.n_real:
                raise ValueError(f"pad_to ({pad_to}) must exceed the real row count ({self.n_real})")
            n_pad = pad_to - self.n_real
            src = np.zeros(n_pad, dtype=np.int64) if pad_source_rows is None else np.asarray(pad_source_rows, dtype=np.int64)
            if src.shape != (n_pad,) or (src < 0).any() or (src >= self.n_real).any():
                raise ValueError(f"pad_source_rows must be {n_pad} indices into the {self.n_real} real rows")
            x_ids = np.concatenate([x_ids, np.take(x_ids, src, axis=ra)], axis=ra)
            y_ids = np.concatenate([y_ids, np.take(y_ids, src, axis=ra)], axis=ra)
        self.n_padded = int(x_ids.shape[ra])
        self._loss_denominator = float(self.n_real)
        self.allow_unsplit_reduce = bool(allow_unsplit_reduce)
        self._split_checked = False
        self.split_check: str | None = None
        self.model = TinyTTSMBatched(cfg, n_arms, init, requires_grad=True)
        self.cfg = cfg
        self.N = n_arms
        self.T = Tensor
        self.dtypes = dtypes
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.order = param_order or sorted(self.model.p.keys())
        self.wd = Tensor(np.array(wds, dtype=np.float32), dtype=dtypes.float32).realize()

        if self._per_arm_data:
            assert x_ids.shape[0] == n_arms and y_ids.shape[0] == n_arms, (x_ids.shape, y_ids.shape, n_arms)
            b, s = x_ids.shape[1], x_ids.shape[2]
            self.b, self.s = b, s
            x_oh_np = np.zeros((n_arms, b * s, cfg.vocab_size), dtype=np.float32)
            x_oh_np[np.arange(n_arms)[:, None], np.arange(b * s)[None, :], x_ids.reshape(n_arms, -1)] = 1.0
            self.x_oh = Tensor(x_oh_np, dtype=dtypes.float32).realize()
            y_oh_np = np.zeros((n_arms, b, cfg.output_size), dtype=np.float32)
            y_oh_np[np.arange(n_arms)[:, None], np.arange(b)[None, :], y_ids.reshape(n_arms, -1)] = 1.0
            self.y_oh = Tensor(y_oh_np, dtype=dtypes.float32).realize()
        else:
            b, s = x_ids.shape
            self.b, self.s = b, s
            x_oh_np = np.zeros((b * s, cfg.vocab_size), dtype=np.float32)
            x_oh_np[np.arange(b * s), x_ids.reshape(-1)] = 1.0
            self.x_oh = Tensor(x_oh_np, dtype=dtypes.float32).reshape(1, b * s, cfg.vocab_size)
            self.x_oh = self.x_oh.expand(n_arms, b * s, cfg.vocab_size).realize()

            y_oh_np = np.zeros((b, cfg.output_size), dtype=np.float32)
            y_oh_np[np.arange(b), y_ids.reshape(-1)] = 1.0
            self.y_oh = Tensor(y_oh_np, dtype=dtypes.float32).reshape(1, b, cfg.output_size)
            self.y_oh = self.y_oh.expand(n_arms, b, cfg.output_size).realize()

        self._mask = None
        if pad_to is not None:
            mask_np = np.concatenate([np.ones(self.n_real), np.zeros(self.n_padded - self.n_real)]).astype(np.float32)
            self._mask = Tensor(mask_np, dtype=dtypes.float32).reshape(1, b, 1).realize()
            from tinygrad.helpers import Context
            with Context(BEAM=0):
                logits0 = self.model.forward_from_oh(self.x_oh, b, s)
                per_row0 = self.model.per_row_loss_from_oh(logits0, self.y_oh).numpy()
            check_pre_mask_loss_finite(per_row0)

        self.m_state = {n: self.T.zeros_like(self.model.p[n]).contiguous().realize() for n in self.order}
        self.v_state = {n: self.T.zeros_like(self.model.p[n]).contiguous().realize() for n in self.order}
        for n in self.order:
            self.model.p[n] = self.model.p[n].contiguous().realize()
            self.model.p[n].requires_grad = True
        self.step_count_t = Tensor([0], dtype=dtypes.float32).realize()

        wd_r_cache: dict[int, Any] = {}
        for n in self.order:
            ndim = len(self.model.p[n].shape)
            if ndim not in wd_r_cache:
                wd_r_cache[ndim] = self.wd.reshape(n_arms, *([1] * (ndim - 1))).realize()
        self._wd_r_cache = wd_r_cache

        self._ds_names, self._trits, self._scale, self._buf_scale16, self._q, self._wd_factor = [], {}, {}, {}, {}, {}
        self._bc, self._t = None, 0
        self._staged = False
        if cfg.ds:
            self._ds_names = [n for n in self.order if n in cfg.ternary_weights]
            self._staged = bool(cfg.ds_stages)
            if self._staged:
                self._trits = {}
                if cfg.ds_compose not in ("additive", "ncf"):
                    raise ValueError(f"ds_compose={cfg.ds_compose!r} not in ('additive', 'ncf')")
            else:
                self._trits = {n: Tensor.zeros(*self.model.p[n].shape, dtype=dtypes.int8).contiguous().realize() for n in self._ds_names}
            self._scale = {n: self.model.const[n.rsplit(".", 1)[0] + ".ds_scale"] for n in self._ds_names}
            self._buf_scale16 = {n: (2.0 * self._scale[n] / 1.0).cast(dtypes.float16).realize() for n in self._ds_names}
            self._q = {n: (self._buf_scale16[n].cast(dtypes.float32) / float(cfg.ds_clip)).realize() for n in self._ds_names}
            self._bc = Tensor.zeros(2).contiguous().realize()
            self._u = {n: Tensor.zeros(*self.model.p[n].shape, dtype=dtypes.float32).contiguous().realize() for n in self._ds_names} if (cfg.ds_dither and not self._staged) else {}
            any_dither = cfg.ds_dither if not self._staged else any(c[1] for c in cfg.stage_cfgs)
            if any_dither and len(cfg.dither_seeds) != n_arms:
                raise ValueError(f"ds_dither needs one KeyedRNG master seed per arm: got {len(cfg.dither_seeds)} for {n_arms} arms")
            self._st_trits, self._st_q, self._st_hist, self._st_u = {}, {}, {}, {}
            if self._staged:
                for n in self._ds_names:
                    shp = tuple(self.model.p[n].shape)
                    self._st_trits[n] = [Tensor.zeros(*shp, dtype=(dtypes.int8 if c[0] <= 127 else dtypes.int16)).contiguous().realize() for c in cfg.stage_cfgs]
                    self._st_q[n] = [(self._buf_scale16[n].cast(dtypes.float32) / float(c[0])).realize() for c in cfg.stage_cfgs]
                    self._st_u[n] = [Tensor.zeros(*shp, dtype=dtypes.float32).contiguous().realize() if c[1] else None for c in cfg.stage_cfgs]
                    if cfg.ds_compose == "ncf":
                        self._st_hist[n] = [None] + [Tensor.zeros(shp[0], i, *shp[1:], dtype=dtypes.float32).contiguous().realize() for i in range(1, len(cfg.ds_stages))]
            wdt = Tensor(np.asarray(wds, dtype=np.float32))
            self._wd_factor = {n: (1.0 - lr * wdt).reshape(n_arms, *([1] * (len(self.model.p[n].shape) - 1))).realize() for n in self.order if n not in self._ds_names}

        def _raw_step():
            if cfg.ds:
                return self._raw_step_ds()
            self.step_count_t.assign(self.step_count_t + 1)
            p = self.model.p
            logits = self.model.forward_from_oh(self.x_oh, b, s)
            loss_per_arm = self._loss_per_arm(logits)
            loss_total = loss_per_arm.sum()

            for t in p.values():
                t.grad = None
            loss_total.backward()

            grads = {n: p[n].grad for n in self.order}
            self.T.realize(*grads.values())

            for n in self.order:
                g = grads[n]
                new_m = self.b1 * self.m_state[n] + (1 - self.b1) * g
                new_v = self.b2 * self.v_state[n] + (1 - self.b2) * g * g
                self.m_state[n].assign(new_m)
                self.v_state[n].assign(new_v)
                m_hat = self.m_state[n] / (1 - self.b1 ** self.step_count_t)
                v_hat = self.v_state[n] / (1 - self.b2 ** self.step_count_t)
                wd_r = self._wd_r_cache[len(p[n].shape)]
                update = m_hat / (v_hat.sqrt() + self.eps) + wd_r * p[n]
                p[n].assign(p[n] - self.lr * update)

            out = [loss_per_arm] + [p[n] for n in self.order] + \
                  [self.m_state[n] for n in self.order] + [self.v_state[n] for n in self.order]
            return tuple(t.realize() for t in out)

        self._jit_step = TinyJit(_raw_step)

    def _set_bc(self) -> None:
        self._t += 1
        self._bc.assign(self.T(np.array([1.0 - self.b1 ** self._t, 1.0 - self.b2 ** self._t], dtype=np.float32))).realize()

    dither_step_shift = 0

    def dither_keys(self) -> list[str]:
        return [f"dither/{n}" for n in self._ds_names]

    def _draw_dither(self, n: str, step: int, stage_idx: int = 0) -> np.ndarray:
        from ..rng import KeyedRNG
        shp = tuple(self.model.p[n].shape[1:])
        if _NATIVE_DITHER_DEFAULT:
            from .. import native_guard, rng_native
            with native_guard.armed():
                return np.stack([rng_native.rand_f32(KeyedRNG(int(sd)).subkey(f"dither/{n}", int(step), int(stage_idx)), shp) for sd in self.cfg.dither_seeds])
        import torch
        return np.stack([torch.rand(shp, generator=KeyedRNG(int(sd)).torch_gen(f"dither/{n}", int(step), int(stage_idx)), dtype=torch.float32).numpy() for sd in self.cfg.dither_seeds])

    def _set_u(self) -> None:
        step = self._t - 1 + self.dither_step_shift
        for n in self._ds_names:
            if self._staged:
                for i, u in enumerate(self._st_u[n]):
                    if u is not None:
                        u.assign(self.T(self._draw_dither(n, step, i))).realize()
            else:
                self._u[n].assign(self.T(self._draw_dither(n, step))).realize()

    def _raw_step_ds(self):
        from .tinygrad_leg import ds_update
        from .tinygrad_wafer import adamw_update_arms
        b, s = self.b, self.s
        p, cfg = self.model.p, self.cfg
        logits = self.model.forward_from_oh(self.x_oh, b, s)
        loss_per_arm = self._loss_per_arm(logits)
        for t in p.values():
            t.grad = None
        loss_per_arm.sum().backward()
        loss_per_arm = loss_per_arm.realize()
        grads = {n: p[n].grad for n in self.order}
        self.T.realize(*grads.values())
        written, hist_tmp = [], []
        for n in self.order:
            if self._staged and n in self._st_trits:
                from .tinygrad_leg import ds_update_stages
                new_p, new_m, new_v, new_ts, new_hs = ds_update_stages(p[n], grads[n], self.m_state[n], self.v_state[n], self._st_trits[n], self._st_q[n], self._scale[n], self._bc,
                                                                     self.lr, self.b1, self.b2, self.eps, cfg.stage_cfgs, cfg.ds_compose, self._st_hist.get(n), self._st_u[n], hist_axis=1)
                for i, nt in enumerate(new_ts):
                    written.append(self._st_trits[n][i].assign(nt))
                    if cfg.ds_compose == "ncf" and i > 0:
                        hist_tmp.append((self._st_hist[n][i], new_hs[i].contiguous()))
            elif n in self._trits:
                if cfg.ds_ema_alpha is not None and n in self.model.shadow:
                    new_p, new_m, new_v, new_t, new_shadow = ds_update(p[n], grads[n], self.m_state[n], self.v_state[n], self._trits[n], self._scale[n], self._q[n], self._bc,
                                                          self.lr, self.b1, self.b2, self.eps, clip=cfg.ds_clip, leak=cfg.ds_leak, u=(self._u[n] if cfg.ds_dither else None),
                                                          shadow=self.model.shadow[n], ema_alpha=cfg.ds_ema_alpha)
                    written.append(self.model.shadow[n].assign(new_shadow))
                else:
                    new_p, new_m, new_v, new_t = ds_update(p[n], grads[n], self.m_state[n], self.v_state[n], self._trits[n], self._scale[n], self._q[n], self._bc,
                                                          self.lr, self.b1, self.b2, self.eps, clip=cfg.ds_clip, leak=cfg.ds_leak, u=(self._u[n] if cfg.ds_dither else None))
                written.append(self._trits[n].assign(new_t))
            else:
                new_p, new_m, new_v = adamw_update_arms(p[n], grads[n], self.m_state[n], self.v_state[n], self._bc, self.lr, self._wd_factor[n], self.b1, self.b2, self.eps)
            written += [self.m_state[n].assign(new_m), self.v_state[n].assign(new_v), p[n].assign(new_p)]
        if hist_tmp:
            self.T.realize(*[t for _, t in hist_tmp])
            written += [h.assign(t) for h, t in hist_tmp]
        self.T.realize(*written)
        out = [loss_per_arm] + [p[n] for n in self.order] + [self.m_state[n] for n in self.order] + [self.v_state[n] for n in self.order]
        return tuple(t.realize() for t in out)

    def _loss_per_arm(self, logits):
        if self._mask is None:
            return self.model.cross_entropy_per_arm_from_oh(logits, self.y_oh)
        per_row = self.model.per_row_loss_from_oh(logits, self.y_oh)
        return (per_row * self._mask).sum(axis=(1, 2)) / self._loss_denominator

    def captured_kernel_names(self) -> list[str]:
        cap = self._jit_step.captured
        if cap is None:
            return []
        from tinygrad.uop.ops import Ops
        names = []
        for u in cap.linear.toposort():
            if u.op is Ops.PROGRAM:
                nm = getattr(u.arg, "name", None)
                if nm:
                    names.append(_ANSI.sub("", nm))
        return names

    def _check_loss_reduce_split(self) -> None:
        import warnings
        V = self.model.cfg.output_size
        names = self.captured_kernel_names()
        matches = [n for n in names if f"_{V}_{V}_" in n]
        if not matches:
            self.split_check = "UNVERIFIED"
            warnings.warn("split check could not verify the schedule: no per-arm loss-reduce kernel found in the captured graph "
                          "(different tinygrad or backend?)", RuntimeWarning, stacklevel=3)
            return
        stuck = [n for n in matches if loss_reduce_kernel_is_unsplit(n, V, self.n_padded)]
        self.split_check = ("unsplit_allowed" if self.allow_unsplit_reduce else "UNSPLIT_RAISED") if stuck else "passed"
        if stuck and not self.allow_unsplit_reduce:
            raise RuntimeError(
                f"per-arm loss reduce is on the UNSPLIT schedule {stuck[0]} at {self.n_padded} rows x {self.model.N} arms: no listed amount "
                f"divided the row axis, so BEAM left it on one ~13 ms schedule. Pad to a row count with listed divisors (pad_to=..., e.g. 1400 for "
                f"1346 real rows) or, if an unsplit run is deliberate (a reference or a control), pass allow_unsplit_reduce=True.")

    def loss_reduce_kernels(self) -> list[dict]:
        import contextlib
        import io
        from tinygrad.helpers import Context
        while self._jit_step.cnt < 2:
            self.train_step()
        buf = io.StringIO()
        with Context(DEBUG=2), contextlib.redirect_stdout(buf):
            self.train_step()
        V = self.model.cfg.output_size
        rows = []
        for line in buf.getvalue().splitlines():
            m = _DEBUG2_LINE.search(_ANSI.sub("", line))
            if m and f"_{V}_{V}_" in m.group(2):
                rows.append({"name": m.group(2).strip(), "us": float(m.group(5)) * (1000.0 if m.group(6) == "ms" else 1.0)})
        return rows

    def assert_split_loss_reduce(self) -> dict:
        rows = self.loss_reduce_kernels()
        if not rows:
            raise RuntimeError("no per-arm loss-reduce kernel found in the DEBUG=2 replay (per-kernel DEBUG lines need JIT=2; "
                               "the default-on check and captured_kernel_names() work under any JIT); cannot verify the schedule")
        big = max(rows, key=lambda r: r["us"])
        if loss_reduce_kernel_is_unsplit(big["name"], self.model.cfg.output_size, self.n_padded):
            raise RuntimeError(
                f"loss reduce is on the UNSPLIT schedule {big['name']} ({big['us'] / 1000:.2f} ms) at {self.n_padded} rows x "
                f"{self.model.N} arms: no listed amount divided the row axis (or the arm count flipped the split). This is the slow ~13 ms form.")
        return big

    def train_step(self) -> np.ndarray:
        if self.cfg.ds:
            self._set_bc()
            if (self.cfg.ds_dither and not self._staged) or (self._staged and any(c[1] for c in self.cfg.stage_cfgs)):
                self._set_u()
        out = self._jit_step()
        if not self._split_checked and self._jit_step.captured is not None:
            self._split_checked = True
            self._check_loss_reduce_split()
        loss = out[0].numpy()
        self._snap()
        return loss

    def _snap(self) -> None:
        cfg = self.cfg
        if not (cfg.ternary and cfg.k_storage is not None):
            return
        self.model._snap_ternary()
        self.T.realize(*[self.model.p[n] for n in sorted(cfg.ternary_weights)])

    def capture_status(self) -> dict:
        j = self._jit_step
        return {"cnt": j.cnt, "captured": j.captured is not None,
                "is_replaying": j.cnt >= 2 and j.captured is not None}

    def named_params(self) -> dict[str, np.ndarray]:
        return {n: t.numpy() for n, t in self.model.p.items()}

    def moment_state(self) -> dict[str, dict[str, np.ndarray]]:
        return {n: {"m": self.m_state[n].numpy(), "v": self.v_state[n].numpy()}
                for n in self.order}

    def arm_params(self, arm_idx: int) -> dict[str, np.ndarray]:
        full = self.named_params()
        return {n: full[n][arm_idx] for n in self.order}

    def arm_moments(self, arm_idx: int) -> dict[str, dict[str, np.ndarray]]:
        full = self.moment_state()
        return {n: {"m": full[n]["m"][arm_idx], "v": full[n]["v"][arm_idx]} for n in self.order}

    def eval_logits(self, x_ids: np.ndarray) -> np.ndarray:
        from tinygrad.helpers import Context
        with Context(BEAM=0):
            return self.model.forward(x_ids).numpy()

    def optimizer_spec(self) -> dict:
        if self.cfg.ds and self._staged:
            return {"family": "delta_sigma", "dsm_stages": [{"k": int(k), "dither": bool(d), "buffer_leak": float(lk), "weight": float(w)} for (k, d, lk, w) in self.cfg.ds_stages],
                    "dsm_compose": self.cfg.ds_compose, "half": 1.0, "use_adam_shaper": True, "shaper_kind": "adam", "lr": float(self.lr), "b1": float(self.b1), "b2": float(self.b2), "eps": float(self.eps),
                    "weight_decay_non_ds_per_arm": [float(x) for x in self.wd.numpy()], "weight_decay_ds": None, "grad_clip": None, "loss_scale": None,
                    "loss_divisor": float(self._loss_denominator), "n_arms": int(self.N)}
        if self.cfg.ds:
            return {"family": "delta_sigma", "buffer_type": "k5_dither" if self.cfg.ds_dither else "k5_nodither", "clip": int(self.cfg.ds_clip), "half": 1.0, "buffer_leak": float(self.cfg.ds_leak), "use_adam_shaper": True,
                    "shaper_kind": "adam", "lr": float(self.lr), "b1": float(self.b1), "b2": float(self.b2), "eps": float(self.eps),
                    "weight_decay_non_ds_per_arm": [float(x) for x in self.wd.numpy()], "weight_decay_ds": None, "grad_clip": None, "loss_scale": None,
                    "loss_divisor": float(self._loss_denominator), "n_arms": int(self.N)}
        return {"family": "adamw", "lr": float(self.lr), "b1": float(self.b1), "b2": float(self.b2), "eps": float(self.eps),
                "weight_decay_per_arm": [float(x) for x in self.wd.numpy()], "grad_clip": None, "loss_scale": None,
                "loss_divisor": float(self._loss_denominator), "n_arms": int(self.N)}

    def bias_correction_state(self) -> dict[str, float]:
        t = self._t if self.cfg.ds else int(round(float(np.asarray(self.step_count_t.numpy()).ravel()[0])))
        return {"b1_t": float(self.b1 ** t), "b2_t": float(self.b2 ** t)}

    def specimen_source(self, arm_idx: int) -> dict:
        if not 0 <= arm_idx < self.N:
            raise IndexError(f"arm_idx {arm_idx} outside 0..{self.N - 1}")
        w, mom = self.arm_params(arm_idx), self.arm_moments(arm_idx)
        bc = self.bias_correction_state()
        if self.cfg.ds:
            step = np.asarray(float(self._t), dtype=np.float32); params = {}
            for n in self.order:
                slots = {"exp_avg": mom[n]["m"], "exp_avg_sq": mom[n]["v"], "step": step}
                if self._staged and n in self._st_trits:
                    slots.update(scale=self._scale[n].numpy()[arm_idx])
                    for i in range(len(self.cfg.ds_stages)):
                        slots[f"stage_{i}_buffer_scale"] = self._buf_scale16[n].numpy()[arm_idx]
                        slots[f"stage_{i}_buffer_trits"] = self._st_trits[n][i].numpy()[arm_idx]
                        if self.cfg.ds_compose == "ncf" and i > 0:
                            slots[f"stage_{i}_nhist"] = self._st_hist[n][i].numpy()[arm_idx]
                elif n in self._trits:
                    slots.update(scale=self._scale[n].numpy()[arm_idx], half=np.asarray(1.0, dtype=np.float32), buffer_scale=self._buf_scale16[n].numpy()[arm_idx],
                                 buffer_trits=self._trits[n].numpy()[arm_idx])
                params[n] = {"weight": w[n], "track": "continuous", "opt_slots": slots}
            return {"params": params, "family": "delta_sigma", "hyper": {**bc, "lr": float(self.lr)}}
        params = {n: {"weight": w[n], "track": "continuous",
                      "opt_slots": {"moment1": mom[n]["m"], "moment2": mom[n]["v"]}} for n in self.order}
        return {"params": params, "family": "adamw", "hyper": {**bc, "lr": float(self.lr)}}

    def arm_view(self, arm_idx: int) -> "TTSMArmView":
        return TTSMArmView(self, arm_idx)

    def restore_adamw_moments(self, optimizer_state: dict[str, dict], resolved_step: int) -> None:
        if self.cfg.ds:
            raise ValueError(
                "restore_adamw_moments is the plain-AdamW path only; a delta_sigma "
                "TTSM trainer hand-rolls its own optimizer state and needs its own "
                "restore design (not built yet)"
            )
        if self.N != 1:
            raise ValueError(f"restore_adamw_moments is the one-arm-branch path only; got N={self.N}")
        for n in self.order:
            slots = optimizer_state.get(n)
            if not slots:
                continue
            self.m_state[n].assign(np.asarray(slots["moment1"], dtype=np.float32)[None, ...]).realize()
            self.v_state[n].assign(np.asarray(slots["moment2"], dtype=np.float32)[None, ...]).realize()
        n_steps = int(resolved_step) + 1
        self.step_count_t.assign(self.T([float(n_steps)], dtype=self.dtypes.float32)).realize()

    def restore_delta_sigma_state(self, optimizer_state: dict[str, dict], resolved_step: int) -> None:
        if not self.cfg.ds:
            raise ValueError(
                "restore_delta_sigma_state is the delta_sigma path only; a plain-AdamW "
                "TTSM trainer has no _trits/_scale to restore -- use restore_adamw_moments"
            )
        if self.N != 1:
            raise ValueError(f"restore_delta_sigma_state is the one-arm-branch path only; got N={self.N}")
        for n in self.order:
            slots = optimizer_state.get(n)
            if not slots:
                continue
            self.m_state[n].assign(np.asarray(slots["exp_avg"], dtype=np.float32)[None, ...]).realize()
            self.v_state[n].assign(np.asarray(slots["exp_avg_sq"], dtype=np.float32)[None, ...]).realize()
            if self._staged and n in self._st_trits:
                np_dtype = self._st_trits[n][0].numpy().dtype
                for i in range(len(self.cfg.ds_stages)):
                    self._st_trits[n][i].assign(
                        np.asarray(slots[f"stage_{i}_buffer_trits"]).astype(np_dtype)[None, ...]
                    ).realize()
                    hist_key = f"stage_{i}_nhist"
                    if hist_key in slots:
                        self._st_hist[n][i].assign(
                            np.asarray(slots[hist_key], dtype=np.float32)[None, ...]
                        ).realize()
            elif n in self._trits:
                self._trits[n].assign(
                    np.asarray(slots["buffer_trits"]).astype(np.int8)[None, ...]
                ).realize()
        self._t = int(resolved_step) + 1


class TTSMArmView:

    class _P:
        def __init__(self, shape): self.shape = shape

    def __init__(self, trainer: "TinyTTSMBatchedTrainerJIT", arm_idx: int):
        self._t, self.arm_idx = trainer, arm_idx
        import dataclasses, types
        self.cfg = types.SimpleNamespace(**dataclasses.asdict(trainer.cfg), ternary_weights=trainer.cfg.ternary_weights if (trainer.cfg.ternary or trainer.cfg.ds) else frozenset())
        self.order = trainer.order
        self.model = type("M", (), {})()
        self.model.p = {n: self._P(tuple(trainer.model.p[n].shape[1:])) for n in trainer.order}

    def specimen_source(self) -> dict:
        return self._t.specimen_source(self.arm_idx)
