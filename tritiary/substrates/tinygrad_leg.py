# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SQRT2 = math.sqrt(2.0)

_TERNARY_WEIGHTS = frozenset({
    "layers.0.attn.W_Q.weight", "layers.0.attn.W_K.weight",
    "layers.0.attn.W_V.weight", "layers.0.attn.W_O.weight",
    "layers.0.ffn.W_in.weight", "layers.0.ffn.W_out.weight",
})

_TERNARY_SUFFIXES = (
    "attn.W_Q.weight", "attn.W_K.weight", "attn.W_V.weight", "attn.W_O.weight",
    "ffn.W_in.weight", "ffn.W_out.weight",
)


def ternary_weight_names(n_layers: int) -> frozenset:
    return frozenset(f"layers.{i}.{suffix}" for i in range(n_layers) for suffix in _TERNARY_SUFFIXES)


@dataclass
class LegConfig:
    vocab_size: int
    output_size: int
    seq_len: int = 3
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    n_layers: int = 1
    ternary: bool = False
    k_storage: int | None = None
    k_forward: int = 1
    ternary_weights: frozenset = field(default_factory=lambda: _TERNARY_WEIGHTS)
    ds: bool = False
    ds_clip: int = 121
    ds_leak: float = 1.0
    causal: bool = False
    ds_saturate_at_edge: bool = False
    ds_refractory_n: int = 0
    ds_quantum: float = 1.0
    ds_normalize_in: str | None = None
    loss_slice: tuple | None = None


def _tg():
    from tinygrad import Tensor, dtypes
    return Tensor, dtypes


def _quantise_k(w, k: int):
    scale = w.abs().mean(axis=1, keepdim=True).maximum(1e-8)
    half = (3 ** k - 1) / 2
    wq = (w / scale * half).round().clip(-half, half) / half * scale
    return wq


def _linear(x, w, k_forward: int | None, ternary: bool, bias=None):
    if ternary:
        wq = _quantise_k(w, k_forward)
        w_use = w + (wq - w).detach()
    else:
        w_use = w
    y = x.matmul(w_use.transpose(-2, -1))
    if bias is not None:
        y = y + bias
    return y


def _gelu_exact(x):
    return 0.5 * x * (1.0 + (x / SQRT2).erf())


def _softmax_lastdim(x):
    m = x.max(axis=-1, keepdim=True)
    e = (x - m).exp()
    return e / e.sum(axis=-1, keepdim=True)


DS_TAP = None
_TAP_KEYS = ("input_term", "b_pre", "n_steps", "b_post", "new_trits", "grad", "p_in")


def ds_update(p, g, m, v, trits, scale, q, bc, lr: float, b1: float, b2: float, eps: float, clip: int = 121, half: float = 1.0, leak: float = 1.0, u=None, shadow=None, ema_alpha: float | None = None, saturate_at_edge: bool = False, refractory=None, refractory_n: int = 0, tap: dict | None = None, veto=None):
    from tinygrad import dtypes
    if refractory is not None and ema_alpha is not None:
        raise NotImplementedError("ds_update: refractory + dither-shadow combination not designed; use at most one")
    new_m = m * b1 + g * (1.0 - b1)
    new_v = v * b2 + (g * g) * (1.0 - b2)
    m_hat = new_m / bc[0]
    v_hat = new_v / bc[1]
    shaped = m_hat / (v_hat.sqrt() + eps)
    b_prev = trits.cast(dtypes.float32) * q
    b_leaked = b_prev * leak if leak != 1.0 else b_prev
    input_term = shaped * (-lr)
    if refractory is not None:
        active = refractory > 0
        b = active.where(b_prev, b_leaked + input_term)
    else:
        active = None
        b = b_leaked + input_term
    tau = scale / half
    n_steps = (b / tau).round()
    if tap is not None:
        tap["input_term"], tap["b_pre"], tap["n_steps"] = input_term, b, n_steps
        tap["grad"], tap["p_in"] = g, p
    if active is not None:
        n_steps = active.where(n_steps.zeros_like(), n_steps)
    if veto is not None:
        direction = n_steps.sign()
        opposed = ((veto[0] * direction) < 0) | ((veto[1] * direction) < 0)
        if tap is not None:
            tap["vetoed"] = opposed & (n_steps != 0)
        n_steps = opposed.where(n_steps.zeros_like(), n_steps)
    new_p = (p + n_steps / half).clip(-1.0, 1.0)
    committed = new_p - p
    b = b - committed * half * tau
    if saturate_at_edge:
        b = ((new_p >= 1.0) & (b > 0)).where(b.zeros_like(), b)
        b = ((new_p <= -1.0) & (b < 0)).where(b.zeros_like(), b)
    if tap is not None:
        tap["b_post"] = b
    if u is None:
        new_trits = (b / q).round().clip(-float(clip), float(clip)).cast(dtypes.int8)
    else:
        bs = b / q
        fl = bs.floor()
        new_trits = (fl + (u < (bs - fl)).cast(dtypes.float32)).clip(-float(clip), float(clip)).cast(dtypes.int8)
    if tap is not None:
        tap["new_trits"] = new_trits
    if refractory is not None:
        flipped = committed.abs() > 1e-9
        decremented = (refractory - 1.0).maximum(0.0)
        new_refractory = flipped.where(refractory.full_like(float(refractory_n)), decremented)
        return new_p, new_m, new_v, new_trits, new_refractory
    if ema_alpha is None:
        return new_p, new_m, new_v, new_trits
    new_shadow = shadow * ema_alpha + new_p * (1.0 - ema_alpha)
    return new_p, new_m, new_v, new_trits, new_shadow


def ds_update_stages(p, g, m, v, stage_trits, stage_q, scale, bc, lr: float, b1: float, b2: float, eps: float, stages, compose: str = "additive", nhist=None, us=None, hist_axis: int = 0):
    from tinygrad import dtypes
    new_m = m * b1 + g * (1.0 - b1)
    new_v = v * b2 + (g * g) * (1.0 - b2)
    m_hat = new_m / bc[0]
    v_hat = new_v / bc[1]
    shaped = m_hat / (v_hat.sqrt() + eps)
    tau = scale
    S = len(stages)
    carry = shaped * (-lr)
    stage_b, n_list, post_list = [], [], []
    for i, (clip, _dither, leak, _w) in enumerate(stages):
        b_i = stage_trits[i].cast(dtypes.float32) * stage_q[i]
        b_i = b_i * leak + carry
        n_i = (b_i / tau).round()
        post_i = b_i - n_i * tau
        stage_b.append(b_i); n_list.append(n_i); post_list.append(post_i)
        carry = post_i
    new_nhist: list = [None] * S
    if compose == "ncf":
        flip_raw = n_list[0] * stages[0][3]
        for i in range(1, S):
            coeffs = [1.0]
            for _ in range(i):
                nxt = [0.0] * (len(coeffs) + 1)
                for j, c in enumerate(coeffs):
                    nxt[j] += c
                    nxt[j + 1] -= c
                coeffs = nxt
            hist = nhist[i]
            pre = (slice(None),) * hist_axis
            diff = n_list[i] * coeffs[0]
            for j in range(1, i + 1):
                diff = diff + hist[pre + (j - 1,)] * coeffs[j]
            flip_raw = flip_raw + diff * stages[i][3]
            new_nhist[i] = n_list[i].unsqueeze(hist_axis).cat(hist[pre + (slice(0, i - 1),)], dim=hist_axis) if i > 1 else n_list[i].unsqueeze(hist_axis)
        n_steps = flip_raw.round()
        new_p = (p + n_steps).clip(-1.0, 1.0)
        resid = post_list
    else:
        acc = None
        for i in range(S):
            term = n_list[i] * stages[i][3]
            acc = term if acc is None else acc + term
        n_steps = acc.round()
        new_p = (p + n_steps).clip(-1.0, 1.0)
        committed_cont = (new_p - p) * tau
        sum_w = sum(st[3] for st in stages)
        resid = [stage_b[i] - committed_cont * (stages[i][3] / sum_w) for i in range(S)]
    new_trits = []
    for i, (clip, dither, _leak, _w) in enumerate(stages):
        dt = dtypes.int8 if clip <= 127 else dtypes.int16
        bs = resid[i] / stage_q[i]
        if dither:
            fl = bs.floor()
            r = fl + (us[i] < (bs - fl)).cast(dtypes.float32)
        else:
            r = bs.round()
        new_trits.append(r.clip(-float(clip), float(clip)).cast(dt))
    return new_p, new_m, new_v, new_trits, new_nhist


def adamw_update(p, g, m, v, bc, lr: float, wd: float, b1: float, b2: float, eps: float):
    new_m = m * b1 + g * (1.0 - b1)
    new_v = v * b2 + (g * g) * (1.0 - b2)
    m_hat = new_m / bc[0]
    v_hat = new_v / bc[1]
    p2 = p * (1.0 - lr * wd) if wd > 0.0 else p
    return p2 - lr * (m_hat / (v_hat.sqrt() + eps)), new_m, new_v


def _ds_scale_name(weight_name: str) -> str:
    return weight_name.rsplit(".", 1)[0] + ".ds_scale"


class TinyTRM:

    def __init__(self, cfg: LegConfig, init: dict[str, np.ndarray], *,
                 requires_grad: bool = False):
        Tensor, dtypes = _tg()
        self.cfg = cfg
        self.T = Tensor
        self.dtypes = dtypes
        self.p: dict[str, Any] = {}
        self.const: dict[str, Any] = {}
        for name, arr in init.items():
            t = Tensor(arr.astype(np.float32), dtype=dtypes.float32)
            if cfg.ds and name.endswith(".ds_scale"):
                self.const[name] = t.realize()
                continue
            t.requires_grad = requires_grad
            self.p[name] = t

    def _is_ternary(self, name: str) -> bool:
        return self.cfg.ternary and name in self.cfg.ternary_weights

    def _lin(self, x, wname, bname=None):
        w = self.p[wname]
        b = self.p[bname] if bname is not None else None
        if self.cfg.ds and wname in self.cfg.ternary_weights:
            w = w * self.const[_ds_scale_name(wname)]
            return _linear(x, w, None, False, b)
        return _linear(x, w, self.cfg.k_forward, self._is_ternary(wname), b)

    def _onehot(self, ids: np.ndarray, num: int):
        flat = ids.reshape(-1)
        oh = np.zeros((flat.shape[0], num), dtype=np.float32)
        oh[np.arange(flat.shape[0]), flat] = 1.0
        return self.T(oh, dtype=self.dtypes.float32)

    def forward(self, x_ids: np.ndarray):
        b, s = x_ids.shape
        pos_ids = np.tile(np.arange(s), (b, 1))
        return self.forward_onehots(self._onehot(x_ids, self.cfg.vocab_size), self._onehot(pos_ids, self.cfg.seq_len), b, s)

    def _hidden_states(self, tok_oh, pos_oh, b: int, s: int):
        cfg = self.cfg
        d = cfg.d_model
        tok = tok_oh.matmul(self.p["token_embed.weight"])
        tok = tok.reshape(b, s, d)
        pos = pos_oh.matmul(self.p["pos_embed.weight"])
        pos = pos.reshape(b, s, d)
        h = tok + pos
        for i in range(cfg.n_layers):
            h = h + self._attn(h, i)
            h = h + self._ffn(h, i)
        return h

    def forward_onehots(self, tok_oh, pos_oh, b: int, s: int):
        h = self._hidden_states(tok_oh, pos_oh, b, s)
        last = h[:, -1, :]
        return last.matmul(self.p["unembed.weight"].transpose(-2, -1))

    def forward_all_positions(self, x_ids: np.ndarray):
        b, s = x_ids.shape
        pos_ids = np.tile(np.arange(s), (b, 1))
        h = self._hidden_states(self._onehot(x_ids, self.cfg.vocab_size), self._onehot(pos_ids, self.cfg.seq_len), b, s)
        return h.matmul(self.p["unembed.weight"].transpose(-2, -1))

    def _attn(self, x, layer_idx: int = 0):
        cfg = self.cfg
        b, s, d = x.shape
        hd = d // cfg.n_heads
        q = self._lin(x, f"layers.{layer_idx}.attn.W_Q.weight").reshape(b, s, cfg.n_heads, hd).transpose(1, 2)
        k = self._lin(x, f"layers.{layer_idx}.attn.W_K.weight").reshape(b, s, cfg.n_heads, hd).transpose(1, 2)
        v = self._lin(x, f"layers.{layer_idx}.attn.W_V.weight").reshape(b, s, cfg.n_heads, hd).transpose(1, 2)
        scores = q.matmul(k.transpose(-2, -1)) / math.sqrt(hd)
        if cfg.causal:
            mask = self.T.full((s, s), float("-inf"), dtype=scores.dtype).triu(1)
            scores = scores + mask
        probs = _softmax_lastdim(scores)
        out = probs.matmul(v)
        out = out.transpose(1, 2).reshape(b, s, d)
        return self._lin(out, f"layers.{layer_idx}.attn.W_O.weight")

    def _ffn(self, x, layer_idx: int = 0):
        h = self._lin(x, f"layers.{layer_idx}.ffn.W_in.weight", f"layers.{layer_idx}.ffn.W_in.bias")
        h = _gelu_exact(h)
        return self._lin(h, f"layers.{layer_idx}.ffn.W_out.weight", f"layers.{layer_idx}.ffn.W_out.bias")

    @property
    def loss_width(self) -> int:
        sl = self.cfg.loss_slice
        return int(sl[1] - sl[0]) if sl else int(self.cfg.output_size)

    def cross_entropy_per_row(self, logits, y_oh):
        if self.cfg.loss_slice:
            lo, hi = self.cfg.loss_slice
            logits = logits[:, lo:hi]
        m = logits.max(axis=-1, keepdim=True)
        lse = (logits - m).exp().sum(axis=-1, keepdim=True).log() + m
        picked = (logits * y_oh).sum(axis=-1, keepdim=True)
        return (lse - picked).reshape(-1)

    def cross_entropy(self, logits, y_ids: np.ndarray):
        return self.cross_entropy_per_row(logits, self._onehot(y_ids, self.loss_width)).mean()

    def named_params(self) -> dict[str, np.ndarray]:
        return {name: t.numpy() for name, t in self.p.items()}


    def _snap_ternary(self):
        if not self.cfg.ternary or self.cfg.k_storage is None:
            return
        ks = self.cfg.k_storage
        half = (3 ** ks - 1) / 2
        for name in self.cfg.ternary_weights:
            w = self.p[name].detach()
            if ks == 1:
                scale = w.abs().mean(axis=1, keepdim=True).maximum(1e-8)
            else:
                scale = w.abs().max(axis=1, keepdim=True).maximum(1e-8)
            snapped = (w / scale * half).round().clip(-half, half) / half * scale
            self.p[name].assign(snapped.detach())


class _SpecimenSourceMixin:

    def bias_correction_state(self) -> dict[str, float]:
        return {"b1_t": float(np.asarray(self.opt.b1_t.numpy()).ravel()[0]),
                "b2_t": float(np.asarray(self.opt.b2_t.numpy()).ravel()[0])}

    def specimen_source(self) -> dict[str, dict]:
        weights = self.named_params()
        m_list = [t.numpy() for t in self.opt.m]
        v_list = [t.numpy() for t in self.opt.v]
        slots_by_name = {name: {"moment1": m_list[i], "moment2": v_list[i]}
                         for i, name in enumerate(self.order)}
        ternary_names = self.cfg.ternary_weights if self.cfg.ternary else frozenset()
        out = {}
        for name, w in weights.items():
            out[name] = {
                "weight": w,
                "track": "continuous",
                "opt_slots": slots_by_name.get(name, {}),
            }
        return {"params": out, "family": "adamw",
                "hyper": {"b1_t": self.bias_correction_state()["b1_t"],
                          "b2_t": self.bias_correction_state()["b2_t"],
                          "lr": self.opt.lr if isinstance(self.opt.lr, float)
                          else float(np.asarray(self.opt.lr.numpy()).ravel()[0])}}


class TinyTrainer(_SpecimenSourceMixin):

    def __init__(self, cfg: LegConfig, init: dict[str, np.ndarray], *,
                 lr=1e-3, b1=0.9, b2=0.98, eps=1e-8, weight_decay=1.0,
                 param_order: list[str] | None = None):
        from tinygrad.nn.optim import AdamW
        self.model = TinyTRM(cfg, init, requires_grad=True)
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
        self.model._snap_ternary()
        self.T.training = False
        return loss_val

    def eval_loss(self, x_ids, y_ids) -> float:
        self.T.training = False
        logits = self.model.forward(x_ids)
        return float(self.model.cross_entropy(logits, y_ids).numpy())

    def named_params(self) -> dict[str, np.ndarray]:
        return self.model.named_params()


class TinyTrainerJIT(_SpecimenSourceMixin):

    _tap_bufs = None

    def __init__(self, cfg: LegConfig, init: dict[str, np.ndarray], x_ids: np.ndarray, y_ids: np.ndarray, *,
                 lr=1e-3, b1=0.9, b2=0.98, eps=1e-8, weight_decay=1.0, param_order: list[str] | None = None,
                 pad_to: int | None = None, pad_source_rows: np.ndarray | None = None, allow_unsplit_reduce: bool = False):
        from tinygrad.nn.optim import AdamW
        from tinygrad.engine.jit import TinyJit
        self.n_real = int(x_ids.shape[0])
        self.pad_to = pad_to
        y_soft = np.issubdtype(np.asarray(y_ids).dtype, np.floating)
        if y_soft:
            y_ids = np.asarray(y_ids)
            lw = int(cfg.loss_slice[1] - cfg.loss_slice[0]) if cfg.loss_slice else int(cfg.output_size)
            if y_ids.ndim != 2 or y_ids.shape != (self.n_real, lw):
                raise ValueError(f"soft targets must be ({self.n_real}, {lw}); got {y_ids.shape}")
            if not np.isfinite(y_ids).all() or (y_ids < 0).any() or not np.allclose(y_ids.sum(-1), 1.0, atol=1e-5):
                raise ValueError("soft targets must be finite, non-negative, and sum to 1 along each row")
        if pad_to is not None:
            if pad_to <= self.n_real:
                raise ValueError(f"pad_to ({pad_to}) must exceed the real row count ({self.n_real})")
            n_pad = pad_to - self.n_real
            src = np.zeros(n_pad, dtype=np.int64) if pad_source_rows is None else np.asarray(pad_source_rows, dtype=np.int64)
            if src.shape != (n_pad,) or (src < 0).any() or (src >= self.n_real).any():
                raise ValueError(f"pad_source_rows must be {n_pad} indices into the {self.n_real} real rows")
            x_ids = np.concatenate([x_ids, x_ids[src]], axis=0)
            y_ids = np.concatenate([y_ids, y_ids[src]], axis=0)
        self.n_padded = int(x_ids.shape[0])
        self._loss_denominator = float(self.n_real)
        self.allow_unsplit_reduce = bool(allow_unsplit_reduce)
        self.split_check: str | None = None
        self._split_checked = False
        self.model = TinyTRM(cfg, init, requires_grad=True)
        self.cfg = cfg
        self.T = self.model.T
        self.order = param_order or sorted(self.model.p.keys())
        self._hyper = {"lr": float(lr), "b1": float(b1), "b2": float(b2), "eps": float(eps), "weight_decay": float(weight_decay)}
        if cfg.ds:
            self.opt = None
            self._init_ds()
        else:
            self.opt = AdamW([self.model.p[n] for n in self.order], lr=lr, b1=b1, b2=b2, eps=eps, weight_decay=weight_decay)
        b, s = x_ids.shape
        pos_ids = np.tile(np.arange(s), (b, 1))
        self._tok_oh = self.model._onehot(x_ids, cfg.vocab_size).realize()
        self._pos_oh = self.model._onehot(pos_ids, cfg.seq_len).realize()
        if y_soft:
            self._y_oh = self.T(np.ascontiguousarray(y_ids, dtype=np.float32), dtype=self.model.dtypes.float32).realize()
        else:
            self._y_oh = self.model._onehot(y_ids, self.model.loss_width).realize()
        self.loss_kind = "soft" if y_soft else "hard"
        self._bs = (b, s)
        mask = np.concatenate([np.ones(self.n_real), np.zeros(self.n_padded - self.n_real)]).astype(np.float32)
        self._mask = self.T(mask).realize()
        from tritiary.substrates.tinygrad_ttsm import check_pre_mask_loss_finite
        self.T.training = False
        per_row = self._per_row_loss().numpy()
        check_pre_mask_loss_finite(per_row.reshape(1, -1))
        self._grad_norm_buf = self.T.zeros(()).contiguous().realize()
        self._jit_step = TinyJit(self._step)

    def _per_row_loss(self):
        logits = self.model.forward_onehots(self._tok_oh, self._pos_oh, *self._bs)
        return self.model.cross_entropy_per_row(logits, self._y_oh)

    def _init_ds(self) -> None:
        from tinygrad import dtypes
        T, cfg, p = self.T, self.cfg, self.model.p
        if cfg.ternary:
            raise ValueError("LegConfig.ds and LegConfig.ternary are exclusive: a DeltaSigmaLinear weight is a trit, not a KLinear shadow")
        self._ds_names = [n for n in self.order if n in cfg.ternary_weights]
        for n in self.order:
            p[n] = p[n].contiguous().realize(); p[n].requires_grad = True
        self._m = {n: T.zeros(*p[n].shape).contiguous().realize() for n in self.order}
        self._v = {n: T.zeros(*p[n].shape).contiguous().realize() for n in self.order}
        self._trits = {n: T.zeros(*p[n].shape, dtype=dtypes.int8).contiguous().realize() for n in self._ds_names}
        self._scale = {n: self.model.const[_ds_scale_name(n)] for n in self._ds_names}
        self._buf_scale16 = {n: (2.0 * self._scale[n] / 1.0).cast(dtypes.float16).realize() for n in self._ds_names}
        self._q = {n: (self._buf_scale16[n].cast(dtypes.float32) / float(cfg.ds_clip)).realize() for n in self._ds_names}
        self._bc = T.zeros(2).contiguous().realize()
        self._t = 0
        self._tap_bufs = None
        if DS_TAP is not None:
            self._tap_bufs = {n: {k: T.zeros(*p[n].shape, dtype=(dtypes.int8 if k == "new_trits" else dtypes.float32)).contiguous().realize() for k in _TAP_KEYS}
                              for n in self._ds_names}

    def _set_bc(self) -> None:
        self._t += 1
        h = self._hyper
        self._bc.assign(self.T(np.array([1.0 - h["b1"] ** self._t, 1.0 - h["b2"] ** self._t], dtype=np.float32))).realize()

    def _grad_norm_expr(self, grads: dict):
        total = None
        for n in self.order:
            term = (grads[n] * grads[n]).sum()
            total = term if total is None else total + term
        return total.sqrt()

    def _step_ds(self):
        self.T.training = True
        p, cfg, h = self.model.p, self.cfg, self._hyper
        loss = (self._per_row_loss() * self._mask).sum() / self._loss_denominator
        for n in self.order:
            p[n].grad = None
        loss.backward()
        loss = loss.realize()
        grads = {n: p[n].grad for n in self.order}
        self.T.realize(*grads.values())
        self._grad_norm_buf.assign(self._grad_norm_expr(grads)).realize()
        written = []
        for n in self.order:
            if n in self._trits:
                tap = {} if self._tap_bufs is not None else None
                new_p, new_m, new_v, new_t = ds_update(p[n], grads[n], self._m[n], self._v[n], self._trits[n], self._scale[n], self._q[n], self._bc,
                                                      h["lr"], h["b1"], h["b2"], h["eps"], clip=cfg.ds_clip, leak=cfg.ds_leak, tap=tap)
                written.append(self._trits[n].assign(new_t))
                if tap is not None:
                    written += [self._tap_bufs[n][k].assign(tap[k]) for k in _TAP_KEYS]
            else:
                new_p, new_m, new_v = adamw_update(p[n], grads[n], self._m[n], self._v[n], self._bc, h["lr"], h["weight_decay"], h["b1"], h["b2"], h["eps"])
            written += [self._m[n].assign(new_m), self._v[n].assign(new_v), p[n].assign(new_p)]
        self.T.realize(*written)
        self.T.training = False
        return loss

    def _step(self):
        if self.cfg.ds:
            return self._step_ds()
        self.T.training = True
        loss = (self._per_row_loss() * self._mask).sum() / self._loss_denominator
        self.opt.zero_grad()
        loss.backward()
        loss = loss.realize()
        grads = {n: self.model.p[n].grad for n in self.order}
        self.T.realize(*grads.values())
        self._grad_norm_buf.assign(self._grad_norm_expr(grads)).realize()
        self.opt.step()
        self.T.training = False
        return loss

    def captured_kernel_names(self) -> list[str]:
        cap = self._jit_step.captured
        if cap is None:
            return []
        from tinygrad.uop.ops import Ops
        from tritiary.substrates.tinygrad_ttsm import _ANSI
        return [_ANSI.sub("", nm) for u in cap.linear.toposort() if u.op is Ops.PROGRAM and (nm := getattr(u.arg, "name", None))]

    def _check_loss_reduce_split(self) -> None:
        import warnings
        from tritiary.substrates.tinygrad_ttsm import loss_reduce_kernel_is_unsplit
        V = self.model.loss_width
        matches = [n for n in self.captured_kernel_names() if f"_{V}_{V}_" in n]
        if not matches:
            self.split_check = "UNVERIFIED"
            warnings.warn("split check could not verify the schedule: no loss-reduce kernel found in the captured graph "
                          "(different tinygrad or backend?)", RuntimeWarning, stacklevel=3)
            return
        stuck = [n for n in matches if loss_reduce_kernel_is_unsplit(n, V, self.n_padded)]
        self.split_check = ("unsplit_allowed" if self.allow_unsplit_reduce else "UNSPLIT_RAISED") if stuck else "passed"
        if stuck and not self.allow_unsplit_reduce:
            raise RuntimeError(f"loss reduce is on the UNSPLIT schedule {stuck[0]} at {self.n_padded} rows: no listed amount divided the row axis. "
                               f"Pad to a row count with listed divisors (pad_to=..., e.g. 1400 for 1346 real rows) or, if an unsplit run is "
                               f"deliberate (a reference or a control), pass allow_unsplit_reduce=True.")

    def train_step(self) -> float:
        if self.cfg.ds:
            self._set_bc()
        loss = float(self._jit_step().numpy())
        if self._tap_bufs is not None:
            DS_TAP(self._t - 1, {n: {k: b.numpy() for k, b in d.items()} for n, d in self._tap_bufs.items()})
        self._snap()
        if not self._split_checked and self._jit_step.cnt >= 2:
            self._split_checked = True
            self._check_loss_reduce_split()
        return loss

    def _snap(self) -> None:
        if not (self.cfg.ternary and self.cfg.k_storage is not None):
            return
        self.model._snap_ternary()
        self.T.realize(*[self.model.p[n] for n in self.cfg.ternary_weights])

    def named_params(self) -> dict[str, np.ndarray]:
        return self.model.named_params()

    def grad_norm(self) -> float:
        return float(self._grad_norm_buf.numpy())

    def arm_params(self, arm_idx: int = 0) -> dict[str, np.ndarray]:
        if arm_idx != 0:
            raise IndexError(f"arm_idx {arm_idx}: this trainer has one arm")
        return self.named_params()

    def eval_logits(self, x_ids: np.ndarray) -> np.ndarray:
        from tinygrad.helpers import Context
        with Context(BEAM=0):
            return self.model.forward(x_ids).numpy()

    def bias_correction_state(self) -> dict[str, float]:
        if self.cfg.ds:
            h = self._hyper
            return {"b1_t": float(h["b1"] ** self._t), "b2_t": float(h["b2"] ** self._t)}
        return super().bias_correction_state()

    def specimen_source(self) -> dict[str, dict]:
        if not self.cfg.ds:
            return super().specimen_source()
        step = np.asarray(float(self._t), dtype=np.float32)
        out = {}
        for n, w in self.named_params().items():
            slots = {"exp_avg": self._m[n].numpy(), "exp_avg_sq": self._v[n].numpy(), "step": step}
            if n in self._trits:
                slots.update(scale=self._scale[n].numpy(), half=np.asarray(1.0, dtype=np.float32), buffer_scale=self._buf_scale16[n].numpy(),
                             buffer_trits=self._trits[n].numpy())
            out[n] = {"weight": w, "track": "continuous", "opt_slots": slots}
        return {"params": out, "family": "delta_sigma", "hyper": {**self.bias_correction_state(), "lr": self._hyper["lr"]}}

    def optimizer_spec(self) -> dict:
        h = self._hyper
        if self.cfg.ds:
            return {"family": "delta_sigma", "buffer_type": "k5_nodither", "clip": int(self.cfg.ds_clip), "half": 1.0, "buffer_leak": float(self.cfg.ds_leak), "use_adam_shaper": True,
                    "shaper_kind": "adam", "lr": h["lr"], "b1": h["b1"], "b2": h["b2"], "eps": h["eps"], "weight_decay_non_ds": h["weight_decay"], "weight_decay_ds": None,
                    "grad_clip": None, "loss_scale": None, "loss_divisor": float(self._loss_denominator), "n_arms": 1}
        return {"family": "adamw", "lr": h["lr"], "b1": h["b1"], "b2": h["b2"], "eps": h["eps"], "weight_decay": h["weight_decay"],
                "grad_clip": None, "loss_scale": None, "loss_divisor": float(self._loss_denominator), "n_arms": 1}


def restore_adamw_moments(trainer: "TinyTrainerJIT", optimizer_state: dict[str, dict],
                          resolved_step: int) -> None:
    if trainer.cfg.ds:
        raise ValueError(
            "restore_adamw_moments is the plain-AdamW path only; delta_sigma hand-rolls "
            "its own optimizer state (_m/_v/_trits/_t) and needs its own restore design"
        )
    opt = trainer.opt
    for i, name in enumerate(trainer.order):
        slots = optimizer_state.get(name)
        if not slots:
            continue
        opt.m[i].assign(np.asarray(slots["moment1"], dtype=np.float32)).realize()
        opt.v[i].assign(np.asarray(slots["moment2"], dtype=np.float32)).realize()
    saved = next((sl for sl in optimizer_state.values() if sl and "b1_t" in sl and "b2_t" in sl), None)
    if saved is not None:
        opt.b1_t.assign(np.asarray(saved["b1_t"], dtype=np.float32).reshape(1)).realize()
        opt.b2_t.assign(np.asarray(saved["b2_t"], dtype=np.float32).reshape(1)).realize()
        return
    n_steps = resolved_step + 1
    import os
    from ..fp16_lo import adam_counters, fp16_lo_from_env
    if fp16_lo_from_env() and not os.environ.get("_TRITIARY_FP16_LO_NO_M2"):
        man = getattr(trainer, "_fp16_lo_counter_manifest", None)
        if man is not None:
            from ..fp16_lo import counter_replay_mismatch
            bad = counter_replay_mismatch(man, opt.b1, opt.b2)
            if bad:
                raise ValueError(f"FP16-LO counter replay refused: this process differs from the tape's adam_counter_replay manifest on {bad} ({man})")
        t1, t2 = adam_counters(opt.b1, opt.b2, n_steps)
        opt.b1_t.assign(np.array([t1], dtype=np.float32)).realize()
        opt.b2_t.assign(np.array([t2], dtype=np.float32)).realize()
        return
    opt.b1_t.assign(np.array([opt.b1 ** n_steps], dtype=np.float32)).realize()
    opt.b2_t.assign(np.array([opt.b2 ** n_steps], dtype=np.float32)).realize()


def restore_delta_sigma_state(trainer: "TinyTrainerJIT", optimizer_state: dict[str, dict],
                              resolved_step: int) -> None:
    if not trainer.cfg.ds:
        raise ValueError(
            "restore_delta_sigma_state is the delta_sigma path only; a plain-AdamW trainer "
            "has no _m/_v/_trits/_t to restore -- use restore_adamw_moments"
        )
    for n in trainer.order:
        slots = optimizer_state.get(n)
        if not slots:
            continue
        trainer._m[n].assign(np.asarray(slots["exp_avg"], dtype=np.float32)).realize()
        trainer._v[n].assign(np.asarray(slots["exp_avg_sq"], dtype=np.float32)).realize()
        if n in trainer._trits:
            trainer._trits[n].assign(
                np.asarray(slots["buffer_trits"]).astype(np.int8)
            ).realize()
    trainer._t = int(resolved_step) + 1


def tinygrad_lattice_cell_indices(trainer: "TinyTrainerJIT") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    cfg = trainer.cfg
    if cfg.ds:
        for name in trainer._ds_names:
            out[name] = np.round(trainer.model.p[name].numpy() * 1.0).astype(np.int64)
        return out
    if cfg.ternary and cfg.k_storage is not None:
        p = {name: trainer.model.p[name].numpy() for name in cfg.ternary_weights
             if name in trainer.model.p}
        out.update(_ternary_lattice_cell_indices_from_p(cfg.k_storage, p))
    return out


def _ternary_lattice_cell_indices_from_p(k_storage: int, p: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    ks = k_storage
    half = (3 ** ks - 1) / 2
    for name, w in p.items():
        w = w.astype(np.float64)
        if ks == 1:
            scale = np.maximum(np.abs(w).mean(axis=1, keepdims=True), 1e-8)
        else:
            scale = np.maximum(np.abs(w).max(axis=1, keepdims=True), 1e-8)
        idx = np.clip(np.round(w / scale * half), -half, half)
        out[name] = idx.astype(np.int64)
    return out


def tinygrad_lattice_cell_indices_ttsm_arm(trainer: "TinyTTSMBatchedTrainerJIT", arm_idx: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    cfg = trainer.cfg
    if cfg.ds:
        if trainer._staged:
            for n, stage_list in trainer._st_trits.items():
                for i, t in enumerate(stage_list):
                    out[f"{n}__stage{i}"] = t.numpy()[arm_idx].astype(np.int64)
        else:
            for n, t in trainer._trits.items():
                out[n] = t.numpy()[arm_idx].astype(np.int64)
        return out
    if cfg.ternary and cfg.k_storage is not None:
        p = {name: trainer.model.p[name].numpy()[arm_idx] for name in cfg.ternary_weights
             if name in trainer.model.p}
        out.update(_ternary_lattice_cell_indices_from_p(cfg.k_storage, p))
    return out


class TinyFlipProbeTTSM:

    def __init__(self, every: int = 1) -> None:
        every = int(every)
        if every < 1:
            raise ValueError(f"flip_probe_every must be >= 1, got {every}")
        self.every = every
        self._prev: dict[str, np.ndarray] = {}
        self._prev_step: int | None = None

    def observe(self, step: int, trainer: "TinyTTSMBatchedTrainerJIT", arm_idx: int) -> dict[str, float]:
        if step % self.every:
            return {}
        cells = tinygrad_lattice_cell_indices_ttsm_arm(trainer, arm_idx)
        out: dict[str, float] = {}
        if self._prev:
            total = 0.0
            for name, idx in cells.items():
                prev = self._prev.get(name)
                if prev is None or prev.shape != idx.shape:
                    continue
                n = float((prev != idx).sum())
                out[f"trit_flips__{name.replace('/', '__').replace('.', '__')}"] = n
                total += n
            if out:
                out["trit_flips"] = total
                out["trit_flips_span"] = float(step - (self._prev_step or 0))
        self._prev = cells
        self._prev_step = step
        return out


class TinyFlipProbe:

    def __init__(self, every: int = 1) -> None:
        every = int(every)
        if every < 1:
            raise ValueError(f"flip_probe_every must be >= 1, got {every}")
        self.every = every
        self._prev: dict[str, np.ndarray] = {}
        self._prev_step: int | None = None

    def observe(self, step: int, trainer: "TinyTrainerJIT") -> dict[str, float]:
        if step % self.every:
            return {}
        cells = tinygrad_lattice_cell_indices(trainer)
        out: dict[str, float] = {}
        if self._prev:
            total = 0.0
            for name, idx in cells.items():
                prev = self._prev.get(name)
                if prev is None or prev.shape != idx.shape:
                    continue
                n = float((prev != idx).sum())
                out[f"trit_flips__{name.replace('/', '__').replace('.', '__')}"] = n
                total += n
            if out:
                out["trit_flips"] = total
                out["trit_flips_span"] = float(step - (self._prev_step or 0))
        self._prev = cells
        self._prev_step = step
        return out


def _matrix_cond_np(w: np.ndarray) -> float:
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        w = w.reshape(w.shape[0], -1)
    try:
        s = np.linalg.svd(w, compute_uv=False)
    except np.linalg.LinAlgError:
        return float("nan")
    s_max, s_min = float(s[0]), float(s[-1])
    if s_min == 0.0:
        return float("inf")
    return s_max / s_min


def tinygrad_circuit_scalars(trainer: "TinyTrainerJIT") -> dict[str, float]:
    p = trainer.model.p
    names = {
        "cond_WQ": "layers.0.attn.W_Q.weight", "cond_WK": "layers.0.attn.W_K.weight",
        "cond_WV": "layers.0.attn.W_V.weight", "cond_WO": "layers.0.attn.W_O.weight",
        "cond_ffn": "layers.0.ffn.W_in.weight", "cond_Wout": "layers.0.ffn.W_out.weight",
    }
    return {out_name: _matrix_cond_np(p[param_name].numpy())
           for out_name, param_name in names.items() if param_name in p}


def forward_loss(cfg: LegConfig, init: dict[str, np.ndarray],
                 x_ids: np.ndarray, y_ids: np.ndarray) -> tuple[float, np.ndarray]:
    model = TinyTRM(cfg, init, requires_grad=False)
    logits = model.forward(x_ids)
    loss = model.cross_entropy(logits, y_ids)
    return float(loss.numpy()), logits.numpy()
