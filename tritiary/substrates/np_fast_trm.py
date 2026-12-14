# Research code: comments and docstrings removed for publication, code otherwise unchanged. See PROVENANCE.md.
from __future__ import annotations

import math
from typing import Any

import numpy as np

F32 = np.float32
_A = F32(0.3275911)
_P = [F32(c) for c in (1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592)]
_INV_SQRT2 = F32(1.0 / math.sqrt(2.0))


class FastPathRefusal(ValueError):
    pass


def check_scope(leg) -> None:
    bad = []
    if leg.n_layers != 1:
        bad.append(f"n_layers={leg.n_layers}")
    if leg.ternary:
        bad.append("ternary")
    if leg.ds:
        bad.append("ds (delta_sigma)")
    if leg.causal:
        bad.append("causal")
    if leg.d_model % leg.n_heads:
        bad.append("d_model % n_heads")
    if bad:
        raise FastPathRefusal(f"np fast path covers the default TRM leg only; refused: {', '.join(bad)}")


def _poly(t):
    acc = _P[0]
    for c in _P[1:]:
        acc = acc * t + c
    return acc


def _dpoly(t):
    n = len(_P) - 1
    acc = F32(n) * _P[0]
    for i, c in enumerate(_P[1:-1], start=1):
        acc = acc * t + F32(n - i) * c
    return acc


def _gelu_fwd_np(f):
    u = f * _INV_SQRT2
    au = np.abs(u)
    t = F32(1.0) / (F32(1.0) + _A * au)
    p = _poly(t)
    e = np.exp(-(u * u))
    erf = np.sign(u) * (F32(1.0) - t * p * e)
    g = F32(0.5) * f * (F32(1.0) + erf)
    derf = e * ((p + t * _dpoly(t)) * _A * t * t + F32(2.0) * au * t * p)
    return g, F32(0.5) * (F32(1.0) + erf) + F32(0.5) * f * derf * _INV_SQRT2


def _make_numba_gelu():
    try:
        import os
        import numba
    except ImportError:
        return None
    if "NUMBA_THREADING_LAYER" not in os.environ:
        numba.config.THREADING_LAYER = "omp"
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    a = np.float32(_A)
    c0, c1, c2, c3, c4 = (np.float32(c) for c in _P)
    r2 = np.float32(_INV_SQRT2)
    one, half, two = np.float32(1.0), np.float32(0.5), np.float32(2.0)
    d0, d1, d2, d3 = np.float32(4.0) * c0, np.float32(3.0) * c1, np.float32(2.0) * c2, c3

    @numba.njit(parallel=True, cache=True, fastmath=False)
    def kern(f, bias, g, dgdf):
        n, m = f.shape
        for i in numba.prange(n):
            for j in range(m):
                x = f[i, j] + bias[j]
                f[i, j] = x
                u = x * r2
                au = abs(u)
                t = one / (one + a * au)
                p = (((c0 * t + c1) * t + c2) * t + c3) * t + c4
                dp = ((d0 * t + d1) * t + d2) * t + d3
                e = np.exp(-(u * u))
                s = one if u > 0 else (-one if u < 0 else np.float32(0.0))
                erf = s * (one - t * p * e)
                g[i, j] = half * x * (one + erf)
                derf = e * ((p + t * dp) * a * t * t + two * au * t * p)
                dgdf[i, j] = half * (one + erf) + half * x * derf * r2
    return kern


_NUMBA_GELU = None
_NUMBA_TRIED = False


def gelu_kernel_flavor() -> str:
    global _NUMBA_GELU, _NUMBA_TRIED
    if not _NUMBA_TRIED:
        _NUMBA_TRIED = True
        import os
        if os.environ.get("TRITIARY_FAST_NO_NUMBA") != "1":
            _NUMBA_GELU = _make_numba_gelu()
            global _NUMBA_ATTN
            _NUMBA_ATTN = _make_numba_attn() if _NUMBA_GELU is not None else None
    return "numba" if _NUMBA_GELU is not None else "numpy"


def gelu_bias_fwd(f, bias):
    if gelu_kernel_flavor() == "numba":
        g = np.empty_like(f)
        d = np.empty_like(f)
        _NUMBA_GELU(f, bias, g, d)
        return g, d
    f += bias
    return _gelu_fwd_np(f)


def _attn_fwd_np(q, KV, scale):
    K, V = KV[:, :, 0], KV[:, :, 1]
    sc = np.einsum("nhe,nshe->nhs", q, K) * scale
    sc = sc - sc.max(-1, keepdims=True)
    pr = np.exp(sc)
    pr /= pr.sum(-1, keepdims=True)
    return pr, np.einsum("nhs,nshe->nhe", pr, V)


def _attn_bwd_np(datt, pr, q, KV, scale):
    K, V = KV[:, :, 0], KV[:, :, 1]
    dpr = np.einsum("nhe,nshe->nhs", datt, V)
    dsc = pr * (dpr - (dpr * pr).sum(-1, keepdims=True)) * scale
    dKV = np.empty_like(KV)
    dKV[:, :, 0] = np.einsum("nhs,nhe->nshe", dsc, q)
    dKV[:, :, 1] = np.einsum("nhs,nhe->nshe", pr, datt)
    return np.einsum("nhs,nshe->nhe", dsc, K), dKV


def _make_numba_attn():
    try:
        import numba
    except ImportError:
        return None
    zero = np.float32(0.0)

    @numba.njit(parallel=True, cache=True, fastmath=False)
    def fwd(q, KV, scale, pr, att):
        n, H, E = q.shape
        S = KV.shape[1]
        for i in numba.prange(n):
            for h in range(H):
                mx = np.float32(-np.inf)
                for j in range(S):
                    acc = zero
                    for e in range(E):
                        acc += q[i, h, e] * KV[i, j, 0, h, e]
                    acc = acc * scale
                    pr[i, h, j] = acc
                    if acc > mx:
                        mx = acc
                tot = zero
                for j in range(S):
                    v = np.exp(pr[i, h, j] - mx)
                    pr[i, h, j] = v
                    tot += v
                for j in range(S):
                    pr[i, h, j] = pr[i, h, j] / tot
                for e in range(E):
                    acc = zero
                    for j in range(S):
                        acc += pr[i, h, j] * KV[i, j, 1, h, e]
                    att[i, h, e] = acc

    @numba.njit(parallel=True, cache=True, fastmath=False)
    def bwd(datt, pr, q, KV, scale, dq, dKV):
        n, H, E = q.shape
        S = KV.shape[1]
        for i in numba.prange(n):
            dsc = np.empty(S, dtype=np.float32)
            for h in range(H):
                dot = zero
                for j in range(S):
                    acc = zero
                    for e in range(E):
                        acc += datt[i, h, e] * KV[i, j, 1, h, e]
                    dsc[j] = acc
                    dot += acc * pr[i, h, j]
                for j in range(S):
                    dsc[j] = pr[i, h, j] * (dsc[j] - dot) * scale
                for e in range(E):
                    acc = zero
                    for j in range(S):
                        acc += dsc[j] * KV[i, j, 0, h, e]
                        dKV[i, j, 0, h, e] = dsc[j] * q[i, h, e]
                        dKV[i, j, 1, h, e] = pr[i, h, j] * datt[i, h, e]
                    dq[i, h, e] = acc
    return fwd, bwd


_NUMBA_ATTN = None


def attn_fwd(q, KV, scale):
    if gelu_kernel_flavor() == "numba":
        n, H, E = q.shape
        pr = np.empty((n, H, KV.shape[1]), dtype=F32)
        att = np.empty_like(q)
        _NUMBA_ATTN[0](q, KV, scale, pr, att)
        return pr, att
    return _attn_fwd_np(q, KV, scale)


def attn_bwd(datt, pr, q, KV, scale):
    if gelu_kernel_flavor() == "numba":
        dq = np.empty_like(q)
        dKV = np.empty_like(KV)
        _NUMBA_ATTN[1](datt, pr, q, KV, scale, dq, dKV)
        return dq, dKV
    return _attn_bwd_np(datt, pr, q, KV, scale)


class NpTRM:

    def __init__(self, leg, x_ids: np.ndarray):
        check_scope(leg)
        self.leg = leg
        self.x = np.ascontiguousarray(x_ids, dtype=np.int64)
        n, s = self.x.shape
        self.n, self.s = n, s
        self.H = leg.n_heads
        self.hd = leg.d_model // leg.n_heads
        self.inv_sqrt_hd = F32(1.0 / math.sqrt(self.hd))
        oh = np.zeros((n * s, leg.vocab_size), dtype=F32)
        oh[np.arange(n * s), self.x.reshape(-1)] = 1.0
        self.tok_oh_T = np.ascontiguousarray(oh.T)

    @staticmethod
    def _wkv(p):
        return np.concatenate([p["layers.0.attn.W_K.weight"], p["layers.0.attn.W_V.weight"]], axis=0)

    @staticmethod
    def logits(p: dict, leg, x_ids: np.ndarray) -> np.ndarray:
        H, d = leg.n_heads, leg.d_model
        hd = d // H
        x = np.asarray(x_ids, dtype=np.int64)
        n, s = x.shape
        h0 = p["token_embed.weight"][x] + p["pos_embed.weight"][None, :s]
        last = np.ascontiguousarray(h0[:, -1])
        q = (last @ p["layers.0.attn.W_Q.weight"].T).reshape(n, H, hd)
        KV = (h0.reshape(n * s, d) @ NpTRM._wkv(p).T).reshape(n, s, 2, H, hd)
        _, att = attn_fwd(q, KV, F32(1.0 / math.sqrt(hd)))
        h1 = last + att.reshape(n, d) @ p["layers.0.attn.W_O.weight"].T
        g, _ = gelu_bias_fwd(h1 @ p["layers.0.ffn.W_in.weight"].T, p["layers.0.ffn.W_in.bias"])
        h2 = h1 + (g @ p["layers.0.ffn.W_out.weight"].T + p["layers.0.ffn.W_out.bias"])
        return h2 @ p["unembed.weight"].T

    def loss_and_grads(self, p: dict, y_oh: np.ndarray) -> tuple[F32, dict]:
        leg, n, s, H, hd = self.leg, self.n, self.s, self.H, self.hd
        d = leg.d_model
        WQ, WO = p["layers.0.attn.W_Q.weight"], p["layers.0.attn.W_O.weight"]
        WKV = self._wkv(p)
        Win, bin_, Wout, bout = (p["layers.0.ffn.W_in.weight"], p["layers.0.ffn.W_in.bias"],
                                 p["layers.0.ffn.W_out.weight"], p["layers.0.ffn.W_out.bias"])
        Wun = p["unembed.weight"]
        h0 = p["token_embed.weight"][self.x] + p["pos_embed.weight"][None, :s]
        h0f = h0.reshape(n * s, d)
        last = np.ascontiguousarray(h0[:, -1])
        q = (last @ WQ.T).reshape(n, H, hd)
        KV = (h0f @ WKV.T).reshape(n, s, 2, H, hd)
        pr, att = attn_fwd(q, KV, self.inv_sqrt_hd)
        att = att.reshape(n, d)
        h1 = last + att @ WO.T
        g, dgdf = gelu_bias_fwd(h1 @ Win.T, bin_)
        h2 = h1 + (g @ Wout.T + bout)
        lg_full = h2 @ Wun.T
        sl = leg.loss_slice
        lg = lg_full[:, sl[0]:sl[1]] if sl is not None else lg_full
        m = lg.max(-1, keepdims=True)
        z = lg - m
        ez = np.exp(z)
        se = ez.sum(-1, keepdims=True)
        lse = np.log(se)
        loss = (lse[:, 0] - (z * y_oh).sum(-1)).sum(dtype=F32) / F32(n)
        dlg = (ez / se - y_oh) * F32(1.0 / n)
        if sl is not None:
            dfull = np.zeros_like(lg_full)
            dfull[:, sl[0]:sl[1]] = dlg
            dlg = dfull
        gr = {}
        gr["unembed.weight"] = dlg.T @ h2
        dh2 = dlg @ Wun
        gr["layers.0.ffn.W_out.bias"] = dh2.sum(0)
        gr["layers.0.ffn.W_out.weight"] = dh2.T @ g
        df = dh2 @ Wout
        df *= dgdf
        gr["layers.0.ffn.W_in.bias"] = df.sum(0)
        gr["layers.0.ffn.W_in.weight"] = df.T @ h1
        dh1 = dh2 + df @ Win
        gr["layers.0.attn.W_O.weight"] = dh1.T @ att
        datt = (dh1 @ WO).reshape(n, H, hd)
        dq, dKV = attn_bwd(datt, pr, q, KV, self.inv_sqrt_hd)
        dq = dq.reshape(n, d)
        dKVf = dKV.reshape(n * s, 2 * d)
        gr["layers.0.attn.W_Q.weight"] = dq.T @ last
        dWKV = dKVf.T @ h0f
        gr["layers.0.attn.W_K.weight"] = np.ascontiguousarray(dWKV[:d])
        gr["layers.0.attn.W_V.weight"] = np.ascontiguousarray(dWKV[d:])
        dh0 = (dKVf @ WKV).reshape(n, s, d)
        dh0[:, -1] += dq @ WQ + dh1
        gr["pos_embed.weight"] = dh0.sum(0)
        gr["token_embed.weight"] = self.tok_oh_T @ dh0.reshape(n * s, d)
        return loss, gr


class _Arr:
    __slots__ = ("a", "setter")

    def __init__(self, a, setter=None):
        self.a = a
        self.setter = setter

    @property
    def shape(self):
        return self.a.shape

    def numpy(self):
        return self.a.copy()

    def assign(self, x):
        x = np.asarray(x, dtype=F32).reshape(self.a.shape)
        if self.setter is not None:
            self.setter(x)
        else:
            self.a[...] = x
        return self

    def realize(self):
        return self


class _Opt:

    def __init__(self, trainer):
        self._t = trainer
        self.b1, self.b2 = trainer._hyper["b1"], trainer._hyper["b2"]

    @property
    def m(self):
        return [_Arr(self._t._m[n]) for n in self._t.order]

    @property
    def v(self):
        return [_Arr(self._t._v[n]) for n in self._t.order]

    @property
    def b1_t(self):
        return _Arr(np.array([self._t._b1_t], dtype=F32), lambda x: setattr(self._t, "_b1_t", F32(x.reshape(-1)[0])))

    @property
    def b2_t(self):
        return _Arr(np.array([self._t._b2_t], dtype=F32), lambda x: setattr(self._t, "_b2_t", F32(x.reshape(-1)[0])))

    @property
    def lr(self):
        return float(self._t._hyper["lr"])


class _ModelView:
    def __init__(self, trainer):
        self._t = trainer

    @property
    def p(self):
        return {n: _Arr(a) for n, a in self._t.p.items()}

    def named_params(self):
        return {n: a.copy() for n, a in self._t.p.items()}


class NpFastTrainer:

    backend = "numpy-fast"

    @property
    def backend_tag(self) -> str:
        return f"numpy-fast/{gelu_kernel_flavor()}"

    def __init__(self, cfg, init: dict[str, np.ndarray], x_ids, y_ids, *, lr=1e-3, b1=0.9, b2=0.98, eps=1e-8,
                 weight_decay=1.0, param_order=None, **_ignored):
        check_scope(cfg)
        self.cfg = cfg
        self.n_real = self.n_padded = int(np.asarray(x_ids).shape[0])
        self.p = {k: np.array(v, dtype=F32, order="C", copy=True) for k, v in init.items()}
        self.order = list(param_order or sorted(self.p))
        self.net = NpTRM(cfg, x_ids)
        y = np.asarray(y_ids)
        if np.issubdtype(y.dtype, np.floating):
            self.y_oh = np.ascontiguousarray(y, dtype=F32)
            self.loss_kind = "soft"
        else:
            width = int(cfg.loss_slice[1] - cfg.loss_slice[0]) if cfg.loss_slice else int(cfg.output_size)
            self.y_oh = np.zeros((y.shape[0], width), dtype=F32)
            self.y_oh[np.arange(y.shape[0]), y] = 1.0
            self.loss_kind = "hard"
        self._hyper = {"lr": float(lr), "b1": float(b1), "b2": float(b2), "eps": float(eps), "weight_decay": float(weight_decay)}
        self._m = {n: np.zeros_like(self.p[n]) for n in self.order}
        self._v = {n: np.zeros_like(self.p[n]) for n in self.order}
        self._b1_t = F32(1.0)
        self._b2_t = F32(1.0)
        self._grad_norm = F32(0.0)
        self.split_check = "n/a (numpy fast path)"
        self.model = _ModelView(self)
        self.opt = _Opt(self)

    def train_step(self) -> float:
        h = self._hyper
        b1, b2 = F32(h["b1"]), F32(h["b2"])
        omb1, omb2 = F32(1.0 - h["b1"]), F32(1.0 - h["b2"])
        lr, eps, wd = F32(h["lr"]), F32(h["eps"]), F32(h["weight_decay"])
        loss, gr = self.net.loss_and_grads(self.p, self.y_oh)
        tot = F32(0.0)
        for n in self.order:
            tot = tot + (gr[n] * gr[n]).sum(dtype=F32)
        self._grad_norm = np.sqrt(tot)
        self._b1_t = F32(self._b1_t * b1)
        self._b2_t = F32(self._b2_t * b2)
        c1, c2 = F32(1.0) - self._b1_t, F32(1.0) - self._b2_t
        for n in self.order:
            g, w, m, v = gr[n], self.p[n], self._m[n], self._v[n]
            m *= b1
            m += omb1 * g
            v *= b2
            v += omb2 * (g * g)
            up = (m / c1) / (np.sqrt(v / c2) + eps)
            up += wd * w
            w -= lr * up
        return float(loss)

    def grad_norm(self) -> float:
        return float(self._grad_norm)

    def named_params(self) -> dict[str, np.ndarray]:
        return {n: a.copy() for n, a in self.p.items()}

    def arm_params(self, arm_idx: int = 0):
        if arm_idx != 0:
            raise IndexError(f"arm_idx {arm_idx}: this trainer has one arm")
        return self.named_params()

    def eval_logits(self, x_ids: np.ndarray) -> np.ndarray:
        return NpTRM.logits(self.p, self.cfg, x_ids)

    def bias_correction_state(self) -> dict[str, float]:
        return {"b1_t": float(self._b1_t), "b2_t": float(self._b2_t)}

    def specimen_source(self) -> dict[str, Any]:
        out = {n: {"weight": self.p[n].copy(), "track": "continuous",
                   "opt_slots": {"moment1": self._m[n].copy(), "moment2": self._v[n].copy()}} for n in self.p}
        return {"params": out, "family": "adamw", "hyper": {**self.bias_correction_state(), "lr": self._hyper["lr"]}}

    def optimizer_spec(self) -> dict:
        h = self._hyper
        return {"family": "adamw", "lr": h["lr"], "b1": h["b1"], "b2": h["b2"], "eps": h["eps"], "weight_decay": h["weight_decay"],
                "grad_clip": None, "loss_scale": None, "loss_divisor": float(self.n_real), "n_arms": 1, "backend": self.backend}


_MODES = {"": "off", "0": "off", "off": "off", "np": "np", "auto": "auto"}


def fastpath_mode() -> str:
    import os
    v = os.environ.get("TRITIARY_FASTPATH", "")
    if v not in _MODES:
        raise ValueError(f"TRITIARY_FASTPATH={v!r}: known values are 'np', 'auto', 'off' or unset")
    return _MODES[v]


def fastpath_from_env() -> bool:
    return fastpath_mode() == "np"


def in_fast_scope(cfg, leg) -> bool:
    if getattr(cfg, "optimizer", "adamw") != "adamw":
        return False
    try:
        check_scope(leg)
    except FastPathRefusal:
        return False
    return True


def make_fast_trm_trainer(cfg, leg, init, order, x_tr, y_tr, *, weight_decay, follow: bool | None = None):
    mode = fastpath_mode()
    want = follow if follow is not None else (mode == "np" or (mode == "auto" and in_fast_scope(cfg, leg)))
    if not want:
        return None
    if getattr(cfg, "optimizer", "adamw") != "adamw":
        raise FastPathRefusal(f"np fast path covers optimizer adamw only; refused: optimizer={cfg.optimizer!r}")
    return NpFastTrainer(leg, init, x_tr, y_tr, lr=cfg.lr, b1=cfg.beta1, b2=cfg.beta2, eps=1e-8,
                         weight_decay=weight_decay, param_order=order)
