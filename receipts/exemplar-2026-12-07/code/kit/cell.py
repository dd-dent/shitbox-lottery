# Research code: comments and docstrings removed for publication. Changes beyond that are listed in PROVENANCE.md.
import json, os, re, shutil, sys, time, hashlib, platform
import numpy as np
from pathlib import Path
from tritiary.config import HatchConfig
from tritiary.hatchery import hatch
from tritiary.tape import TapeReader
from tritiary.substrates.tinygrad_init_np import trm_keyed_init_np_full
from tritiary.substrates.np_fast_trm import NpFastTrainer

BUDGET = {1.0: 25000, 2.0: 14000, 4.0: 8000}
KFI = 500

def parse(cid):
    m = re.fullmatch(r"p(\d+)_s(\d+)_i(\d+)_wd([\d.]+)", cid)
    return int(m[1]), int(m[2]), int(m[3]), float(m[4])

def carve(P, cfg, tape_path):
    init, order, leg, xtr, ytr, xte, yte = trm_keyed_init_np_full(cfg)
    a, b = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    S = ((a + b) % P).ravel()
    X = np.stack([a.ravel(), b.ravel(), np.full(P * P, P)], 1).astype(np.asarray(xte).dtype)
    c = np.arange(P); d = (S[:, None] - c[None, :]) % P
    cnt = np.bincount(d.ravel(), minlength=P)
    F = np.arange(1, P // 2 + 1)
    r = TapeReader(tape_path); rows = []
    for st in [int(s) for s in r.checkpoint_steps]:
        pr = r.params_exact_at(st)
        tr = NpFastTrainer(leg, {n: np.asarray(pr[n], dtype=np.float32) for n in order}, xtr, ytr, param_order=order, weight_decay=cfg.weight_decay)
        lo = np.asarray(tr.eval_logits(X), dtype=np.float64)
        L = lo - lo.mean(1, keepdims=True)
        g = np.bincount(d.ravel(), weights=L.ravel(), minlength=P) / cnt
        G = np.fft.rfft(g); al = 2 * np.abs(G[F]) / P; ph = np.angle(G[F])
        top = float(al.max()); keys = [int(k) for k, x in zip(F, al) if x >= 0.05 * top]
        rank = np.argsort(-al)[:8]
        rows.append(dict(step=st, keys=keys, frac_d=float(np.sum(g[d] ** 2) / np.sum(L ** 2)),
                         allpairs_acc=float((lo.argmax(-1) == S).mean()),
                         top=[dict(k=int(F[i]), alpha=float(al[i]), phi=float(ph[i])) for i in rank]))
    return rows
