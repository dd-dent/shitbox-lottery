"""Cook ONE exemplar cell, carve every keyframe, hash params at every keyframe. usage: python cook.py CELL OUTDIR
CELL = p97_s{split}_i{init}_wd{wd}. Needs KIT (dir with flight cell.py + tritiary @053d4e0a) on PYTHONPATH.
Writes OUTDIR/CELL/{tape.h5, meta.json, frames.jsonl, cell.json}. frames.jsonl: one row per keyframe with
param hash, carved keys (alpha >= 5% of top), top-8 (k, alpha, phi), frac_d, net all-pairs acc, expert acc, agreement."""
import hashlib, json, os, shutil, sys, time
from pathlib import Path
import numpy as np
import cell  # flight-cook cell.py (parse + carve conventions)
from tritiary.config import HatchConfig
from tritiary.hatchery import hatch
from tritiary.tape import TapeReader
from tritiary.substrates.tinygrad_init_np import trm_keyed_init_np_full
from tritiary.substrates.np_fast_trm import NpFastTrainer

STEPS, KFI = int(os.environ.get("EX_STEPS", 8000)), 500  # EX_STEPS only for smoke tests

def frames(P, cfg, tape):
    init, order, leg, xtr, ytr, xte, yte = trm_keyed_init_np_full(cfg)
    a, b = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    S = ((a + b) % P).ravel()
    X = np.stack([a.ravel(), b.ravel(), np.full(P * P, P)], 1).astype(np.asarray(xte).dtype)
    c = np.arange(P); d = (S[:, None] - c[None, :]) % P; cnt = np.bincount(d.ravel(), minlength=P)
    F = np.arange(1, P // 2 + 1); D = (np.arange(P)[:, None] - c[None, :]) % P
    r = TapeReader(tape); rows = []
    for st in [int(s) for s in r.checkpoint_steps]:
        pr = r.params_exact_at(st); h = hashlib.sha256()
        for n in sorted(pr): h.update(np.ascontiguousarray(np.asarray(pr[n])).tobytes())
        tr = NpFastTrainer(leg, {n: np.asarray(pr[n], dtype=np.float32) for n in order}, xtr, ytr, param_order=order, weight_decay=cfg.weight_decay)
        lo = np.asarray(tr.eval_logits(X), dtype=np.float64); net = lo.argmax(-1)
        L = lo - lo.mean(1, keepdims=True)
        g = np.bincount(d.ravel(), weights=L.ravel(), minlength=P) / cnt
        G = np.fft.rfft(g); al = 2 * np.abs(G[F]) / P; ph = np.angle(G[F])
        top = float(al.max()); keys = [int(k) for k, x in zip(F, al) if x >= 0.05 * top]
        E = sum(al[k - 1] * np.cos(2 * np.pi * k * D / P + ph[k - 1]) for k in keys)  # expert logits [s, c]
        ep = E.argmax(1)
        rows.append(dict(step=st, phash=h.hexdigest()[:16], keys=keys, nkeys=len(keys),
                         top=[dict(k=int(F[i]), alpha=float(al[i]), phi=float(ph[i])) for i in np.argsort(-al)[:8]],
                         frac_d=float(np.sum(g[d] ** 2) / np.sum(L ** 2)), allpairs_acc=float((net == S).mean()),
                         expert_acc=float((ep == np.arange(P)).mean()), agreement=float((net == ep[S]).mean())))
    return rows

def main():
    cid, root = sys.argv[1], Path(sys.argv[2])
    P, split, seed, wd = cell.parse(cid)
    cfg = HatchConfig(task="modadd", p=P, seed=seed, split_seed=split, steps=STEPS, device="cpu", rng_version=1,
                      weight_decay=wd, keyframe_interval=KFI, final_keyframe=True, gallery_root=str(root / "_g" / cid),
                      tags=["exemplar:2026-12-07", f"cell:{cid}"])
    t0 = time.time(); spec = Path(hatch(cfg, allow_duplicate=True)); t_cook = time.time() - t0
    out = root / cid; out.mkdir(parents=True, exist_ok=True)
    for n in ("tape.h5", "meta.json"): shutil.move(str(spec / n), str(out / n))
    t1 = time.time(); rows = frames(P, cfg, str(out / "tape.h5")); t_carve = time.time() - t1
    with open(out / "frames.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    meta = json.load(open(out / "meta.json"))
    rec = dict(cell=cid, p=P, split=split, seed=seed, wd=wd, steps=STEPS, kfi=KFI, cook_s=round(t_cook, 1),
               steps_per_s=round(STEPS / t_cook, 2), carve_s=round(t_carve, 1), tape_bytes=os.path.getsize(out / "tape.h5"),
               final_phash=rows[-1]["phash"], final_keys=rows[-1]["keys"], final_agreement=rows[-1]["agreement"],
               final_test_acc=meta.get("final_test_acc", (meta.get("summary") or {}).get("final_test_acc")),
               env={k: os.environ.get(k) for k in ("TRITIARY_FASTPATH", "TRITIARY_EXACT_RESUME", "OPENBLAS_CORETYPE", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")},
               box=os.environ.get("EX_BOX", "?"), ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(rec, open(out / "cell.json", "w"), indent=1)
    shutil.rmtree(root / "_g" / cid, ignore_errors=True)
    print("DONE", json.dumps({k: rec[k] for k in ("cell", "steps_per_s", "final_phash", "final_keys", "final_agreement", "final_test_acc")}), flush=True)

if __name__ == "__main__":
    main()
