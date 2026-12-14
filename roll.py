"""One roll of the shitbox lottery.

Trains a small transformer on addition mod 67 (seed 0, weight decay 0.01) for 2,000 steps on the CPU,
hashes the weights at steps 1, 10, 100, 200, 1000 and 2000, and compares them with a reference measured
at 1 OpenBLAS thread on Intel cloud boxes (2026-12-13). See the README for what has and hasn't rolled it yet.

    python roll.py [label]           # pins the settings below, then runs
    python roll.py [label] --as-is   # uses your environment unchanged (for hunting what splits the bits)

Prints one JSON line (to send back) and a short verdict. Writes no results to disk. numba does write its compiled
code to __pycache__ folders inside tritiary/ and loads it on the next run without checking where it came from, so
start from a fresh clone, not a copy someone else has run; the skill's preflight refuses a copy with caches in it.
"""
import os
import sys

# The three settings that decide the bits. They must be set before numpy loads.
PINNED = {
    "OPENBLAS_CORETYPE": "HASWELL",  # AVX2 matrix kernels: both Intel and AMD x86-64 run the same ones
    "OPENBLAS_NUM_THREADS": "1",     # other counts give other bits, and OpenBLAS cuts a count down to the CPUs it sees
    "TRITIARY_FASTPATH": "np",       # the numpy/numba trainer; refuse anything else
}
# Two more switches turn numba's compiled kernels off: tritiary's own, and numba's. The pinned run clears both.
UNPINNED = ("TRITIARY_FAST_NO_NUMBA", "NUMBA_DISABLE_JIT")
AS_IS = "--as-is" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--as-is"]
OVERRIDDEN = {}
if not AS_IS:
    for k, v in PINNED.items():
        if os.environ.get(k) not in (None, v):
            OVERRIDDEN[k] = os.environ[k]
        os.environ[k] = v
    for k in UNPINNED:
        if k in os.environ:
            OVERRIDDEN[k] = os.environ.pop(k)

import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

from tritiary.config import HatchConfig  # noqa: E402
from tritiary.substrates.np_fast_trm import make_fast_trm_trainer  # noqa: E402
from tritiary.substrates.tinygrad_init_np import trm_keyed_init_np_full  # noqa: E402

STEPS = 2000
MARKS = (1, 10, 100, 200, 1000, 2000)
# Params-only sha256 (first 16 hex digits) and final test accuracy. Measured 2026-12-13 on an Intel Xeon cloud box with 1, 2
# and 4 usable CPUs (same bits each time), Python 3.12, numpy 2.4.4, numba 0.68.1, with the PINNED settings above.
EXPECTED = {1: "c467aa740da727ef", 10: "810ce2f5e7d17217", 100: "3fd6d04ef9686228", 200: "68200b802652f11d",
            1000: "bf7317f9f73b9a1b", 2000: "0016a2fb948b61de"}
EXPECTED_FINAL_TEST = 0.48616
# The setup the reference was measured in. A run outside it can still match, but a mismatch outside it breaks nothing.
EXPECTED_BACKEND = "numpy-fast/numba"
TESTED_VERSIONS = {"python": "3.12", "numpy": "2.4.4", "numba": "0.68.1"}


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    label = ARGS[0] if ARGS else "roll"
    for k, v in OVERRIDDEN.items():
        print(f"note: your environment had {k}={v}; this run uses {PINNED.get(k, 'it unset')} (add --as-is to keep yours)")
    cfg = HatchConfig(task="modadd", seed=0, steps=STEPS, device="cpu", rng_version=1, weight_decay=0.01)
    init, order, leg, x_tr, y_tr, x_te, y_te = trm_keyed_init_np_full(cfg)
    tr = make_fast_trm_trainer(cfg, leg, init, order, x_tr, y_tr, weight_decay=cfg.weight_decay)

    def digest(full):
        h = hashlib.sha256()
        for n in tr.order:
            h.update(tr.p[n].tobytes())
            if full:
                h.update(tr._m[n].tobytes())
                h.update(tr._v[n].tobytes())
        return h.hexdigest()[:16]

    marks = {}
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        tr.train_step()
        if step in MARKS:
            marks[step] = (digest(False), digest(True))
    dt = time.perf_counter() - t0
    acc = float((tr.eval_logits(x_te).argmax(-1) == y_te).mean())

    import numpy  # noqa: E402,PLC0415
    try:
        import numba  # noqa: E402,PLC0415
        numba_version = numba.__version__
        jit_off = bool(numba.config.DISABLE_JIT)
    except ImportError:
        numba_version, jit_off = None, False

    env = {k: os.environ.get(k) for k in ("TRITIARY_FASTPATH", "OPENBLAS_NUM_THREADS", "OPENBLAS_CORETYPE", "NUMBA_NUM_THREADS",
                                          "TRITIARY_FAST_NO_NUMBA", "NUMBA_DISABLE_JIT")}
    versions = dict(numpy=numpy.__version__, numba=numba_version)
    backend = tr.backend_tag
    if jit_off and backend.endswith("/numba"):
        backend += " (jit off)"  # numba imported but ran as plain Python: not the tested trainer
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count()
    print(json.dumps(dict(label=label, backend=backend, steps=STEPS, steps_per_s=round(STEPS / dt, 1),
                          final_test=round(acc, 5), marks=marks, cpu=cpu_name(), cpus=cpus, machine=platform.machine(), os=platform.system(),
                          python=platform.python_version(), versions=versions, as_is=AS_IS, env=env)))

    print()
    print("step   params hash        expected")
    same = True
    for step in MARKS:
        got = marks[step][0]
        ok = got == EXPECTED[step]
        same &= ok
        print(f"{step:>5}  {got}   {EXPECTED[step][:6]}…  {'match' if ok else 'DIFFERENT'}")
    same &= round(acc, 5) == EXPECTED_FINAL_TEST
    print(f"final test accuracy {acc:.5f} (expected {EXPECTED_FINAL_TEST})")
    print()
    backend_ok = backend == EXPECTED_BACKEND
    print(f"backend {backend} (expected {EXPECTED_BACKEND}){'' if backend_ok else '  WRONG BACKEND'}")
    print()
    off = []
    if platform.machine().lower() not in ("x86_64", "amd64"):
        off.append(f"machine {platform.machine()}")
    if platform.system() != "Linux":
        off.append(f"OS {platform.system()}")
    if AS_IS:
        off.append("--as-is")
    if not backend_ok:
        off.append(f"backend {backend}")
    if not platform.python_version().startswith(TESTED_VERSIONS["python"] + "."):
        off.append(f"Python {platform.python_version()}")
    off += [f"{k} {versions[k]}" for k in ("numpy", "numba") if versions[k] != TESTED_VERSIONS[k]]
    tested = not off
    if same and backend_ok:
        print("MATCH: bit-identical to the reference." + ("" if tested else f" (outside the tested setup: {', '.join(off)})"))
    elif same:
        print(f"INCONSISTENT: the hashes match but the backend is {backend}, not {EXPECTED_BACKEND}. "
              "The tested trainer did not run, so this is not a match. Please send the JSON line above.")
    elif tested:
        print("DIFFERENT on an x86-64 box with the pinned settings. That would break the claim: please send the JSON line above.")
    else:
        print(f"DIFFERENT, outside the tested setup ({', '.join(off)}). Expected; a new row is still welcome.")


if __name__ == "__main__":
    main()
