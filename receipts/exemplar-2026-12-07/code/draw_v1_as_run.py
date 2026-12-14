"""Log this box's draw (which CPU it got) BEFORE any cooking. usage: python draw.py OUTDIR LABEL -> prints box id, writes OUTDIR/<box>/DRAW.json"""
import hashlib, json, os, platform, sys, time
out, label = sys.argv[1], sys.argv[2]
ci = open("/proc/cpuinfo").read()
field = lambda k: next((l.split(":", 1)[1].strip() for l in ci.splitlines() if l.startswith(k)), "?")
flags = field("flags").split()
boot = open("/proc/sys/kernel/random/boot_id").read().strip() if os.path.exists("/proc/sys/kernel/random/boot_id") else ""
box = hashlib.sha256(f"exemplar-2026-12-07|{platform.node()}|{boot}".encode()).hexdigest()[:10]
d = dict(box=box, label=label, ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), cpu=field("model name"),
         vendor=field("vendor_id"), family=field("cpu family"), model=field("model"), nproc=os.cpu_count(),
         flags_sha=hashlib.sha256(" ".join(flags).encode()).hexdigest()[:12], avx2="avx2" in flags, avx512f="avx512f" in flags,
         amx="amx_tile" in flags, mem_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
         python=platform.python_version(), env={k: os.environ.get(k) for k in ("OPENBLAS_CORETYPE", "OPENBLAS_NUM_THREADS", "TRITIARY_FASTPATH", "TRITIARY_EXACT_RESUME")})
try:
    import numpy, numba, h5py; d["versions"] = dict(numpy=numpy.__version__, numba=numba.__version__, h5py=h5py.__version__)
except Exception as e: d["versions"] = str(e)
os.makedirs(f"{out}/{box}", exist_ok=True); json.dump(d, open(f"{out}/{box}/DRAW.json", "w"), indent=1)
print(box); print("DRAW", json.dumps(d), file=sys.stderr)
