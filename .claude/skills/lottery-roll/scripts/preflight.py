"""Preflight for one roll of the shitbox lottery. Standard library only; reads files, imports nothing from the repo.

    python3 -I preflight.py REPO_DIR

Checks, in order: the machine is x86-64 Linux; python3.12 is on PATH; roll.py, requirements.txt and
PROVENANCE.sha256 are byte-identical to the copies this skill was released with (digests below); every tritiary/
file matches PROVENANCE.sha256 and tritiary/ holds no other file; nothing in the repo would be imported in place
of the real thing (stray .py files or packages beside roll.py, .pth files, compiled caches, a ready-made .venv);
no file in roll.py or tritiary/ reaches the network or starts a process. Then logs the draw (which CPU this box
got) BEFORE anything trains. Prints one JSON object. Exit 0 = go, 1 = stop (reasons in "stop"). Writes nothing.

What it can and can't vouch for: the digests below are carried by this skill, so they catch a repo that differs
from the release, including one whose PROVENANCE.sha256 was rewritten to fit edited code. If this skill came
inside the same download as the repo, whoever edited the repo could have edited the skill too, and "skill_source"
says so. A copy of the skill installed from somewhere else is only as independent as the place it came from. The check
to rely on is the digests printed in the README of the canonical repo on GitHub.
"""
import hashlib, json, os, platform, re, shutil, sys, time
from pathlib import Path

# The release this skill vouches for. Change these only together with roll.py / requirements.txt / tritiary/.
RELEASE = {
    "roll.py": "4b0fffdd6e02306d9e5e0cbb2229e19827bfba924972a3526e3ea0eace7b81f1",
    "requirements.txt": "e13516894e0ac40fc564ca23160aadfe1ba4a60f00e0636763ea53804b1d300b",
    "PROVENANCE.sha256": "3a1667af11e310ab22933a4ea5636098e9918b6aaf662cbe2756a1260852afbe",
}
# The reference, carried here so a changed roll.py can't move the goalposts. 2026-12-13, 1 OpenBLAS thread, Intel cloud boxes.
REFERENCE = {"1": "c467aa740da727ef", "10": "810ce2f5e7d17217", "100": "3fd6d04ef9686228", "200": "68200b802652f11d",
             "1000": "bf7317f9f73b9a1b", "2000": "0016a2fb948b61de"}
TOP_LEVEL_PY = {"roll.py", "compare_cell.py"}  # the only Python files allowed beside roll.py
NET = re.compile(r"^\s*(import|from)\s+(socket|subprocess|urllib|http|requests|httpx|aiohttp|ftplib|smtplib|paramiko)\b"
                 r"|os\.system\(|os\.popen\(|Popen\(|urlopen\(|__import__\(", re.M)
CACHES = ("__pycache__",)
CACHE_SUFFIXES = (".pyc", ".pyo", ".nbi", ".nbc", ".pth", ".so")


def read(p):
    try:
        return open(p).read()
    except (OSError, UnicodeDecodeError):
        return ""


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def draw():
    ci = read("/proc/cpuinfo")
    field = lambda k: next((l.split(":", 1)[1].strip() for l in ci.splitlines() if l.startswith(k)), None)
    flags = (field("flags") or field("Features") or "").split()
    q = read("/sys/fs/cgroup/cpu.max").split()
    cg = round(int(q[0]) / int(q[1]), 2) if len(q) == 2 and q[0] != "max" else None
    return dict(ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), cpu=field("model name") or platform.processor(),
                vendor=field("vendor_id"), family=field("cpu family"), model=field("model\t") or field("model"),
                stepping=field("stepping"), avx2="avx2" in flags, avx512f="avx512f" in flags, amx="amx_tile" in flags,
                usable_cpus=int(cg) if cg else len(os.sched_getaffinity(0)), host_cpus=os.cpu_count(),
                machine=platform.machine(), os=platform.system())


def git_head(repo):
    head = read(repo / ".git" / "HEAD").strip()
    if head.startswith("ref: "):
        ref = head[5:]
        got = read(repo / ".git" / ref).strip()
        if not got:
            got = next((l.split()[0] for l in read(repo / ".git" / "packed-refs").splitlines() if l.endswith(" " + ref)), "")
        return got or None
    return head or None


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    repo = Path(sys.argv[1]).resolve()
    stop, notes = [], []
    machine = platform.machine().lower()
    tested = machine in ("x86_64", "amd64") and platform.system() == "Linux"
    if not tested:
        notes.append(f"{platform.system()} {machine} is outside the tested setup: a DIFFERENT result is expected and is still a new row")
    if not shutil.which("python3.12"):
        stop.append("python3.12 not on PATH (the roll pins Python 3.12)")

    for name, want in RELEASE.items():
        p = repo / name
        if not p.is_file():
            stop.append(f"no {name} in {repo}")
        elif sha(p) != want:
            stop.append(f"{name} differs from the release this skill vouches for: wrong repo, a newer release, or an edited copy")
    roll = repo / "roll.py"
    if roll.is_file():
        missing = [h for h in REFERENCE.values() if h not in read(roll)]
        if missing:
            stop.append(f"roll.py's reference differs from this skill's ({len(missing)} of 6 hashes missing)")

    prov, tri = repo / "PROVENANCE.sha256", repo / "tritiary"
    if not prov.is_file() or not tri.is_dir():
        stop.append("PROVENANCE.sha256 or tritiary/ missing")
    else:
        lines = [l.split(None, 1) for l in read(prov).splitlines() if l.strip()]
        listed, bad = set(), []
        for digest, name in lines:
            rel = Path(name.lstrip("*").strip()).as_posix()
            listed.add(rel)
            f = tri / rel
            if ".." in Path(rel).parts or Path(rel).is_absolute() or not f.is_file() or sha(f) != digest:
                bad.append(rel)
        if bad:
            stop.append(f"{len(bad)} of {len(lines)} tritiary files fail PROVENANCE.sha256: {', '.join(bad[:5])}")
        extra = sorted(f.relative_to(tri).as_posix() for f in tri.rglob("*")
                       if (f.is_file() or f.is_symlink()) and f.relative_to(tri).as_posix() not in listed)
        if extra:
            stop.append(f"tritiary/ holds {len(extra)} file(s) PROVENANCE.sha256 doesn't list: {', '.join(extra[:5])}")
        notes.append(f"provenance: {len(lines) - len(bad)}/{len(lines)} OK, {len(extra)} unlisted")

    # Anything Python could import instead of the real thing, when roll.py runs from this folder.
    shadow = []
    for f in sorted(repo.iterdir()):
        if f.name == ".git":
            continue
        if f.is_file() and f.suffix in (".py", ".pth") and f.name not in TOP_LEVEL_PY:
            shadow.append(f.name)
        if f.is_dir() and f.name != "tritiary" and (f / "__init__.py").exists():
            shadow.append(f.name + "/")
    if (repo / ".venv").exists():
        shadow.append(".venv/ (make a fresh one; never reuse one that came with a download)")
    cached = sorted(str(f.relative_to(repo)) for f in repo.rglob("*")
                    if ".git" not in f.relative_to(repo).parts and ".venv" not in f.relative_to(repo).parts
                    and (f.name in CACHES or f.suffix in CACHE_SUFFIXES))
    if shadow:
        stop.append("files beside roll.py that Python could import in place of the real ones: " + ", ".join(shadow[:8]))
    if cached:
        stop.append(f"{len(cached)} compiled or cache file(s) present before the first run (clone fresh, or delete them): "
                    + ", ".join(cached[:5]))

    hits = []
    for f in [roll, *sorted(tri.rglob("*.py"))] if tri.is_dir() else [roll]:
        for m in NET.finditer(read(f)):
            hits.append(f"{f.relative_to(repo)}: {m.group(0).strip()}")
    if hits:
        stop.append("network or process calls found (read them before running): " + "; ".join(hits[:5]))

    here = Path(__file__).resolve()
    inside = repo == here or repo in here.parents
    skill = dict(preflight_sha256=sha(here),
                 skill_source="inside the repo it checks: it catches damage, not a deliberate edit of repo and skill together"
                 if inside else "installed separately from the repo: as trustworthy as the place you got it from")
    print(json.dumps(dict(go=not stop, tested_setup=tested, stop=stop, notes=notes, git_head=git_head(repo), skill=skill,
                          draw=draw()), indent=1))
    sys.exit(0 if not stop else 1)


if __name__ == "__main__":
    main()
