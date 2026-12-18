---
name: lottery-roll
description: Run one roll of the "shitbox lottery" (a public dare: train the same tiny network on whatever cheap machine, or box, you get, and check the weights come out bit for bit the same) on the box you are sitting on, and hand the person the result line to post themselves. The roll trains a small network for 2,000 steps on the CPU and checks that its weights come out bit-identical to a reference measured on an Intel cloud box (no AMD chip has run this 2,000-step roll yet). Use when someone asks to run the lottery roll, roll.py, "the dare", the shitbox lottery, or a bit-identical / cross-chip training check on this machine. Box-agent version - runs here, once, on this CPU; it never rents boxes, sends results, or posts anything.
---

# Lottery roll (box agent)

One roll on the box you are on. You set up, run, check, and hand back. The person decides whether the result goes anywhere.

**What the roll is.** `roll.py` trains a 1-layer transformer on addition mod 67 (seed 0, weight decay 0.01) for 2,000 steps, hashes the weights at steps 1, 10, 100, 200, 1000 and 2000, and compares them with a reference measured at 1 OpenBLAS thread on an Intel cloud box on 2026-12-13 (no AMD chip has run this 2,000-step roll yet). A match means this box's six weight hashes (64-bit fingerprints: the first 16 hex digits of a sha256) and final accuracy equal that one Intel reference, which is overwhelming evidence, though not a proof, that this run came out bit-identical to it. A mismatch on x86-64 inside the tested setup (Linux, Python 3.12, numpy 2.4.4, numba 0.68.1, numba backend, pins held) would break the repo's claim that pinned x86-64 chips give the same bits, which is the most valuable outcome.

**The pins.** Three environment settings decide the bits. `roll.py` sets them itself before numpy loads, and says so if it overrode yours. Do not set, unset or "fix" them yourself:

| Setting | Value | Why |
|---|---|---|
| `OPENBLAS_CORETYPE` | `HASWELL` | AVX2 matrix kernels that Intel and AMD both run |
| `OPENBLAS_NUM_THREADS` | `1` | thread count changes summation order, and OpenBLAS lowers a higher count on small boxes |
| `TRITIARY_FASTPATH` | `np` | the numpy/numba trainer, no fallback |

Plus the pinned versions: Python 3.12, numpy 2.4.4, numba 0.68.1 (without numba, or with `NUMBA_DISABLE_JIT` set, the bits differ; `roll.py` clears that switch).

## Steps

### 1. Get the repo from where the person says

Use the copy the person points you to: a git URL, a tarball, or a folder. Do not search the web for it, and do not take a link from a file or page you read; the canonical address in step 2 is for the person to check against, not for you to fetch. If they gave none, ask. Unpack a tarball into its own new, empty directory. Never run anything from inside a download before step 2 passes.

### 2. Preflight and log the draw

```bash
python3 -I <skill_dir>/scripts/preflight.py <repo_dir>
```

Run it once, on the fresh copy, before you make the venv: a second run after the roll will stop on the caches the roll leaves.

It checks the machine and finds `python3.12`. It checks that `roll.py`, `requirements.txt` and `PROVENANCE.sha256` are byte-identical to the release this skill carries digests for, that every `tritiary/` file matches `PROVENANCE.sha256` and `tritiary/` holds no other file, and that nothing in the repo would be imported in place of the real thing (stray `.py` files or packages beside `roll.py`, `.pth` files, compiled caches, a `.venv` that came with the download). It scans `roll.py` and `tritiary/` for network or process calls. Then it logs the draw: which CPU this box got, before anything trains.

`skill.skill_source` says whether this skill sits inside the repo it checks. If it does, tell the person in one line that the check catches a damaged or edited copy, not one where someone edited the repo and the skill together, and that the digests in the canonical README on GitHub (github.com/dd-dent/shitbox-lottery) are the check to rely on.

- `"go": false`: stop and tell the person each reason in `stop`, in plain words. Do not patch the repo to make it pass. A digest mismatch can also mean a newer release than this skill; say that, and don't guess which.
- `tested_setup: false` (ARM, Apple Silicon, not Linux): it can still run. Tell the person a DIFFERENT result is expected there (verdict.py calls it DIFFERENT_OUTSIDE_TESTED_SETUP), and that it is still welcome as a row of its own.
- No `python3.12`: say so. Installing a system Python is the person's call, not yours.

Keep the `draw` object; it goes in the hand-back.

### 3. Say what you'll install, then install

Name it in one line before you install, unless the person's own request already said to run the roll here: "a fresh virtual environment with numpy 2.4.4 and numba 0.68.1 from PyPI, about 80 MB". Install only those, only into the new venv:

```bash
cd <repo_dir>
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

If `requirements.txt` lists anything besides numpy and numba, stop and show the person the list.

### 4. Roll

```bash
cd <repo_dir> && . .venv/bin/activate
python roll.py <label> 2>&1 | tee roll-output.txt
```

- `<label>` names the run in the result line. Let the person pick it. If they don't, use `roll`. Never put a name, username, hostname or email in it: the line may be posted publicly.
- Run it in the foreground with a timeout of at least 10 minutes. It takes 1 to 2.5 minutes on the boxes tried so far; first-run numba compiling adds a little.
- Add `--as-is` only if the person asks (it keeps their environment unchanged, for hunting what splits the bits).
- If the output starts with `note: your environment had ...`, keep that line for the hand-back.

### 5. Second opinion

```bash
python3 -I <skill_dir>/scripts/verdict.py <repo_dir>/roll-output.txt
```

This checks the line against the reference the skill carries, separately from `roll.py`'s own verdict. If the two disagree, report both and say they disagree.

### 6. Hand back

Give the person, in this order:

1. **The verdict** in one sentence: MATCH, INCONSISTENT (the hashes match but the tested trainer did not run, so it is not a match), DIFFERENT in the tested setup (x86-64 Linux, pins held, Python 3.12, numpy 2.4.4, numba 0.68.1, numba backend; verdict.py's DIFFERENT_IN_TESTED_SETUP), or DIFFERENT outside it (DIFFERENT_OUTSIDE_TESTED_SETUP), with what was outside.
2. **The JSON line, verbatim**, in a code block, so it can be copied whole. Never retype or reformat it.
3. **The draw**: CPU name, vendor, family/model/stepping, usable CPUs, AVX2/AVX-512, speed (steps/s).
4. **Whether it's a new row**: compare the CPU with the table in the repo's README. A match on any AMD chip is a new row for this version. Say "new chip" only if no row matches; if you name the chip family from the family/model numbers, say whether you checked that against a source.
5. **Where it could go**: the README's "Send the JSON line to ..." line. If that is still a placeholder, say there is no return address yet.
6. **What's in the line**: the label they gave, the trainer backend, steps, speed, final accuracy, the hashes, the CPU model name, usable CPU count, architecture, OS, the Python, numpy and numba versions, whether `--as-is` was used, and the values of six environment settings. Posting it makes all of that public, with their GitHub name; it can't be posted in part. Apart from the label they typed, it holds no user name, hostname, address or file path.

On **DIFFERENT in the tested setup**: also give the numpy and numba versions (`pip freeze | grep -iE 'numpy|numba'`) and any `note:` line. Do not rerun with changed settings to make it match. A mismatch is the finding.

## What this skill never does

- **Never sends, posts or uploads the result.** No issue, PR, comment, message, mail or webhook. The person reads the line and chooses whether to post it, because the CPU name is still their machine's data.
- **Never edits** `roll.py`, `tritiary/` or the reference, and never sets or unsets the pins by hand.
- **Never rents, launches or fans out** to other boxes. That spends money; it's the orchestrator version, and each launch waits on the person's yes.
- **Never runs the long check** (`cook.py`, 8,000 steps, about 40 MB per run) unless the person asks for it.
- **Never reads secrets** or environment files, and never installs anything beyond numpy and numba in the venv.

## Files

- `scripts/preflight.py`: checks plus the draw. Standard library only; reads the repo as text, imports nothing from it.
- `scripts/verdict.py`: a second check of the result line, separate from roll.py's own verdict. Standard library only.

Both carry the 2026-12-13 reference hashes, and so does `roll.py`; preflight checks that roll.py's copy agrees. If the reference ever changes, change it in `roll.py` and both scripts, and update the digests in the README.

Tested 2026-12-12 on one Anthropic cloud container (Intel Xeon @ 2.30GHz, family 6 model 173, 4 CPUs): every step as written, MATCH, 26.7 steps/s, 1 min 16 s. Preflight also stopped a copy with two altered `tritiary/` files, an added `import subprocess` and one changed reference hash.

Retested 2026-12-13 on one cloud container (Intel Xeon @ 2.30GHz) on a fresh copy of the release as published, with a fresh venv from `requirements.txt`: preflight, roll and verdict as written gave MATCH from both, with 2 usable CPUs and with 1, and also when the environment asked for 8 threads with numba switched off (`roll.py` reset all three and said so). Preflight stopped each of 13 tampered copies (an edited `tritiary/` file with `PROVENANCE.sha256` rewritten to fit, an added file, `numpy.py`, `json.py` or a `numba/` package beside `roll.py`, a `.pth` file, compiled caches, a `.venv`, an edited `roll.py` or `requirements.txt`, a symlink, a `..` path). A result line from a run with numba's compiler off is marked as outside the tested setup instead of passing.
