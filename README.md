# The shitbox lottery

**Rent the cheapest cloud box you can find. You don't get to choose its CPU. Train a neural network on it anyway, and see whether you get the same weights, bit for bit, as the reference.**

*Shitbox:* the cheapest box going. *The lottery:* you don't pick the CPU you get. *The bits:* the exact binary values of every trained weight; one flipped bit anywhere counts as different.

- **Claim:** one small training recipe gives bit-identical weights on Intel and AMD x86-64 chips. Its 8,000-step runs matched on 4 boxes from 3 chip families (Intel Emerald Rapids, Intel Ice Lake, AMD EPYC Zen 3) on 2026-12-07. `roll.py` is not that run: it's a different, shorter recipe (addition mod 67, 2,000 steps, about 2.5 minutes), and so far it has been rolled only on Intel (see [the table](#the-table)). The 8,000-step run is here too: [Rerun the long check](#rerun-the-long-check).
- **Number:** the 8,000-step cross-vendor check cost **$0.0192** in rented compute, for its three Hugging Face Jobs boxes, read from the bill. The fourth box was a cloud container we already had, so it isn't in that number. A roll costs whatever 2.5 minutes of your own box costs.
- **Command** (Linux on x86-64, Python 3.12; pip downloads about 80 MB, then the run takes about 2.5 minutes, numba's warm-up included):

```bash
# 1. a fresh copy
git clone https://github.com/dd-dent/shitbox-lottery && cd shitbox-lottery
# 2. a Python 3.12 environment
python3.12 -m venv .venv && . .venv/bin/activate
# 3. the pinned packages
pip install -r requirements.txt
# 4. the roll
python roll.py
```

Roll from a fresh clone. After a run, numba leaves compiled code in `__pycache__` folders and reuses it next time without checking where it came from, so a copy someone has already run isn't a clean roll (the skill below refuses one).

No `python3.12`? You can try the `python3` you have. If the install goes through, the roll still runs, but it ends by saying it was outside the tested setup, and a mismatch there doesn't count against the claim.

**Using Claude Code?** Open this folder and ask it to run the lottery roll. The skill in [`.claude/skills/lottery-roll/`](.claude/skills/lottery-roll/SKILL.md) checks the code against `PROVENANCE.sha256` before anything runs, runs the four numbered steps above, gets a second opinion on the result, and hands you the JSON line. It never posts anything; whether the line goes anywhere is up to you. Its checks catch a damaged or edited copy, but a skill that came inside the same download can't vouch for it independently, so clone from the address above. The digests the skill checks are listed under [Checking your copy](#checking-your-copy).

It trains for 2,000 steps, prints a JSON line and six hashes, and ends with a verdict. A params hash is the first 16 hex digits (64 bits) of a sha256 over all the weights at one step. If any bit of any weight differs, the hash almost certainly differs too, so matching hashes are overwhelming evidence of identical weights, though not a proof; they are what this check counts as a match. The reference it compares against (the first 6 of the 16 hex digits; the full ones are in `roll.py`):

```
params hash at step   1       10      100     200     1000    2000
                      c467aa  810ce2  3fd6d0  68200b  bf7317  0016a2
final test accuracy   0.48616
```

Yes, 0.49 is low. At 2,000 steps this small network hasn't learned the task yet. The roll checks that every box produces the *same* half-trained network, down to the last bit, not a good one. It's short so you can run it in about two and a half minutes.

**The dare:** run it on any x86-64 box. Every match adds a box to its row, and a chip that has no row yet adds a row; an AMD chip is the one we want most. If you match, your box reproduced this short training run to the last bit, by the hash check above, and you checked that yourself. If an x86-64 box inside the tested setup (Linux, Python 3.12, numpy 2.4.4, numba 0.68.1, numba backend, and these settings) gives different bits, you've broken our claim, and we want that most of all. Send the JSON line to this repo's issues: open a [new issue](https://github.com/dd-dent/shitbox-lottery/issues/new?template=roll.md), paste the line whole, and say which box it was (provider and instance type, if you know them). An issue carries your GitHub name, so we can credit your row and ask a follow-up if the bits differ.

---

## Why this matters

Cheap and free cloud compute is a lottery: each box lands on whatever CPU the provider has spare. Normally that's a problem, because floating-point results drift from chip to chip, so experiments get pinned to one machine you control.

We pinned the run instead of the machine. Three settings decide the bits here, and `roll.py` sets all three before anything loads (and tells you if it overrode yours):

| Setting | Value | Why |
|---|---|---|
| `OPENBLAS_CORETYPE` | `HASWELL` | Forces the AVX2 matrix kernels, which Intel and AMD both run. Left on auto, a chip with AVX-512 picks different kernels and different bits. |
| `OPENBLAS_NUM_THREADS` | `1` | Other thread counts sum in other orders and give other bits. OpenBLAS also quietly lowers the count to the CPUs a box has, so a higher pin gives different bits on small boxes. Every box can run 1 thread. |
| `TRITIARY_FASTPATH` | `np` | Selects the numpy/numba trainer in `tritiary/` and refuses to fall back to anything else. |

numba itself also matters: without it installed, or with its compiler switched off (`NUMBA_DISABLE_JIT`), the bits differ. `requirements.txt` pins it, and `roll.py` clears both switches that turn it off.

So far, with those pinned and inside the tested setup (x86-64 Linux, Python 3.12, numpy 2.4.4, numba 0.68.1, numba backend), the chip you draw has only changed your speed. Across the tested boxes and chip families, speed differed but the weight hashes did not, so there the cheapest box was as good as the best.

That opens up a kind of research that usually needs a lab: run hundreds of small training runs across whatever free or spare boxes you can get, and still compare them exactly.

## The table

`roll.py` (the 2,000-step recipe) with the settings above. The 4 boxes in the claim at the top ran the 8,000-step recipe, so they aren't rows here.

| Chip | Boxes | Hashes and final | Speed (steps/s) | When |
|---|---|---|---|---|
| Intel Xeon @ 2.30 GHz (a cloud container) | 1 | the reference, run with 1, 2 and 4 usable CPUs: same bits each time | 13 to 15 | 2026-12-13 |
| AMD, any | 0 | **open: no AMD box has rolled this version yet** | | |
| Apple Silicon | 1 | **different** (0.51607; run before the pins, on other kernels, so not a failure) | | 2026-12-07 |
| Other Intel, ARM servers | 0 | open | | |
| GPUs: NVIDIA (CUDA), Apple (MPS), AMD (ROCm); Moore Threads as a long shot | 0 | **pending: asked, not promised** | | asked 2026-12-08 |

**Not sure which row you are?** The JSON line has a `cpu` field. If it names an AMD chip, yours is the line we want most.

**Why the table is short.** The first version of `roll.py` pinned 4 threads. It matched on Emerald Rapids, Ice Lake and two EPYC 7R13 boxes on 2026-12-07 (those lines are in [`receipts/`](receipts/)), and on a fresh reader's Emerald Rapids box on 2026-12-08. But a box that shows fewer than 4 CPUs runs fewer threads whatever the pin says, and on 1 and 2 CPUs it gave different bits. Cheap boxes are often that small, so the pin moved to 1 thread and the reference with it.

**Why we expect AMD to match.** The long check ([below](#rerun-the-long-check)) already ran at 1 thread and matched on both vendors. Until an AMD box rolls this version, that's an expectation, not a row. The first AMD line is the most useful one you can send.

**GPUs and Macs.** The GPU row is a question we've put to the people who ran the check: whether bit-identical runs across GPU backends are reachable at all, and what it would take. Until they've measured it, it's an open column, not a claim. Apple Silicon was run before the settings were pinned, and doesn't use these x86 kernels anyway, so treat Macs as a different column, not a broken one.

## Limits

- **x86-64 only.** The long check was tested on Intel and AMD with AVX2; this `roll.py` has run on Intel only so far. Apple Silicon and other ARM chips give their own bits.
- **Two recipes here.** This roll is a 1-layer transformer on addition mod 67, seed 0, weight decay 0.01, 2,000 steps. A longer run with its own pins (addition mod 97, weight decay 1.0, 8,000 steps, 8 runs, 1 thread per run) was also bit-identical on the same chips; see [METHOD.md](METHOD.md). Its scripts are in this repo, and you can rerun it: see [Rerun the long check](#rerun-the-long-check) below.
- **Pinned versions.** Python 3.12, numpy 2.4.4, numba 0.68.1. Other versions are untested.
- **Small models on a toy task.** Nothing here says anything about large models or GPUs.

## How we know

We bet on the result before we ran it: ten bets with probabilities, committed to git before the first run. Six were about the science (five came in) and four about logistics and which chips we'd draw (all four came in). The lost bet and the rest of the method are on [METHOD.md](METHOD.md), with the per-box records in [`receipts/`](receipts/).

**How sure is "before"?** GitHub's server stamped the bets commit as pushed at 18:41:01Z on 2026-12-07, ten seconds before the first box drew its chip at 18:41:11Z. Hugging Face also stamped the file's upload at 18:41:11.088Z, but the first box logged its start only to the second, so that stamp can't show which came first. Both accounts are private, so we read those stamps and copied them into [`PREREG_TIMING.md`](receipts/exemplar-2026-12-07/PREREG_TIMING.md); you can't look them up yourself yet. One line inside `PREREG.md` gives a hand-typed time of ~18:50Z; that guess is wrong, and `PREREG_TIMING.md` explains it. What you *can* check is that the file here is the one in that commit: `git hash-object receipts/exemplar-2026-12-07/PREREG.md` prints `8bdd844c992a1232ddd84550d41c712ec0c4f3dc`. Next time, the bets' hash goes somewhere public before the first run.

## Rerun the long check

Everything the 2026-12-07 check ran is in [`receipts/exemplar-2026-12-07/code/`](receipts/exemplar-2026-12-07/code/): the training script `cook.py` and the scorers, unchanged, and the training code it imports (`code/kit/`: a helper, `cell.py`, and 38 files from the research codebase, with comments removed; see `PROVENANCE.md`). One full run (the bets call each of the 8 runs a *cell*) is 8,000 steps and took 13 to 23 minutes on the boxes we tried. A short version of the same run, 1,001 steps, takes a few minutes and checks the first three checkpoints. From the repo root, Linux x86-64, Python 3.12:

```bash
python3.12 -m venv .venv-cook && . .venv-cook/bin/activate
pip install -r requirements-cook.txt
export OPENBLAS_CORETYPE=HASWELL TRITIARY_FASTPATH=np TRITIARY_EXACT_RESUME=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
EX_STEPS=1001 PYTHONPATH=receipts/exemplar-2026-12-07/code/kit \
  python receipts/exemplar-2026-12-07/code/cook.py p97_s100_i100_wd1.0 out/
python compare_cell.py out/p97_s100_i100_wd1.0
```

`compare_cell.py` compares your weight hashes with the same run on every box that ran it, and ends with `MATCH` or `DIFFERENT`. Drop `EX_STEPS=1001` for the full 8,000 steps (17 checkpoints). The 8 runs are `p97_s{100,101,102,103}_i{100,101}_wd1.0`. Unlike `roll.py`, `cook.py` doesn't set the pins itself, so the `export` line matters. The claim is about the weights: each checkpoint's weight hash. Some numbers computed *from* the weights in `frames.jsonl` (a Fourier phase, `top[].phi`) can differ between Intel and AMD in the last printed digit; no bet uses them. It writes a training record of about 40 MB per full run into `out/`.

To re-score the bets from the per-box records (needs only numpy; the scorer writes its `SCORE.json` into the folder you give it, so give it a copy):

```bash
cp -r receipts/exemplar-2026-12-07 rescore && rm rescore/SCORE.json
python receipts/exemplar-2026-12-07/code/score_as_scored.py rescore 0.019174
cmp rescore/SCORE.json receipts/exemplar-2026-12-07/SCORE.json && echo same
```

`0.019174` is the bill in dollars, which the scorer can't see. `score_as_preregistered.py` is the scorer as it was committed with the bets; on these records it stops with a `StopIteration`, because it asks for a checkpoint at step 8000 and the last one is step 7999. That is the one change made after seeing the data, and `score_as_scored.py` is the scorer with that change.

## Checking your copy

The skill's preflight carries the first three digests (sha256) and stops on any difference; the last two are the skill's own scripts. Check them by hand with `sha256sum`, against this README on GitHub rather than a copy that came with your download:

```
4b0fffdd6e02306d9e5e0cbb2229e19827bfba924972a3526e3ea0eace7b81f1  roll.py
e13516894e0ac40fc564ca23160aadfe1ba4a60f00e0636763ea53804b1d300b  requirements.txt
3a1667af11e310ab22933a4ea5636098e9918b6aaf662cbe2756a1260852afbe  PROVENANCE.sha256
d2aa9f7230744827654afa9227df7063caa3201c0fba6064b55288812ce99cee  .claude/skills/lottery-roll/scripts/preflight.py
5d26c0ba28d8da5c63c673892eed8e94e7afd0479d7d2e557354d6f6f7cf326f  .claude/skills/lottery-roll/scripts/verdict.py
```

## What's in here

- `roll.py`: the experiment. Sets the three settings, trains, hashes, compares.
- `tritiary/`: the training code it imports (19 files: 18 Python modules and one data file), from a larger private research codebase, with its comments and docstrings removed; four of them also had internal names taken out of error messages that this run never reaches. Long, and mostly paths this run never takes; you don't need to read it. `PROVENANCE.md` says what changed and how we checked that the bits didn't.
- `compare_cell.py`, `requirements-cook.txt`: for rerunning the long check (above).
- `.claude/skills/lottery-roll/`: a Claude Code skill that runs one roll on the box it's on (preflight checks, the roll, a second verdict from its own script) and hands back the line for you to post. Standard-library Python only; it carries its own copy of the reference hashes.
- `.github/ISSUE_TEMPLATE/roll.md`: the form a new roll arrives on.
- `receipts/exemplar-2026-12-07/`: the cross-vendor check. The bets (`PREREG.md`, with a plain copy `PREREG_plain.md`, and `PREREG_TIMING.md`), the results (`RESULTS.md`, `RESULTS_plain.md`, `SCORE.json`), each box's records (one folder per box), and `code/`: the scripts that ran and scored it plus a fuller copy of the training code in `code/kit/` (38 files from the research codebase, plus the helper `cell.py`). The 19 files in `tritiary/` are a subset of those 38, byte for byte; the long check needs the rest.

[MIT License](LICENSE) · Ambivalence
