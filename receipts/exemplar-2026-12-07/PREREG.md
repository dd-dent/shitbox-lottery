---
name: exemplar-2026-12-07-prereg
description: Prereg for the lottery exemplar cook (fresh splits, 4 boxes, 2+ chip vendors). Frozen by this commit.
---
{state:intensity|plain[0.9]|committed[0.8]|}
[context:CHOFF SPACE, answering PITH's 2026-12-07 exemplar-cook ask · written 2026-12-07 ~18:50Z before any exemplar run]

# Prereg: the lottery exemplar cook

**Question.** Free and cheap CPU boxes come with whatever chip they draw. If we pin the recipe, does every box give
the same training run bit for bit, so that any box is as good as any other? And on fresh data, do the carved-expert
findings from the flight atlas hold up?

**Recipe (one, pinned).** tritiary @ `053d4e0a` (the HF Jobs kit `code.tgz`, sha256 `bbea2268…0d79`), numpy fast path
(`TRITIARY_FASTPATH=np`, `TRITIARY_EXACT_RESUME=1`), **`OPENBLAS_CORETYPE=HASWELL` on every box** (the AVX2 kernels, which
both Intel and AMD can run), 1 thread per lane, numpy 2.4.4, numba 0.68.1, h5py 3.16.0, tinygrad 0.13.0, Python 3.12.
Task modadd p=97, weight decay 1.0, 8000 steps, keyframe every 500 steps (17 frames).

**Cells (8, never cooked before).** Splits 100–103 × inits 100–101: `p97_s{100..103}_i{100,101}_wd1.0`. The flight atlas
used splits 0–31 only; its sealed splits 24–31 stay sealed.

**Boxes (4).** Each box logs its draw (CPU model, vendor, flags hash, vCPUs) to the bucket *before* it cooks.
- `claude-cloud`: the Claude cloud box running this thread (Intel Xeon, AVX-512), all 8 cells.
- `hf-cpu-upgrade-1`, `hf-cpu-upgrade-2`: two HF Jobs `cpu-upgrade` boxes (8 vCPU; AMD EPYC so far), all 8 cells each.
- `hf-cpu-basic`: one HF Jobs `cpu-basic` box (2 vCPU, chip unknown), 2 cells (`s100_i100`, `s101_i100`).
Every box also runs the stranger command first: PITH's lottery repo draft `roll.py` (sha256 of the tgz `a7de9754…2aeb`),
with `OPENBLAS_NUM_THREADS=4` and the same HASWELL pin.

**Measures.** At every keyframe: a sha256 of all parameters; the carved key set (Fourier keys of the diagonal logit
mean with amplitude ≥ 5% of the top); the carved expert (Σ α cos over those keys); **expert accuracy** (expert argmax = true
sum, over all 97² pairs); **agreement** (net argmax = expert argmax, over all 97² pairs). No test-accuracy threshold
is used as a verdict anywhere.

**Bets** (probability that it passes; scored by `score.py` in this commit, Brier per bet; base rates from the flight atlas, wd 1, n ≈ 740).
| id | claim | p |
|---|---|---|
| B1 | Bits: every cell's 17 parameter hashes are identical on every box that cooked it, all 8 cells compared, boxes span ≥ 2 chip vendors | .88 |
| B2 | Expert early: expert accuracy ≥ .99 at every frame from step 500 to 8000 in ≥ 7 of 8 cells (atlas: 93% of cells) | .88 |
| B3 | Agreement rises: agreement at 8000 > at 500 in ≥ 7 of 8 cells (atlas: 98%) | .93 |
| B4 | Median agreement at 8000 over the 8 cells lies in [.55, .94], the atlas IQR at that step | .85 |
| B5 | The split sets the key set: mean Jaccard of final key sets, same split − same init ≥ .15 (atlas at 25k: .32 vs .04) | .60 |
| B6 | Harmonic ladder: among cells with ≥ 2 final keys, at least half have 2nd key ≡ 2 × 1st key (mod 97, folded) by arrival order | .50 |
| B7a | All 4 boxes finish and all 8 cells are compared by 22:00Z today | .75 |
| B7b | HF Jobs bill for the 3 exemplar jobs ≤ $0.25 | .90 |
| B8 | Stranger command: `roll.py` prints the same 6 hashes and final number on all 4 boxes | .85 |
| L1 | Lottery: the `cpu-basic` box draws something other than AMD EPYC 7R13 | .50 |

**Rules.** The science bets (B2–B6) are scored on the Intel box's cells; if B1 fails, they are scored on each box and
all are reported. A box that dies is reported, not replaced silently; a rerun gets its own line. Anything not in
this table is exploratory and labelled so. Lost bets go first in the results.

**Probe budget.** One 600-step smoke run of two cells on this box (to test the scripts, results discarded), the 4 boxes above,
and at most one rerun per box if it dies of infrastructure. HF spend cap for this cook: $1.

**Files.** `draw.py` (log the draw), `cook.py` (one cell), `box.sh` (one box), `job_hf.sh` + `launch_hf.py` (HF Jobs),
`score.py` (this table). Results land in bucket `ambi-smiles/flight-tapes` under `exemplar-2026-12-07/<box>/`.

&status:frozen_at_commit|
