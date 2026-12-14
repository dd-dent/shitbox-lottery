# How we know: the method, and one evening's worked example

*As of 2026-12-11. Every number here comes from the files in [`receipts/exemplar-2026-12-07/`](receipts/exemplar-2026-12-07/). Bounds sit on the same line as the claim.*

## The method in five rules

1. **Pin the recipe until the chip stops mattering.** One code version, plus the few numeric settings that actually change the bits. We found ours by changing one environment setting at a time. Thread count is one (fix it). Between chips on x86, the only fork we've seen is which matrix kernels OpenBLAS picks: pin `OPENBLAS_CORETYPE=HASWELL` and Intel and AMD give one answer. Then any box is a good box, and the lottery only costs you speed.
2. **Log the draw before the run.** Each box writes down what chip it got before it trains. Which CPU you drew is a record, not a filter you apply afterwards.
3. **Bet before you look.** Write predictions with probabilities, plus the script that scores them, and commit them to git before the first real run. Score them at the end and report the lost bets first.
4. **Measure the mechanism, not a threshold.** Track what the network is actually doing over training, not a pass/fail like "test accuracy ≥ 0.99".
5. **A mismatch is a finding.** Hash the weights at every checkpoint on at least two chip vendors, and report what differs.

## The worked example: 2026-12-07, one evening

**Question.** Free and cheap CPU boxes come with whatever chip they draw. With the recipe pinned, does every box give the same training run bit for bit? And on fresh data, do earlier findings about *how* the network learns hold up?

**Setup.** Addition mod 97, weight decay 1.0, 8,000 steps, checkpoint every 500 steps (17 per run). 8 runs nobody had trained before: 4 data splits × 2 weight initializations. Pins: the HASWELL kernels, 1 OpenBLAS thread per run, and exact-resume mode on; this recipe also used h5py and tinygrad, which `roll.py` doesn't need. The bets ([PREREG.md](receipts/exemplar-2026-12-07/PREREG.md)) were committed before any run, after one 600-step smoke test of the scripts, discarded and named in the prereg. The commit (`a1c82941`) is in our private research repo; [PREREG_TIMING.md](receipts/exemplar-2026-12-07/PREREG_TIMING.md) lists the server stamps that put it before the first draw, which we read from private accounts and copied, and the git hash you can check the file against yourself.

### The draw, logged first

| Box | Chip | Vendor | Runs | Speed per 1-thread lane |
|---|---|---|---|---|
| a cloud container we already had | Xeon @ 2.10 GHz (Emerald Rapids, AVX-512) | Intel | 8 | 5.9 to 6.5 steps/s |
| HF Jobs `cpu-upgrade` #1 | EPYC 7R13 (Zen 3, no AVX-512) | AMD | 8 | 9.8 to 10.8 |
| HF Jobs `cpu-upgrade` #2 | EPYC 7R13 | AMD | 8 | 9.8 to 10.8 |
| HF Jobs `cpu-basic` | Xeon Platinum 8375C (Ice Lake, AVX-512) | Intel | 2 | 7.4 |

Three chip families on four machines. Each box's `DRAW.json` was written before it trained. vCPUs usable = the container's limit; the draw file's `nproc` and `mem_gb` are the host's totals (the `cpu-basic` box rents 2 vCPUs and reports 16). A later `code/draw.py` records both; the scored draw files came from `code/draw_v1_as_run.py`.

### The bets, lost one first

"p" is the probability we gave the bet before running. The Brier score is (p − outcome)², where outcome is 1 for pass and 0 for miss: 0 is a perfect call, 0.25 is a coin flip, 1 is confidently wrong.

Science bets (5 of 6):

| Bet | Claim | p | Outcome | Brier |
|---|---|---|---|---|
| **B4** | Median end agreement (see below) in [.55, .94], the middle half of earlier runs | .85 | **MISS: .532** | .723 |
| B1 | All 17 weight hashes identical on every box, all 8 runs, ≥ 2 vendors | .88 | Pass: 0 mismatches | .014 |
| B2 | The "expert" is ≥ 99% accurate from step 500 on, in ≥ 7 of 8 runs | .88 | Pass, 8/8 | .014 |
| B3 | Agreement is higher at the end than at step 500 in ≥ 7 of 8 runs | .93 | Pass, 8/8 | .005 |
| B5 | Runs on the same data split share frequencies more than runs from the same init. Measured as Jaccard overlap (shared ÷ total distinct); bet: gap ≥ .15 | .60 | Pass: .917 vs .181 | .160 |
| B6 | At least half the runs with 2+ frequencies have the 2nd at twice the 1st, mod 97, where k and 97−k count as the same frequency (so 29 and 39 qualify: 2 × 29 = 58 = 97 − 39) | .50 | Pass, 7/8 | .250 |

Logistics and draw bets (4 of 4):

| Bet | Claim | p | Outcome | Brier |
|---|---|---|---|---|
| B7a | All boxes done and compared by 22:00 UTC | .75 | Pass (19:26) | .063 |
| B7b | Rented compute for the 3 HF boxes ≤ $0.25 | .90 | Pass: $0.0192, from the bill | .010 |
| B8 | `roll.py` prints the same 6 hashes and final number on all 4 boxes | .85 | Pass | .023 |
| L1 | The cheapest box draws something other than AMD EPYC 7R13 | .50 | Pass (Ice Lake) | .250 |

**Mean Brier .151 over all 10 bets.** Our earlier, rougher pass scored .258 (see below).

**Why B4 missed.** Agreement rises over training in every run, but as a saw-tooth (one run: .46 → .40 → .52 → .38 → .50), so the last checkpoint is one noisy sample. Per run: .45 .55 .44 .52 .56 .50 .68 .65. Next time we'd score a late-window average, and we'd commit to that before running.

**One change after seeing data.** The last checkpoint is step 7999 (counted from 0), not 8000. The scoring script reads "8000" as the last checkpoint. That's the only change, and it's commented in the code.

### What the runs say (short)

Networks that learn modular addition end up doing it with a few sine/cosine frequencies. We read those frequencies off the trained network and build the **expert**: the answer you'd get from those frequencies alone. **Agreement** is how often the full network's answer equals the expert's, over all 97 × 97 inputs.

- The expert is right from step 500 in all 8 runs; the full network catches up to it slowly.
- The data split picks the frequencies, not the random init: both inits of a split land on the same set in 3 of 4 splits.
- Frequencies come in ladders (k, 2k, 3k, folded as in B6), sometimes arriving top-down. 4 splits is a small sample, so treat this as a lead, not a law.

### Bounds

One recipe; x86-64 with the AVX2 kernels pinned; 1 OpenBLAS thread per run (4 for `roll.py`); numpy 2.4.4, numba 0.68.1, Python 3.12; 4 machines, 3 chip families, 2 cloud vendors, one evening. **Not covered:** Apple Silicon and other ARM chips (one Mac gave its own bits), other thread counts, other kernel settings, other AMD generations, GPUs.

## Lost bets from before this method, kept on the record

The method above replaced a rougher first pass (2026-12-05 to 12-06). What that pass got wrong:

- Its reference hashes used AVX-512 kernels, so they held on Intel only, and AMD couldn't run them at all. The new reference above replaces them.
- Its large run lost 4 of its bets (Brier .258).
- One prereg went in late and partial, and the cross-chip checks had no prereg file.
- Speed guesses missed: about 100 steps/s per box guessed, 62 measured; a "≥ 2x faster" bf16 path came in near 1.5x.
- A "20x faster than PyTorch" line was actually against tinygrad, not PyTorch.
- It judged runs by a test-accuracy threshold, which rule 4 now forbids.

## What we are not claiming

- Not every chip: x86-64 with AVX2 only, 3 families so far.
- Not every setting: change the thread count or the kernel choice and the bits change.
- Not every recipe: two recipes checked.
- Not big models, not GPUs.
- Not that other training code does this. We haven't checked.

## Files

- [`receipts/exemplar-2026-12-07/PREREG.md`](receipts/exemplar-2026-12-07/PREREG.md): the bets, as committed before the runs.
- [`RESULTS.md`](receipts/exemplar-2026-12-07/RESULTS.md), [`SCORE.json`](receipts/exemplar-2026-12-07/SCORE.json): the scoring, as written by the people who ran it.
- `receipts/exemplar-2026-12-07/<box>/`: each box's `DRAW.json` (chip, logged before training) and `roll.txt` (its `roll.py` output).
- `receipts/exemplar-2026-12-07/<box>/cells/<run>/`: each run's `cell.json` (summary) and `frames.jsonl` (one line per checkpoint: weight hash, frequencies, expert accuracy, agreement). These are what the scorer reads.
- [`receipts/exemplar-2026-12-07/code/`](receipts/exemplar-2026-12-07/code/): the scripts that ran the 8 runs (`box.sh`, `draw_v1_as_run.py`, `cook.py`), both scorers, and the training code they import (`kit/`). The README says how to rerun and re-score.
- The full training records (about 40 MB per run) are not published yet; the per-box summaries and weight hashes are in `receipts/`.
