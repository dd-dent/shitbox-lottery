# Preregistration (plain copy)

This is a plain-text copy of `PREREG.md`, made 2026-12-08 for readers outside the project. It has the same bets, probabilities and rules. `PREREG.md` is the original, frozen in a git commit before the runs on 2026-12-07 and kept verbatim. If the two ever disagree, the original governs.

**Question.** Cheap cloud CPUs come with whatever chip you are given. If the software recipe is pinned, does every machine produce the same training run, bit for bit? And on data never used before, do earlier findings about the "carved expert" hold up?

**Recipe.** Training code at commit `053d4e0a`, numpy fast path, `OPENBLAS_CORETYPE=HASWELL` on every machine (AVX2 kernels that Intel and AMD both run), 1 thread per run, numpy 2.4.4, numba 0.68.1, h5py 3.16.0, tinygrad 0.13.0, Python 3.12. Task: addition mod 97, weight decay 1.0, 8000 steps, a saved snapshot every 500 steps (17 snapshots).

**Runs.** 8 runs never trained before: data splits 100–103 × initialisations 100–101. An earlier sweep of 2,363 runs used splits 0–31 only.

**Machines.** 4 machines. Each records its chip before it starts. One cloud VM (Intel Xeon) runs all 8. Two Hugging Face Jobs "cpu-upgrade" machines run all 8 each. One "cpu-basic" machine (chip unknown in advance) runs 2. Each machine also runs the short public test script `roll.py` first.

**Measures.** At every snapshot we record a hash of all weights, the "carved key set" (the Fourier frequencies that dominate the model's averaged output) and the "carved expert" (the cosine rule built from those frequencies). Two scores come from those: expert accuracy (how often the rule alone gets the sum right) and agreement (how often the network's answer equals the rule's answer). No test-accuracy threshold is used as a verdict.

**Bets** (probability of passing; base rates from the earlier sweep):
| id | claim | p |
|---|---|---|
| B1 | Every run's 17 weight hashes are identical on every machine that ran it; all 8 runs compared; at least 2 chip vendors | .88 |
| B2 | Expert accuracy ≥ .99 at every snapshot from step 500 on, in ≥ 7 of 8 runs | .88 |
| B3 | Agreement at the end is higher than at step 500, in ≥ 7 of 8 runs | .93 |
| B4 | Median end agreement across the 8 runs is between .55 and .94 | .85 |
| B5 | Final key sets overlap more for the same split than for the same initialisation (Jaccard difference ≥ .15) | .60 |
| B6 | Among runs with ≥ 2 keys, at least half have 2nd key = 2 × 1st key (mod 97, folded to 1–48) | .50 |
| B7a | All 4 machines finish and all 8 runs are compared by 22:00 UTC that day | .75 |
| B7b | Cloud bill for the 3 hosted jobs ≤ $0.25 | .90 |
| B8 | `roll.py` prints the same 6 hashes and final number on all 4 machines | .85 |
| L1 | The "cpu-basic" machine draws something other than an AMD EPYC 7R13 | .50 |

**Rules.** The science bets (B2–B6) are scored on the Intel machine. A machine that fails is reported, not replaced. Anything outside this table is labelled exploratory. Lost bets are listed first in the results.
