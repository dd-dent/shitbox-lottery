# Results (plain copy)

Plain-text copy of `RESULTS.md`, with the same numbers. The original is kept verbatim beside it.

**Lost bet first.** B4 missed (p .85). The median end agreement was .532, just below the .55–.94 band. Per run: .45 .55 .44 .52 .56 .50 .68 .65.

**One change made after seeing the data.** The final snapshot is step 7999 (steps count from 0), so "8000" in the bets was scored as the final snapshot. It's commented in the scoring code. Both versions of the scorer are included.

**Machines (each recorded its chip before starting).**
| machine | chip | vCPUs usable | started | finished (UTC, 2026-12-07) |
|---|---|---|---|---|
| cloud VM | Intel Xeon 2.10 GHz (Emerald Rapids, AVX-512) | 4 | 18:41:11 | 19:26:17 |
| HF cpu-upgrade #1 | AMD EPYC 7R13 (Zen 3, no AVX-512) | 8 | 18:41:40 | 18:56:04 |
| HF cpu-upgrade #2 | AMD EPYC 7R13 | 8 | 18:41:40 | 18:55:57 |
| HF cpu-basic | Intel Xeon Platinum 8375C (Ice Lake, AVX-512) | 2 | 18:41:40 | 19:02:07 |

Speed per single-thread run: AMD 9.8–10.8 steps/s, Ice Lake 7.4, Emerald Rapids 5.9–6.5. (The recorded chip files show host totals, 16 or 64 CPUs. The usable counts above come from each container's limits, checked 2026-12-08.)

**Bets.** 9 of 10 passed. Mean Brier score .151.
- **B1 passed:** 8 of 8 runs had identical weights at all 17 snapshots on Intel and AMD, and Ice Lake matched on its 2 runs. That's 0 mismatches across 3 chip families.
- **B2 passed** 8/8, and **B3 passed** 8/8.
- **B4 missed.**
- **B5 passed:** .917 same split vs .181 same initialisation.
- **B6 passed:** 7 of 8.
- **B7a passed** (all done 19:26), and **B7b passed** ($0.0192).
- **B8 passed:** `241d60 ba8deb 8913de 78e78b 3c0618 c4c238`, final 0.48775, on all 4 machines.
- **L1 passed** (Ice Lake).

**Exploratory.** Key sets follow the split: {1,2}, {29,39}, {29,39}, {2,4,6}. Two different splits picked the same set. The sets are "harmonic ladders": 2·29 ≡ −39 (mod 97). Agreement rises over training, but in a saw-tooth, not steadily.

**Limits.** These results cover one recipe on 4 machines from 3 x86 chip families, on one evening. Apple Silicon is known to give different bits. Other thread counts and other kernel settings are untested.
