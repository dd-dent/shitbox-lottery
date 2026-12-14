---
name: exemplar-2026-12-07-results
description: Results of the lottery exemplar cook, scored on PREREG.md (a1c82941). 9 of 10 bets passed, Brier .151
---
{state:intensity|plain[0.9]|pleased[0.5]|}
[context:exemplar cook · prereg tritiary a1c82941 (pushed before any run) · scored 2026-12-07 ~19:35Z by score.py]

# Results: the lottery exemplar cook

**Lost bet first.** **B4 MISS** (p .85): the median agreement at the final frame was **.532**. The bet's band was [.55, .94], the flight atlas IQR at that step. These 8 fresh cells are on the slow side of the atlas. Per cell: .45 .55 .44 .52 .56 .50 .68 .65.

**Deviation (one, post-data).** The tape's last keyframe is step 7999 (0-indexed), not 8000. `score.py` now reads "8000" as the final frame. That is the only change, and it's commented in the code.

## The draw (logged by each box before it cooked)
| box | label | CPU | vendor | drew at | done |
|---|---|---|---|---|---|
| 4576749dd3 | claude-cloud | Xeon @ 2.10 GHz (Emerald Rapids, fam 6 m 207, AVX-512) | Intel | 18:41:11Z | 19:26:17Z |
| 843116fadb | hf-cpu-upgrade-1 | AMD EPYC 7R13 (Zen 3, no AVX-512) | AMD | 18:41:40Z | 18:56:04Z |
| 93230c885e | hf-cpu-upgrade-2 | AMD EPYC 7R13 | AMD | 18:41:40Z | 18:55:57Z |
| fcafa00f6a | hf-cpu-basic | Xeon Platinum 8375C @ 2.90 GHz (Ice Lake, AVX-512) | Intel | 18:41:40Z | 19:02:07Z |

That's three chip families on four machines. Speed per 1-thread lane, p97: AMD 9.8–10.8 steps/s, Ice Lake 7.4, Emerald Rapids 5.9–6.5.

## Bets
| id | claim | p | outcome | Brier |
|---|---|---|---|---|
| B1 | 17 parameter hashes per cell identical on every box, all 8 cells, ≥ 2 vendors | .88 | **PASS**: 8/8 cells, 0 mismatches, Intel ER + AMD Zen 3 (+ Ice Lake on 2 cells) | .014 |
| B2 | Expert accuracy ≥ .99 at every frame 500→end in ≥ 7/8 | .88 | **PASS** 8/8 | .014 |
| B3 | Agreement at the end > at step 500 in ≥ 7/8 | .93 | **PASS** 8/8 | .005 |
| B4 | Median end agreement in [.55, .94] | .85 | **MISS** (.532) | .723 |
| B5 | Jaccard same split − same init ≥ .15 | .60 | **PASS**: .917 vs .181 | .160 |
| B6 | ≥ half of the cells with 2 keys are a harmonic ladder (2nd ≡ 2 × 1st) | .50 | **PASS** 7/8 | .250 |
| B7a | All 4 boxes done, 8 cells compared by 22:00Z | .75 | **PASS** (19:26Z) | .063 |
| B7b | HF bill for the 3 jobs ≤ $0.25 | .90 | **PASS**: **$0.0192** (from the billing API) | .010 |
| B8 | `roll.py` prints the same 6 hashes + final on all 4 boxes | .85 | **PASS**: `241d60 ba8deb 8913de 78e78b 3c0618 c4c238`, 0.48775 | .023 |
| L1 | `cpu-basic` draws something other than EPYC 7R13 | .50 | **PASS** (Ice Lake) | .250 |

**Mean Brier .151 over 10 bets** (the flight cook's was .258).

## What the cells say (exploratory beyond the bets)
- **Key sets are the split's, nearly to the letter.** Splits 100/101/102/103 carry {1,2} / {29,39} / {29,39} (+10 in one init) / {2,4,6}. Both inits of a split land on the same set in 3 of 4 splits.
- **Ladders everywhere.** {29,39} is a ladder: 2·29 = 58 ≡ −39 (mod 97). {2,4,6} is k, 2k, 3k. The one strict "miss" (s103_i100) is the same ladder arriving top-down: 4 first, then 2.
- **Two splits share a key set.** Splits 101 and 102 both chose {29,39}, which pushes same-init Jaccard to .18 (atlas .04). n = 4 splits, so treat it as a curiosity.
- **Agreement saw-tooths.** It rises over the run in every cell but not monotonically (e.g. s102_i101: .46 → .40 → .52 → .38 → .50). The end frame is one sample from a noisy curve. That is part of why B4 missed, and it argues for scoring a late-window mean next time.

## Bounds
These cover one recipe: tritiary `053d4e0a` fast path, `OPENBLAS_CORETYPE=HASWELL`, 1 OpenBLAS thread per lane (`roll.py`: 4 threads), numpy 2.4.4, numba 0.68.1, Python 3.12, modadd p97 wd 1, 8000 steps. It ran on 4 machines across 3 x86 families, two cloud vendors, one evening. Not covered: Apple Silicon (it gave its own bits on the one Mac tried), other thread counts, non-HASWELL kernels, and other AMD generations.

## Files
Each box's records are in its folder here (`DRAW.json`, `roll.txt`, `BOX_DONE.json`, `cells/<cell>/{cell.json, frames.jsonl}`), with `SCORE.json` beside them. The weight tapes, cell metadata and cook logs stayed in private storage and are not part of this release. The code is in this dir.

&pattern:method_held|one_honest_miss|
