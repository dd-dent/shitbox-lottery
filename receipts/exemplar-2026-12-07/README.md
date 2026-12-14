# Receipts: cross-vendor check, 2026-12-07

From the people who ran the check (see `../../PROVENANCE.md` for the two routes). Copied unchanged, except: comments were removed from the Python files in `code/kit/` and a few internal names there were replaced (listed in `../../PROVENANCE.md`); in `RESULTS.md`, the `[context:…]` line and one line under Bounds named internal teams and now don't, and the line under Files named the private storage bucket and now says what is and isn't here; in `code/score_as_scored.py`, line 2 named that bucket; in `EQUIVALENCE.txt`, line 2 named an internal tag. `PREREG.md` and the four scripts that `PREREG_TIMING.md` pins are byte-identical, so their git blob ids still check; they mention the teams that asked for and wrote parts of the check, and `PREREG.md` and `score_as_preregistered.py` name the storage bucket. Written before the runs: `PREREG.md`, each `DRAW.json`, and the scripts in `code/` named in `PREREG_TIMING.md`. Written after: `RESULTS.md`, `SCORE.json`, each box's `roll.txt`, `BOX_DONE.json` and `cells/`, plus `PREREG_plain.md`, `RESULTS_plain.md` (plain-language copies, 2026-12-08; the originals govern), `EQUIVALENCE.txt` (2026-12-08: the 19 files `roll.py` imports are the same at both code versions) and `PREREG_TIMING.md` (2026-12-11).

| Folder | Box | Chip |
|---|---|---|
| `4576749dd3/` | a cloud container | Intel Xeon, Emerald Rapids |
| `843116fadb/` | HF Jobs `cpu-upgrade` #1 | AMD EPYC 7R13 |
| `93230c885e/` | HF Jobs `cpu-upgrade` #2 | AMD EPYC 7R13 |
| `fcafa00f6a/` | HF Jobs `cpu-basic` | Intel Xeon Platinum 8375C, Ice Lake |

**Reading `roll.txt`:** these were printed by the earlier version of `roll.py`, whose "expected" column was an older reference measured with AVX-512 kernels (`02a6b1…`, 0.49666). So every line there says `DIFFERENT`. What matters is that all four boxes printed the *same* hashes, `241d60 ba8deb 8913de 78e78b 3c0618 c4c238` and 0.48775, which became the reference of the next `roll.py`, at 4 threads. Today's `roll.py` pins 1 thread and has its own reference; `../../README.md` says why.

The notes in curly braces at the top of `PREREG.md` and `RESULTS.md` (`{state:...}`, `&pattern:...`) are the authors' working notation. They carry no data. If the jargon gets in the way, read the `_plain.md` copies first.

**Reading `cells/`:** one folder per run the box trained. `frames.jsonl` has one line per checkpoint (17 per full run): `phash` is the first 16 hex digits of a sha256 over the weights, which is what bet B1 compares across boxes; the rest are the measurements the science bets score. `cell.json` is the run's summary.
