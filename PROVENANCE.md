# Provenance

`tritiary/` holds 19 files (18 Python modules and one data file) from a private research codebase, tritiary, at commit `23cd3a0e` (2026-12-06). They are the modules Python actually imports when `roll.py` runs (traced 2026-12-07 with `sys.modules`). At that commit they were byte-identical to the code the 2026-12-07 cross-vendor check ran (tritiary `053d4e0a`); `receipts/exemplar-2026-12-07/EQUIVALENCE.txt` lists their digests at both commits.

**What we changed for publication, and how you can tell it didn't matter.** The research code's comments and docstrings were written for its authors: notes about internal tools, people and earlier experiments. For this release they were removed from every Python file in `tritiary/` and `receipts/exemplar-2026-12-07/code/kit/`, and each file starts with a one-line note saying so. Nothing else in those files changed, except as listed below. Two checks, run 2026-12-13:

- **Same program.** For each file not listed below, Python's parse tree of the published file equals the parse tree of the original with its docstrings dropped (`ast.dump`, line numbers ignored). Comments don't reach the parse tree, so this says the code is the same code.
- **Same bits.** The original files and the published ones give the same `roll.py` hashes at 1 thread, and the 1,001-step long-check rerun below matched every box that ran it on the published files, exceptions included.

Because the files changed, their digests no longer equal the ones in `EQUIVALENCE.txt` and the original `SHA256SUMS`; those record the code as it ran. `PROVENANCE.sha256` and `code/kit/SHA256SUMS` record the files as published. Check them here with:

```bash
cd tritiary && sha256sum -c ../PROVENANCE.sha256     # on macOS: shasum -a 256 -c
cd receipts/exemplar-2026-12-07/code/kit && sha256sum -c SHA256SUMS
```

The exceptions, none on a path the roll or the long check computes with:

- `tritiary/config.py` (both copies, so also the one `roll.py` imports): two error messages, for settings neither run uses, named people or internal roles; they now just state the rule.
- `tritiary/substrates/tinygrad_init_np.py`, `tinygrad_leg.py` and `tinygrad_ttsm.py` (both copies), and `tritiary/rng.py` and `tritiary/tape.py` in `code/kit/`: error messages, for paths neither run takes, named internal design notes; the names were taken out and the rest of each message kept. Only text inside those messages changed, which we checked by comparing the parse trees with every text value blanked.
- `tritiary/metallease.py`: replaced by a stub with the same names. The original coordinated GPU use between jobs on one Apple machine and did nothing on any other device; the stub does nothing on every device.
- `cell.py`: the upload step and its command-line entry point were removed. `cook.py` uses only `parse`, which is unchanged.
- `tritiary/substrates/tinygrad_hatch.py`, `tritiary/hatchery.py`, `tritiary/datahome.py`: error messages and one metadata hint named internal files, tools and decisions; they now say the same thing in general words. One metadata key that named an internal tool was dropped from the profiler record.
- `tritiary/taxonomy.yaml` (not imported by either run): one comment named a person.

Most of the code's length is paths this run never takes. Third-party packages imported during a roll: `numpy`, `numba` (and its `llvmlite`). Some module names mention tinygrad or torch, after the research code they came from; none of them import those packages here. `libm_apple_f32.py` and its data file are imported by `rng_native.py`, so they ship; they reproduce Apple's float32 math functions in plain numpy. We haven't traced which of their paths this run takes.

`roll.py` is new, written for this repo. It builds the trainer the same way the research code does, sets the three pinned settings, and compares against the reference. An earlier version of `roll.py`, at 4 OpenBLAS threads, printed one reference on all 4 boxes of the cross-vendor check (see `receipts/exemplar-2026-12-07/*/roll.txt`). The current version pins 1 thread, because OpenBLAS lowers the thread count on boxes with fewer CPUs and the 4-thread reference then came out different on 1- and 2-CPU boxes. Its reference was measured on 2026-12-13 on an Intel Xeon cloud box with 1, 2 and 4 usable CPUs, with the same bits each time. It sets the pins itself, checks full 16-digit hashes and the final accuracy, and calls a run a match only when the numba trainer ran with its compiler on.

`receipts/exemplar-2026-12-07/` comes from the people who ran the check, by two routes:

- **Their release bundle** (2026-12-11): `PREREG.md`, `PREREG_plain.md`, `PREREG_TIMING.md`, `RESULTS.md`, `RESULTS_plain.md`, `SCORE.json`, `EQUIVALENCE.txt` and `code/`. `code/kit/` is the training code at tritiary `053d4e0a` plus the helper `cell.py`, changed as described above. `code/box.sh`, `cook.py`, `draw_v1_as_run.py` and `score_as_preregistered.py` are unchanged and have the git blob ids that `PREREG_TIMING.md` lists for the prereg commit (`git hash-object <file>`); so is `PREREG.md`. `code/draw.py` and `code/score_as_scored.py` are the later versions, made after the runs. In `RESULTS.md` and `EQUIVALENCE.txt`, the names of internal teams and one internal tag were replaced with general words; the receipts README lists where.
- **The results storage** (private, on Hugging Face) where the boxes wrote their records: each box's `DRAW.json`, `roll.txt`, `BOX_DONE.json` and `cells/<run>/{cell.json, frames.jsonl}`, unchanged. The training records themselves (`tape.h5`, about 40 MB each) stay there.

Checked on 2026-12-11 on an Intel Emerald Rapids cloud container, Python 3.12, before the cleanup: the bundle's checksums and blob ids; `score_as_scored.py` run on a copy of these records rebuilds `SCORE.json` byte for byte; and a 1,001-step rerun of `p97_s100_i100_wd1.0` with the README's commands gave the same weight hashes at steps 0, 500 and 1000 (`b44420f7…`, `c6b26ab3…`, `13d49dfd…`) as all four boxes that ran it. Rechecked on 2026-12-13 on a fresh copy of this repo after the cleanup and the move to 1 thread, Intel Xeon @ 2.30GHz cloud container, Python 3.12.3, fresh venv from `requirements.txt`: `roll.py` matched all six reference hashes and 0.48616 with 2 usable CPUs, with 1 usable CPU, and with numba switched off and 8 threads asked for in the environment (it reset all three); and the same 1,001-step rerun matched all four boxes at steps 0, 500 and 1000.
