# When was the prereg frozen? (timing receipt, 2026-12-08/11)

`PREREG.md` in this folder is byte-identical to the file in the private tritiary commit `a1c829411aa5caba3b9f0768fc3fd25730105358`.
Check it yourself: `git hash-object PREREG.md` should print `8bdd844c992a1232ddd84550d41c712ec0c4f3dc` (git blob id), and `sha256sum PREREG.md` should give `865229e057536f181ae190a9ab5ccca3b7c92e4a2af31cb0e469167af99955f2`.

Timestamps (UTC, 2026-12-07), in order:
| time | what | who stamped it |
|---|---|---|
| 18:40:59 | commit a1c82941 created (author/committer date) | our own clock (self-asserted) |
| 18:41:01 | branch pushed to GitHub with a1c82941 as its head (repo activity API, `branch_creation`) | GitHub's server |
| 18:41:11.088 | PREREG.md (same sha256) uploaded to a Hugging Face storage bucket the jobs read from (`uploaded_at`) | Hugging Face's server |
| 18:41:11 | first machine (the Intel cloud VM) records its chip and starts | the machine's clock |
| 18:41:23–24 | the three Hugging Face jobs are created (`created_at`) | Hugging Face's server |
| 18:41:40 | the three Hugging Face machines record their chips and start | the machines' clocks |

One line in `PREREG.md` disagrees with this table. Its header says "written 2026-12-07 ~18:50Z before any exemplar run". That ~18:50Z was a rough time typed by hand into the file, and it is wrong: the commit holding the file is stamped 18:40:59 and was on GitHub at 18:41:01, ten seconds before the first machine started at 18:41:11. Read literally, ~18:50Z would put the bets after the runs began, so we say so here instead of editing the frozen file, which would change its hash.

Limit, stated plainly: the GitHub repository and the storage bucket are private. The two server stamps above were read by us from those services and copied here; a stranger cannot look them up independently today. Next time the prereg's hash goes to a public, server-stamped place before the first run.

Commit object of a1c82941 (as `git cat-file -p` prints it, signature omitted): tree 414187939362b7ac92e5ab5934e039062ef860cf, parent 48c3ec836a629ff300c7e323119a78804da97aa9, author/committer time 1796668859 (= 2026-12-07T18:40:59Z).
Blob ids in that commit: PREREG.md 8bdd844c…, cook.py 78be3bc5…, draw.py 836ae392… (= `code/draw_v1_as_run.py`; the later `code/draw.py` differs), box.sh e8e28064…, score.py f25f1a39… (= `code/score_as_preregistered.py`).
