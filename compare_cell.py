"""Compare one rerun cell of the long check with the receipts.

    python compare_cell.py out/p97_s100_i100_wd1.0

Reads your out/<cell>/frames.jsonl (written by receipts/exemplar-2026-12-07/code/cook.py) and compares the
weight hash at every checkpoint step you have with the same cell's frames.jsonl from every box in
receipts/exemplar-2026-12-07/ that ran it. A short run (EX_STEPS=1001) is compared at steps 0, 500 and 1000.
Uses only the standard library. Writes nothing.
"""
import json
import sys
from pathlib import Path

RECEIPTS = Path(__file__).resolve().parent / "receipts" / "exemplar-2026-12-07"


def hashes(frames_path):
    with open(frames_path) as f:
        return {r["step"]: r["phash"] for r in map(json.loads, f)}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    mine_dir = Path(sys.argv[1])
    cell = mine_dir.name
    mine = hashes(mine_dir / "frames.jsonl")
    boxes = sorted(RECEIPTS.glob(f"*/cells/{cell}/frames.jsonl"))
    if not boxes:
        sys.exit(f"no receipts for cell {cell!r}; the cells are p97_s{{100..103}}_i{{100,101}}_wd1.0")
    all_ok = True
    for path in boxes:
        box = path.parents[2].name
        chip = json.load(open(RECEIPTS / box / "DRAW.json"))["cpu"]
        ref = hashes(path)
        steps = sorted(s for s in mine if s in ref)
        diff = [s for s in steps if mine[s] != ref[s]]
        all_ok &= bool(steps) and not diff
        verdict = "match" if steps and not diff else ("DIFFERENT at steps " + ", ".join(map(str, diff)) if diff else "no common steps")
        print(f"{box}  {chip:<48} {len(steps):>2} steps compared  {verdict}")
    print()
    print("MATCH: bit-identical to every receipt box at every step compared." if all_ok
          else "DIFFERENT: please send your cell.json and frames.jsonl.")


if __name__ == "__main__":
    main()
