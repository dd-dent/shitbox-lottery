"""Score the exemplar cook against PREREG.md. usage: python score.py ROOT [SPEND_USD]
ROOT = a folder of the exemplar records, like receipts/exemplar-2026-12-07/ (one dir per box: DRAW.json, roll.txt, cells/<cell>/{cell.json,frames.jsonl}, BOX_DONE.json).
SPEND_USD = HF Jobs bill for the exemplar jobs (from api/settings/billing/usage/jobs), for B7b. Prints and writes ROOT/SCORE.json."""
import glob, itertools, json, os, sys
import numpy as np
P = 97
CELLS = [f"p97_s{s}_i{i}_wd1.0" for s in (100, 101, 102, 103) for i in (100, 101)]
BETS = dict(B1=.88, B2=.88, B3=.93, B4=.85, B5=.60, B6=.50, B7a=.75, B7b=.90, B8=.85, L1=.50)
root = sys.argv[1]; spend = float(sys.argv[2]) if len(sys.argv) > 2 else None
boxes = {}
for dj in sorted(glob.glob(f"{root}/*/DRAW.json")):
    bd = os.path.dirname(dj); dr = json.load(open(dj)); cells = {}
    for cj in glob.glob(f"{bd}/cells/*/cell.json"):
        c = json.load(open(cj)); cells[c["cell"]] = [json.loads(l) for l in open(cj.replace("cell.json", "frames.jsonl"))]
    roll = None
    if os.path.exists(f"{bd}/roll.txt"):
        try: roll = json.loads(open(f"{bd}/roll.txt").readline())
        except Exception: roll = None
    done = json.load(open(f"{bd}/BOX_DONE.json")) if os.path.exists(f"{bd}/BOX_DONE.json") else None
    boxes[dr["box"]] = dict(draw=dr, cells=cells, roll=roll, done=done)
R = dict(boxes={b: dict(label=v["draw"]["label"], cpu=v["draw"]["cpu"], avx512f=v["draw"]["avx512f"], nproc=v["draw"]["nproc"],
                        draw_ts=v["draw"]["ts"], done=(v["done"] or {}).get("done"), cells=sorted(v["cells"])) for b, v in boxes.items()})
# B1: every cell's 17 keyframe param hashes identical on every box that cooked it; >= 2 chip vendors among the boxes
mism, compared = [], 0
for c in CELLS:
    seqs = {b: [f["phash"] for f in v["cells"][c]] for b, v in boxes.items() if c in v["cells"]}
    if len(seqs) >= 2:
        compared += 1
        if len({tuple(s) for s in seqs.values()}) > 1:
            ref = next(iter(seqs.values())); mism.append(dict(cell=c, first_diff_step=min(boxes[b]["cells"][c][i]["step"] for b, s in seqs.items() for i in range(len(s)) if s[i] != ref[i])))
vendors = {v["draw"]["vendor"] for v in boxes.values() if v["cells"]}
R["B1"] = dict(cells_compared=compared, mismatches=mism, vendors=sorted(vendors), pass_=compared == len(CELLS) and not mism and len(vendors) >= 2)
# science on the reference box: the first box (by label order) that cooked all 8 cells, Intel preferred
full = [b for b, v in boxes.items() if all(c in v["cells"] for c in CELLS)]
full.sort(key=lambda b: (boxes[b]["draw"]["vendor"] != "GenuineIntel", boxes[b]["draw"]["label"]))
ref = full[0] if full else None; R["science_box"] = ref
if ref:
    F = boxes[ref]["cells"]
    # DEVIATION (post-data, 2026-12-07 ~19:30Z): the tape's final keyframe is step 7999 (0-indexed last step), not 8000;
    # "8000" in PREREG means the final frame. Nothing else changed.
    at = lambda c, s, k: F[c][-1][k] if s == 8000 else next(f[k] for f in F[c] if f["step"] == s)
    b2 = [c for c in CELLS if min(f["expert_acc"] for f in F[c] if 500 <= f["step"] <= 8000) >= .99]
    R["B2"] = dict(n=len(b2), of=8, pass_=len(b2) >= 7)
    b3 = [c for c in CELLS if at(c, 8000, "agreement") > at(c, 500, "agreement")]
    R["B3"] = dict(n=len(b3), of=8, pass_=len(b3) >= 7)
    a8 = [at(c, 8000, "agreement") for c in CELLS]
    R["B4"] = dict(median=float(np.median(a8)), per_cell={c: round(at(c, 8000, "agreement"), 4) for c in CELLS}, pass_=.55 <= float(np.median(a8)) <= .94)
    J = lambda x, y: len(set(x) & set(y)) / max(1, len(set(x) | set(y)))
    K = {c: F[c][-1]["keys"] for c in CELLS}; sp = lambda c: c.split("_")[1]; ini = lambda c: c.split("_")[2]
    js = [J(K[x], K[y]) for x, y in itertools.combinations(CELLS, 2) if sp(x) == sp(y)]
    ji = [J(K[x], K[y]) for x, y in itertools.combinations(CELLS, 2) if ini(x) == ini(y)]
    R["B5"] = dict(J_same_split=float(np.mean(js)), J_same_init=float(np.mean(ji)), n_pairs=[len(js), len(ji)], final_keys=K,
                   pass_=float(np.mean(js)) - float(np.mean(ji)) >= .15)
    lad = {}
    for c in CELLS:
        fr = [f for f in F[c] if f["step"] >= 500]; fin = set(fr[-1]["keys"]); amp = {t["k"]: t["alpha"] for t in fr[-1]["top"]}
        arr = {}
        for k in fin:
            t = None
            for f in fr:
                t = (t if t is not None else f["step"]) if k in f["keys"] else None
            arr[k] = t
        order = sorted(fin, key=lambda k: (arr[k], -amp.get(k, 0)))
        if len(order) >= 2:
            x = (order[1] * pow(order[0], -1, P)) % P; lad[c] = dict(k1=order[0], k2=order[1], canon=min(x, P - x))
    R["B6"] = dict(cells_with_2nd_key=len(lad), ladder=sum(v["canon"] == 2 for v in lad.values()), detail=lad,
                   pass_=bool(lad) and sum(v["canon"] == 2 for v in lad.values()) >= len(lad) / 2)
    R["curves"] = {c: [[f["step"], round(f["agreement"], 4), f["nkeys"], round(f["expert_acc"], 4)] for f in F[c]] for c in CELLS}
dones = [v["done"]["done"] for v in boxes.values() if v["done"]]
R["B7a"] = dict(boxes_done=len(dones), last_done=max(dones) if dones else None,
                pass_=len(dones) == len(boxes) >= 4 and compared == len(CELLS) and max(dones) <= "2026-12-07T22:00:00Z")
R["B7b"] = dict(spend_usd=spend, pass_=None if spend is None else spend <= .25)
rolls = {b: (tuple(m[0][:6] for _, m in sorted(v["roll"]["marks"].items(), key=lambda kv: int(kv[0]))), v["roll"]["final_test"]) for b, v in boxes.items() if v["roll"]}
R["B8"] = dict(boxes=len(rolls), distinct=[list(x) for x in set(rolls.values())], pass_=len(rolls) == len(boxes) >= 4 and len(set(rolls.values())) == 1)
basic = [v["draw"]["cpu"] for v in boxes.values() if v["draw"]["label"].startswith("hf-cpu-basic")]
R["L1"] = dict(cpu_basic=basic, pass_=bool(basic) and all("EPYC 7R13" not in x for x in basic))
br = {k: (BETS[k] - (1.0 if R[k]["pass_"] else 0.0)) ** 2 for k in BETS if k in R and R[k].get("pass_") is not None}
R["brier"] = dict(per_bet={k: round(v, 4) for k, v in br.items()}, mean=round(float(np.mean(list(br.values()))), 4), n=len(br))
json.dump(R, open(f"{root}/SCORE.json", "w"), indent=1); print(json.dumps({k: v for k, v in R.items() if k != "curves"}, indent=1))
