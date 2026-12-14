"""Second opinion on one roll, independent of roll.py's own verdict. Standard library only.

    python3 -I verdict.py RESULT_LINE_FILE       # a file holding roll.py's JSON line (or its whole output)

Finds the JSON line, checks the six params hashes, the final test accuracy and the backend against the reference
this skill carries, and says whether the run was inside the tested setup. Prints one JSON object. Writes nothing.

Verdicts:
  MATCH                           hashes, final accuracy and backend all equal the reference
  INCONSISTENT                    hashes and accuracy match but the backend is not the tested one (or is missing):
                                  the tested trainer did not run, or the line was edited. Not a match.
  DIFFERENT_IN_TESTED_SETUP       a mismatch with every condition of the claim held. This would break the claim.
  DIFFERENT_OUTSIDE_TESTED_SETUP  a mismatch with some condition not held ("outside" lists which). Expected.
"""
import json, sys

REFERENCE = {"1": "c467aa740da727ef", "10": "810ce2f5e7d17217", "100": "3fd6d04ef9686228", "200": "68200b802652f11d",
             "1000": "bf7317f9f73b9a1b", "2000": "0016a2fb948b61de"}
REFERENCE_FINAL = 0.48616
BACKEND = "numpy-fast/numba"
PINS = {"OPENBLAS_CORETYPE": "HASWELL", "OPENBLAS_NUM_THREADS": "1", "TRITIARY_FASTPATH": "np"}
VERSIONS = {"numpy": "2.4.4", "numba": "0.68.1"}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    line = next((l for l in open(sys.argv[1]) if l.lstrip().startswith('{"label"')), None)
    if line is None:
        sys.exit("no JSON line starting with {\"label\" found")
    r = json.loads(line)
    marks = r.get("marks", {})
    diff = [s for s, h in REFERENCE.items() if (marks.get(s) or [None])[0] != h]
    final_ok = r.get("final_test") == REFERENCE_FINAL
    backend_ok = r.get("backend") == BACKEND
    env = r.get("env") or {}
    versions = r.get("versions") or {}
    outside = []
    if (r.get("machine") or "").lower() not in ("x86_64", "amd64"):
        outside.append(f"machine {r.get('machine')!r}")
    if r.get("os") != "Linux":
        outside.append(f"os {r.get('os')!r}")
    if r.get("as_is") is not False:
        outside.append("as_is not false")
    outside += [f"{k}={env.get(k)!r}" for k, v in PINS.items() if env.get(k) != v]
    for k in ("TRITIARY_FAST_NO_NUMBA", "NUMBA_DISABLE_JIT"):
        if env.get(k) is not None:
            outside.append(f"{k}={env.get(k)!r}")
    if not backend_ok:
        outside.append(f"backend {r.get('backend')!r}")
    if not str(r.get("python") or "").startswith("3.12."):
        outside.append(f"python {r.get('python')!r}")
    outside += [f"{k} {versions.get(k)!r}" for k, v in VERSIONS.items() if versions.get(k) != v]
    if not diff and final_ok:
        verdict = "MATCH" if backend_ok else "INCONSISTENT"
    elif not outside:
        verdict = "DIFFERENT_IN_TESTED_SETUP"
    else:
        verdict = "DIFFERENT_OUTSIDE_TESTED_SETUP"
    print(json.dumps(dict(verdict=verdict, hashes_different_at=diff, final_test=r.get("final_test"), final_ok=final_ok,
                          backend=r.get("backend"), backend_ok=backend_ok, in_tested_setup=not outside, outside=outside,
                          cpu=r.get("cpu"), steps_per_s=r.get("steps_per_s"), label=r.get("label")), indent=1))


if __name__ == "__main__":
    main()
