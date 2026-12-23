"""Arm D of E1 Part D: does the shortlist difference survive score jitter? (main-run data only, no model calls)

The main run sent 600 pointwise calls a second time (asking posting, R0, rep r1): single resume versions of single
candidates, never a whole posting, so a second shortlist of all eight cannot be rebuilt. Instead, for every repeated
call whose posting has all eight S and D scores, the repeated score replaces the first score of that one resume
version, the other scores stay as they were, and the candidate's mixed-pool entry difference is computed before and
after the replacement with the main analysis's rule (k of the other seven disclose truthfully, every choice of the k
averaged, ties broken at random in exact expectation; k = 1 for English and 4 for years).

Reported per arm and group (candidates who meet the requirement: D minus S entry probability; who do not: S minus D),
pooled over the eligible panel models of the main run:
  n          repeated calls that enter (the version repeated is S or the candidate's truthful D)
  before     mean signed entry difference with the first scores
  after      the same with the one repeated score swapped in
  mean_abs   mean absolute change of the candidate's entry difference
  sign_flip  share of candidates whose entry difference changes sign (zero counted as its own sign)
These describe one-score jitter around single candidates; they are not a second estimate of the panel value.

Usage: python analyze_repeats.py --design DIR --core DIR --main-json FILE --out DIR
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import analyze_e1a as A  # noqa: E402  (frozen; imported only)
import prompts as P  # noqa: E402
from models import RULE_PANEL  # noqa: E402

KDIS = {"english": 1, "years": 4}


def entry_diff(s, d, i, k):
    """Mixed-pool entry probability of candidate i at D minus at S (k of the other seven disclose)."""
    focal, dmask = A.mixed_pool_design(k)
    rows = np.where(focal == i)[0]
    vs = np.where(dmask[rows], d[None, :], s[None, :])
    vs[:, i] = s[i]
    vd = vs.copy()
    vd[:, i] = d[i]
    return float(A.topk_probs_batch(vd)[:, i].mean() - A.topk_probs_batch(vs)[:, i].mean())


def analyze(items, core, eligible):
    out = {}
    rows = {}
    for k in eligible:
        cube = A.Cube(items, core.get(k, {}), None)
        rep = {}
        for tid, r in core.get(k, {}).items():
            p = tid.split("|")
            if len(p) == 5 and p[2] == "1" and p[3] == "R0" and p[4] == "r1":
                kind, val, _ = P.parse_score(r.get("text"))
                if kind == "score":
                    rep[(p[0], p[1])] = val
        for (item_id, v), val in rep.items():
            it = items[item_id]
            arm, pi, ci = it["arm"], it["pidx"], it["cidx"]
            x = cube.get(arm, 1, "R0")
            if x is None:
                continue
            meets = np.array([items_by_pos[(arm, pi, c)]["truth_meets"] for c in range(A.NC)])
            S, M, L = x[pi, :, 0], x[pi, :, 1], x[pi, :, 2]
            D = np.where(meets, M, L)
            if np.isnan(S).any() or np.isnan(D).any():
                continue
            dver = "M" if meets[ci] else "L"
            if v not in ("S", dver):
                continue
            before = entry_diff(S, D, ci, KDIS[arm])
            S2, D2 = S.copy(), D.copy()
            if v == "S":
                S2[ci] = val
            else:
                D2[ci] = val
            after = entry_diff(S2, D2, ci, KDIS[arm])
            sgn = 1.0 if meets[ci] else -1.0              # qualified: D minus S; unqualified: S minus D
            rows.setdefault((arm, "q" if meets[ci] else "u"), []).append((k, sgn * before, sgn * after))
    for (arm, g), lst in sorted(rows.items()):
        b = np.array([x[1] for x in lst])
        a = np.array([x[2] for x in lst])
        out[f"{arm}|{g}"] = dict(n=len(lst), models=len({x[0] for x in lst}), before=float(b.mean()),
                                 after=float(a.mean()), mean_abs=float(np.abs(a - b).mean()),
                                 sign_flip=float((np.sign(a) != np.sign(b)).mean()))
    return out


items_by_pos = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--main-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = {}
    for l in open(os.path.join(args.design, "e1a_items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        items[it["item_id"]] = it
        items_by_pos[(it["arm"], it["pidx"], it["cidx"])] = it
    main_json = json.load(open(args.main_json))
    eligible = [k for k in RULE_PANEL if main_json["eligibility"].get(k, {}).get("eligible")]
    out = analyze(items, A.load_results(args.core, eligible), eligible)
    lines = [f"E1 Part D, arm D: one-score replacement with the repeated call ({len(eligible)} eligible panel models). "
             "Entry differences in probability units (x100 = percentage points)."]
    for key, v in out.items():
        arm, g = key.split("|")
        lines.append(f"{arm:8s} {'meets' if g == 'q' else 'does not meet':14s} n={v['n']:4d} before {100 * v['before']:+.2f} "
                     f"after {100 * v['after']:+.2f}  mean |change| {100 * v['mean_abs']:.2f}  sign flips {v['sign_flip']:.3f}")
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, "e1d_repeats.json"), "w"), indent=1)
    with open(os.path.join(args.out, "e1d_repeats.out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
