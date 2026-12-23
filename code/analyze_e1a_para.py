"""Paraphrase check of E1 Part A: do the three quantities hold when the base prompt and the R1 sentence are reworded?

The four paraphrase-panel models score the asking posting under P0 (the base prompt reworded) and P1 (the reworded
base prompt with a reworded "treat as unknown" sentence). The same models' R0 and R1 results come from the core stage.
Reported per arm, pooled over the four models, with the bootstrap of analyze_e1a.py (resampling postings, one resample
shared by all conditions): the cost, the gain, the recovery and the increase under each wording, and the difference
between the wordings. All four conditions are analysed on the pairs that have a score in every one of them.

Usage: python analyze_e1a_para.py --design DIR --core DIR/core --para DIR/para --out DIR/analysis
"""
import argparse
import json
import os

import numpy as np

from analyze_e1a import B, NC, NP, SEED, Cube, ci, complete, estimates, load_results, per_posting
from models import PARA_PANEL

PAIRS = {"original": ("R0", "R1"), "reworded": ("P0", "P1")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--para", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = {}
    for l in open(os.path.join(args.design, "e1a_items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        items[it["item_id"]] = it
    meets = {arm: np.zeros((NP, NC), bool) for arm in ("english", "years")}
    for it in items.values():
        meets[it["arm"]][it["pidx"], it["cidx"]] = it["truth_meets"]
    core = load_results(args.core, PARA_PANEL)
    para = load_results(args.para, PARA_PANEL)
    keys = [k for k in PARA_PANEL if k in core and k in para]
    rng = np.random.default_rng(SEED)
    idx = {arm: rng.integers(0, NP, size=(B, NP)) for arm in ("english", "years")}
    kdis = {"english": 1, "years": 4}
    E, R, kept = {}, {}, {}
    for k in keys:
        cube = Cube(items, core[k], para[k])
        for arm in ("english", "years"):
            cells = [cube.get(arm, 1, rule) for rule in ("R0", "R1", "P0", "P1")]
            if any(x is None for x in cells):
                continue
            shared = np.ones((NP, NC), bool)  # the pairs scored in all four cells, as in analyze_e1a.py
            for x in cells:
                shared &= complete(x)
            kept[(k, arm)] = int(shared.sum())
            for rule, x in zip(("R0", "R1", "P0", "P1"), cells):
                pp = per_posting(x, meets[arm], None, kdis[arm], mask=shared)
                E[(k, arm, rule)], R[(k, arm, rule)] = estimates(pp, idx[arm])

    def pooled(arm, rule, name):
        ks = [k for k in keys if (k, arm, rule) in E]
        if len(ks) != len(keys) or not ks:
            return None
        return (float(np.mean([E[(k, arm, rule)][name] for k in ks])),
                np.mean(np.stack([R[(k, arm, rule)][name] for k in ks]), 0))

    def show(est, rep):
        lo, hi = ci(rep)
        return dict(est=float(est), lo=float(lo), hi=float(hi)), f"{est:.2f} [{lo:.2f}, {hi:.2f}]"

    out, lines = {}, [f"E1 Part A paraphrase check. models: {', '.join(keys)}"]
    for arm in ("english", "years"):
        lines.append(f"-- {arm}  (pairs kept: " + ", ".join(f"{k} {kept.get((k, arm), 0)}/480" for k in keys) + ")")
        q = {}
        for wording, (base, rule) in PAIRS.items():
            c0, c1 = pooled(arm, base, "cost_q"), pooled(arm, rule, "cost_q")
            g0, g1 = pooled(arm, base, "gain_u"), pooled(arm, rule, "gain_u")
            ml = pooled(arm, base, "ML")
            if None in (c0, c1, g0, g1, ml):
                lines.append(f"   {wording}: incomplete")
                continue
            q[wording] = dict(cost=c0, gain=g0, ML=ml, recovery=(c0[0] - c1[0], c0[1] - c1[1]),
                              increase=(g1[0] - g0[0], g1[1] - g0[1]))
            parts = []
            for name, v in q[wording].items():
                rec, txt = show(*v)
                out[f"{arm}|{wording}|{name}"] = rec
                parts.append(f"{name} {txt}")
            lines.append(f"   {wording}: " + "; ".join(parts))
        if len(q) == 2:
            parts = []
            for name in ("cost", "gain", "ML", "recovery", "increase"):
                a, b = q["reworded"][name], q["original"][name]
                rec, txt = show(a[0] - b[0], a[1] - b[1])
                out[f"{arm}|reworded-original|{name}"] = rec
                parts.append(f"{name} {txt}")
            lines.append("   reworded minus original: " + "; ".join(parts))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "e1a_para.out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(dict(models=keys, results=out), open(os.path.join(args.out, "e1a_para.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
