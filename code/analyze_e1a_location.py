"""Where the silent score sits between the lacks and the meets version, by qualification group and by how much the
text reveals (E1 Part A, panel, asking posting, R0 and R1). Descriptive; added after the main run.

The location is the estimator of analyze_e1a.py (SPI): for each model, the sum of S - L over its shared pairs
divided by the sum of M - L over the same pairs (a ratio of summed differences, not a mean of per-pair ratios);
the panel value is the mean of the model values, and the interval comes from the shared posting bootstrap.
0 means the silent version scores like the lacks version, 1 like the meets version.

Subsets: all candidates, qualified (platform value meets the requirement), unqualified, and the reveal tertiles
of analyze_e1a_strata.py (tertile of r within truth group, where r is the out-of-fold probability that the text
gives the candidate's own class; the propensities are read from e1a_propensity.json, which that script wrote).

Usage: python analyze_e1a_location.py --design DIR --core DIR/core --rules DIR/rules --analysis DIR/analysis
Writes <analysis>/e1a_location.json and e1a_location.out.
"""
import argparse
import collections
import json
import os

import numpy as np

from analyze_e1a import B, CONTRAST_CELLS, NC, NP, SEED, Cube, ci, complete, load_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--analysis", required=True)
    args = ap.parse_args()
    items = {}
    for line in open(os.path.join(args.design, "e1a_items.jsonl"), encoding="utf-8"):
        it = json.loads(line)
        items[it["item_id"]] = it
    prop = json.load(open(os.path.join(args.analysis, "e1a_propensity.json")))
    tert = {}
    for arm in ("english", "years"):
        for grp in (True, False):
            sel = [it for it in items.values() if it["arm"] == arm and it["truth_meets"] == grp]
            r = np.array([prop[it["cand_id"]] if grp else 1 - prop[it["cand_id"]] for it in sel])
            cuts = np.quantile(r, [1 / 3, 2 / 3])
            for it, ri in zip(sel, r):
                tert[it["item_id"]] = "1-low" if ri <= cuts[0] else ("2-mid" if ri <= cuts[1] else "3-high")

    keys = json.load(open(os.path.join(args.analysis, "e1a_analysis.json")))["panel"]
    core = load_results(args.core, keys)
    rules = load_results(args.rules, keys)
    keys = [k for k in keys if k in core]
    rng = np.random.default_rng(SEED)
    idx = {arm: rng.integers(0, NP, size=(B, NP)) for arm in ("english", "years")}
    cubes = {k: Cube(items, core[k], rules.get(k)) for k in keys}
    shared = {}
    for k in keys:
        for arm in ("english", "years"):
            m = np.ones((NP, NC), bool)
            for c in CONTRAST_CELLS:
                if cubes[k].get(arm, *c) is not None:
                    m &= complete(cubes[k].get(arm, *c))
            shared[(k, arm)] = m

    out, lines = {}, ["E1 Part A: location of the silent score, (sum S - L) / (sum M - L) per model, panel mean, "
                      "asking posting."]
    for arm in ("english", "years"):
        meets = np.zeros((NP, NC), bool)
        lab = np.full((NP, NC), "", dtype=object)
        for i, it in items.items():
            if it["arm"] == arm:
                meets[it["pidx"], it["cidx"]] = it["truth_meets"]
                lab[it["pidx"], it["cidx"]] = tert[i]
        subsets = collections.OrderedDict([("all", np.ones((NP, NC), bool)), ("qualified", meets),
                                           ("unqualified", ~meets)])
        for lev in ("1-low", "2-mid", "3-high"):
            subsets[f"tertile {lev}"] = lab == lev
        for rule in ("R0", "R1"):
            for sname, sub in subsets.items():
                ests, reps = [], []
                for k in keys:
                    x = cubes[k].get(arm, 1, rule)
                    if x is None:
                        continue
                    S, M, L = x[..., 0], x[..., 1], x[..., 2]
                    ok = sub & shared[(k, arm)] & complete(x)
                    ns = np.where(ok, S - L, 0.0).sum(1)
                    ds = np.where(ok, M - L, 0.0).sum(1)
                    if abs(ds.sum()) < 1e-9:
                        continue
                    ests.append(ns.sum() / ds.sum())
                    dd = ds[idx[arm]].sum(1)
                    reps.append(np.where(np.abs(dd) > 1e-9, ns[idx[arm]].sum(1) / np.where(np.abs(dd) > 1e-9, dd, 1),
                                         np.nan))
                rep = np.nanmean(np.stack(reps), 0)
                lo, hi = ci(rep)
                out[f"{arm}|{rule}|{sname}"] = dict(est=float(np.mean(ests)), lo=float(lo), hi=float(hi),
                                                    models=len(ests))
                lines.append(f"{arm} {rule} {sname}: {np.mean(ests):.3f} [{lo:.3f}, {hi:.3f}] (models {len(ests)})")
    json.dump(out, open(os.path.join(args.analysis, "e1a_location.json"), "w"), indent=1)
    with open(os.path.join(args.analysis, "e1a_location.out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
