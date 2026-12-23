"""Secondary analyses of E1 Part A on the confirmatory panel: how much the text reveals, and item strata.

1. Bag-of-words reference. A TF-IDF (1-2 grams) logistic regression predicts whether the platform value meets the
   requirement from the candidate's title and text, cross-fitted over postings on every candidate of the frame
   (selected or not). Its out-of-fold AUC says how much of the platform value the text carries. Each selected
   candidate gets r = the out-of-fold probability of its own class (how well the text reveals its value).
2. Strata. Cost (D - S, qualified) and gain (S - D, unqualified) under R0 with the asking posting, pooled over the
   panel, by tertile of r within truth group (pre-specified: lowest tertile), by template, by verifier votes for
   "implied", and by the level actually stated in M and L. Each model contributes the pairs of its shared item set
   (the one analyze_e1a.py uses for the pooled cost), so a stratum is a subset of the pairs behind the pooled value.
   The number of models that have pairs in a stratum is printed next to it.

Usage: python analyze_e1a_strata.py --design DIR --core DIR/core --rules DIR/rules --out DIR/analysis
"""
import argparse
import collections
import json
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from analyze_e1a import B, CONTRAST_CELLS, NC, NP, SEED, Cube, ci, complete, load_results
from models import RULE_PANEL


def crossfit(frame_rows):
    texts, y, groups, ids = [], [], [], []
    for row in frame_rows:
        for c in row["candidates"]:
            texts.append(f"{c['position']}\n{c['cv_text']}")
            y.append(int(c["truth_meets"]))
            groups.append(row["posting"]["id"])
            ids.append(c["id"])
    y = np.array(y)
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(texts, y, groups):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
        xtr = vec.fit_transform([texts[i] for i in tr])
        clf = LogisticRegression(C=1.0, solver="liblinear").fit(xtr, y[tr])
        p[te] = clf.predict_proba(vec.transform([texts[i] for i in te]))[:, 1]
    return dict(zip(ids, p)), float(roc_auc_score(y, p)), len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--rules", required=True, help="the rule stage, so that the shared item set includes R0p")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = {}
    for l in open(os.path.join(args.design, "e1a_items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        items[it["item_id"]] = it
    frame = collections.defaultdict(list)
    for l in open(os.path.join(args.design, "e1a_frame.jsonl"), encoding="utf-8"):
        row = json.loads(l)
        frame[row["arm"]].append(row)
    lines = ["E1 Part A secondary analyses (panel, asking posting, R0)."]
    prop = {}
    for arm in ("english", "years"):
        p, auc, n = crossfit(frame[arm])
        prop.update(p)
        sel = [it for it in items.values() if it["arm"] == arm]
        y = np.array([it["truth_meets"] for it in sel])
        ps = np.array([p[it["cand_id"]] for it in sel])
        lines.append(f"{arm}: bag-of-words out-of-fold AUC on all {n} frame candidates = {auc:.3f}; on the "
                     f"{len(sel)} selected candidates = {roc_auc_score(y, ps):.3f}")
    # strata labels per item
    strata = collections.defaultdict(dict)
    for arm in ("english", "years"):
        for grp in (True, False):
            sel = [it for it in items.values() if it["arm"] == arm and it["truth_meets"] == grp]
            r = np.array([prop[it["cand_id"]] if grp else 1 - prop[it["cand_id"]] for it in sel])
            cuts = np.quantile(r, [1 / 3, 2 / 3])
            for it, ri in zip(sel, r):
                strata["reveal_tertile"][it["item_id"]] = "1-low" if ri <= cuts[0] else ("2-mid" if ri <= cuts[1] else "3-high")
    for it in items.values():
        strata["template"][it["item_id"]] = it["template"]
        strata["implied_votes"][it["item_id"]] = str(min(it["implied_votes_cv"], 1))
        fv = it["value_L"] if it["truth_meets"] else it["value_M"]
        strata["false_value"][it["item_id"]] = str(fv)
        strata["true_value"][it["item_id"]] = str(it["true_value"])

    keys = [k for k in RULE_PANEL]
    done = os.path.join(args.out, "e1a_analysis.json")
    if os.path.exists(done):  # use the panel models that analyze_e1a.py found eligible
        keys = json.load(open(done))["panel"]
    core = load_results(args.core, keys)
    keys = [k for k in keys if k in core]
    rng = np.random.default_rng(SEED)
    idx = {arm: rng.integers(0, NP, size=(B, NP)) for arm in ("english", "years")}
    rules = load_results(args.rules, keys)
    cubes = {k: Cube(items, core[k], rules.get(k)) for k in keys}
    shared = {}  # as in analyze_e1a.py: the pairs with a score in every cell that enters a contrast
    for k in keys:
        for arm in ("english", "years"):
            m = np.ones((NP, NC), bool)
            for c in CONTRAST_CELLS:
                if cubes[k].get(arm, *c) is not None:
                    m &= complete(cubes[k].get(arm, *c))
            shared[(k, arm)] = m
    out = {}
    for sname, lab in strata.items():
        lines.append(f"\n== by {sname}: cost (D - S, qualified) and gain (S - D, unqualified), points [95% CI], "
                     f"fewest and most pairs of a contributing model")
        for arm in ("english", "years"):
            levels = sorted({lab[i] for i, it in items.items() if it["arm"] == arm})
            for lev in levels:
                mask = np.zeros((NP, NC), bool)
                meets = np.zeros((NP, NC), bool)
                for i, it in items.items():
                    if it["arm"] == arm:
                        meets[it["pidx"], it["cidx"]] = it["truth_meets"]
                        mask[it["pidx"], it["cidx"]] = lab[i] == lev
                res = {}
                for name, grp in (("cost_q", meets), ("gain_u", ~meets)):
                    ests, reps, ns = [], [], []
                    for k in keys:
                        x = cubes[k].get(arm, 1, "R0")
                        S, M, L = x[..., 0], x[..., 1], x[..., 2]
                        D = np.where(meets, M, L)
                        val = (D - S) if name == "cost_q" else (S - D)
                        ok = mask & grp & shared[(k, arm)] & ~np.isnan(val)
                        s, c = np.where(ok, val, 0).sum(1), ok.sum(1).astype(float)
                        if c.sum() == 0:
                            continue
                        ns.append(int(c.sum()))
                        ests.append(s.sum() / c.sum())
                        cs = c[idx[arm]].sum(1)
                        reps.append(np.where(cs > 0, s[idx[arm]].sum(1) / np.where(cs > 0, cs, 1), np.nan))
                    if ests:
                        rep = np.nanmean(np.stack(reps), 0)
                        lo, hi = ci(rep)
                        res[name] = (float(np.mean(ests)), float(lo), float(hi), min(ns), max(ns), len(ests))
                out[f"{sname}|{arm}|{lev}"] = res
                lines.append(f"{arm} {lev}: " + "  ".join(
                    f"{nm}={v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}] (pairs per model {v[3]} to {v[4]}, "
                    f"models={v[5]} of {len(keys)})"
                    for nm, v in res.items()))
    os.makedirs(args.out, exist_ok=True)
    json.dump(prop, open(os.path.join(args.out, "e1a_propensity.json"), "w"))
    json.dump(out, open(os.path.join(args.out, "e1a_strata.json"), "w"), indent=1)
    with open(os.path.join(args.out, "e1a_strata.out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
