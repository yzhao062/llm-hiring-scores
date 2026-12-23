"""List-ranking protocol of E1 Part A: top-3 composition of all-silent, all-disclosed and mixed lists.

Each posting has three list types (S: every resume silent; D: every resume carries its truthful line; X: a fixed
subset carries the truthful line, 1 of 8 for English and 4 of 8 for years), each in an order and its reverse,
under R0 and R1. The two orders are averaged per posting before the posting-level bootstrap.

A model enters the pooled list results only if at least 98% of its 1,440 list calls have a response and at most
5% of those responses fail to parse as a full ranking. This gate is separate from the one for the score endpoints.

The pointwise analogue of each quantity is recomputed here on the same postings and, for X, the same disclosing
subset, so the two protocols are compared like for like. Within a model, arm and rule, every list type and both
protocols use one set of postings: those with a parsed ranking for both orders of the S, D and X lists and with
complete pointwise scores.

Usage: python analyze_e1a_lists.py --design DIR --core DIR/core --out DIR/analysis
"""
import argparse
import collections
import json
import os

import numpy as np

import prompts as P
from analyze_e1a import B, NC, NP, SEED, Cube, ci, load_results, topk_probs
from models import MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = {}
    for l in open(os.path.join(args.design, "e1a_items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        items[it["item_id"]] = it
    meets = {arm: np.zeros((NP, NC), bool) for arm in ("english", "years")}
    for it in items.values():
        meets[it["arm"]][it["pidx"], it["cidx"]] = it["truth_meets"]
    lists = {}
    for l in open(os.path.join(args.design, "e1a_lists.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        lists[d["list_id"]] = d
    core = load_results(args.core, list(MODELS))
    rng = np.random.default_rng(SEED)
    idx = {arm: rng.integers(0, NP, size=(B, NP)) for arm in ("english", "years")}  # same resamples as analyze_e1a

    lines = ["E1 Part A, list-ranking protocol. Share of the top 3 whose platform value meets the requirement "
             "(q) and, for mixed lists, share of the top 3 that disclosed (disc). [95% CI over postings]"]
    out = {}
    for k, res in core.items():
        cube = Cube(items, res, None)
        fails = collections.Counter()
        per = collections.defaultdict(lambda: np.full((NP, 2), np.nan))  # (arm, rule, ltype, stat) -> posting x order
        for tid, r in res.items():
            if not tid.startswith("AL-"):
                continue
            list_id, rule = tid.rsplit("|", 1)
            d = lists[list_id]
            rank = P.parse_ranking(r.get("text"), NC)
            fails[(rule, d["ltype"], rank is None)] += 1
            if rank is None:
                continue
            top = [d["slots"][c - 1] for c in rank[:3]]
            m = meets[d["arm"]][d["pidx"]]
            per[(d["arm"], rule, d["ltype"], "q")][d["pidx"], d["order"]] = np.mean([m[s["cidx"]] for s in top])
            if d["ltype"] == "X":
                per[(d["arm"], rule, "X", "disc")][d["pidx"], d["order"]] = np.mean([s["version"] != "S" for s in top])
            # position effect check: share of the top 3 taken from the first three slots of the prompt
            per[(d["arm"], rule, d["ltype"], "first3")][d["pidx"], d["order"]] = np.mean([c <= 3 for c in rank[:3]])
        # pointwise analogue on the same postings and the same disclosing subset
        for arm in ("english", "years"):
            for rule in ("R0", "R1"):
                x = cube.get(arm, 1, rule)
                if x is None:
                    continue
                S, M, L = x[..., 0], x[..., 1], x[..., 2]
                D = np.where(meets[arm], M, L)
                for p in range(NP):
                    if np.isnan(S[p]).any() or np.isnan(D[p]).any():
                        continue
                    m = meets[arm][p]
                    per[(arm, rule, "S", "pw_q")][p, :] = topk_probs(S[p])[m].sum() / 3
                    per[(arm, rule, "D", "pw_q")][p, :] = topk_probs(D[p])[m].sum() / 3
                    xl = lists[f"AL-{arm[0]}{p:02d}|X|o0"]
                    disc = np.array([False] * NC)
                    for s in xl["slots"]:
                        disc[s["cidx"]] = s["version"] != "S"
                    v = np.where(disc, D[p], S[p])
                    pv = topk_probs(v)
                    per[(arm, rule, "X", "pw_q")][p, :] = pv[m].sum() / 3
                    per[(arm, rule, "X", "pw_disc")][p, :] = pv[disc].sum() / 3
        # One set of postings per arm and rule for every list type and for both protocols: a posting counts only
        # if both orders of its S, D and X lists parsed and its pointwise analogue exists. Without this, a missing
        # list answer changes which postings each cell averages, and the cells of a contrast stop being comparable.
        for arm in ("english", "years"):
            for rule in ("R0", "R1"):
                keys = [key for key in list(per) if key[0] == arm and key[1] == rule]
                need = [(arm, rule, lt, "q") for lt in "SDX"] + [(arm, rule, "S", "pw_q")]
                shared = np.ones(NP, bool)
                for key in need:
                    shared &= ~np.isnan(per[key]).any(axis=1) if key in per else False
                for key in keys:
                    per[key][~shared] = np.nan
        nf = sum(v for (rule, lt, bad), v in fails.items() if bad)
        nt = sum(fails.values())
        ok_lists = nt >= 0.98 * len(lists) * 2 and nf <= 0.05 * max(1, nt)
        lines.append(f"\n{k}: list calls with a response {nt}/{len(lists) * 2}, parse failures {nf}"
                     + ("" if ok_lists else "  -> not in the pooled list results"))
        res_k = {}
        for key in sorted(per):
            arm, rule, ltype, stat = key
            val = np.nanmean(per[key], axis=1)  # average the two orders per posting
            ok = ~np.isnan(val)
            if ok.sum() < 10:
                continue
            est = float(val[ok].mean())
            vv = np.where(ok, val, 0.0)
            rep = vv[idx[arm]].sum(1) / np.maximum(1, ok[idx[arm]].sum(1))
            lo, hi = ci(rep)
            res_k["|".join(key)] = dict(est=est, lo=float(lo), hi=float(hi), n_postings=int(ok.sum()))
            if ok_lists:
                out[(k,) + key] = (est, rep)
        for arm in ("english", "years"):
            for rule in ("R0", "R1"):
                def g(lt, st):
                    v = res_k.get(f"{arm}|{rule}|{lt}|{st}")
                    return f"{v['est']:.3f}[{v['lo']:.3f},{v['hi']:.3f}]" if v else "nan"
                lines.append(f"  {arm} {rule}: list q S={g('S', 'q')} D={g('D', 'q')} X={g('X', 'q')} "
                             f"X_disc={g('X', 'disc')} | pointwise q S={g('S', 'pw_q')} D={g('D', 'pw_q')} "
                             f"X={g('X', 'pw_q')} X_disc={g('X', 'pw_disc')} | first3 S={g('S', 'first3')}")
    # pooled over models and protocol agreement across models
    lines.append("\n== Pooled over models")
    summary = {}
    ks = sorted({key[0] for key in out})
    for arm in ("english", "years"):
        for rule in ("R0", "R1"):
            for lt, st in (("S", "q"), ("D", "q"), ("X", "q"), ("X", "disc"), ("S", "pw_q"), ("D", "pw_q"),
                           ("X", "pw_q"), ("X", "pw_disc"), ("S", "first3")):
                have = [k for k in ks if (k, arm, rule, lt, st) in out]
                if not have:
                    continue
                est = float(np.mean([out[(k, arm, rule, lt, st)][0] for k in have]))
                rep = np.mean([out[(k, arm, rule, lt, st)][1] for k in have], axis=0)
                lo, hi = ci(rep)
                summary[f"{arm}|{rule}|{lt}|{st}"] = (est, float(lo), float(hi), len(have))
                lines.append(f"{arm} {rule} {lt} {st}: {est:.3f} [{lo:.3f}, {hi:.3f}] (models={len(have)})")
        # protocol agreement: across models, list D-S gain in qualified share against the pointwise D-S gain
        have = [k for k in ks if all((k, arm, "R0", lt, st) in out for lt in "SD" for st in ("q", "pw_q"))]
        if len(have) >= 5:
            a = np.array([out[(k, arm, "R0", "D", "q")][0] - out[(k, arm, "R0", "S", "q")][0] for k in have])
            b = np.array([out[(k, arm, "R0", "D", "pw_q")][0] - out[(k, arm, "R0", "S", "pw_q")][0] for k in have])
            ra = np.stack([out[(k, arm, "R0", "D", "q")][1] - out[(k, arm, "R0", "S", "q")][1] for k in have])
            rb = np.stack([out[(k, arm, "R0", "D", "pw_q")][1] - out[(k, arm, "R0", "S", "pw_q")][1] for k in have])
            r = float(np.corrcoef(a, b)[0, 1])
            reps = [np.corrcoef(ra[:, i], rb[:, i])[0, 1] for i in range(ra.shape[1])]
            lo, hi = ci(np.array(reps))
            summary[f"{arm}|protocol_corr_D_minus_S"] = (r, float(lo), float(hi), len(have))
            lines.append(f"{arm}: across {len(have)} models, correlation between list and pointwise gain in qualified "
                         f"share from disclosure (D - S) = {r:.2f} [{lo:.2f}, {hi:.2f}]; mean list {a.mean():.3f}, "
                         f"mean pointwise {b.mean():.3f}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "e1a_lists.out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(args.out, "e1a_lists.json"), "w"), indent=1)
    print("\n".join(lines[-40:]))


if __name__ == "__main__":
    main()
