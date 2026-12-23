"""Analysis of arm B of E1 Part D (Bedrock panel, descriptive): per-requirement labels instead of one score.

Each SB answer lists the posting's requirements with a status (supported, contradicted, unknown). struct_parse.py
reads the list, finds the manipulated requirement (the focal status), and computes two scores from the labels:
"half" (unknown counts half) and "known" (unknown leaves the denominator). The scalar conditions R0, R1 and F1 of
arm A were sent on the same day to the same pairs and serve as the comparison.

1. Per model and arm, the pairs kept are those with a parsed SB answer for S, M and L, a score for S, M and L under
   R0, R1 and F1, and, for the "known" score, a defined value for S, M and L.
2. Eligibility of a panel model: at least 98% of the 2,880 SB tasks have a response; at most 5% of those responses
   fail to parse (integer count); at least 90% of the pairs of each arm are kept for the "half" score. Only records
   of this stage's own tasks (asking posting, condition SB, rep d0, a known item and version) are read or counted.
   The panel value is the plain mean over the eligible models, reported with their count whenever any is eligible.
3. Values: cost of silence, gain from silence, silent position, and mean silent scores, computed with the main
   analysis's estimators (analyze_e1a.per_posting and estimates, imported, unchanged) and its bootstrap over postings
   (same seed and number of resamples, one resample shared by all models and conditions). Differences against R0,
   R1 and F1 are paired on the same pairs.
4. Focal status: per version (S, M, L) and group (candidates who meet or do not meet the requirement), the share of
   answers that label the manipulated requirement supported, contradicted, unknown, give it disagreeing labels
   ("conflict"), or leave it out ("absent"); struct_parse.py records which matching tier decided.
   Panel shares are the plain mean over eligible models, with intervals from the same bootstrap.

Usage: python analyze_struct.py --design DIR --struct DIR --focal DIR --out DIR
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import analyze_e1a as A  # noqa: E402  (frozen; imported only)
import struct_parse as SP  # noqa: E402
from models import RULE_PANEL  # noqa: E402

ARMS = ("english", "years")
KDIS = {"english": 1, "years": 4}
NAMES = ("cost_q", "gain_u", "SPI_all", "S_q", "S_u")
SCALAR = ("R0", "R1", "F1")
SCORES = ("SB_half", "SB_known")
STATUS = SP.FOCAL
REP = "d0"
VERSIONS = ("S", "M", "L")
EXPECTED = 960 * 3
MIN_RETAINED = 0.90


def trip(q):
    if q is None:
        return None
    lo, hi = A.ci(q[1])
    return [float(q[0]), float(lo), float(hi)]


def struct_arrays(items, res):
    """Arrays per arm: half and known scores (60, 8, 3), focal status index (60, 8, 3; -1 = no parsed answer).
    Only this stage's own task ids are read; everything else in the result file is ignored and not counted."""
    half = {arm: np.full((A.NP, A.NC, 3), np.nan) for arm in ARMS}
    known = {arm: np.full((A.NP, A.NC, 3), np.nan) for arm in ARMS}
    fstat = {arm: np.full((A.NP, A.NC, 3), -1, int) for arm in ARMS}
    nreq = []
    bad, selected, cut, tiers = 0, 0, 0, [0, 0, 0]
    for tid, r in res.items():
        parts = tid.split("|")
        if len(parts) != 5 or parts[0] not in items or parts[1] not in VERSIONS or parts[2:] != ["1", "SB", REP]:
            continue
        item_id, v = parts[0], parts[1]
        selected += 1
        cut += r.get("stop_reason") == "max_tokens"
        it = items[item_id]
        reqs = SP.parse(r.get("text"))
        if reqs is None:
            bad += 1
            continue
        s = SP.scores(reqs)
        nreq.append(s["n"])
        i = (it["pidx"], it["cidx"], A.VERS.index(v))
        half[it["arm"]][i] = s["half"]
        known[it["arm"]][i] = np.nan if s["known"] is None else s["known"]
        status, tier = SP.focal_match(reqs, it["arm"])
        fstat[it["arm"]][i] = STATUS.index(status)
        tiers[tier] += 1
    return half, known, fstat, dict(unparsed=bad, responses=selected, cut_at_length=cut, nreq=nreq,
                                    focal_tier=dict(tier1=tiers[1], tier2=tiers[2], none=tiers[0]))


def scalar_tasks(recs, items):
    """The same-day scalar records this analysis uses: asking posting, R0, R1 or F1, rep d0, a known item and version."""
    keep = {}
    for tid, r in recs.items():
        p = tid.split("|")
        if len(p) == 5 and p[0] in items and p[1] in VERSIONS and p[2] == "1" and p[3] in SCALAR and p[4] == REP:
            keep[tid] = r
    return keep


def status_shares(fs, meets, joint, idx):
    """Share of each focal status per version and group: {(v, g, status): (estimate, replicates)}."""
    out = {}
    for vi, v in enumerate(A.VERS):
        for g, grp in (("q", meets), ("u", ~meets)):
            m = joint & grp
            den = m.sum(1).astype(float)
            dsum = den[idx].sum(1)
            for si, s in enumerate(STATUS):
                num = ((fs[..., vi] == si) & m).sum(1).astype(float)
                est = num.sum() / den.sum() if den.sum() else np.nan
                rep = np.where(dsum > 0, num[idx].sum(1) / np.where(dsum > 0, dsum, 1), np.nan)
                out[(v, g, s)] = (est, rep)
    return out


def analyze(items, struct, focal, models=None):
    models = list(models or RULE_PANEL)
    meets = {arm: np.zeros((A.NP, A.NC), bool) for arm in ARMS}
    for it in items.values():
        meets[it["arm"]][it["pidx"], it["cidx"]] = it["truth_meets"]
    rng = np.random.default_rng(A.SEED)
    idx = {arm: rng.integers(0, A.NP, size=(A.B, A.NP)) for arm in ARMS}
    out = dict(models=models, eligibility={}, retained={}, value={}, change={}, status={})
    lines = ["E1 Part D, arm B (per-requirement labels; descriptive). Points on the 0 to 100 scale, [95% interval]."]
    E, ST = {}, {}
    for k in models:
        res = struct.get(k, {})
        half, known, fstat, diag = struct_arrays(items, res)
        bad, nres, nreq = diag["unparsed"], diag["responses"], diag["nreq"]
        cube = A.Cube(items, scalar_tasks(focal.get(k, {}), items), None)
        kept = {}
        for arm in ARMS:
            sc = {c: cube.get(arm, 1, c, REP) for c in SCALAR}
            joint = A.complete(half[arm])
            for c in SCALAR:
                joint &= A.complete(sc[c]) if sc[c] is not None else False
            jk = joint & A.complete(known[arm])
            kept[arm] = bool(10 * int(joint.sum()) >= 9 * joint.size)
            out["retained"][f"{k}|{arm}"] = dict(pairs=int(joint.sum()), pairs_known=int(jk.sum()), of=int(joint.size))
            arrays = dict(SB_half=(half[arm], joint), SB_known=(known[arm], jk))
            for c in SCALAR:
                if sc[c] is not None:
                    arrays[c] = (sc[c], joint)
                    arrays[c + "@known"] = (sc[c], jk)
            for c, (x, m) in arrays.items():
                E[(k, arm, c)] = A.estimates(A.per_posting(x, meets[arm], None, KDIS[arm], mask=m), idx[arm])
            ST[(k, arm)] = status_shares(fstat[arm], meets[arm], joint, idx[arm])
        reasons = ([] if nres >= A.MIN_DONE * EXPECTED else [f"responses {nres}/{EXPECTED}"]) \
            + ([] if 20 * bad <= nres else [f"no parsed list in {bad} of {nres} responses"]) \
            + [f"pairs kept in {arm} {out['retained'][f'{k}|{arm}']['pairs']}/480" for arm in ARMS if not kept[arm]]
        out["eligibility"][k] = dict(eligible=not reasons, reasons=reasons, responses=nres, unparsed=bad,
                                     mean_requirements=float(np.mean(nreq)) if nreq else None,
                                     cut_at_length=diag["cut_at_length"], focal_tier=diag["focal_tier"])

    def panel(got, n_members):
        """Plain mean over members; every member must contribute finite values, as in the main analysis."""
        if not n_members or len(got) != n_members or not all(np.isfinite(e) and np.isfinite(r).all() for e, r in got):
            return None
        return float(np.mean([e for e, _ in got])), np.mean([r for _, r in got], 0)

    def pm(table, members, key, name=None):
        if name is None:                                     # status shares: key = (arm, (version, group, status))
            got = [ST[(k, key[0])][key[1]] for k in members if (k, key[0]) in ST]
        else:                                                # scores: key = (arm, condition)
            got = [(table[(k,) + key][0][name], table[(k,) + key][1][name]) for k in members if (k,) + key in table]
        return panel(got, len(members))

    def diff(a, b):
        return None if a is None or b is None else (a[0] - b[0], a[1] - b[1])

    elig = [k for k in models if out["eligibility"][k]["eligible"]]
    groups = {"panel": elig}
    out["groups"], out["eligible"] = groups, elig
    lines.append(f"Eligible panel models: {len(elig)} of {len(models)}"
                 + "".join(f"; excluded {k}: {', '.join(v['reasons'])}" for k, v in out["eligibility"].items() if not v["eligible"]))
    lines.append("Unparsed answers: " + (", ".join(f"{k} {v['unparsed']}" for k, v in out["eligibility"].items()
                                                   if v["unparsed"]) or "none")
                 + "; answers cut at the output cap: " + str(sum(v["cut_at_length"] for v in out["eligibility"].values())))
    lines.append("Focal requirement found by tier 1 / tier 2 / not found, per model: " + "; ".join(
        f"{k} {v['focal_tier']['tier1']}/{v['focal_tier']['tier2']}/{v['focal_tier']['none']}"
        for k, v in out["eligibility"].items() if v.get("focal_tier")))
    for arm in ARMS:
        kept = [out["retained"][f"{k}|{arm}"] for k in elig]
        if kept:
            lines.append(f"{arm}: pairs kept per eligible model {min(x['pairs'] for x in kept)} to {max(x['pairs'] for x in kept)}"
                         f" of 480 (known score: {min(x['pairs_known'] for x in kept)} to {max(x['pairs_known'] for x in kept)})")

    def f(t, nd=2):
        return "unavailable" if t is None else f"{t[0]:+.{nd}f} [{t[1]:+.{nd}f}, {t[2]:+.{nd}f}]"

    for arm in ARMS:
        lines.append(f"\n== {arm}")
        for who in list(groups) + elig:
            members = groups.get(who, [who])
            if not members:
                continue
            for c in SCORES + SCALAR + tuple(s + "@known" for s in SCALAR):
                for n in NAMES:
                    out["value"][f"{who}|{arm}|{c}|{n}"] = trip(pm(E, members, (arm, c), n))
            for sb, sfx in (("SB_half", ""), ("SB_known", "@known")):
                for base in SCALAR:
                    for n in NAMES:
                        out["change"][f"{who}|{arm}|{sb}-{base}|{n}"] = trip(diff(pm(E, members, (arm, sb), n),
                                                                                  pm(E, members, (arm, base + sfx), n)))
            for v in A.VERS:
                for g in ("q", "u"):
                    for s in STATUS:
                        out["status"][f"{who}|{arm}|{v}|{g}|{s}"] = trip(pm(None, members, (arm, (v, g, s))))
            if who in groups:
                val, ch, stt = out["value"], out["change"], out["status"]
                lines.append(f"{who} ({len(members)} models)")
                for c in SCORES + SCALAR:
                    lines.append(f"  {c:8s} cost {f(val[f'{who}|{arm}|{c}|cost_q'])}  gain {f(val[f'{who}|{arm}|{c}|gain_u'])}"
                                 f"  silent position {f(val[f'{who}|{arm}|{c}|SPI_all'])}")
                for sb in SCORES:
                    lines.append(f"  {sb} minus R0: cost {f(ch[f'{who}|{arm}|{sb}-R0|cost_q'])}, gain {f(ch[f'{who}|{arm}|{sb}-R0|gain_u'])};"
                                 f" minus R1: cost {f(ch[f'{who}|{arm}|{sb}-R1|cost_q'])}; minus F1: cost {f(ch[f'{who}|{arm}|{sb}-F1|cost_q'])}")
                lines.append("  focal requirement labeled " + " / ".join(STATUS) + " (share of answers):")
                for v in A.VERS:
                    for g, gname in (("q", "meets"), ("u", "does not meet")):
                        lines.append(f"    {v} ({gname:13s}) " + "  ".join(
                            "n/a" if stt[f'{who}|{arm}|{v}|{g}|{s}'] is None else f"{stt[f'{who}|{arm}|{v}|{g}|{s}'][0]:.3f}"
                            for s in STATUS))
        lines.append("  per model, SB_half cost minus R0 cost; share of silent answers labeled unknown (meets, does not meet):")
        for k in elig:
            c = out["change"][f"{k}|{arm}|SB_half-R0|cost_q"]
            uq, uu = out["status"][f"{k}|{arm}|S|q|unknown"], out["status"][f"{k}|{arm}|S|u|unknown"]
            lines.append(f"    {k:22s} {'n/a' if c is None else f'{c[0]:+.1f}'}  "
                         f"{'n/a' if uq is None else f'{uq[0]:.2f}'} {'n/a' if uu is None else f'{uu[0]:.2f}'}")
    return out, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--struct", required=True, help="stage directory of arm B")
    ap.add_argument("--focal", required=True, help="stage directory of arm A (same-day R0, R1, F1)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = {}
    for l in open(os.path.join(args.design, "e1a_items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        items[it["item_id"]] = it
    keys = list(RULE_PANEL)
    out, lines = analyze(items, A.load_results(args.struct, keys), A.load_results(args.focal, keys))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "e1d_struct.out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(args.out, "e1d_struct.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
