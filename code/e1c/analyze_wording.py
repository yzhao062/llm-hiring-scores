"""Analysis of the wording stage on the Bedrock panel (E1 Part C). Descriptive: the stage was added after the main run.

It asks whether the result of the main run for the "unknown" rule R1 (the cost of silence for qualified candidates
rises on the panel) holds for four other sentences that say the same thing (U1 to U4), with the base prompt unchanged.
The stage sent seven conditions on one day: R0, R0p and R1 again, and U1 to U4. Every comparison below is between
conditions of that day; the scores of the main run enter only the regression gate and the replication table.

The estimators are those of the main analysis, imported from analyze_e1a.py (a frozen file, never edited): the same
per-posting statistics, the same bootstrap over postings with the same seed, and the same panel mean, to which every
eligible panel model must contribute.

1. Regression gate. From the main run's files alone, on the main analysis's own item sets, the script recomputes
   sixteen panel values and compares estimate and interval with the main run's analysis file. A mismatch stops it.
2. Item set. Per model and arm: the pairs with a score for S, M and L under all seven conditions of the stage.
3. Eligibility of a panel model: eligible in the main run; at least 98% of the stage's tasks have a response; at
   most 5% of those responses lack a score (integer count); at least 90% of the pairs of each arm are kept. With
   fewer than ten eligible models no panel label is given.
4. For R1 and each wording: cost, gain, silent position and mean silent scores, and the change of each against R0
   and against R0p; for each wording also against R1. The change of the cost gets a label from its two intervals:
     up_both / down_both                  both lie above (below) zero
     up_vs_R0_only / down_vs_R0_only      separated from no rule, not from the unrelated sentence
     not_separated                        both include zero
     mixed                                separated from the unrelated sentence only, or in opposite directions
     unavailable                          an eligible model has no estimate
   The two directions are also stored as a pair of signs, so a "mixed" label never hides the direction against R0.
   Labels are given for the panel, for the panel without gpt-oss 120B (the model with the largest R1 change in the
   main run), and for each model; the per-model labels are counted.
5. Outcome per arm, by the rule fixed in the plan before the run (arm_outcome below).
6. Replication. For R0, R0p and R1: the panel value of this stage minus that of the main run on the same prompts,
   and the R1 contrasts of both dates side by side. Reported, not used as a gate.

Usage: python analyze_wording.py --design DIR --core DIR --rules DIR --wording DIR --out DIR --main-json FILE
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

RESENT = ["R0", "R0p", "R1"]
WORDINGS = ["U1", "U2", "U3", "U4"]
CONDS = RESENT + WORDINGS
REP = "w0"                           # rep field of every task id of this stage
ARMS = ("english", "years")
NAMES = ("cost_q", "gain_u", "SPI_all", "S_q", "S_u")
DOMINANT = "gpt-oss-120b"
WITHOUT = "panel_without_" + DOMINANT
KDIS = {"english": 1, "years": 4}    # as in analyze_e1a.main
EXPECTED = 960 * 3 * len(CONDS)
MIN_RETAINED = 0.90                  # share of an arm's pairs a model must keep (tested as 10 * kept >= 9 * all)
GATE = (("C1_cost_q", "R0", None, "cost_q"), ("C2_recovery", "R0", "R1", "cost_q"),
        ("placebo_recovery", "R0", "R0p", "cost_q"), ("recovery_vs_placebo", "R0p", "R1", "cost_q"),
        ("C3_unqualified_increase", "R1", "R0", "gain_u"), ("R0|SPI_all", "R0", None, "SPI_all"),
        ("R1|SPI_all", "R1", None, "SPI_all"), ("R1-R0|SPI_all", "R1", "R0", "SPI_all"))


def trip(q):
    if q is None:
        return None
    lo, hi = A.ci(q[1])
    return [float(q[0]), float(lo), float(hi)]


def sign(t):
    """+1 or -1 when the interval lies above or below zero, 0 when it includes zero, None when there is no interval."""
    if t is None or not all(np.isfinite(v) for v in t):
        return None
    return 1 if t[1] > 0 else -1 if t[2] < 0 else 0


def cost_label(t0, tp):
    """Label of a cost change from its interval against no rule (t0) and against the unrelated sentence (tp). The
    direction against no rule is never dropped: a fall against R0 alone is down_vs_R0_only, not a null."""
    s0, sp = sign(t0), sign(tp)
    if s0 is None or sp is None:
        return "unavailable"
    if s0 == sp:
        return {1: "up_both", -1: "down_both", 0: "not_separated"}[s0]
    if sp == 0:
        return "up_vs_R0_only" if s0 > 0 else "down_vs_R0_only"
    return "mixed"                       # separated from the unrelated sentence only, or in opposite directions


def arm_outcome(signs):
    """Outcome of one arm from the signs of the cost changes. signs: {group: {condition: (s0, sp) or None}} for the
    groups "panel" and WITHOUT (None in place of a group that cannot be formed) and the conditions R1, U1 to U4.
      narrow          a wording lowers the cost against no rule, on the panel or on the panel without gpt-oss 120B
      unavailable     no such fall, and a label needed for the rule is missing
      same_direction  R1 and at least three wordings, the same ones in both groups, rise against both baselines
      other           everything else; reported wording by wording
    """
    groups = [g for g in ("panel", WITHOUT) if signs.get(g)]
    if any(signs[g].get(c) is not None and signs[g][c][0] < 0 for g in groups for c in WORDINGS):
        return "narrow"
    if len(groups) < 2 or any(signs[g].get(c) is None for g in groups for c in ["R1"] + WORDINGS):
        return "unavailable"
    rising = [c for c in WORDINGS if all(signs[g][c] == (1, 1) for g in groups)]
    if len(rising) >= 3 and all(signs[g]["R1"] == (1, 1) for g in groups):
        return "same_direction"
    return "other"


def analyze(items, core, rules, wording, main_json=None, models=None):
    """core, rules, wording: {model: {task_id: record}} as returned by analyze_e1a.load_results."""
    models = list(models or RULE_PANEL)
    meets = {arm: np.zeros((A.NP, A.NC), bool) for arm in ARMS}
    for it in items.values():
        meets[it["arm"]][it["pidx"], it["cidx"]] = it["truth_meets"]
    rng = np.random.default_rng(A.SEED)
    idx = {arm: rng.integers(0, A.NP, size=(A.B, A.NP)) for arm in ARMS}
    out = dict(models=models, eligibility={}, retained={}, gate={}, value={}, change={}, label={}, signs={}, counts={},
               outcome={}, replication={})
    lines = ["E1 Part C, wording stage on the Bedrock panel (descriptive). Points on the 0 to 100 scale, [95% interval]."]
    E_main, E, E_old, E_new = {}, {}, {}, {}                # (model, arm, condition) -> (estimates, replicates)
    for k in models:
        if k not in core:
            out["eligibility"][k] = dict(eligible=False, reasons=["no main-run results"])
            continue
        new = wording.get(k, {})
        bad = sum(P.parse_score(r.get("text"))[0] != "score" for r in new.values())
        merged = dict(rules.get(k, {}))
        merged.update(new)
        cube = A.Cube(items, core[k], merged)
        kept = {}
        for arm in ARMS:
            shared = np.ones((A.NP, A.NC), bool)
            for c in A.CONTRAST_CELLS:
                if cube.get(arm, *c) is not None:
                    shared &= A.complete(cube.get(arm, *c))
            old = {r: cube.get(arm, 1, r) for r in RESENT}
            cur = {c: cube.get(arm, 1, c, REP) for c in CONDS}
            for r in RESENT:
                if old[r] is not None:
                    E_main[(k, arm, r)] = A.estimates(A.per_posting(old[r], meets[arm], None, KDIS[arm], mask=shared), idx[arm])
            joint = np.ones((A.NP, A.NC), bool)
            for c in CONDS:
                joint &= A.complete(cur[c]) if cur[c] is not None else False
            both = joint & shared                           # pairs usable at both dates, for the replication table
            kept[arm] = bool(10 * int(joint.sum()) >= 9 * joint.size)   # at least 90% of the pairs, in integers
            out["retained"][f"{k}|{arm}"] = dict(pairs=int(joint.sum()), of=int(joint.size), meets=int((joint & meets[arm]).sum()),
                                                 also_in_main_set=int(both.sum()))
            for c in CONDS:
                if cur[c] is not None:
                    E[(k, arm, c)] = A.estimates(A.per_posting(cur[c], meets[arm], None, KDIS[arm], mask=joint), idx[arm])
            for r in RESENT:
                if old[r] is not None and cur[r] is not None:
                    E_old[(k, arm, r)] = A.estimates(A.per_posting(old[r], meets[arm], None, KDIS[arm], mask=both), idx[arm])
                    E_new[(k, arm, r)] = A.estimates(A.per_posting(cur[r], meets[arm], None, KDIS[arm], mask=both), idx[arm])
        main_ok = True if main_json is None else bool(main_json["eligibility"].get(k, {}).get("eligible"))
        reasons = ([] if main_ok else ["not eligible in the main run"]) \
            + ([] if len(new) >= A.MIN_DONE * EXPECTED else [f"responses {len(new)}/{EXPECTED}"]) \
            + ([] if 20 * bad <= len(new) else [f"no score in {bad} of {len(new)} responses"]) \
            + [f"pairs kept in {arm} {out['retained'][f'{k}|{arm}']['pairs']}/480" for arm in ARMS if not kept[arm]]
        out["eligibility"][k] = dict(eligible=not reasons, reasons=reasons, responses=len(new), without_score=bad,
                                     cut_at_length=sum(r.get("stop_reason") == "max_tokens" for r in new.values()),
                                     more_than_one_try=sum((r.get("tries") or 1) > 1 for r in new.values()))

    def pm(table, members, arm, cond, name):
        """Panel mean as in the main analysis: every member must contribute finite values, or there is no value."""
        got = [(table[(k, arm, cond)][0][name], table[(k, arm, cond)][1][name]) for k in members if (k, arm, cond) in table]
        if not members or len(got) != len(members) or not all(np.isfinite(e) and np.isfinite(r).all() for e, r in got):
            return None
        return float(np.mean([e for e, _ in got])), np.mean([r for _, r in got], 0)

    def diff(a, b):
        return None if a is None or b is None else (a[0] - b[0], a[1] - b[1])

    if main_json is not None:                               # 1. regression gate on the main run's own sets and panel
        mpanel = [k for k in RULE_PANEL if main_json["eligibility"].get(k, {}).get("eligible")]
        worst = 0.0
        for arm in ARMS:
            for tag, c1, c2, name in GATE:
                q = pm(E_main, mpanel, arm, c1, name)
                if c2:
                    q = diff(q, pm(E_main, mpanel, arm, c2, name))
                mine, ref = trip(q), main_json["confirmatory"][f"{arm}|{tag}"]
                gaps = [float("inf")] if mine is None else [abs(mine[i] - ref[n]) for i, n in enumerate(("est", "lo", "hi"))]
                # a missing or non-finite value on either side fails the gate (max() alone can skip a NaN)
                gap = max(gaps) if all(np.isfinite(g) for g in gaps) else float("inf")
                worst = max(worst, gap)
                out["gate"][f"{arm}|{tag}"] = dict(recomputed=mine, main=[ref["est"], ref["lo"], ref["hi"]], gap=gap)
        out["gate"]["passed"] = bool(worst < 1e-9)
        lines.append(f"Regression gate against the main analysis ({len(GATE) * 2} values, estimate and interval): "
                     f"largest difference {worst:.2e} -> {'passed' if worst < 1e-9 else 'FAILED'}")
        if worst >= 1e-9:
            return out, lines

    elig = [k for k in models if out["eligibility"][k].get("eligible")]
    big = len(elig) >= A.MIN_PANEL
    groups = {"panel": elig if big else [], WITHOUT: [k for k in elig if k != DOMINANT] if big and DOMINANT in elig else []}
    out["groups"], out["eligible"] = groups, elig
    lines.append(f"Eligible panel models: {len(elig)} of {len(models)}"
                 + ("" if big else f" -> fewer than {A.MIN_PANEL}: no panel value or label is given")
                 + ("" if DOMINANT in elig else f"; {DOMINANT} is not eligible, so the panel without it cannot be formed")
                 + "".join(f"; excluded {k}: {', '.join(v['reasons'])}" for k, v in out["eligibility"].items() if not v["eligible"]))
    lines.append("Responses without a score: " + (", ".join(
        f"{k} {v['without_score']}" for k, v in out["eligibility"].items() if v.get("without_score")) or "none")
        + ". Tasks answered after more than one try: " + str(sum(v.get("more_than_one_try", 0) for v in out["eligibility"].values())))
    for arm in ARMS:
        kept = [out["retained"][f"{k}|{arm}"]["pairs"] for k in elig]
        if kept:
            lines.append(f"{arm}: pairs kept per eligible model, fewest {min(kept)} and most {max(kept)} of 480")
    for arm in ARMS:
        for who in list(groups) + elig:
            members = groups.get(who, [who])
            val = {c: {n: pm(E, members, arm, c, n) for n in NAMES} for c in CONDS}
            for c in CONDS:
                for n in NAMES:
                    out["value"][f"{who}|{arm}|{c}|{n}"] = trip(val[c][n])
            for c in ["R0p", "R1"] + WORDINGS:
                for base in RESENT:
                    if base != c:
                        for n in NAMES:
                            out["change"][f"{who}|{arm}|{c}-{base}|{n}"] = trip(diff(val[c][n], val[base][n]))
            for c in ["R1"] + WORDINGS:
                t0, tp = out["change"][f"{who}|{arm}|{c}-R0|cost_q"], out["change"][f"{who}|{arm}|{c}-R0p|cost_q"]
                out["label"][f"{who}|{arm}|{c}"] = cost_label(t0, tp)
                out["signs"][f"{who}|{arm}|{c}"] = None if sign(t0) is None or sign(tp) is None else [sign(t0), sign(tp)]
                if c != "R1":
                    s = sign(out["change"][f"{who}|{arm}|{c}-R1|cost_q"])
                    out["label"][f"{who}|{arm}|{c}|vs_R1"] = {None: "unavailable", 1: "above", -1: "below", 0: "not_separated"}[s]
        for c in ["R1"] + WORDINGS:
            labs = [out["label"][f"{k}|{arm}|{c}"] for k in elig]
            out["counts"][f"{arm}|{c}"] = {lab: labs.count(lab) for lab in sorted(set(labs))}
        sg = {g: ({c: (tuple(out["signs"][f"{g}|{arm}|{c}"]) if out["signs"][f"{g}|{arm}|{c}"] else None)
                   for c in ["R1"] + WORDINGS} if groups[g] else None) for g in groups}
        out["outcome"][arm] = arm_outcome(sg) if big else "panel_too_small"
        for r in RESENT:                                    # 6. the same prompts at the two dates
            for who in groups:
                o = {n: pm(E_old, groups[who], arm, r, n) for n in NAMES}
                w = {n: pm(E_new, groups[who], arm, r, n) for n in NAMES}
                out["replication"][f"{who}|{arm}|{r}"] = {n: dict(main_run=trip(o[n]), this_stage=trip(w[n]),
                                                                 difference=trip(diff(w[n], o[n]))) for n in NAMES}
        for who in groups:
            for base in ("R0", "R0p"):
                out["replication"][f"{who}|{arm}|R1-{base}|cost_q"] = dict(
                    main_run=trip(diff(pm(E_old, groups[who], arm, "R1", "cost_q"), pm(E_old, groups[who], arm, base, "cost_q"))),
                    this_stage=trip(diff(pm(E_new, groups[who], arm, "R1", "cost_q"), pm(E_new, groups[who], arm, base, "cost_q"))))

    def f(t, nd=2):
        return "unavailable" if t is None else f"{t[0]:+.{nd}f} [{t[1]:+.{nd}f}, {t[2]:+.{nd}f}]"

    def v0(key, nd=2):
        t = out["value"][key]
        return "unavailable" if t is None else f"{t[0]:.{nd}f}"

    for arm in ARMS:
        lines.append(f"\n== {arm}: outcome by the plan's rule: {out['outcome'][arm]}")
        for who in groups:
            if not groups[who]:
                lines.append(f"{who}: not formed")
                continue
            lines.append(f"{who} ({len(groups[who])} models), same day: cost under R0 {v0(f'{who}|{arm}|R0|cost_q')}, R0p "
                         f"{v0(f'{who}|{arm}|R0p|cost_q')}, R1 {v0(f'{who}|{arm}|R1|cost_q')}; silent position R0 "
                         f"{v0(f'{who}|{arm}|R0|SPI_all')}, R1 {v0(f'{who}|{arm}|R1|SPI_all')}")
            for c in ["R1"] + WORDINGS:
                ch = out["change"]
                lines.append(f"  {c:3s} cost vs R0 {f(ch[f'{who}|{arm}|{c}-R0|cost_q'])}, vs R0p {f(ch[f'{who}|{arm}|{c}-R0p|cost_q'])}"
                             + (f", vs R1 {f(ch[f'{who}|{arm}|{c}-R1|cost_q'])}" if c != "R1" else "")
                             + f"; gain vs R0 {f(ch[f'{who}|{arm}|{c}-R0|gain_u'])}; silent position {v0(f'{who}|{arm}|{c}|SPI_all')}"
                             + f"; label {out['label'][f'{who}|{arm}|{c}']}")
            rp = out["replication"]
            lines.append(f"  this stage minus the main run, same prompts: cost under R0 {f(rp[f'{who}|{arm}|R0']['cost_q']['difference'])}, "
                         f"R0p {f(rp[f'{who}|{arm}|R0p']['cost_q']['difference'])}, R1 {f(rp[f'{who}|{arm}|R1']['cost_q']['difference'])}; "
                         f"R1 against R0: main run {f(rp[f'{who}|{arm}|R1-R0|cost_q']['main_run'])}, this stage "
                         f"{f(rp[f'{who}|{arm}|R1-R0|cost_q']['this_stage'])}; R1 against R0p: main run "
                         f"{f(rp[f'{who}|{arm}|R1-R0p|cost_q']['main_run'])}, this stage {f(rp[f'{who}|{arm}|R1-R0p|cost_q']['this_stage'])}")
        lines.append("  models by label of the cost change: " + "; ".join(
            f"{c} {out['counts'][f'{arm}|{c}']}" for c in ["R1"] + WORDINGS))
        lines.append("  per model, change of the cost against R0 (label):")
        for k in elig:
            lines.append(f"    {k:22s} " + "  ".join(
                f"{c} {out['change'][f'{k}|{arm}|{c}-R0|cost_q'][0]:+.1f} ({out['label'][f'{k}|{arm}|{c}']})"
                if out["change"][f"{k}|{arm}|{c}-R0|cost_q"] else f"{c} n/a" for c in ["R1"] + WORDINGS))
    return out, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--wording", required=True, help="stage directory of the wording stage")
    ap.add_argument("--out", required=True)
    ap.add_argument("--main-json", required=True, help="e1a_analysis.json of the main run")
    args = ap.parse_args()
    items = {}
    for l in open(os.path.join(args.design, "e1a_items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        items[it["item_id"]] = it
    keys = list(RULE_PANEL)
    out, lines = analyze(items, A.load_results(args.core, keys), A.load_results(args.rules, keys),
                         A.load_results(args.wording, keys), json.load(open(args.main_json)))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "e1c_wording.out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(args.out, "e1c_wording.json"), "w"), indent=1)
    print("\n".join(lines))
    sys.exit(0 if out["gate"].get("passed") else 5)


if __name__ == "__main__":
    main()
