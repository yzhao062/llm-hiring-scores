"""Analysis of arm A of E1 Part D (Bedrock panel, descriptive): R1 narrowed to the manipulated requirement (F1).

The stage sent four conditions on one day: R0, R0p and R1 again, and F1. The estimators, item sets, eligibility
rules, regression gate against the main run, labels and replication table are those of the Part C wording analysis
(e1c/analyze_wording.py), reused unchanged; only the condition list and the rep field differ. That module reads its
condition list from module globals at call time, so run() sets them for the duration of one call and restores them
afterwards, also on an exception. Two further differences from Part C, both scoped the same way:
  - The panel value is reported with the number of eligible models whenever any model is eligible (Part C gave no
    panel value below ten eligible models).
  - Only this stage's own task ids are passed on (asking posting, conditions R0, R0p, R1, F1, rep d0, a known item
    and version), so stray records cannot enter the arrays or the response counts.
The wording analysis's per-arm "outcome" label (a rule written for four wordings) is dropped from the output.

The same code analyzes the 2026-12-05 stage that sends N1 (names the requirement only) in F1's place: pass
--cond N1 --rep n0 --name e1d_named. Nothing else changes.

Usage: python analyze_focal.py --design DIR --core DIR --rules DIR --focal DIR --out DIR --main-json FILE
       [--cond F1|N1 --rep d0|n0 --name e1d_focal|e1d_named]
"""
import argparse
import contextlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "e1c"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import analyze_wording as W  # noqa: E402
import analyze_e1a as A  # noqa: E402
from models import RULE_PANEL  # noqa: E402

CONDS = ["R0", "R0p", "R1", "F1"]
REP = "d0"


def set_condition(cond, rep):
    """Point the module at the F1 stage (default) or the N1 stage."""
    global CONDS, REP
    assert cond in ("F1", "N1") and rep in ("d0", "n0")
    CONDS, REP = ["R0", "R0p", "R1", cond], rep


@contextlib.contextmanager
def part_d_settings():
    saved = (W.WORDINGS, W.CONDS, W.REP, W.EXPECTED, A.MIN_PANEL)
    W.WORDINGS, W.CONDS, W.REP = [CONDS[-1]], list(CONDS), REP
    W.EXPECTED = 960 * 3 * len(CONDS)
    A.MIN_PANEL = 1
    try:
        yield
    finally:
        W.WORDINGS, W.CONDS, W.REP, W.EXPECTED, A.MIN_PANEL = saved


def own_tasks(stage, items):
    """Keep only this stage's task ids."""
    out = {}
    for k, recs in stage.items():
        keep = {}
        for tid, r in recs.items():
            p = tid.split("|")
            if len(p) == 5 and p[0] in items and p[1] in ("S", "M", "L") and p[2] == "1" and p[3] in CONDS and p[4] == REP:
                keep[tid] = r
        out[k] = keep
    return out


def run(items, core, rules, focal, main_json):
    with part_d_settings():
        out, lines = W.analyze(items, core, rules, own_tasks(focal, items), main_json)
    out.pop("outcome", None)
    # keep each arm header ("== english") and drop the wording stage's outcome label from it
    lines = [l.split(": outcome by the plan's rule")[0].replace("E1 Part C, wording stage", f"E1 Part D, arm A ({CONDS[-1]})")
             for l in lines]
    return out, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--focal", required=True, help="stage directory of arm A")
    ap.add_argument("--out", required=True)
    ap.add_argument("--main-json", required=True, help="e1a_analysis.json of the main run")
    ap.add_argument("--cond", default="F1", choices=["F1", "N1"])
    ap.add_argument("--rep", choices=["d0", "n0"], help="replicate tag (default: d0 for F1, n0 for N1)")
    ap.add_argument("--name", help="output file stem (default: e1d_focal for F1, e1d_named for N1)")
    args = ap.parse_args()
    expected = {"F1": "d0", "N1": "n0"}[args.cond]      # the replicate tag the builder writes for each condition
    if args.rep and args.rep != expected:
        sys.exit(f"--rep {args.rep} does not match --cond {args.cond}; the builder tags {args.cond} tasks {expected}")
    args.rep = expected
    args.name = args.name or {"F1": "e1d_focal", "N1": "e1d_named"}[args.cond]
    set_condition(args.cond, args.rep)
    items = {}
    for l in open(os.path.join(args.design, "e1a_items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        items[it["item_id"]] = it
    keys = list(RULE_PANEL)
    out, lines = run(items, A.load_results(args.core, keys), A.load_results(args.rules, keys),
                     A.load_results(args.focal, keys), json.load(open(args.main_json)))
    if not out.get("eligible"):
        sys.exit(f"no model is eligible in this stage; nothing written ({args.cond}, rep {args.rep})")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{args.name}.out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(out, open(os.path.join(args.out, f"{args.name}.json"), "w"), indent=1)
    print("\n".join(lines))
    sys.exit(0 if out["gate"].get("passed") else 5)


if __name__ == "__main__":
    main()
