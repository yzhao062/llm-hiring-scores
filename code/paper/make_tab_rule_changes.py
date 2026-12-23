"""Write the body of Table tab:e1rules (Appendix B.7): the change under R1, F1, and N1 against no rule sent in the same
stage, for the silent score of qualified and unqualified candidates, the cost of silence, and the gain from silence.

R1 comes from the main run (e1a_analysis.json, confirmatory): S_q and S_u from R1-R0, the cost change as minus
C2_recovery (the cost removed by R1), and the gain change as C3_unqualified_increase. F1 and N1 come from the later
stages (e1d_focal.json and e1d_named.json, change.panel|<arm>|<rule>-R0|<quantity>, each [estimate, lower, upper]).
Cells use the formatter of make_tables.py: one decimal, mint when the interval lies above zero, coral when below.

Usage: python make_tab_rule_changes.py --e1a E1A_ANALYSIS_DIR --e1d E1D_ANALYSIS_DIR [--out-tex-dir DIR]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tables import cell  # noqa: E402

ARMS = [("english", "English"), ("years", "years")]
COLS = ["S_q", "cost_q", "S_u", "gain_u"]


def neg(c):
    return {"est": -c["est"], "lo": -c["hi"], "hi": -c["lo"]}


def triple(v):
    return {"est": v[0], "lo": v[1], "hi": v[2]}


def build(e1a_dir, e1d_dir):
    conf = json.load(open(os.path.join(e1a_dir, "e1a_analysis.json"), encoding="utf-8"))["confirmatory"]
    foc = json.load(open(os.path.join(e1d_dir, "e1d_focal.json"), encoding="utf-8"))["change"]
    nam = json.load(open(os.path.join(e1d_dir, "e1d_named.json"), encoding="utf-8"))["change"]
    rows, values = [], {}
    for rule in ("R1", "F1", "N1"):
        for arm, armname in ARMS:
            if rule == "R1":
                q = {"S_q": conf[f"{arm}|R1-R0|S_q"], "cost_q": neg(conf[f"{arm}|C2_recovery"]),
                     "S_u": conf[f"{arm}|R1-R0|S_u"], "gain_u": conf[f"{arm}|C3_unqualified_increase"]}
            else:
                src = foc if rule == "F1" else nam
                q = {k: triple(src[f"panel|{arm}|{rule}-R0|{k}"]) for k in COLS}
            cells = [cell(q[k], 1, 1) for k in COLS]
            rows.append(f"{rule}, {armname} & " + " & ".join(c[0] for c in cells) + " \\\\")
            values[f"{rule}|{arm}"] = {k: c[1] for k, c in zip(COLS, cells)}
    return "\n".join(rows) + "\n", values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1a", required=True)
    ap.add_argument("--e1d", required=True)
    ap.add_argument("--out-tex-dir", required=True)
    args = ap.parse_args()
    body, values = build(args.e1a, args.e1d)
    os.makedirs(args.out_tex_dir, exist_ok=True)
    with open(os.path.join(args.out_tex_dir, "tab_e1rules_body.tex"), "w", encoding="utf-8") as fh:
        fh.write(body)
    with open(os.path.join(args.out_tex_dir, "tab_e1rules_values.json"), "w", encoding="utf-8") as fh:
        json.dump(values, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
