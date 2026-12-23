"""Write the LaTeX bodies of the E1 tables from the analysis output, so that no number in the paper is typed by hand.

Reads <analysis>/e1a_analysis.json (analyze_e1a.py) and writes into --out-dir:
  tab_e1_score_body.tex      panel quantities per arm on the score scale: estimate [95% interval], shaded by the
                             sign of the interval (main text)
  tab_e1_shortlist_body.tex  the same quantities for entry into a top-three shortlist of eight (appendix)
  tab_location_body.tex      where the silent score sits between the lacks and the meets version, by group and
                             by reveal tertile, from e1a_location.json (analyze_e1a_location.py; appendix)
  e1_numbers.json            the printed numbers, the per-model cost, gain and stated-value effect, and further
                             panel quantities that the text cites, for the claim check

The R1 rows print the change under R1: the cost row negates the stored recovery (C2_recovery, the cost removed by
R1), so a positive value means a higher cost, as in the rewording and rule-change tables of Appendix B; the gain
row is the stored change in the gain.
e1_numbers.json keeps the stored values, unnegated.

Shading: mint when the interval lies above zero, coral when it lies below zero, none when it contains zero. The
shade follows the unrounded interval, as the decision rules do. When the bound nearest zero of a shaded cell would
print as zero, the cell is printed with more decimals, so the printed interval never contradicts its shade.
An unavailable quantity is printed as "n/a (k of n)".

Usage: python make_tables.py --analysis DIR/analysis --out-dir DIR
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models import MODELS, RULE_PANEL  # noqa: E402

# Row labels are short enough for a one-column table; the captions define the quantities.
LABELS = ["Cost of silence", "\\quad asking $-$ control", "Gain from silence", "\\quad asking $-$ control",
          "Change in cost under R1", "\\quad against R0p", "Change in gain under R1", "\\quad against R0p"]
# Rows whose stored quantity is the negative of the printed change (the cost removed by R1).
NEGATE = {"C2_recovery", "recovery_vs_placebo", "C2_recovery_mixentry", "recovery_mixentry_vs_placebo"}
LOCATION_ROWS = [("all", "All candidates"), ("qualified", "Qualified"), ("unqualified", "Unqualified"),
                 ("tertile 1-low", "Third, text reveals least"), ("tertile 2-mid", "Middle third"),
                 ("tertile 3-high", "Third, text reveals most")]
# (file, scale, decimals, tags in the order of LABELS). Shortlist quantities are probabilities, printed in
# percentage points.
TABLES = [
    ("tab_e1_score_body.tex", 1, 1,
     ["C1_cost_q", "P2_cost_q_did", "gain_u", "P2_gain_u_did", "C2_recovery", "recovery_vs_placebo",
      "C3_unqualified_increase", "increase_vs_placebo"]),
    ("tab_e1_shortlist_body.tex", 100, 1,
     ["C1_mixentry_cost_q", "P2_mixentry_cost_q_did", "mixentry_gain_u", "P2_mixentry_gain_u_did",
      "C2_recovery_mixentry", "recovery_mixentry_vs_placebo", "C3_increase_mixentry",
      "increase_mixentry_vs_placebo"]),
]
# Further panel quantities that the text cites: (tag, scale, decimals).
EXTRA = [("R0|SPI_all", 1, 2), ("R1|SPI_all", 1, 2), ("R1-R0|S_q", 1, 1), ("R1-R0|S_u", 1, 1), ("R1-R0|D_q", 1, 1),
         ("R1-R0|D_u", 1, 1), ("R1-R0p|S_q", 1, 1), ("R1-R0p|S_u", 1, 1), ("P2_ML_asks", 1, 1),
         ("P2_ML_control", 1, 1), ("P2_ML_ratio", 1, 2), ("placebo_recovery", 1, 2), ("placebo_increase", 1, 2)]
ARMS = [("english", "English"), ("years", "Years")]


def cell(c, scale, nd):
    """LaTeX cell and the printed numbers for one confirmatory quantity."""
    if c is None:
        return "--", None
    if c.get("unavailable"):
        return f"n/a ({c['contributing']} of {c['panel']})", dict(unavailable=True, contributing=c["contributing"])
    shade = "\\cellcolor{tabmint}" if c["lo"] > 0 else ("\\cellcolor{tabcoral}" if c["hi"] < 0 else "")
    near = c["lo"] * scale if c["lo"] > 0 else (c["hi"] * scale if c["hi"] < 0 else None)
    while near is not None and round(near, nd) == 0 and nd < 8:
        nd += 1  # the bound that decides the shade must not print as zero
    est, lo, hi = (round(c[k] * scale, nd) + 0.0 for k in ("est", "lo", "hi"))
    return f"{shade}{est:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]", dict(est=est, lo=lo, hi=hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    res = json.load(open(os.path.join(args.analysis, "e1a_analysis.json")))
    conf = res["confirmatory"]
    os.makedirs(args.out_dir, exist_ok=True)
    numbers = dict(panel=res["panel"], confirmatory_status=res["confirmatory_status"], main={}, models={})

    nrows = 0
    for fname, scale, nd, tags in TABLES:
        lines = []
        for label, tag in zip(LABELS, tags):
            cells = []
            for arm, _ in ARMS:
                c = conf.get(f"{arm}|{tag}")
                shown = dict(c, est=-c["est"], lo=-c["hi"], hi=-c["lo"]) if (tag in NEGATE and c and "est" in c) else c
                tex, _ = cell(shown, scale, nd)
                cells.append(tex)
                numbers["main"][f"{arm}|{tag}"] = cell(c, scale, nd)[1]
            lines.append(f"{label} & {cells[0]} & {cells[1]} \\\\")
            nrows += 1
        with open(os.path.join(args.out_dir, fname), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    loc = json.load(open(os.path.join(args.analysis, "e1a_location.json")))  # required, like e1a_analysis.json
    rows = []
    for key, name in LOCATION_ROWS:
        cells = []
        for arm, _ in ARMS:
            c = loc[f"{arm}|R0|{key}"]
            cells.append(f"{c['est']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]")
            numbers["main"][f"{arm}|location|{key}"] = dict(est=round(c["est"], 2), lo=round(c["lo"], 2),
                                                            hi=round(c["hi"], 2))
        rows.append(f"{name} & {cells[0]} & {cells[1]} \\\\")
    with open(os.path.join(args.out_dir, "tab_location_body.tex"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    for tag, scale, nd in EXTRA:
        for arm, _ in ARMS:
            numbers["main"][f"{arm}|{tag}"] = cell(conf.get(f"{arm}|{tag}"), scale, nd)[1]

    by = {(r["model"], r["arm"]): r for r in res["per_model"]}
    keys = [k for k in RULE_PANEL if (k, "english") in by] + \
           [k for k in MODELS if k not in RULE_PANEL and (k, "english") in by]
    for k in keys:
        for arm, _ in ARMS:
            r = by.get((k, arm))
            for name in ("cost_q", "gain_u", "ML"):
                if r is not None:
                    c = dict(est=r[name], lo=r[name + "_lo"], hi=r[name + "_hi"])
                    numbers["models"][f"{k}|{arm}|{name}"] = cell(c, 1, 1)[1]
    json.dump(numbers, open(os.path.join(args.out_dir, "e1_numbers.json"), "w"), indent=1)
    print(f"table rows {nrows}, models {len(keys)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
