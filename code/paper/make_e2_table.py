"""Write the LaTeX body of the E2 table: within-ad AUC of each scorer for the two labels of the same resumes.

Reads <analysis>/e2_models_auc.tsv and e2_nomodel_ceilings.tsv (E2 analysis scripts) and writes tab_e2_body.tex and
e2_numbers.json into --out-dir. Rows: the constructed quality level as a predictor of callbacks, the two reference
predictors (logistic regressions on 11 resume fields, cross-fitted over ads), then the eight models.

Usage: python make_e2_table.py --analysis DIR/analysis --out-dir DIR
"""
import argparse
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models import E2_MODELS, MODELS  # noqa: E402


def f(x, lo, hi):
    return f"{float(x):.2f} [{float(lo):.2f}, {float(hi):.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    rows = {r["model"]: r for r in csv.DictReader(open(os.path.join(args.analysis, "e2_models_auc.tsv")),
                                                  delimiter="\t")}
    # the no-model numbers are printed by e2_nomodel.py; read them from its stdout so nothing is retyped
    text = open(os.path.join(args.analysis, "e2_nomodel.stdout")).read()

    def grab(header, line):
        block = text[text.index(header):]
        m = re.search(line + r":\s+([0-9.]+) \(95% CI \[([0-9.]+), ([0-9.]+)\]", block)
        return m.groups()

    q_cb = grab("QUALITY_LABEL_FOR_CALLBACK", "WITHIN_AD_AUC")
    ref_q = grab("CEILING_QUALITY", "WITHIN_AD_AUC")
    ref_cb = grab("CEILING_CALLBACK", "WITHIN_AD_AUC")
    numbers = dict(quality_label_for_callback=q_cb, reference_quality=ref_q, reference_callback=ref_cb, models={})
    lines = [f"Quality level itself & -- & {f(*q_cb)} \\\\",
             f"Regression on 11 fields & {f(*ref_q)} & {f(*ref_cb)} \\\\", "\\midrule"]
    for k in E2_MODELS:
        r = rows[k]
        q = (r["auc_quality_within"], r["auc_quality_within_ci_lo"], r["auc_quality_within_ci_hi"])
        c = (r["auc_callback_within"], r["auc_callback_within_ci_lo"], r["auc_callback_within_ci_hi"])
        numbers["models"][k] = dict(quality=q, callback=c)
        lines.append(f"{MODELS[k]['label']} & {f(*q)} & {f(*c)} \\\\")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "tab_e2_body.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(numbers, open(os.path.join(args.out_dir, "e2_numbers.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
