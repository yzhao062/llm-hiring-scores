"""Write the LaTeX body of the wording table (E1 Part C) from the analysis output, so no number is typed by hand.

Reads <analysis>/e1c_wording.json (analyze_wording.py) and writes into --out-dir:
  tab_e1c_wording_body.tex   change of the cost of silence under R1 and under each rewording on the twelve-model
                             panel, against no rule and against the control sentence (the values for the panel
                             without gpt-oss 120B go to e1c_numbers.json and the text)
  e1c_numbers.json           the printed numbers and the further values that the text cites, for the claim check

Cells are formatted and shaded by make_tables.cell, as in the other E1 tables: mint when the interval lies above
zero, coral when it lies below zero, none when it includes zero.

Usage: python make_wording_table.py --analysis DIR --out-dir DIR
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper"))
from make_tables import cell  # noqa: E402

ARMS = ("english", "years")
ROWS = [("R1", "R1"), ("U1", "U1"), ("U2", "U2"), ("U3", "U3"), ("U4", "U4")]
WITHOUT = "panel_without_gpt-oss-120b"
BLOCKS = [("panel", "R0", "Against no rule (R0)"), ("panel", "R0p", "Against the control sentence (R0p)")]
NAMES = ("cost_q", "gain_u", "SPI_all", "S_q", "S_u")


def as_conf(t):
    return None if t is None else dict(est=t[0], lo=t[1], hi=t[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    A = json.load(open(os.path.join(args.analysis, "e1c_wording.json")))
    assert A["gate"]["passed"], "the analysis did not pass its regression gate"
    numbers = dict(eligible=A["eligible"], groups=A["groups"], outcome=A["outcome"], counts=A["counts"], label={},
                   change={}, value={}, replication={}, retained={}, eligibility=A["eligibility"])
    lines = []
    for group, base, title in BLOCKS:
        lines.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for cond, label in ROWS:
            cells = []
            for arm in ARMS:
                tex, num = cell(as_conf(A["change"].get(f"{group}|{arm}|{cond}-{base}|cost_q")), 1, 1)
                cells.append(tex)
                numbers["change"][f"{group}|{arm}|{cond}-{base}|cost_q"] = num
            lines.append(f"\\quad {label} & {cells[0]} & {cells[1]} \\\\")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "tab_e1c_wording_body.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for key, t in A["change"].items():                       # further changes that the text cites
        who = key.split("|")[0]
        if who in ("panel", WITHOUT) and key not in numbers["change"]:
            numbers["change"][key] = cell(as_conf(t), 1, 2 if key.endswith("SPI_all") else 1)[1]
    for key, t in A["value"].items():
        if key.split("|")[0] in ("panel", WITHOUT):
            numbers["value"][key] = cell(as_conf(t), 1, 2 if key.endswith("SPI_all") else 1)[1]
    for key, lab in A["label"].items():
        if key.split("|")[0] in ("panel", WITHOUT):
            numbers["label"][key] = lab
    for key, v in A["replication"].items():
        nd = 2 if key.endswith("SPI_all") else 1
        numbers["replication"][key] = {k: (cell(as_conf(x), 1, nd)[1] if isinstance(x, list) or x is None else
                                           {kk: cell(as_conf(xx), 1, 2 if k == "SPI_all" else 1)[1] for kk, xx in x.items()})
                                       for k, x in v.items()}
    for arm in ARMS:
        kept = [A["retained"][f"{k}|{arm}"]["pairs"] for k in A["eligible"]]
        numbers["retained"][arm] = dict(fewest=min(kept), most=max(kept)) if kept else None
    json.dump(numbers, open(os.path.join(args.out_dir, "e1c_numbers.json"), "w"), indent=1)
    print(f"table rows {len(lines)}, eligible models {len(A['eligible'])}, outcome {A['outcome']} -> {args.out_dir}")


if __name__ == "__main__":
    main()
