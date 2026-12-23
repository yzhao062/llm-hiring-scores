"""Write the LaTeX bodies of the field-estimate and missing-evidence-rule tables, and their JSON values.

Reuses field_estimates() from make_fig_candidates.py for the weighted field estimates and intervals, and writes:
  tab_field_body.tex   one row per Figure 1 lane in Figure 1's order plus the missing-evidence rule row
  tab_rules_body.tex   four rows comparing the rule fractions across matrix, corpus stratum, and field
  tab_field_values.json  every number printed in both tables

Usage:
  python make_tab_field.py --coding CODINGDIR --latex LATEXDIR --out-values-dir FIGDIR [--out-tex-dir DIR]
"""
import argparse
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_fig_candidates import field_estimates  # noqa: E402


def pct(x):
    """Round a share in [0, 1] to whole percent half up, matching check_survey_claims.py."""
    return math.floor(100 * x + 0.5 + 1e-9)


def fmt_pct_ci(est_pct, lo_pct, hi_pct, est=None, lo=None, hi=None):
    """Whole percent; a share that is above zero but rounds to zero prints with one decimal, so it differs from a true zero."""
    if est is not None and est > 0 and est_pct == 0:
        return f"{100 * est:.1f}\\% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{est_pct}\\% [{lo_pct}, {hi_pct}]"


def r3(x):
    return round(x, 3)


def matrix_rules(latex_dir):
    """Read the missing-evidence column (sixth of eight) from the 20 Appendix A rows."""
    matrix_tex = open(os.path.join(latex_dir, "sections", "A_matrix.tex"), encoding="utf-8").read()
    matrix = {}
    for chunk in re.split(r"\\\\\s*\n", matrix_tex):
        parts = chunk.split("\n & ")
        key = re.search(r"\\cite[pt]\{([^}]+)\}", parts[0])
        if key and len(parts) == 8:
            matrix[key.group(1)] = " ".join(parts[5].split())
    if len(matrix) != 20:
        sys.exit(f"expected 20 matrix rows in A_matrix.tex, parsed {len(matrix)}")
    return {key: ("not_applicable" if cell.startswith("Not applicable (job side)")
                  else "no_rule" if cell.startswith(("Not reported", "No stated rule"))
                  else "stated") for key, cell in matrix.items()}


def build_outputs(coding_dir, latex_dir):
    analysis_path = os.path.join(coding_dir, "analysis-v4-wholefield-118.json")
    sampled_path = os.path.join(coding_dir, "dual-v4-keys-frame-118.txt")
    cert_path = os.path.join(coding_dir, "corpus-stratum", "cert-keys.txt")
    clear_path = os.path.join(coding_dir, "corpus-stratum", "clear-rules-118.json")

    lanes, lane, rule = field_estimates(coding_dir, analysis_path, sampled_path, cert_path)
    fin = json.load(open(analysis_path, encoding="utf-8"))["final"]
    sampled = open(sampled_path, encoding="utf-8").read().split()
    clear = json.load(open(clear_path, encoding="utf-8"))

    inc = lambda r: r["include"] is True
    reads = lambda r: inc(r) and r["missing_category"] != "not_applicable"

    codes_path = os.path.join(latex_dir, "matrix-rules.json")
    if os.path.isfile(codes_path):
        with open(codes_path, encoding="utf-8") as source:
            rules = json.load(source)
    else:
        rules = matrix_rules(latex_dir)
    if len(rules) != 20 or not set(rules.values()) <= {"not_applicable", "stated", "no_rule"}:
        raise ValueError("Expected 20 matrix rule categories")
    matrix_n = sum(v != "not_applicable" for v in rules.values())
    matrix_no_rule = sum(v == "no_rule" for v in rules.values())
    matrix_with_rule = matrix_n - matrix_no_rule

    values = {"lanes": {}, "rule": {}, "rules_table": {}}
    field_rows = []
    for ax, name in lanes:
        e = lane[ax]
        sampled_count = sum(
            1 for k in sampled if inc(fin[k]) and (ax in fin[k]["label_axes"] or ax in fin[k]["endpoint_axes"])
        )
        f_pct, lo_pct, hi_pct = pct(e["field"]), pct(e["lo"]), pct(e["hi"])
        field_rows.append(
            f"{name} & {sampled_count}/{e['n_sampled']} & {fmt_pct_ci(f_pct, lo_pct, hi_pct, e['field'], e['lo'], e['hi'])} & "
            f"{e['corpus_count']}/{e['corpus_n']} \\\\"
        )
        values["lanes"][ax] = {
            "label": name,
            "sampled_count": sampled_count,
            "n_sampled": e["n_sampled"],
            "field_pct": f_pct,
            "lo_pct": lo_pct,
            "hi_pct": hi_pct,
            "field": r3(e["field"]),
            "lo": r3(e["lo"]),
            "hi": r3(e["hi"]),
            "corpus_count": e["corpus_count"],
            "corpus_n": e["corpus_n"],
        }

    rule_sampled_count = sum(
        1 for k in sampled if reads(fin[k]) and fin[k]["missing_category"] not in ("no_rule_stated", "not_applicable")
    )
    rf_pct, rlo_pct, rhi_pct = pct(rule["field"]), pct(rule["lo"]), pct(rule["hi"])
    field_rows.append("\\midrule")
    field_rows.append(
        f"States a missing-evidence rule & {rule_sampled_count}/{rule['n_sampled']} & "
        f"{fmt_pct_ci(rf_pct, rlo_pct, rhi_pct)} & {rule['corpus_count']}/{rule['corpus_n']} \\\\"
    )
    values["rule"] = {
        "label": "States a missing-evidence rule",
        "sampled_count": rule_sampled_count,
        "n_sampled": rule["n_sampled"],
        "field_pct": rf_pct,
        "lo_pct": rlo_pct,
        "hi_pct": rhi_pct,
        "field": r3(rule["field"]),
        "lo": r3(rule["lo"]),
        "hi": r3(rule["hi"]),
        "corpus_count": rule["corpus_count"],
        "corpus_n": rule["corpus_n"],
    }

    cw = clear["whole_field"]
    cf_pct, clo_pct, chi_pct = pct(cw["weighted"]), pct(cw["interval95"][0]), pct(cw["interval95"][1])
    rules_rows = [
        f"Corpus, matrix & Any rule & {matrix_with_rule}/{matrix_n} \\\\",
        f"Corpus, codebook & Any rule & {rule['corpus_count']}/{rule['corpus_n']} \\\\",
        f"Search frame & Any rule & {fmt_pct_ci(rf_pct, rlo_pct, rhi_pct)} \\\\",
        f"Search frame & Clear rule & {fmt_pct_ci(cf_pct, clo_pct, chi_pct)} \\\\",
    ]
    values["rules_table"] = {
        "matrix_corpus": {"count": matrix_with_rule, "n": matrix_n, "no_rule_count": matrix_no_rule},
        "codebook_corpus": {"count": rule["corpus_count"], "n": rule["corpus_n"]},
        "field_any_rule": {
            "field_pct": rf_pct,
            "lo_pct": rlo_pct,
            "hi_pct": rhi_pct,
            "field": r3(rule["field"]),
            "lo": r3(rule["lo"]),
            "hi": r3(rule["hi"]),
            "n": rule["n_sampled"] + rule["corpus_n"],
            "sampled_n": rule["n_sampled"],
            "corpus_n": rule["corpus_n"],
        },
        "field_clear_rule": {
            "field_pct": cf_pct,
            "lo_pct": clo_pct,
            "hi_pct": chi_pct,
            "field": r3(cw["weighted"]),
            "lo": r3(cw["interval95"][0]),
            "hi": r3(cw["interval95"][1]),
            "count": cw["count"],
            "n": cw["n"],
            "sampled_count": clear["sampled"]["count"],
            "sampled_n": clear["sampled"]["n"],
            "corpus_count": clear["certainty"]["count"],
            "corpus_n": clear["certainty"]["n"],
        },
    }
    return "\n".join(field_rows) + "\n", "\n".join(rules_rows) + "\n", values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coding", required=True)
    ap.add_argument("--latex", required=True)
    ap.add_argument("--out-values-dir", required=True)
    ap.add_argument("--out-tex-dir", help="defaults to <latex>/generated")
    args = ap.parse_args()

    out_tex_dir = args.out_tex_dir or os.path.join(args.latex, "generated")
    os.makedirs(out_tex_dir, exist_ok=True)
    os.makedirs(args.out_values_dir, exist_ok=True)

    tab_field, tab_rules, values = build_outputs(args.coding, args.latex)
    with open(os.path.join(out_tex_dir, "tab_field_body.tex"), "w", encoding="utf-8") as fh:
        fh.write(tab_field)
    with open(os.path.join(out_tex_dir, "tab_rules_body.tex"), "w", encoding="utf-8") as fh:
        fh.write(tab_rules)
    with open(os.path.join(args.out_values_dir, "tab_field_values.json"), "w", encoding="utf-8") as fh:
        json.dump(values, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
