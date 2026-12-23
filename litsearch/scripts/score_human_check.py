"""Agreement of the human coding sheet with the final codes, and with each model coder.

The sheet (xlsx or csv written by build_human_check.py) answers four questions per paper. Each answer is compared
with the code it restates:
  Q1 inclusion            -> include
  Q2 missing evidence     -> missing_evidence.category (six values); also collapsed to rule stated / no rule
                             stated / does not read candidate material
  Q3 outside record       -> ii_statement_truth on the label or the endpoint axes
  Q4 post-hire outcome    -> vi_post_hire_outcome on the label or the endpoint axes
The reference codes are the final codes (analysis-v4-wholefield-118.json) and each model coder's codes (codes-v4/).
A blank answer is not coded. Papers can be left out with --exclude (e.g., papers whose resolution the coder has seen).

Usage: python -I score_human_check.py CODING_DIR SHEET OUT_JSON [--exclude KEY,KEY] [--tex OUT_TEX] [--export-csv OUT_CSV]
  --tex         writes the body of the paper's agreement table (Appendix C) from the comparison with the final codes
  --export-csv  writes the answers alone (key, four questions, note), without the sheet's links and local paths
"""
import collections
import csv
import json
import os
import sys

Q = {"include": "Q1 纳入？", "missing": "Q2 缺失证据怎么处理？", "statement_truth": "Q3 核对外部记录？",
     "post_hire": "Q4 入职后结果？"}
YES_NO = {"是": True, "否": False}
Q2_MAP = {"没写明": "no_rule_stated", "当作未知": "unknown", "当作不满足": "negative", "当作满足": "present",
          "拒绝打分或转人工": "abstention", "不读候选人材料": "not_applicable"}
FIELDS = ["include", "missing", "missing_3way", "statement_truth", "post_hire"]


def kappa(pairs):
    """Cohen's kappa and observed agreement, as in tools/analyze_dual.py; kappa is None when both sides are constant."""
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[x] * cb[x] for x in set(ca) | set(cb)) / n / n
    return ((po - pe) / (1 - pe) if pe < 1 else None), po


def three_way(cat):
    return {"no_rule_stated": "no_rule", "not_applicable": "not_applicable"}.get(cat, "rule_stated")


def ref_codes(include, category, label_axes, endpoint_axes):
    axes = set(label_axes or []) | set(endpoint_axes or [])
    return {"include": bool(include), "missing": category, "missing_3way": three_way(category),
            "statement_truth": "ii_statement_truth" in axes, "post_hire": "vi_post_hire_outcome" in axes}


def read_sheet(path):
    if path.endswith(".xlsx"):
        import openpyxl
        ws = openpyxl.load_workbook(path, data_only=True)["编码"]
        it = ws.iter_rows(values_only=True)
        head = [str(h) for h in next(it)]
        return [dict(zip(head, r)) for r in it if any(v not in (None, "") for v in r)]
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def human_codes(row):
    def val(q):
        v = row.get(Q[q])
        return None if v is None or str(v).strip() == "" else str(v).strip()
    out = {}
    for q in ("include", "statement_truth", "post_hire"):
        v = val(q)
        if v is not None:
            if v not in YES_NO:
                sys.exit(f"{row.get('编号')}: {Q[q]} has {v!r}, expected 是 or 否")
            out[q] = YES_NO[v]
    v = val("missing")
    if v is not None:
        if v not in Q2_MAP:
            sys.exit(f"{row.get('编号')}: {Q['missing']} has {v!r}, expected one of {list(Q2_MAP)}")
        out["missing"] = Q2_MAP[v]
        out["missing_3way"] = three_way(Q2_MAP[v])
    return out


TEX_ROWS = [("include", "Inclusion"), ("missing", "Missing-evidence category"),
            ("missing_3way", "\\quad Rule, no rule, or not applicable"),
            ("statement_truth", "Statement truth (axis ii)"), ("post_hire", "Post-hire outcome (axis vi)")]


def write_tex(res, path):
    """Agreement and kappa per code; kappa is printed as -- when it is undefined or one side marks no paper yes on a
    yes/no code, and both cells are -- for an unanswered question."""
    lines = []
    for f, name in TEX_ROWS:
        c = res[f]
        if not c["n"]:
            lines.append(f"{name} & -- & -- \\\\")
            continue
        flat = c["kappa"] is None or (f in ("include", "statement_truth", "post_hire")
                                      and 0 in (c["human_yes"], c["reference_yes"]))
        k = "--" if flat else f"{c['kappa']:.2f}"
        lines.append(f"{name} & {round(100 * c['agreement'])}\\% & {k} \\\\")
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    coding, sheet, out_json = sys.argv[1:4]
    exclude = ({k.strip() for k in sys.argv[sys.argv.index("--exclude") + 1].split(",") if k.strip()}
               if "--exclude" in sys.argv else set())
    final = json.load(open(f"{coding}/analysis-v4-wholefield-118.json"))["final"]
    all_rows = read_sheet(sheet)
    unknown = exclude - {str(r["编号"]) for r in all_rows}
    if unknown:
        sys.exit(f"--exclude names keys that are not in the sheet: {sorted(unknown)}")
    rows = [r for r in all_rows if str(r["编号"]) not in exclude]

    def from_final(k):
        v = final[k]
        return ref_codes(v["include"], v["missing_category"], v["label_axes"], v["endpoint_axes"])

    def from_coder(src):
        def f(k):
            d = json.load(open(f"{coding}/codes-v4/{src}/{k}.json"))
            return ref_codes(d.get("include"), (d.get("missing_evidence") or {}).get("category"),
                             (d.get("label_meaning") or {}).get("axes"), (d.get("endpoint") or {}).get("axes"))
        return f

    refs = {"final": from_final, "claude": from_coder("claude"), "agy": from_coder("agy")}
    result = {"sheet": os.path.basename(sheet), "papers": len(rows), "excluded": sorted(exclude), "against": {}}
    disagreements = []
    for name, ref in refs.items():
        pairs = {f: [] for f in FIELDS}
        for r in rows:
            k = str(r["编号"])
            h, o = human_codes(r), ref(k)
            for f in FIELDS:
                if f in h:
                    pairs[f].append((h[f], o[f]))
                    if name == "final" and h[f] != o[f] and f != "missing_3way":
                        disagreements.append({"key": k, "field": f, "human": h[f], "final": o[f]})
        res = {}
        for f, p in pairs.items():
            if p:
                kp, po = kappa(p)
                res[f] = {"n": len(p), "agreement": round(po, 3), "kappa": None if kp is None else round(kp, 2),
                          "human_yes": sum(a is True for a, _ in p), "reference_yes": sum(b is True for _, b in p)}
            else:
                res[f] = {"n": 0}
        result["against"][name] = res
    result["disagreements_with_final"] = disagreements
    json.dump(result, open(out_json, "w"), indent=1, ensure_ascii=False)
    if "--tex" in sys.argv:
        write_tex(result["against"]["final"], sys.argv[sys.argv.index("--tex") + 1])
    if "--export-csv" in sys.argv:
        with open(sys.argv[sys.argv.index("--export-csv") + 1], "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["编号"] + list(Q.values()) + ["备注"])
            for r in rows:
                w.writerow([r["编号"]] + [r.get(q) or "" for q in Q.values()] + [r.get("备注") or ""])
    print(f"{len(rows)} papers" + (f" (excluded {sorted(exclude)})" if exclude else ""))
    print(f"{'question':16s} " + " ".join(f"{n:>22s}" for n in refs))
    for f in FIELDS:
        cells = []
        for n in refs:
            c = result["against"][n][f]
            k = "--" if c.get("kappa") is None else f"{c['kappa']:.2f}"
            cells.append(f"n={c['n']:2d} a={c['agreement']:.2f} k={k}" if c["n"] else "-")
        print(f"{f:16s} " + " ".join(f"{c:>22s}" for c in cells))
    for f in ("statement_truth", "post_hire"):
        c = result["against"]["final"][f]
        if c["n"]:
            print(f"{f}: human says yes on {c['human_yes']}, final codes on {c['reference_yes']}")
    print(f"{len(disagreements)} disagreements with the final codes (listed in {out_json})")


if __name__ == "__main__":
    main()
