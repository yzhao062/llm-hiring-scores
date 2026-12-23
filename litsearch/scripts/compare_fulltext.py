"""Compare the jointly included records with and without public full text on the stage-2 screening labels.

The 1,015 records that both stage-2 models included under the final rule (screen2-sets-2026-12-04-fieldexp.json) split by inclusion criterion 3
(frame_counts.source: public full text unless the source is "other"). For each record a field takes the label that
both models gave it, or "split" when they differ. Labels come from the stored stage-2 answers and are parsed as in
tally_screen2.py; no model is called. Year comes from candidates.jsonl.

Usage: python compare_fulltext.py LITSEARCH_DIR OUT_JSON OUT_TEX
       python compare_fulltext.py --render OUT_JSON OUT_TEX      (the table body from a stored JSON alone)
OUT_TEX is the LaTeX body of the appendix table: one row per label, counts and column shares.
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame_counts import source  # noqa: E402

TASK_NAMES = [("requirement_extraction", "Requirement extraction"), ("matching_or_ranking", "Matching or ranking"),
              ("resume_screening", "Resume screening"), ("interview", "Interviewing"),
              ("audit_of_hiring_system", "Audit of a hiring system")]
EVAL_NAMES = [("benchmark", "Benchmark"), ("audit", "Audit"), ("experiment", "Experiment"), ("user_study", "User study"),
              ("field_experiment", "Field experiment")]
SYS_NAMES = [("large_language_model", "Large language model"), ("other_transformer_nlp", "Other Transformer model"),
             ("other_machine_learning", "Other machine learning")]


def labels(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("error"):
            continue
        t = re.sub(r"<think>.*?</think>", "", r.get("text") or "", flags=re.S)
        lab = None
        for x in reversed(re.findall(r"\{[^{}]*\}", t)):
            try:
                lab = json.loads(x)
                break
            except Exception:
                pass
        out[r["task_id"]] = lab or {}
    return out


def main():
    L, out_json, out_tex = sys.argv[1:4]
    rec = {}
    for line in open(f"{L}/candidates.jsonl"):
        r = json.loads(line)
        rec[r["key"]] = r
    keys = json.load(open(f"{L}/screen2-sets-2026-12-04-fieldexp.json"))["both_include"]  # the final stage-2 sets
    a, b = labels(f"{L}/screen2/results/deepseek-v3.2.jsonl"), labels(f"{L}/screen2/results/glm-5.jsonl")
    groups = {"open": [k for k in keys if source(rec[k]) != "other"], "closed": [k for k in keys if source(rec[k]) == "other"]}
    res = {g: dict(n=len(ks)) for g, ks in groups.items()}
    for field in ("task", "evaluation", "system"):
        for g, ks in groups.items():
            c = collections.Counter()
            for k in ks:
                x, y = a.get(k, {}).get(field), b.get(k, {}).get(field)
                c[x if x == y and x else "split"] += 1
            res[g][field] = dict(c)
    for g, ks in groups.items():
        res[g]["year"] = dict(collections.Counter(str(rec[k].get("year")) for k in ks))
    json.dump(res, open(out_json, "w"), indent=1, sort_keys=True)
    render(res, out_tex)
    print(json.dumps(res, indent=1, sort_keys=True))


def render(res, out_tex):
    no, nc = res["open"]["n"], res["closed"]["n"]

    def row(name, co, cc):
        return f"{name} & {co} ({100 * co / no:.0f}\\%) & {cc} ({100 * cc / nc:.0f}\\%) \\\\"

    lines = [f"Records & {no} & {nc} \\\\", "\\midrule"]
    for field, names in (("task", TASK_NAMES), ("evaluation", EVAL_NAMES), ("system", SYS_NAMES)):
        head = {"task": "Task", "evaluation": "Evaluation", "system": "System"}[field]
        lines.append(f"\\multicolumn{{3}}{{l}}{{\\textit{{{head}}}}} \\\\")
        for key, name in names:
            lines.append(row("\\quad " + name, res["open"][field].get(key, 0), res["closed"][field].get(key, 0)))
        lines.append(row("\\quad Labels differ", res["open"][field].get("split", 0), res["closed"][field].get("split", 0)))
    with open(out_tex, "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--render":
        render(json.load(open(sys.argv[2])), sys.argv[3])
    else:
        main()
