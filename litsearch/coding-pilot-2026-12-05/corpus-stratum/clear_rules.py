"""Weighted share of studies whose missing-evidence rule the coordinator judged clear (after reading each stated rule
in context), among included studies that read candidate material. Same weights as analyze_dual.py.
Usage: python -I clear_rules.py CODINGDIR ANALYSIS_JSON SAMPLED_KEYS CERT_KEYS OUT_JSON"""
import collections, json, math, sys
C, A, SK, CK, OUT = sys.argv[1:6]
CLEAR_SAMPLED = {"C07410", "C01879", "C06161", "C01903"}
CLEAR_CERT = {"K04", "K05", "K10", "K13"}
fin = json.load(open(A))["final"]
sampled, cert = open(SK).read().split(), open(CK).read().split()
rows = [r for r in json.load(open(f"{C}/frame-v2.json"))["rows"] if r["key"] not in set(cert)]
st = lambda r: ("v1" if r["rank"] < 352 else "ext", str(r["stratum"]), r["year_bucket"])
N = collections.Counter(st(r) for r in rows); info = {r["key"]: r for r in rows}
PILOT = {r["key"] for r in json.load(open(f"{C}/pilot-sample.json"))["sample"]}   # kept at weight 1, as in analyze_dual.py
ci = collections.Counter(st(info[k]) for k in sampled); pi = collections.Counter(st(info[k]) for k in sampled if k in PILOT)
w = {k: 1.0 if k in PILOT else (N[st(info[k])] - pi[st(info[k])]) / (ci[st(info[k])] - pi[st(info[k])]) for k in sampled}
reads = lambda r: r["include"] is True and r["missing_category"] != "not_applicable"
ks = [k for k in sampled if reads(fin[k]) and k not in PILOT]; kp = [k for k in sampled if reads(fin[k]) and k in PILOT]
kc = [k for k in cert if reads(fin[k])]
for k in CLEAR_SAMPLED | CLEAR_CERT:
    assert fin[k]["missing_category"] not in ("no_rule_stated", "not_applicable") and reads(fin[k]), k
W = sum(w[k] for k in ks); p = sum(w[k] for k in ks if k in CLEAR_SAMPLED) / W
def wilson(p, n, z=1.96):
    d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d
lo, hi = wilson(p, W * W / sum(w[k] ** 2 for k in ks))  # Kish's effective sample size, as in analyze_dual.py
pc = len([k for k in kp if k in CLEAR_SAMPLED]); cc = len([k for k in kc if k in CLEAR_CERT])
g = lambda x: (W * x + pc) / (W + len(kp)); f = lambda x: (W * x + pc + cc) / (W + len(kp) + len(kc))
n_s = len(ks) + len(kp); c_s = len([k for k in ks if k in CLEAR_SAMPLED]) + pc
out = {"sampled": {"n": n_s, "count": c_s, "weighted": round(g(p), 3), "wilson95": [round(g(lo), 3), round(g(hi), 3)]},
       "certainty": {"n": len(kc), "count": cc}, "whole_field": {"n": n_s + len(kc), "count": c_s + cc,
       "weighted": round(f(p), 3), "interval95": [round(f(lo), 3), round(f(hi), 3)]}}
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out))
