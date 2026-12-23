"""Dual-sample analysis: inter-coder agreement (Cohen's kappa) before adjudication, final codes after adjudication,
and weighted proportions.

Sampled part: the six pilot papers (pilot-sample.json) were drawn first and kept, and each frame part x task x year
stratum of frame-v2.json was then filled to its 25% quota from the papers that remained. The estimate conditions on the
pilots: they enter at weight 1 like the certainty stratum, and every other sampled paper is weighted by the remaining
papers of its stratum over the remaining papers drawn from it (papers without full text are treated as missing at
random within their stratum). Certainty stratum (optional): papers that
enter the frame with probability 1 (the in-window corpus papers), weight 1; a certainty paper that also sits in
frame-v2.json is removed from its sampled stratum's population and sample.

Whole-field estimate = (sum of random-part weights x random-part proportion + fixed count) / (random-part weight +
fixed n), where the fixed papers are the pilots and the certainty stratum. Its interval maps the Wilson interval of the
random part through the same formula, since the fixed papers have no sampling error. The Wilson interval uses Kish's effective sample size of the weighted domain, (sum w)^2 / sum w^2, in
place of the count; it ignores the finite-population correction (25% sampling), which would narrow it.

Codes are read from codes-v4/claude/<key>.json and codes-v4/agy/<key>.json (the committed copies of both coders' codes).

An adjudication entry with "override_agreed": true replaces the value even where the two coders agree (a
coordinator ruling on a field both coders coded the same way).

Usage: python -I analyze_dual.py CODINGDIR ADJ_JSON[,ADJ_JSON2] OUT_JSON SAMPLED_KEYS_FILE [CERTAINTY_KEYS_FILE]"""
import collections, json, math, sys
C, ADJS, OUT, KEYS_FILE = sys.argv[1:5]
CERT_FILE = sys.argv[5] if len(sys.argv) > 5 else None
SRC = {"system": ("criterion1_system", "value"), "task": ("criterion1_system", "task"), "evaluation": ("criterion2_evaluation", "value"),
       "include": ("include", None), "label_axes": ("label_meaning", "axes"), "endpoint_axes": ("endpoint", "axes"),
       "missing_category": ("missing_evidence", "category"), "missing_where": ("missing_evidence", "where"), "cost": ("cost_reported", "value")}
AXES = ["i_source_grounding", "ii_statement_truth", "iii_written_qualification_judgment", "iv_rater_impression", "v_organizational_decision",
        "vi_post_hire_outcome", "vii_constructed_ordering", "job_side_annotation", "perturbation_audit", "none"]


def agy(k):
    return json.load(open(f"{C}/codes-v4/agy/{k}.json"))


def get(code, f):
    top, sub = SRC[f]
    v = code.get(top) if sub is None else (code.get(top) or {}).get(sub)
    if f.endswith("axes"):
        v = tuple(sorted(x for x in (v or []) if x != "none")) or ("none",)
    return v


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(ca[x] * cb[x] for x in set(ca) | set(cb)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0, po


def wilson(p, n, z=1.96):
    if n == 0: return (None, None)
    d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


sampled = open(KEYS_FILE).read().split()
cert = open(CERT_FILE).read().split() if CERT_FILE else []
assert not set(sampled) & set(cert), "a key is both sampled and certainty"
keys = sampled + cert
cl = {k: json.load(open(f"{C}/codes-v4/claude/{k}.json")) for k in keys}
ag = {k: agy(k) for k in keys}


def agreement(ks):
    out = {}
    for f in SRC:
        if f.endswith("axes"):
            per = {ax: kappa([((ax in get(cl[k], f)), (ax in get(ag[k], f))) for k in ks]) for ax in AXES}
            out[f] = {"exact_set": round(sum(get(cl[k], f) == get(ag[k], f) for k in ks) / len(ks), 3),
                      "per_axis_kappa": {ax: round(v[0], 2) for ax, v in per.items() if any(ax in get(c[k], f) for c in (cl, ag) for k in ks)}}
        else:
            kp, po = kappa([(get(cl[k], f), get(ag[k], f)) for k in ks])
            out[f] = {"kappa": round(kp, 2), "agreement": round(po, 3)}
    return out


# final codes: agreed values, else the adjudicated value
adj = {}
for path in ADJS.split(","):
    for k, v in json.load(open(path)).items():
        assert k not in adj, f"{k} adjudicated twice"
        adj[k] = v
final = {}
for k in keys:
    row = {}
    for f in SRC:
        a, b = get(cl[k], f), get(ag[k], f)
        d = next((x for x in adj.get(k, []) if x["field"] == f), None)
        if a == b and not (d and d.get("override_agreed")):
            row[f] = a
        else:
            if d is None:
                row[f] = None
            else:
                v = d["final_value"].strip()
                if f.endswith("axes"):
                    v = tuple(sorted(x.strip() for x in v.split(",") if x.strip() and x.strip() != "none")) or ("none",)
                elif f == "include":
                    v = v.lower() == "true"
                row[f] = v
    final[k] = row
unresolved = [(k, f) for k, r in final.items() for f, v in r.items() if v is None]
if unresolved:                                       # a missing adjudication would enter the shares as a value
    sys.exit(f"unresolved codes (no adjudication for a disputed field): {unresolved}")
# weights for the sampled part
rows = [r for r in json.load(open(f"{C}/frame-v2.json"))["rows"] if r["key"] not in set(cert)]
part = lambda r: "v1" if r["rank"] < 352 else "ext"
st = lambda r: (part(r), str(r["stratum"]), r["year_bucket"])
N = collections.Counter(st(r) for r in rows)
info = {r["key"]: r for r in rows}
PILOT = {r["key"] for r in json.load(open(f"{C}/pilot-sample.json"))["sample"]}
assert PILOT <= set(sampled), "every pilot paper is in the sample"
coded_in = collections.Counter(st(info[k]) for k in sampled)
pilot_in = collections.Counter(st(info[k]) for k in sampled if k in PILOT)
w = {k: 1.0 if k in PILOT else (N[st(info[k])] - pilot_in[st(info[k])]) / (coded_in[st(info[k])] - pilot_in[st(info[k])])
     for k in sampled}


def prop(pred, base):
    kr = [k for k in sampled if base(final[k]) and k not in PILOT]   # the random part of the sample
    kp = [k for k in sampled if base(final[k]) and k in PILOT]
    kc = [k for k in cert if base(final[k])]
    out = {}
    if kr:
        num = sum(w[k] for k in kr if pred(final[k])); W = sum(w[k] for k in kr); p = num / W
        n_eff = W * W / sum(w[k] ** 2 for k in kr)          # Kish's effective sample size of the domain
        lo, hi = wilson(p, n_eff)
        pc = sum(1 for k in kp if pred(final[k]))
        g = lambda x: (W * x + pc) / (W + len(kp))           # beyond the corpus: random part plus the pilots
        n_s = len(kr) + len(kp); c_s = sum(1 for k in kr if pred(final[k])) + pc
        out["sampled"] = {"n": n_s, "count": c_s, "weighted": round(g(p), 3), "unweighted": round(c_s / n_s, 3),
                          "wilson95_on_weighted": [round(g(lo), 3), round(g(hi), 3)], "n_eff": round(n_eff, 1),
                          "weight_sum": round(W + len(kp), 1), "pilots": len(kp), "pilot_count": pc}
    if cert:
        cc = sum(1 for k in kc if pred(final[k]))
        out["certainty"] = {"n": len(kc), "count": cc, "keys": [k for k in kc if pred(final[k])]}
        if kr:
            f = lambda x: (W * x + pc + cc) / (W + len(kp) + len(kc))
            out["whole_field"] = {"n": n_s + len(kc), "count": c_s + cc, "weighted": round(f(p), 3),
                                  "interval95": [round(f(lo), 3), round(f(hi), 3)]}
    return out or None


inc = lambda r: r["include"] is True
reads = lambda r: inc(r) and r["missing_category"] != "not_applicable"
est = {
    "included": prop(inc, lambda r: True),
    "states_missing_evidence_rule_among_reading_candidate_material": prop(lambda r: r["missing_category"] not in ("no_rule_stated", "not_applicable"), reads),
    "missing_category_unknown": prop(lambda r: r["missing_category"] == "unknown", reads),
    "missing_category_negative": prop(lambda r: r["missing_category"] == "negative", reads),
    "cost_reported": prop(lambda r: r["cost"] == "yes", inc),
}
for f in ("label_axes", "endpoint_axes"):
    for ax in AXES:
        e = prop(lambda r, ax=ax: ax in r[f], inc)
        if e and any(e[p]["count"] for p in ("sampled", "certainty") if p in e): est[f"{f}:{ax}"] = e
for t in ("requirement_extraction", "matching_or_ranking", "resume_screening", "interview", "audit_of_hiring_system", "other"):
    est[f"task:{t}"] = prop(lambda r, t=t: r["task"] == t, inc)
agree = {"all": agreement(keys)}
if cert:
    agree["sampled"] = agreement(sampled); agree["certainty"] = agreement(cert)
json.dump({"n_sampled": len(sampled), "n_certainty": len(cert), "agreement": agree, "unresolved": unresolved, "estimates": est,
           "final": {k: {f: (list(v) if isinstance(v, tuple) else v) for f, v in r.items()} for k, r in final.items()}},
          open(OUT, "w"), indent=1)
print(json.dumps({"agreement_all": agree["all"], "unresolved": len(unresolved)}, indent=1)[:2500])
for name, e in est.items():
    print(f"{name:66s} {json.dumps(e)}")
