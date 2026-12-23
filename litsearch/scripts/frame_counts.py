"""Inclusion criterion 3 (public full text) applied mechanically to the stage-1b sets, by full-text source."""
import collections, json, re, sys
OPENPROC = re.compile(r"neurips|neural information processing|international conference on machine learning|\bicml\b|\biclr\b|"
                      r"learning representations|\baaai\b|\bijcai\b|proceedings of machine learning research|\bpmlr\b|ceur|"
                      r"\blrec\b|\bcoling\b|\bacl\b|\bnaacl\b|\bemnlp\b|\beacl\b|association for computational linguistics", re.I)


def source(r):
    doi = (r.get("doi") or "").lower(); v = r.get("venue") or ""
    if r.get("acl_id") or "S2-acl" in (r.get("sources") or []): return "acl"
    if r.get("arxiv_id"): return "arxiv"
    if "10.2139/ssrn" in doi or re.search(r"ssrn|social science research network", v, re.I): return "ssrn"
    if "10.3386" in doi or re.search(r"\bnber\b|national bureau of economic research", v, re.I): return "nber"
    if OPENPROC.search(v) or doi.startswith(("10.1609/", "10.24963/")): return "open_proceedings"
    if doi.startswith("10.1145/"): return "acm"  # ACM Digital Library free to read since 2026-01-01
    return "other"


def main():
    L = sys.argv[1]
    rec = {json.loads(l)["key"]: json.loads(l) for l in open(f"{L}/candidates.jsonl")}
    sets = json.load(open(f"{L}/screen2/sets.json"))
    extra = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
    out = {}
    for name, keys in list(sets.items()) + list(extra.items()):
        c = collections.Counter(source(rec[k]) for k in keys)
        out[name] = dict(total=len(keys), by_source=dict(c), criterion3=sum(v for s, v in c.items() if s != "other"))
        print(name, out[name])
    json.dump(out, open(f"{L}/frame_counts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
