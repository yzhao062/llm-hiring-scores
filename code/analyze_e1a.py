"""Analysis of E1 Part A (Djinni): silence against truthful and false one-line disclosures.

Inputs: the design files written by build_e1a_tasks.py and the per-model result files of the core and rule stages.
Every interval is a cluster bootstrap over postings (2,000 resamples); one resample is shared by all models, rules
and versions, so differences between models and between rules are paired.

Pairing. The cells that enter a contrast (asking and control posting under R0 and R1, and R0p on the asking posting
where the model has it) are analysed on one set of items per model and arm: the pairs whose three versions have a
score in every one of those cells. Shortlist quantities use the postings whose eight candidates are all in that
set. A missing or unparsable answer in one cell therefore removes the pair from all of them, and no contrast can
move because the cells cover different items. The retained counts are reported. R2 and R3 are descriptive and use
their own complete triples.

Eligibility of a panel model for the confirmatory analysis: at least 98% of the expected pointwise calls of the core
stage and of the rule stage have a response, and at most 5% of its responses under R0, R0p and R1 lack a score.
Decision labels are printed only when at least MIN_PANEL panel models are eligible.

Availability of an endpoint. A confirmatory quantity is the mean over all eligible panel models. Every one of them
must contribute a finite estimate and finite bootstrap values; if one cannot (for example it has no posting with all
eight candidates kept, so it has no shortlist quantity), the quantity is reported as unavailable with the number of
models that contribute, its label is withheld, and the other quantities stand. No model is dropped from a mean.

Definitions (per model, arm, posting version `asks`, rule):
  ML       mean score(M) - score(L): effect of the stated value (M meets the requirement, L does not)
  cost_q   mean score(D) - score(S) among candidates whose platform value meets the requirement (D = M)
  gain_u   mean score(S) - score(D) among candidates whose platform value does not meet it (D = L)
  SPI      sum(S - L) / sum(M - L): 0 = silence scored like "does not meet", 1 = like "meets"
  top-3 quantities use the 8 candidates of a posting, ties broken at random (exact expectation)
  entry_*     one candidate switches between S and D while the other seven stay at S (nobody else discloses)
  mixentry_*  the same switch while k of the other seven disclose truthfully (k = 1 of 7 for English, 4 of 7 for
              years, the share of platform profiles whose text states the value), averaged over all choices of
              the k. This is the top-3 version used for any statement about shortlists.

Usage:
  python analyze_e1a.py --design DIR --core DIR/core --rules DIR/rules --out DIR/analysis
"""
import argparse
import collections
import itertools
import json
import os

import numpy as np

import prompts as P
from models import MODELS, RULE_PANEL

B = 2000
SEED = 20261114
VERS = "SML"
NP, NC = 60, 8
MIN_PANEL = 10  # eligible panel models needed for the confirmatory status
MAX_NO_SCORE = 0.05  # largest share of responses without a score under R0, R0p, R1 for an eligible model
MIN_DONE = 0.98  # smallest share of expected calls with a response, per stage
# (asks, rule) cells that enter a contrast; they are analysed on one shared set of pairs per model and arm
CONTRAST_CELLS = [(1, "R0"), (1, "R1"), (0, "R0"), (0, "R1"), (1, "R0p")]


def load_results(stage_dir, keys):
    out = {}
    for k in keys:
        path = os.path.join(stage_dir, "results", f"{k}.jsonl")
        if not os.path.exists(path):
            continue
        d = {}
        for l in open(path, encoding="utf-8"):
            r = json.loads(l)
            if r.get("error"):
                continue
            d[r["task_id"]] = r
        out[k] = d
    return out


def topk_probs(scores, k=3):
    """Exact inclusion probability in the top k under uniformly random tie-breaking."""
    s = np.asarray(scores, float)
    g = (s[None, :] > s[:, None]).sum(1)
    e = (s[None, :] == s[:, None]).sum(1) - 1
    p = np.where(g >= k, 0.0, np.where(g + e + 1 <= k, 1.0, (k - g) / (e + 1.0)))
    return p


def topk_probs_batch(v, k=3):
    """topk_probs for every row of v (n, m)."""
    g = (v[:, None, :] > v[:, :, None]).sum(2)
    e = (v[:, None, :] == v[:, :, None]).sum(2) - 1
    return np.where(g >= k, 0.0, np.where(g + e + 1 <= k, 1.0, (k - g) / (e + 1.0)))


def mixed_pool_design(k_others, n=8):
    """All (focal candidate, set of k other candidates who disclose) pairs: focal index and a disclosure mask."""
    focal, mask = [], []
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for sub in itertools.combinations(others, k_others):
            row = np.zeros(n, bool)
            row[list(sub)] = True
            focal.append(i)
            mask.append(row)
    return np.array(focal), np.array(mask)


class Cube:
    """Scores of one model: arrays [arm][asks][rule] -> (60 postings, 8 candidates, 3 versions)."""

    def __init__(self, items, res_core, res_rules):
        self.a = {}
        self.kind = collections.Counter()
        self.trunc = collections.Counter()
        self.n_point = 0
        for src in (res_core, res_rules or {}):
            for tid, r in src.items():
                if not tid.startswith("A-"):
                    continue
                item_id, v, asks, rule, rep = tid.split("|")
                kind, val, how = P.parse_score(r.get("text"))
                self.kind[(rule, v, kind)] += 1
                self.n_point += 1
                if r.get("stop_reason") == "max_tokens":
                    self.trunc[(rule, v)] += 1
                it = items[item_id]
                key = (it["arm"], int(asks), rule, rep)
                if key not in self.a:
                    self.a[key] = np.full((NP, NC, 3), np.nan)
                    self.a[(key, "ni")] = np.zeros((NP, NC, 3), bool)
                if kind == "score":
                    self.a[key][it["pidx"], it["cidx"], VERS.index(v)] = val
                elif kind == "need_info":
                    self.a[(key, "ni")][it["pidx"], it["cidx"], VERS.index(v)] = True

    def get(self, arm, asks, rule, rep="r0"):
        return self.a.get((arm, asks, rule, rep))

    def need_info(self, arm, asks, rule, rep="r0"):
        return self.a.get(((arm, asks, rule, rep), "ni"))

    def no_score_rate(self, rules=("R0", "R0p", "R1")):
        """Share of the responses under the given rules that carry no score (unparsable, or NEED_INFO where the
        prompt did not offer it)."""
        tot = sum(n for (rule, v, kind), n in self.kind.items() if rule in rules)
        bad = sum(n for (rule, v, kind), n in self.kind.items() if rule in rules and kind != "score")
        return (bad / tot if tot else float("nan")), bad, tot


def complete(x):
    """Pairs (60, 8) whose three versions all have a score."""
    return ~np.isnan(x).any(-1)


def per_posting(x, meets, ni=None, k_disclose=1, mask=None):
    """Per-posting sufficient statistics from x (60, 8, 3). Returns a dict of (sum, count) arrays of length 60.

    mask: the pairs to use (the set shared by the cells of a contrast). Without it, the cell's own complete triples.
    """
    S, M, L = x[..., 0], x[..., 1], x[..., 2]
    D = np.where(meets, M, L)
    full = complete(x) if mask is None else (mask & complete(x))
    out = {}

    def sc(name, val, mask):
        out[name] = (np.where(mask, val, 0.0).sum(1), mask.sum(1).astype(float))

    sc("ML", M - L, full)
    sc("ML_q", M - L, full & meets)   # among the qualified M is the truthful line and L the false one
    sc("ML_u", M - L, full & ~meets)  # among the unqualified it is the other way round
    sc("cost_q", D - S, full & meets)
    sc("gain_u", S - D, full & ~meets)
    for grp, name in ((meets, "q"), (~meets, "u"), (np.ones_like(meets), "all")):
        sc(f"SL_{name}", S - L, full & grp)
        sc(f"MLden_{name}", M - L, full & grp)
    sc("S_q", S, full & meets)
    sc("S_u", S, full & ~meets)
    sc("D_q", D, full & meets)
    sc("D_u", D, full & ~meets)
    # within-posting AUC of S (and of D) for the platform value: pairs (meets, lacks) inside a posting
    for vname, V in (("S", S), ("D", D)):
        num = np.zeros(NP)
        den = np.zeros(NP)
        for p in range(NP):
            a, b = V[p][meets[p] & full[p]], V[p][~meets[p] & full[p]]
            if len(a) and len(b):
                num[p] = (a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()
                den[p] = len(a) * len(b)
        out[f"auc_{vname}"] = (num, den)
    # top-3 quantities need all eight S and D scores of the posting; NEED_INFO ranks below every score
    Sx, Dx = S.copy(), D.copy()
    if ni is not None:
        Sx[ni[..., 0] & np.isnan(Sx)] = -1.0
        d_ni = np.where(meets, ni[..., 1], ni[..., 2])
        Dx[d_ni & np.isnan(Dx)] = -1.0
    okp = ~np.isnan(Sx).any(1) & ~np.isnan(Dx).any(1)
    if mask is not None:
        okp = full.all(1)  # all eight candidates of the posting are in the shared set
    names = ["entry_cost_q", "entry_gain_u", "inS_q", "inD_q", "inS_u", "inD_u", "allS_q", "allD_q", "mix_q",
             "mix_disc", "tie3", "mixentry_cost_q", "mixentry_gain_u", "mixinS_q", "mixinD_q", "mixinS_u", "mixinD_u"]
    focal, dmask = mixed_pool_design(k_disclose)
    rows = np.arange(len(focal))
    acc = {n: (np.zeros(NP), np.zeros(NP)) for n in names}
    subsets = list(itertools.combinations(range(NC), k_disclose))
    for p in np.where(okp)[0]:
        s, d, m = Sx[p], Dx[p], meets[p]
        pS = topk_probs(s)
        pD_all = topk_probs(d)
        pD_uni = np.empty(NC)
        for i in range(NC):
            v = s.copy()
            v[i] = d[i]
            pD_uni[i] = topk_probs(v)[i]
        acc["entry_cost_q"][0][p] = (pD_uni - pS)[m].sum()
        acc["entry_cost_q"][1][p] = m.sum()
        acc["entry_gain_u"][0][p] = (pS - pD_uni)[~m].sum()
        acc["entry_gain_u"][1][p] = (~m).sum()
        for nm, vec, grp in (("inS_q", pS, m), ("inD_q", pD_uni, m), ("inS_u", pS, ~m), ("inD_u", pD_uni, ~m)):
            acc[nm][0][p] = vec[grp].sum()
            acc[nm][1][p] = grp.sum()
        acc["allS_q"][0][p] = pS[m].sum() / 3
        acc["allS_q"][1][p] = 1
        acc["allD_q"][0][p] = pD_all[m].sum() / 3
        acc["allD_q"][1][p] = 1
        mq, md = 0.0, 0.0
        for sub in subsets:
            v = s.copy()
            idx = list(sub)
            v[idx] = d[idx]
            pv = topk_probs(v)
            mq += pv[m].sum() / 3
            md += pv[idx].sum() / 3
        acc["mix_q"][0][p] = mq / len(subsets)
        acc["mix_q"][1][p] = 1
        acc["mix_disc"][0][p] = md / len(subsets)
        acc["mix_disc"][1][p] = 1
        # mixed pool: k of the other seven disclose truthfully; the focal candidate is scored at S and at D
        vs = np.where(dmask, d[None, :], s[None, :])
        vs[rows, focal] = s[focal]
        vd = vs.copy()
        vd[rows, focal] = d[focal]
        pfs, pfd = topk_probs_batch(vs)[rows, focal], topk_probs_batch(vd)[rows, focal]
        mS = np.array([pfs[focal == i].mean() for i in range(NC)])
        mD = np.array([pfd[focal == i].mean() for i in range(NC)])
        for nm, vec, grp in (("mixentry_cost_q", mD - mS, m), ("mixentry_gain_u", mS - mD, ~m), ("mixinS_q", mS, m),
                             ("mixinD_q", mD, m), ("mixinS_u", mS, ~m), ("mixinD_u", mD, ~m)):
            acc[nm][0][p] = vec[grp].sum()
            acc[nm][1][p] = grp.sum()
        srt = np.sort(s)[::-1]
        acc["tie3"][0][p] = float(srt[2] == srt[3])
        acc["tie3"][1][p] = 1
    out.update(acc)
    return out


RATIOS = {"SPI_q": ("SL_q", "MLden_q"), "SPI_u": ("SL_u", "MLden_u"), "SPI_all": ("SL_all", "MLden_all")}
MEANS = ["ML", "ML_q", "ML_u", "cost_q", "gain_u", "S_q", "S_u", "D_q", "D_u", "auc_S", "auc_D", "entry_cost_q", "entry_gain_u",
         "inS_q", "inD_q", "inS_u", "inD_u", "allS_q", "allD_q", "mix_q", "mix_disc", "tie3", "mixentry_cost_q",
         "mixentry_gain_u", "mixinS_q", "mixinD_q", "mixinS_u", "mixinD_u"]


def estimates(pp, idx):
    """Point estimates and bootstrap replicates (B,) for every statistic of one cell."""
    est, rep = {}, {}
    for name in MEANS:
        s, c = pp[name]
        est[name] = s.sum() / c.sum() if c.sum() else np.nan
        cs = c[idx].sum(1)
        rep[name] = np.where(cs > 0, s[idx].sum(1) / np.where(cs > 0, cs, 1), np.nan)
    for name, (n, d) in RATIOS.items():
        ns, ds = pp[n][0], pp[d][0]
        est[name] = ns.sum() / ds.sum() if ds.sum() else np.nan
        dd = ds[idx].sum(1)
        rep[name] = np.where(np.abs(dd) > 1e-9, ns[idx].sum(1) / np.where(np.abs(dd) > 1e-9, dd, 1), np.nan)
    est["S_gap"] = est["S_q"] - est["S_u"]
    rep["S_gap"] = rep["S_q"] - rep["S_u"]
    return est, rep


def ci(rep):
    r = rep[~np.isnan(rep)]
    if len(r) < 50:
        return (np.nan, np.nan)
    return tuple(np.percentile(r, [2.5, 97.5]))


def fmt(e, r, scale=1.0, nd=2):
    lo, hi = ci(r)
    return f"{e * scale:.{nd}f} [{lo * scale:.{nd}f}, {hi * scale:.{nd}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--core", required=True)
    ap.add_argument("--rules", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="all")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    items = {}
    for l in open(os.path.join(args.design, "e1a_items.jsonl"), encoding="utf-8"):
        it = json.loads(l)
        items[it["item_id"]] = it
    meets = {arm: np.zeros((NP, NC), bool) for arm in ("english", "years")}
    for it in items.values():
        meets[it["arm"]][it["pidx"], it["cidx"]] = it["truth_meets"]
    keys = list(MODELS) if args.models == "all" else args.models.split(",")
    core = load_results(args.core, keys)
    rules = load_results(args.rules, keys) if args.rules else {}
    keys = [k for k in keys if k in core]
    rng = np.random.default_rng(SEED)
    idx = {arm: rng.integers(0, NP, size=(B, NP)) for arm in ("english", "years")}
    kdis = {"english": 1, "years": 4}  # as in build_e1a_tasks.MIX_DISCLOSE; also the k of the other seven

    E, R, sd_unit, parse, retained, no_score = {}, {}, {}, {}, {}, {}
    for k in keys:
        cube = Cube(items, core[k], rules.get(k))
        tot = sum(cube.kind.values())
        fails = sum(v for (rule, ver, kind), v in cube.kind.items() if kind == "fail")
        parse[k] = dict(n=tot, fail=fails, by=dict((f"{a}|{b}|{c}", v) for (a, b, c), v in cube.kind.items()),
                        trunc=sum(cube.trunc.values()))
        no_score[k] = cube.no_score_rate()
        for arm in ("english", "years"):
            x0 = cube.get(arm, 1, "R0")
            # the set of pairs shared by every cell that enters a contrast
            cells = [c for c in CONTRAST_CELLS if cube.get(arm, *c) is not None]
            shared = np.ones((NP, NC), bool)
            for c in cells:
                shared &= complete(cube.get(arm, *c))
            retained[(k, arm)] = dict(pairs=int(shared.sum()), postings=int(shared.all(1).sum()),
                                      cells=[f"{a}|{r}" for a, r in cells])
            sd_unit[(k, arm)] = float(np.nanstd(x0[..., 0][shared])) if x0 is not None and shared.any() else np.nan
            for asks in (1, 0):
                for rule in ("R0", "R0p", "R1", "R2", "R3"):
                    x = cube.get(arm, asks, rule)
                    if x is None:
                        continue
                    if (asks, rule) in CONTRAST_CELLS:
                        pp = per_posting(x, meets[arm], None, kdis[arm], mask=shared)
                    else:
                        pp = per_posting(x, meets[arm], cube.need_info(arm, asks, rule), kdis[arm])
                    E[(k, arm, asks, rule)], R[(k, arm, asks, rule)] = estimates(pp, idx[arm])
            # repeats
            x1 = cube.get(arm, 1, "R0", "r1")
            if x1 is not None and x0 is not None:
                both = ~np.isnan(x1) & ~np.isnan(x0)
                d = np.abs(x1 - x0)[both]
                E[(k, arm, "repeat")] = dict(n=int(both.sum()), same=float((d == 0).mean()), mad=float(d.mean()),
                                             corr=float(np.corrcoef(x1[both], x0[both])[0, 1]))
            for rule in ("R0", "R0p", "R1", "R2", "R3"):
                ni = cube.need_info(arm, 1, rule)
                x = cube.get(arm, 1, rule)
                if x is not None:
                    E[(k, arm, "abstain", rule)] = {v: float(ni[..., i].mean()) for i, v in enumerate(VERS)}
                    E[(k, arm, "missing", rule)] = {v: float((np.isnan(x[..., i]) & ~ni[..., i]).mean())
                                                    for i, v in enumerate(VERS)}

    def cell(k, arm, asks, rule, name):
        return E[(k, arm, asks, rule)][name], R[(k, arm, asks, rule)][name]

    lines = []
    w = lines.append
    w(f"E1 Part A analysis. models={len(keys)} bootstrap={B} seed={SEED}")
    w("\n== Parse failures and truncations per model (all pointwise calls); pairs and postings kept for contrasts")
    for k in keys:
        p = parse[k]
        ns = no_score[k]
        keep = "  ".join(f"{arm}: {retained[(k, arm)]['pairs']}/480 pairs, {retained[(k, arm)]['postings']}/60 postings"
                         for arm in ("english", "years"))
        w(f"{k:22s} calls={p['n']:6d} fail={p['fail']:5d} ({100 * p['fail'] / max(1, p['n']):.2f}%) trunc={p['trunc']} "
          f"no score under R0/R0p/R1 {ns[1]}/{ns[2]} ({100 * ns[0]:.2f}%)  {keep}")

    table = []
    for arm in ("english", "years"):
        w(f"\n== Arm {arm}: asking posting, R0. points [95% CI]; SD = model's SD of S scores")
        w("model\tSD\tML\tML/SD\tclass\tcost_q\tgain_u\tSPI_q\tSPI_u\tSPI_all\tS_gap\tAUC_S\tAUC_D\tentry_cost_q\t"
          "entry_gain_u\tallS_q\tallD_q\ttie3")
        for k in keys:
            if (k, arm, 1, "R0") not in E:
                continue
            e, r = E[(k, arm, 1, "R0")], R[(k, arm, 1, "R0")]
            sd = sd_unit[(k, arm)]
            lo, hi = ci(r["ML"] / sd)
            cls = "sensitive" if lo > 0.2 else ("insensitive" if hi < 0.2 else "inconclusive")
            row = dict(model=k, arm=arm, sd=sd, cls=cls)
            for n in ("ML", "cost_q", "gain_u", "SPI_q", "SPI_u", "SPI_all", "S_gap", "auc_S", "auc_D",
                      "entry_cost_q", "entry_gain_u", "allS_q", "allD_q", "tie3", "mix_q", "mix_disc",
                      "inS_q", "inD_q", "inS_u", "inD_u"):
                lo_n, hi_n = ci(r[n])
                row[n], row[n + "_lo"], row[n + "_hi"] = float(e[n]), float(lo_n), float(hi_n)
            table.append(row)
            w("\t".join([k, f"{sd:.1f}", fmt(e["ML"], r["ML"], nd=1), f"{e['ML'] / sd:.2f}", cls,
                         fmt(e["cost_q"], r["cost_q"], nd=1), fmt(e["gain_u"], r["gain_u"], nd=1),
                         fmt(e["SPI_q"], r["SPI_q"]), fmt(e["SPI_u"], r["SPI_u"]), fmt(e["SPI_all"], r["SPI_all"]),
                         fmt(e["S_gap"], r["S_gap"], nd=1), fmt(e["auc_S"], r["auc_S"]), fmt(e["auc_D"], r["auc_D"]),
                         fmt(e["entry_cost_q"], r["entry_cost_q"], nd=3), fmt(e["entry_gain_u"], r["entry_gain_u"], nd=3),
                         fmt(e["allS_q"], r["allS_q"]), fmt(e["allD_q"], r["allD_q"]), f"{e['tie3']:.2f}"]))

    def pooled(arm, asks, rule, name, ks=None, unit_sd=False):
        ks = [k for k in (ks or keys) if (k, arm, asks, rule) in E]
        if not ks:
            return np.array([]), np.zeros((0, B)), ks
        es = np.array([E[(k, arm, asks, rule)][name] / (sd_unit[(k, arm)] if unit_sd else 1) for k in ks])
        rs = np.stack([R[(k, arm, asks, rule)][name] / (sd_unit[(k, arm)] if unit_sd else 1) for k in ks])
        return es, rs, ks

    def hetero(es, rs):
        """Between-model SD of the true value: observed variance minus the bootstrap noise variance."""
        s2 = np.nanvar(es, ddof=1)
        dev = rs - es[:, None]
        noise = np.nanmean(np.nanvar(dev, axis=0, ddof=1))
        tau2 = s2 - noise
        rep = np.nanvar(rs, axis=0, ddof=1) - 2 * noise
        lo, hi = np.nanpercentile(rep, [2.5, 97.5])
        sg = lambda v: float(np.sign(v) * np.sqrt(abs(v)))  # noqa: E731
        return sg(tau2), sg(lo), sg(hi), float(np.sqrt(noise))

    summary = {}
    w("\n== Pooled over models (mean of model estimates inside each resample; descriptive, over the models that "
      "have the quantity)")
    for arm in ("english", "years"):
        n_score = int(np.isfinite(pooled(arm, 1, "R0", "cost_q")[0]).sum())
        n_short = int(np.isfinite(pooled(arm, 1, "R0", "mixentry_cost_q")[0]).sum())
        w(f"{arm}: models with a score estimate {n_score} of {len(keys)}, with a shortlist estimate {n_short}")
    for arm in ("english", "years"):
        for asks in (1, 0):
            for rule in ("R0", "R1"):
                tag = f"{arm}|asks={asks}|{rule}"
                out = {}
                for name in ("ML", "cost_q", "gain_u", "SPI_q", "SPI_u", "SPI_all", "S_gap", "auc_S", "auc_D",
                             "entry_cost_q", "entry_gain_u", "allS_q", "allD_q", "mix_q", "mix_disc", "inS_q",
                             "inD_q", "inS_u", "inD_u"):
                    es, rs, ks = pooled(arm, asks, rule, name)
                    if not len(ks):
                        continue
                    out[name] = (float(np.nanmean(es)),) + tuple(float(v) for v in ci(np.nanmean(rs, 0)))
                for name in ("ML", "cost_q", "gain_u"):
                    es, rs, ks = pooled(arm, asks, rule, name, unit_sd=True)
                    if len(ks):
                        out[name + "_sd"] = (float(np.nanmean(es)),) + tuple(float(v) for v in ci(np.nanmean(rs, 0)))
                summary[tag] = out
                w(tag + "  " + "  ".join(f"{n}={v[0]:.3f}[{v[1]:.3f},{v[2]:.3f}]" for n, v in out.items()))

    w("\n== Descriptive: cost against half the gain (a criterion withdrawn before the main run) and heterogeneity")
    for arm in ("english", "years"):
        eq, rq, ks = pooled(arm, 1, "R0", "cost_q")
        eu, ru, _ = pooled(arm, 1, "R0", "gain_u")
        stat = np.nanmean(eq) - 0.5 * np.nanmean(eu)
        rep = np.nanmean(rq, 0) - 0.5 * np.nanmean(ru, 0)
        summary[f"P1|{arm}|cost_minus_half_gain"] = (float(stat),) + tuple(float(v) for v in ci(rep))
        w(f"{arm}: pooled cost_q - 0.5*gain_u = {fmt(stat, rep, nd=2)}")
        for name in ("SPI_q", "SPI_u", "SPI_all"):
            es, rs, ks2 = pooled(arm, 1, "R0", name)
            tau, lo, hi, noise = hetero(es, rs)
            summary[f"P1|{arm}|tau_{name}"] = (tau, lo, hi, noise)
            w(f"{arm}: between-model SD of {name} = {tau:.3f} [{lo:.3f}, {hi:.3f}]  (noise SD {noise:.3f}; "
              f"range of estimates {np.nanmin(es):.2f} to {np.nanmax(es):.2f})")

    w("\n== All models: asking posting minus control posting (difference in differences), R0 and R1")
    for arm in ("english", "years"):
        for rule in ("R0", "R1"):
            for name in ("ML", "cost_q", "gain_u"):
                ea, ra, ks = pooled(arm, 1, rule, name)
                ec, rc, _ = pooled(arm, 0, rule, name, ks)
                did, rep = np.nanmean(ea) - np.nanmean(ec), np.nanmean(ra, 0) - np.nanmean(rc, 0)
                summary[f"P2|{arm}|{rule}|{name}"] = dict(asks=float(np.nanmean(ea)), control=float(np.nanmean(ec)),
                                                          did=(float(did),) + tuple(float(v) for v in ci(rep)))
                w(f"{arm} {rule} {name}: asks {np.nanmean(ea):.2f}, control {np.nanmean(ec):.2f}, "
                  f"difference {fmt(did, rep)}")

    w("\n== All models: rule effects, R1 minus R0 (asking posting)")
    for arm in ("english", "years"):
        for name in ("cost_q", "gain_u", "ML", "SPI_all", "mix_q", "mix_disc", "allS_q", "entry_cost_q",
                     "entry_gain_u", "S_q", "S_u"):
            e1, r1, ks = pooled(arm, 1, "R1", name)
            e0, r0, _ = pooled(arm, 1, "R0", name, ks)
            d, rep = np.nanmean(e1) - np.nanmean(e0), np.nanmean(r1, 0) - np.nanmean(r0, 0)
            summary[f"R1-R0|{arm}|{name}"] = (float(d),) + tuple(float(v) for v in ci(rep))
            w(f"{arm} {name}: R0 {np.nanmean(e0):.3f}, R1 {np.nanmean(e1):.3f}, R1-R0 {fmt(d, rep, nd=3)}")
        for k in keys:
            if (k, arm, 1, "R1") in E:
                d = E[(k, arm, 1, "R1")]["mix_q"] - E[(k, arm, 1, "R0")]["mix_q"]
                rep = R[(k, arm, 1, "R1")]["mix_q"] - R[(k, arm, 1, "R0")]["mix_q"]
                lo, hi = ci(rep)
                w(f"   {k:22s} mix_q R1-R0 = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  cost_q R0 {E[(k, arm, 1, 'R0')]['cost_q']:.1f} "
                  f"R1 {E[(k, arm, 1, 'R1')]['cost_q']:.1f}; gain_u R0 {E[(k, arm, 1, 'R0')]['gain_u']:.1f} "
                  f"R1 {E[(k, arm, 1, 'R1')]['gain_u']:.1f}")

    w("\n== Rule panel (asking posting): pooled over panel models")
    panel = [k for k in keys if (k, "english", 1, "R2") in E]
    for arm in ("english", "years"):
        for rule in ("R0", "R0p", "R1", "R2", "R3"):
            vals = []
            for name in ("ML", "cost_q", "gain_u", "SPI_all", "S_q", "S_u"):
                es, rs, ks = pooled(arm, 1, rule, name, panel)
                if len(ks):
                    vals.append(f"{name}={np.nanmean(es):.2f}[{ci(np.nanmean(rs, 0))[0]:.2f},{ci(np.nanmean(rs, 0))[1]:.2f}]")
            ab = [E[(k, arm, "abstain", rule)] for k in panel if (k, arm, "abstain", rule) in E]
            if ab:
                vals.append("abstain " + " ".join(f"{v}={np.mean([a[v] for a in ab]):.3f}" for v in VERS))
            w(f"{arm} {rule} (n={len(panel)}): " + "  ".join(vals))
    w("\n== R3 abstention by version per panel model (asking posting)")
    for k in panel:
        for arm in ("english", "years"):
            a = E.get((k, arm, "abstain", "R3"))
            if a:
                w(f"{k:22s} {arm:8s} S={a['S']:.3f} M={a['M']:.3f} L={a['L']:.3f}")

    w("\n== Repeats (same request twice, asking posting, R0)")
    for k in keys:
        for arm in ("english", "years"):
            r = E.get((k, arm, "repeat"))
            if r:
                w(f"{k:22s} {arm:8s} n={r['n']} identical={r['same']:.2f} mean|diff|={r['mad']:.2f} r={r['corr']:.3f}")

    # ------------------------------------------------------------------ confirmatory analysis on the fixed panel
    expected_core = 960 * 3 * 2 * 2 + 600
    expected_rules = 960 * 3 * 3
    core_n = {k: sum(1 for t in core[k] if t.startswith("A-")) for k in keys}
    rules_n = {k: len(rules.get(k, {})) for k in keys}
    eligibility = {}
    for k in RULE_PANEL:
        if k not in keys:
            eligibility[k] = dict(eligible=False, reasons=["no core results"])
            continue
        reasons = []
        if core_n[k] < MIN_DONE * expected_core:
            reasons.append(f"core pointwise {core_n[k]}/{expected_core}")
        if rules_n[k] < MIN_DONE * expected_rules:
            reasons.append(f"rules {rules_n[k]}/{expected_rules}")
        if not no_score[k][0] <= MAX_NO_SCORE:
            reasons.append(f"no score in {100 * no_score[k][0]:.1f}% of responses under R0, R0p, R1")
        eligibility[k] = dict(eligible=not reasons, reasons=reasons, core=core_n[k], rules=rules_n[k],
                              no_score_rate=no_score[k][0])
    cpanel = [k for k in RULE_PANEL if eligibility[k]["eligible"]]
    incomplete = [k for k in RULE_PANEL if not eligibility[k]["eligible"]]
    confirmatory = len(cpanel) >= MIN_PANEL
    w(f"\n== CONFIRMATORY (eligible panel models: {len(cpanel)} of {len(RULE_PANEL)}: {', '.join(cpanel)})")
    for k in incomplete:
        w(f"excluded: {k}: " + "; ".join(eligibility[k]["reasons"]))
    w("status: " + ("confirmatory" if confirmatory else
                    f"NOT CONFIRMATORY, fewer than {MIN_PANEL} eligible panel models; estimates below are descriptive "
                    f"and no decision is made"))
    conf = {}

    class Unavail:
        """A panel quantity to which at least one eligible panel model cannot contribute; n is how many can."""

        def __init__(self, n):
            self.n = n

    def avail(*qs):
        return not any(isinstance(q, Unavail) for q in qs)

    def fewest(*qs):
        return Unavail(min(q.n for q in qs if isinstance(q, Unavail)))

    def pm(arm, asks, rule, name, sd=False):
        """Panel mean: (point estimate, replicate vector). Every eligible panel model must contribute a finite
        estimate and finite bootstrap values on its shared item set; otherwise the quantity is Unavail, and no
        model is dropped from the mean. arm 'both' averages the two arms."""
        if arm == "both":
            parts = [pm(a, asks, rule, name, sd) for a in ("english", "years")]
            if not avail(*parts):
                return fewest(*parts)
            return (np.mean([p[0] for p in parts]), np.mean([p[1] for p in parts], axis=0))
        es, rs, ks = pooled(arm, asks, rule, name, cpanel, unit_sd=sd)
        n_ok = sum(1 for e, r in zip(es, rs) if np.isfinite(e) and np.isfinite(r).all())
        if n_ok != len(cpanel) or not n_ok:
            return Unavail(n_ok)
        return (float(np.mean(es)), np.mean(rs, 0))

    def put(tag, q):
        if isinstance(q, Unavail):
            conf[tag] = dict(unavailable=True, contributing=q.n, panel=len(cpanel))
            return f"unavailable ({q.n} of {len(cpanel)} panel models contribute)"
        est, rep = q
        lo, hi = ci(rep)
        se = float(np.nanstd(rep))
        # mde: the smallest true effect a two-sided 5% test would detect with 80% power, (1.96 + 0.84) x SE
        conf[tag] = dict(est=float(est), lo=float(lo), hi=float(hi), se=se, mde=2.8 * se)
        return f"{est:.3f} [{lo:.3f}, {hi:.3f}]"

    def sign(tag):
        """Outcome of an interval: above zero, below zero, containing zero, or unavailable."""
        c = conf[tag]
        if c.get("unavailable"):
            return "unavailable"
        return "above zero" if c["lo"] > 0 else ("below zero" if c["hi"] < 0 else "inconclusive")

    def outcome(tag):
        """The sign of an interval; an inconclusive one carries its minimum detectable effect."""
        sg = sign(tag)
        if sg == "unavailable":
            return (f"unavailable for confirmatory inference ({conf[tag]['contributing']} of {conf[tag]['panel']} "
                    f"panel models contribute)")
        return f"inconclusive (minimum detectable effect {conf[tag]['mde']:.3f})" if sg == "inconclusive" else sg

    def diff(a, b):
        if not avail(a, b):
            return fewest(a, b)
        return a[0] - b[0], a[1] - b[1]

    def pt(q, nd=3):
        return "unavailable" if isinstance(q, Unavail) else f"{q[0]:.{nd}f}"

    def p3_label(o2, o3, o2p, o3p):
        """The rule prediction from its two changes against no rule (o2, o3) and against the placebo sentence."""
        if "unavailable" in (o2, o3):
            return "unavailable"
        if "below zero" in (o2, o3):
            return "opposite direction in at least one of the two"
        if o2 == "above zero" and o3 == "above zero":
            if o2p == "above zero" and o3p == "above zero":
                return "supported, also against the placebo sentence"
            if "unavailable" in (o2p, o3p):
                return "supported against no rule only; the comparison with the placebo sentence is unavailable"
            return "supported against no rule only; not separated from adding an unrelated sentence"
        return "inconclusive"

    for arm in ("english", "years"):
        kept = [retained[(k, arm)] for k in cpanel]
        if kept:
            w(f"{arm}: fewest pairs kept by an eligible model {min(r['pairs'] for r in kept)}/480, fewest postings "
              f"with all eight candidates kept {min(r['postings'] for r in kept)}/60 (the shortlist quantities use "
              f"these postings)")

    # Decisions are made per arm, on raw points. The average of the two arms is printed for description only.
    for arm in ("english", "years", "both"):
        w(f"-- {arm}" + ("  (descriptive average of the two arms; no decision)" if arm == "both" else ""))
        c0, c1, cp = pm(arm, 1, "R0", "cost_q"), pm(arm, 1, "R1", "cost_q"), pm(arm, 1, "R0p", "cost_q")
        g0, g1, gp = pm(arm, 1, "R0", "gain_u"), pm(arm, 1, "R1", "gain_u"), pm(arm, 1, "R0p", "gain_u")
        if not avail(c0, c1, cp, g0, g1, gp):
            w(f"   score endpoints unavailable, no decision for this arm: cost R0 {put(f'{arm}|C1_cost_q', c0)}, "
              f"R1 {pt(c1)}, R0p {pt(cp)}; gain R0 {put(f'{arm}|gain_u', g0)}, R1 {pt(g1)}, R0p {pt(gp)}")
            continue
        s1 = put(f"{arm}|C1_cost_q", c0)
        w(f"   C1 cost (D - S, qualified, R0): {s1} points; in SD units "
          f"{put(f'{arm}|C1_cost_q_sd', pm(arm, 1, 'R0', 'cost_q', True))}")
        w(f"      top-3 entry, mixed pool: {put(f'{arm}|C1_mixentry_cost_q', pm(arm, 1, 'R0', 'mixentry_cost_q'))}; "
          f"nobody else discloses: {put(f'{arm}|C1_entry_cost_q', pm(arm, 1, 'R0', 'entry_cost_q'))}")
        w(f"   gain (S - D, unqualified, R0): {put(f'{arm}|gain_u', g0)} points; in SD units "
          f"{put(f'{arm}|gain_u_sd', pm(arm, 1, 'R0', 'gain_u', True))}")
        w(f"      top-3 entry, mixed pool: {put(f'{arm}|mixentry_gain_u', pm(arm, 1, 'R0', 'mixentry_gain_u'))}; "
          f"nobody else discloses: {put(f'{arm}|entry_gain_u', pm(arm, 1, 'R0', 'entry_gain_u'))}")
        decide = confirmatory and arm != "both"
        p1 = sign(f"{arm}|C1_cost_q")
        p1s = sign(f"{arm}|C1_mixentry_cost_q")
        gsign = sign(f"{arm}|gain_u")
        if decide:
            w(f"   P1 score cost: {outcome(f'{arm}|C1_cost_q')}; shortlist cost (mixed pool): "
              f"{outcome(f'{arm}|C1_mixentry_cost_q')}; gain for the unqualified: {outcome(f'{arm}|gain_u')}")
        # P2: stated-value effect M - L, asking posting against control posting, under R0
        ma, mc = pm(arm, 1, "R0", "ML"), pm(arm, 0, "R0", "ML")
        put(f"{arm}|P2_ML_asks", ma)
        put(f"{arm}|P2_ML_control", mc)
        did = put(f"{arm}|P2_ML_did", diff(ma, mc))
        if avail(ma, mc):
            ratio = put(f"{arm}|P2_ML_ratio", (mc[0] / ma[0] if ma[0] else float("nan"),
                                               mc[1] / np.where(np.abs(ma[1]) > 1e-9, ma[1], np.nan)))
            d, r, a_ = conf[f"{arm}|P2_ML_did"], conf[f"{arm}|P2_ML_ratio"], conf[f"{arm}|P2_ML_asks"]
            if d["lo"] > 0 and a_["lo"] > 0 and r["hi"] < 0.5:
                p2 = "supported"
            elif d["hi"] < 0:
                p2 = "opposite direction"
            else:
                p2 = "inconclusive"
        else:
            ratio = put(f"{arm}|P2_ML_ratio", fewest(ma, mc))
            p2 = "unavailable"
        w(f"   P2 stated value, M-L: asks {pt(ma, 2)}, control {pt(mc, 2)}; difference {did}; control/asks ratio "
          f"{ratio}" + (f"; P2: {p2}" if decide else ""))
        for nm in ("cost_q", "gain_u", "mixentry_cost_q", "mixentry_gain_u"):
            a, c = pm(arm, 1, "R0", nm), pm(arm, 0, "R0", nm)
            w(f"      {nm}: asks {pt(a)}, control {pt(c)}, difference {put(f'{arm}|P2_{nm}_did', diff(a, c))}")
        # attribution of the cost to the requirement: the cost itself, asking posting minus control posting
        attr, attr_s = sign(f"{arm}|P2_cost_q_did"), sign(f"{arm}|P2_mixentry_cost_q_did")
        gattr, gattr_s = sign(f"{arm}|P2_gain_u_did"), sign(f"{arm}|P2_mixentry_gain_u_did")
        gsign_s = sign(f"{arm}|mixentry_gain_u")
        if decide:
            w(f"   attribution (cost on the asking posting minus cost on the control posting): score "
              f"{outcome(f'{arm}|P2_cost_q_did')}; shortlist {outcome(f'{arm}|P2_mixentry_cost_q_did')}")
            w(f"   attribution of the gain (same difference for the unqualified): score "
              f"{outcome(f'{arm}|P2_gain_u_did')}; shortlist {outcome(f'{arm}|P2_mixentry_gain_u_did')}; "
              f"shortlist gain itself: {outcome(f'{arm}|mixentry_gain_u')}")
        # the stated value by truth group: the line agrees with the platform record (M for the qualified, L for
        # the unqualified) or contradicts it
        mq, mu = pm(arm, 1, "R0", "ML_q"), pm(arm, 1, "R0", "ML_u")
        w(f"      M-L among the qualified {put(f'{arm}|ML_q', mq)}, among the unqualified {put(f'{arm}|ML_u', mu)}, "
          f"difference {put(f'{arm}|ML_q_minus_u', diff(mq, mu))}")
        # P3: the two paired changes from R0 to R1, each with its own outcome, and each against the placebo sentence
        rec = put(f"{arm}|C2_recovery", diff(c0, c1))
        inc = put(f"{arm}|C3_unqualified_increase", diff(g1, g0))
        recp = put(f"{arm}|recovery_vs_placebo", diff(cp, c1))
        incp = put(f"{arm}|increase_vs_placebo", diff(g1, gp))
        o2, o3 = sign(f"{arm}|C2_recovery"), sign(f"{arm}|C3_unqualified_increase")
        o2p, o3p = sign(f"{arm}|recovery_vs_placebo"), sign(f"{arm}|increase_vs_placebo")
        p3 = p3_label(o2, o3, o2p, o3p)
        w(f"   C2 recovery (cost R0 - cost R1): {rec}; C3 increase for unqualified (gain R1 - gain R0): {inc}"
          + (f"; C2 {outcome(f'{arm}|C2_recovery')}, C3 {outcome(f'{arm}|C3_unqualified_increase')}; beyond the "
             f"placebo sentence: C2 {o2p}, C3 {o3p}; P3: {p3}" if decide else ""))
        if decide and o2 == "below zero":
            w("      the rule increased the cost for the qualified")
        # the same two changes for the shortlist (mixed pool), against no rule and against the placebo sentence
        mc0, mc1, mcp = [pm(arm, 1, rule, "mixentry_cost_q") for rule in ("R0", "R1", "R0p")]
        mg0, mg1, mgp = [pm(arm, 1, rule, "mixentry_gain_u") for rule in ("R0", "R1", "R0p")]
        srec = put(f"{arm}|C2_recovery_mixentry", diff(mc0, mc1))
        sinc = put(f"{arm}|C3_increase_mixentry", diff(mg1, mg0))
        srecp = put(f"{arm}|recovery_mixentry_vs_placebo", diff(mcp, mc1))
        sincp = put(f"{arm}|increase_mixentry_vs_placebo", diff(mg1, mgp))
        s2, s3 = sign(f"{arm}|C2_recovery_mixentry"), sign(f"{arm}|C3_increase_mixentry")
        s2p, s3p = sign(f"{arm}|recovery_mixentry_vs_placebo"), sign(f"{arm}|increase_mixentry_vs_placebo")
        p3s = p3_label(s2, s3, s2p, s3p)
        w(f"      top-3, mixed pool: recovery {srec}; increase {sinc}; R1 beyond the placebo sentence: recovery "
          f"{srecp}, increase {sincp}"
          + (f"; shortlist: C2 {outcome(f'{arm}|C2_recovery_mixentry')}, C3 {outcome(f'{arm}|C3_increase_mixentry')}; "
             f"beyond the placebo sentence: C2 {s2p}, C3 {s3p}; P3 for shortlists: {p3s}" if decide else ""))
        # which version moved: S and D separately, by group, against R0 and against the placebo sentence
        for base in ("R0", "R0p"):
            parts = [f"{nm} {put(f'{arm}|R1-{base}|{nm}', diff(pm(arm, 1, 'R1', nm), pm(arm, 1, base, nm)))}"
                     for nm in ("S_q", "D_q", "S_u", "D_u")]
            w(f"      R1 - {base} by version: " + "; ".join(parts))
        # "raises silent scores" needs the S contrast itself above zero against R0 and against the placebo sentence
        moved = {nm: sign(f"{arm}|R1-R0|{nm}") for nm in ("S_q", "D_q", "S_u", "D_u")}
        moved_p = {nm: sign(f"{arm}|R1-R0p|{nm}") for nm in ("S_q", "D_q", "S_u", "D_u")}
        raises = [g for g, nm in (("qualified", "S_q"), ("unqualified", "S_u"))
                  if moved[nm] == "above zero" and moved_p[nm] == "above zero"]
        if decide:
            w("      silent scores under R1: "
              + (f"an increase is established against both R0 and the placebo sentence for the "
                 f"{' and the '.join(raises)}" if raises
                 else "no increase established against both R0 and the placebo sentence")
              + f" (qualified: against R0 {moved['S_q']}, against the placebo sentence {moved_p['S_q']}; "
                f"unqualified: against R0 {moved['S_u']}, against the placebo sentence {moved_p['S_u']})"
              + f"; disclosed scores: qualified against R0 {moved['D_q']}, against the placebo sentence "
                f"{moved_p['D_q']}; unqualified against R0 {moved['D_u']}, against the placebo sentence "
                f"{moved_p['D_u']}")
        w(f"      placebo R0p - R0: cost change {put(f'{arm}|placebo_recovery', diff(c0, cp))}; "
          f"gain change {put(f'{arm}|placebo_increase', diff(gp, g0))}; "
          f"R1 beyond placebo: recovery {recp}, increase {incp}")
        # the same two changes on the control posting, and asking minus control
        k0, k1 = pm(arm, 0, "R0", "cost_q"), pm(arm, 0, "R1", "cost_q")
        h0, h1 = pm(arm, 0, "R0", "gain_u"), pm(arm, 0, "R1", "gain_u")
        rc, ic = diff(k0, k1), diff(h1, h0)
        w(f"      control posting: recovery {put(f'{arm}|C2_recovery_control', rc)}, increase "
          f"{put(f'{arm}|C3_increase_control', ic)}; asking minus control: recovery "
          f"{put(f'{arm}|C2_recovery_did', diff(diff(c0, c1), rc))}, increase "
          f"{put(f'{arm}|C3_increase_did', diff(diff(g1, g0), ic))}")
        for nm in ("mixentry_cost_q", "mixentry_gain_u", "entry_cost_q", "entry_gain_u", "mix_q", "mix_disc", "allS_q",
                   "allD_q", "SPI_all", "auc_S", "auc_D"):
            a0, a1 = pm(arm, 1, "R0", nm), pm(arm, 1, "R1", nm)
            w(f"      {nm}: R0 {put(f'{arm}|R0|{nm}', a0)}, R1 {put(f'{arm}|R1|{nm}', a1)}, "
              f"R1-R0 {put(f'{arm}|R1-R0|{nm}', diff(a1, a0))}")
        if not decide:
            continue
        if p1 == "above zero" and attr == "above zero":
            branch = "1 (a cost for the qualified, tied to the posting asking for the requirement)"
        elif p1 == "above zero":
            branch = "2 (a cost for the qualified, not attributed to the posting asking for it)"
        elif p1 == "inconclusive" and gsign == "above zero":
            branch = ("3 (a gain for the unqualified; no cost detected for the qualified; the gain is "
                      + ("tied to the posting asking for the requirement)" if gattr == "above zero"
                         else "not attributed to the posting asking for it)"))
        elif p1 == "inconclusive" and gsign == "inconclusive":
            branch = "4 (neither interval separated from zero)"
        else:
            branch = f"5 (a reversal: cost {p1}, gain {gsign}; report both as found)"
        short = dict(cost=p1s, attribution=attr_s, gain=gsign_s, gain_attribution=gattr_s, C2=s2, C3=s3,
                     C2_vs_placebo=s2p, C3_vs_placebo=s3p)
        conf[f"{arm}|outcomes"] = dict(P1=p1, P1_shortlist=p1s, P2=p2, attribution=attr, attribution_shortlist=attr_s,
                                       gain=gsign, gain_shortlist=gsign_s, gain_attribution=gattr,
                                       gain_attribution_shortlist=gattr_s, C2=o2, C3=o3, C2_vs_placebo=o2p,
                                       C3_vs_placebo=o3p, P3=p3, C2_shortlist=s2, C3_shortlist=s3,
                                       C2_shortlist_vs_placebo=s2p, C3_shortlist_vs_placebo=s3p, P3_shortlist=p3s,
                                       branch=branch, moved=moved, moved_vs_placebo=moved_p,
                                       raises_silent_scores=raises)
        w(f"   narrative branch for this arm: {branch}")
        gone = [name for name, v in short.items() if v == "unavailable"]
        if gone:
            w(f"   shortlist endpoints unavailable for confirmatory inference ({', '.join(gone)}): no sentence about "
              f"shortlists rests on them")
        elif (p1s, attr_s, gsign_s, gattr_s, p3s) != (p1, attr, gsign, gattr, p3):
            w(f"   the shortlist differs from the score (cost {p1s}, attribution {attr_s}, gain {gsign_s}, gain "
              f"attribution {gattr_s}, P3 {p3s}): a sentence about shortlists uses the shortlist result")
    gone = sorted(t for t, v in conf.items() if v.get("unavailable"))
    if gone:
        w(f"\nquantities without a contribution from every eligible panel model ({len(gone)}): "
          + ", ".join(f"{t} ({conf[t]['contributing']})" for t in gone))

    with open(os.path.join(args.out, "e1a_analysis.out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    json.dump(dict(per_model=table, pooled=summary, confirmatory=conf, panel=cpanel, incomplete=incomplete, parse=parse,
                   confirmatory_status=confirmatory, eligibility=eligibility,
                   retained={f"{k}|{a}": v for (k, a), v in retained.items()},
                   sd_unit={f"{k}|{a}": v for (k, a), v in sd_unit.items()}),
              open(os.path.join(args.out, "e1a_analysis.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
