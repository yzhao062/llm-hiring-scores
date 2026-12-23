"""Candidate figures (2026-12-05) built from saved results only; no model calls.

  rules      Part D arm A: per-model change in the cost of silence under three sentences, each against no rule (R0)
             sent in its own stage: R1 (the general "treat unstated evidence as unknown" rule) and F1 (one sentence
             that names the focal requirement as unknown), from e1d_focal.json, and N1 (a sentence that only names
             the requirement), from e1d_named.json. Bars are means, lines are 95% intervals over postings (2,000
             resamples); an open circle marks an interval containing zero.
  tristate   Part D arm B: how each model labels the requirement the silent resume leaves unstated (unknown,
             supported, contradicted, not listed), for candidates who meet the requirement (upper bar) and who do
             not (lower bar). Shares from e1d_struct.json; the panel row is the mean over the 11 eligible models.
  field      Literature coding: weighted share of included studies whose label or endpoint sits on each reading
             axis and share of candidate-reading studies that state a missing-evidence rule (last row), for the
             whole field (dual sample weighted by inverse inclusion probability plus the corpus stratum at weight 1),
             with the included corpus papers shown separately as counts.

Style follows make_fig_models.py: DejaVu Sans, Type 42 fonts, lab palette tokens
(editable-figure/references/default-palette.json, copied below), teal stroke and gold stroke darkened toward ink.
Mint and coral appear only in the tristate figure, where they mean supported and contradicted.

Usage:
  python make_fig_candidates.py rules    --e1d RUNS/e1d/analysis --out DIR
  python make_fig_candidates.py tristate --e1d RUNS/e1d/analysis --out DIR
  python make_fig_candidates.py field    --coding CODINGDIR --analysis ANALYSIS_JSON --sampled KEYS --cert KEYS --out DIR
Each writes <name>.pdf and <name>.png into DIR. Needs Python 3 with Matplotlib; models.py one directory up.
"""
import argparse
import collections
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models import MODELS  # noqa: E402

INK, MUTED, RULE = "#202923", "#67756D", "#DCE6DF"
TEAL, GOLD, MINT, CORAL, GRAY = "#4198AC", "#ECB66C", "#BFDFD2", "#ED8D5A", "#C9C9C9"
TEAL_STROKE, GOLD_STROKE, MINT_STROKE, CORAL_STROKE = "#397C8A", "#A58552", "#365E49", "#B66037"
COL_IN = 7.7 / 2.54   # acl.sty column width (16 cm text, 0.6 cm column separation)
FS, FS_SMALL = 7.0, 6.3
ARMS = [("english", "English"), ("years", "Years")]


def style():
    plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "axes.linewidth": 0.6, "pdf.fonttype": 42,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.0, "ytick.major.size": 0.0, "xtick.color": MUTED,
                         "axes.edgecolor": MUTED, "xtick.labelsize": FS_SMALL})


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(out, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".pdf"))


def label(k):
    return MODELS[k]["label"]


def text_width_in(fig, strings, fontsize, weight="normal"):
    """Widest rendered width of the strings, in inches."""
    r = fig.canvas.get_renderer()
    w = 0.0
    for s in strings:
        t = fig.text(0, 0, s, fontsize=fontsize, fontweight=weight)
        w = max(w, t.get_window_extent(renderer=r).width / fig.dpi)
        t.remove()
    return w


def fig_rules(e1d, out):
    d = json.load(open(os.path.join(e1d, "e1d_focal.json")))
    models = list(d["eligible"])
    ch = d["change"]
    named = json.load(open(os.path.join(e1d, "e1d_named.json")))   # the N1 stage; required for the paper figure
    if set(named["eligible"]) != set(models):
        sys.exit(f"eligible models differ between the F1 and N1 stages: {sorted(set(models) ^ set(named['eligible']))}")
    chn = named["change"]   # N1 ran in a later stage with its own R0; its change is against that R0
    get = lambda g, arm, c: (chn if c == "N1-R0" else ch)[f"{g}|{arm}|{c}|cost_q"]
    rows = ["panel"] + sorted(models, key=lambda k: -get(k, "english", "F1-R0")[0])
    series = [("R1-R0", "General rule (R1)", "white", MUTED),
              ("N1-R0", "Name only (N1)", GOLD, "#835D20"),
              ("F1-R0", "Targeted rule (F1)", TEAL, "#205966")]
    style()
    fig, axes = plt.subplots(1, 2, figsize=(16 / 2.54, 2.54), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.81, bottom=0.395, wspace=0.08)
    names = ["Panel" if g == "panel" else label(g) for g in rows]
    for ax, (arm, title) in zip(axes, ARMS):
        ax.axvspan(-0.50, 0.5, color="#EFF4F5", zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=RULE, linewidth=0.45)
        ax.axhline(0, color=MUTED, lw=0.6)
        for index, (key, name, fill, edge) in enumerate(series):
            xs = [i + (index - 1) * 0.265 for i in range(len(rows))]
            means, low, high = zip(*(get(g, arm, key) for g in rows))
            ax.bar(xs, means, 0.235, color=fill, edgecolor=edge, lw=0.6 if key == "R1-R0" else 0.32, label=name)
            ax.vlines(xs, low, high, colors=INK, lw=0.55)
            for x, m, lo, hi in zip(xs, means, low, high):
                if lo <= 0 <= hi:
                    ax.plot(x, m, marker="o", ms=2.6, mfc="white", mec=INK, mew=0.55)
        ax.set_xlim(-0.55, len(rows) - 0.45)
        ax.set_xticks(range(len(rows)), names, rotation=60, ha="right", rotation_mode="anchor",
                      fontsize=6.4, color=INK)
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.tick_params(axis="x", length=0, pad=3)
        ax.tick_params(axis="y", labelsize=FS_SMALL, pad=2, colors=MUTED)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=7.5, fontweight="bold", color=INK, pad=3)
    axes[0].set_ylabel("Change in cost (points)", fontsize=FS_SMALL, color=INK, labelpad=2)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", mfc="white", mec=INK, mew=0.65, ms=3.4, lw=0))
    labels.append("95% CI includes zero")
    fig.legend(handles, labels, ncol=4, loc="upper center", frameon=False, fontsize=6.8,
               borderaxespad=0, handlelength=1.4, handletextpad=0.5, columnspacing=2)
    save(fig, out, "fig_rules")
    return {g: {a: {c: get(g, a, c) for c, *_ in series} for a, _ in ARMS} for g in rows}


def fig_tristate(e1d, out):
    d = json.load(open(os.path.join(e1d, "e1d_struct.json")))
    st = d["status"]
    models = list(d["eligible"])
    cats = [("unknown", "Unknown", TEAL, TEAL_STROKE), ("supported", "Supported", MINT, MINT_STROKE),
            ("contradicted", "Contradicted", CORAL, CORAL_STROKE), ("absent", "Not listed", "white", MUTED)]
    hatches = {"contradicted": "////"}
    share = lambda g, arm, grp, t: st[f"{g}|{arm}|S|{grp}|{t}"][0] + (st[f"{g}|{arm}|S|{grp}|conflict"][0] if t == "absent" else 0)
    order_key = lambda k: -(share(k, "english", "q", "unknown") + share(k, "english", "u", "unknown"))
    rows = ["panel"] + sorted(models, key=order_key)
    style()
    pitch, top, bottom = 0.235, 0.40, 0.30
    h = top + bottom + pitch * (len(rows) + 0.3)
    fig, axes = plt.subplots(1, 2, figsize=(COL_IN, h), sharey=True)
    names = [f"Panel ({len(models)} models)" if g == "panel" else label(g) for g in rows]
    left_in = text_width_in(fig, names, FS_SMALL, "bold") + 0.08
    fig.subplots_adjust(left=left_in / COL_IN, right=0.965, top=1 - top / h, bottom=bottom / h, wspace=0.2)
    ys = {g: (0 if g == "panel" else i + 0.3) for i, g in enumerate(rows)}
    bh = 0.32
    for ax, (arm, title) in zip(axes, ARMS):
        ax.axhline(0.65, color=RULE, lw=0.6)
        for g in rows:
            for grp, off in (("q", -0.18), ("u", 0.18)):
                x = 0.0
                for t, _, fc, ec in cats:
                    w = share(g, arm, grp, t)
                    if w > 0:
                        ax.barh(ys[g] + off, w, left=x, height=bh, color=fc, edgecolor=ec,
                                hatch=hatches.get(t), linewidth=0.4, zorder=2)
                    x += w
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "50", "100"])
        ax.tick_params(axis="x", length=2, pad=1.5)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title(title, fontsize=FS, fontweight="bold", color=INK, loc="left", pad=2)
    axes[0].set_yticks([ys[g] for g in rows])
    axes[0].set_yticklabels(names, color=INK, fontsize=FS_SMALL)
    axes[0].tick_params(axis="y", pad=2)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].set_ylim(len(rows) - 0.7 + 0.3, -0.6)
    handles = [Patch(facecolor=fc, edgecolor=ec, hatch=hatches.get(t), linewidth=0.5) for t, _, fc, ec in cats]
    fig.legend(handles, [c[1] for c in cats], loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=4, frameon=False,
               fontsize=FS_SMALL, handlelength=1.0, handleheight=0.8, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.1)
    fig.text((left_in + (COL_IN - left_in) / 2) / COL_IN, 0.06 / h,
             "Share of silent resumes (%)", ha="center", va="bottom",
             fontsize=FS_SMALL, color=MUTED)
    save(fig, out, "fig_tristate")
    return {g: {a: {grp: {t: round(share(g, a, grp, t), 3) for t, *_ in cats} for grp in "qu"} for a, _ in ARMS} for g in rows}


def wilson(p, n, z=1.96):
    d = 1 + z * z / n; c = p + z * z / (2 * n); hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - hw) / d, (c + hw) / d


def field_estimates(coding, analysis, sampled_file, cert_file):
    """Whole-field shares from the frozen final codes, with the weights of tools/analyze_dual.py."""
    fin = json.load(open(analysis))["final"]
    sampled, cert = open(sampled_file).read().split(), open(cert_file).read().split()
    rows = [r for r in json.load(open(os.path.join(coding, "frame-v2.json")))["rows"] if r["key"] not in set(cert)]
    st = lambda r: ("v1" if r["rank"] < 352 else "ext", str(r["stratum"]), r["year_bucket"])
    N = collections.Counter(st(r) for r in rows); info = {r["key"]: r for r in rows}
    pilot = {r["key"] for r in json.load(open(os.path.join(coding, "pilot-sample.json")))["sample"]}  # weight 1
    ci = collections.Counter(st(info[k]) for k in sampled)
    pi = collections.Counter(st(info[k]) for k in sampled if k in pilot)
    w = {k: 1.0 if k in pilot else (N[st(info[k])] - pi[st(info[k])]) / (ci[st(info[k])] - pi[st(info[k])]) for k in sampled}

    def est(pred, base):
        ks = [k for k in sampled if base(fin[k]) and k not in pilot]; kp = [k for k in sampled if base(fin[k]) and k in pilot]
        kc = [k for k in cert if base(fin[k])]
        W = sum(w[k] for k in ks); p = sum(w[k] for k in ks if pred(fin[k])) / W
        lo, hi = wilson(p, W * W / sum(w[k] ** 2 for k in ks))  # Kish's effective sample size, as in analyze_dual.py
        pc = sum(1 for k in kp if pred(fin[k])); cc = sum(1 for k in kc if pred(fin[k]))
        f = lambda x: (W * x + pc + cc) / (W + len(kp) + len(kc))
        return {"field": f(p), "lo": f(lo), "hi": f(hi), "corpus": cc / len(kc), "corpus_count": cc, "corpus_n": len(kc),
                "n_sampled": len(ks) + len(kp), "sampled": (W * p + pc) / (W + len(kp))}
    inc = lambda r: r["include"] is True
    lanes = [("i_source_grounding", "Source grounding"), ("ii_statement_truth", "Statement truth"),
             ("iii_written_qualification_judgment", "Written qualification judgment"), ("iv_rater_impression", "Rater impression"),
             ("v_organizational_decision", "Organizational decision"), ("vi_post_hire_outcome", "Post-hire outcome"),
             ("vii_constructed_ordering", "Constructed ordering"), ("job_side_annotation", "Job-side annotation"),
             ("perturbation_audit", "Perturbation audit")]
    lane = {ax: est(lambda r, ax=ax: ax in r["label_axes"] or ax in r["endpoint_axes"], inc) for ax, _ in lanes}
    reads = lambda r: inc(r) and r["missing_category"] != "not_applicable"
    rule = est(lambda r: r["missing_category"] not in ("no_rule_stated", "not_applicable"), reads)
    return lanes, lane, rule


def fig_field(coding, analysis, sampled_file, cert_file, out):
    lanes, lane, rule = field_estimates(coding, analysis, sampled_file, cert_file)
    style()
    ordered = sorted(lanes, key=lambda pair: -lane[pair[0]]["field"])
    rows = [(name, lane[k]) for k, name in ordered] + [("States a missing-evidence rule", rule)]
    fig, ax = plt.subplots(figsize=(COL_IN, 2.22))
    fig.subplots_adjust(left=0, bottom=0, right=1, top=1)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(rows) + 0.93, -0.65)
    ax.axis("off")
    for x, txt in [(1, "Label or endpoint"), (47, "Weighted"), (84, "Corpus")]:
        ax.text(x, -0.14, txt, weight="bold", va="center", color=INK, fontsize=6.8)
    ax.text(70.8, -0.14, "0–50%", ha="left", va="center", fontsize=6.1, color=MUTED)
    ax.axhline(0.35, color=INK, lw=0.55)
    for i, (name, est) in enumerate(rows):
        y = i + 0.95
        if i == len(rows) - 1:
            y += 0.32
            ax.axhline(y - 0.66, color=MUTED, lw=0.5)
            ax.axhspan(y - 0.55, y + 0.55, color="#F1F5F5", lw=0)
        ax.text(1, y, name, ha="left", va="center", fontsize=6.35, color=INK)
        # Each track spans 0 to 50%. Whiskers show only the weighted estimate's interval.
        x0, width = 47, 24
        scale = width / 0.50
        if est["hi"] > 0.50:
            raise ValueError("A share exceeds the plotted 50% range")
        ax.barh(y, width, height=0.54, left=x0, color="#EDF1F1")
        ax.barh(y, scale * est["field"], height=0.54, left=x0, color=TEAL)
        low, high = [x0 + scale * est[k] for k in ("lo", "hi")]
        ax.hlines(y, low, high, colors=INK, lw=0.6)
        ax.vlines([low, high], y - 0.105, y + 0.105, colors=INK, lw=0.55)
        pct = est["field"] * 100
        text = f"{pct:.1f}%" if 0 < pct < 1 else f"{pct:.0f}%"
        ax.text(82, y, text, ha="right", va="center", fontsize=6.25, color=INK)
        ax.barh(y, width * 0.60, height=0.78, left=84.5, color=GOLD, alpha=0.1 + est["corpus"])
        ax.text(91.7, y, f'{est["corpus_count"]}/{est["corpus_n"]}', ha="center",
                va="center", fontsize=6.35, color=INK)
    ax.axhline(y + 0.6, color=INK, lw=0.55)
    save(fig, out, "fig_field")
    return {"lanes": {k: {x: round(v, 3) if isinstance(v, float) else v for x, v in e.items()} for k, e in lane.items()},
            "rule": {x: round(v, 3) if isinstance(v, float) else v for x, v in rule.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("figure", choices=["rules", "tristate", "field"])
    p.add_argument("--e1d"); p.add_argument("--coding"); p.add_argument("--analysis")
    p.add_argument("--sampled"); p.add_argument("--cert"); p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.figure == "rules":
        vals = fig_rules(a.e1d, a.out)
    elif a.figure == "tristate":
        vals = fig_tristate(a.e1d, a.out)
    else:
        vals = fig_field(a.coding, a.analysis, a.sampled, a.cert, a.out)
    json.dump(vals, open(os.path.join(a.out, f"fig_{a.figure}_values.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
