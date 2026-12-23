"""Figure: per-model cost of silence and gain from silence, with 95% intervals, for the two arms.

Reads <analysis>/e1a_analysis.json (analyze_e1a.py) and writes a PDF and a PNG at the printed width. One row per
model. The twelve panel models come first and the twelve descriptive models follow, each group under its own header
band and ordered by the cost of silence in the English arm. Both series keep one color and one marker shape in both
panels: a teal circle for the cost (candidates who meet the requirement) and a gold square for the gain (candidates
who do not). An open marker means that the 95% interval includes zero. One point of score has the same length in the
two panels (the panel widths follow the axis ranges), so the arms can be compared by eye.

Colors are the lab palette (editable-figure/references/default-palette.json, copied below so the builder runs from
anywhere). The paper's tables use mint for an interval above zero and coral for one below zero, so neither carries
series identity here; teal and gold do, darkened toward ink so that the thin lines and small markers read at print
size (contrast on white at least 3:1, and the two stay apart under red-green and blue-yellow color-vision
deficiencies). The marker shapes carry the identity in grayscale.

With --panel-only, the figure holds the twelve panel models at the column width of acl.sty (7.7 cm), with short arm
titles, no header band, and one stacked key; the main text uses this version and the appendix the full one.

Usage: python make_fig_models.py --analysis DIR/analysis --out FILE.pdf [--panel-only]   (also writes FILE.png)
Needs: Python 3 with Matplotlib (headless Agg backend); models.py one directory up (labels only).
"""
import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from models import MODELS  # noqa: E402

# Lab palette tokens: ink, mutedText, rule. TEAL_STROKE is the token teal (#4198AC) mixed 25% toward ink, and
# GOLD_STROKE the token gold (#ECB66C) mixed 35% toward ink; the contrast with white is 4.8:1 and 3.5:1.
INK, MUTED, RULE = "#202923", "#67756D", "#DCE6DF"
TEAL_STROKE, GOLD_STROKE = "#397C8A", "#A58552"
SERIES = [("cost_q", "Cost of silence, candidates who meet the requirement", TEAL_STROKE, "o", -0.2),
          ("gain_u", "Gain from silence, candidates who do not", GOLD_STROKE, "s", 0.2)]
ARMS = [("english", "English requirement"), ("years", "Years-of-experience requirement")]

WIDTH_IN = 16 / 2.54  # text width of acl.sty: A4 with 2.5 cm margins, so 16 cm
COLUMN_IN = 7.7 / 2.54  # column width of acl.sty
SHORT_ARMS = [("english", "English"), ("years", "Years")]
SHORT_SERIES = ["Cost of silence (meets the requirement)", "Gain from silence (does not meet it)"]
PITCH_IN = 0.172      # vertical space of one model row
FS, FS_SMALL, MS, WHITE_EDGE = 7.5, 7.0, 4.4, 0.6
TICK_STEP = 5


def limits(rows, by, arm):
    """Axis limits from the data: half a point beyond the extreme interval ends, on the half-point grid."""
    lo = min(by[(k, arm)][s + "_lo"] for k in rows for s in ("cost_q", "gain_u"))
    hi = max(by[(k, arm)][s + "_hi"] for k in rows for s in ("cost_q", "gain_u"))
    return math.floor(lo) - 0.5, math.ceil(hi) + 0.5


def text_width_in(fig, strings, fontsize, weight="normal"):
    r = fig.canvas.get_renderer()
    w = 0.0
    for s in strings:
        t = fig.text(0, 0, s, fontsize=fontsize, fontweight=weight)
        w = max(w, t.get_window_extent(r).width / fig.dpi)
        t.remove()
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--panel-only", action="store_true", help="panel models only, at the column width")
    args = ap.parse_args()
    width = COLUMN_IN if args.panel_only else WIDTH_IN
    arms = SHORT_ARMS if args.panel_only else ARMS
    res = json.load(open(os.path.join(args.analysis, "e1a_analysis.json")))
    by = {(r["model"], r["arm"]): r for r in res["per_model"]}
    have = [k for k in MODELS if (k, "english") in by and (k, "years") in by]
    order = lambda ks: sorted(ks, key=lambda k: -by[(k, "english")]["cost_q"])  # noqa: E731
    panel = order([k for k in have if k in res["panel"]])
    rest = order([k for k in have if k not in res["panel"]])
    rows = panel if args.panel_only else panel + rest

    # Row slots: a header band for each group, then its models (no header band with --panel-only).
    groups = [("Panel models", panel)] + ([("Descriptive models", rest)] if rest and not args.panel_only else [])
    ypos, headers, spans_y, y = {}, [], [], 0
    if args.panel_only:
        for k in panel:
            ypos[k] = y
            y += 1
        spans_y.append((-0.5, y - 0.5))
    else:
        for title, ks in groups:
            headers.append((y, f"{title} ({len(ks)}), ordered by English cost of silence"))
            for k in ks:
                y += 1
                ypos[k] = y
            spans_y.append((y - len(ks) + 0.5, y + 0.5))  # from the bottom of the header band to the last row
            y += 1
    n_slots = y

    plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "axes.linewidth": 0.6, "pdf.fonttype": 42})
    lims = {arm: limits(rows, by, arm) for arm, _ in arms}
    top = 0.66 if args.panel_only else 0.55
    fig = plt.figure(figsize=(width, 0.42 + top + PITCH_IN * n_slots))
    H = fig.get_figheight()
    left = text_width_in(fig, [MODELS[k]["label"] for k in rows], FS) + 0.2
    right, gap, bottom = 0.1, 0.22, 0.42
    plot_w = width - left - right - gap
    spans = [lims[arm][1] - lims[arm][0] for arm, _ in arms]
    widths = [plot_w * s / sum(spans) for s in spans]  # equal inches per point of score in both panels
    axes, x0 = [], left
    for w in widths:
        axes.append(fig.add_axes([x0 / width, bottom / H, w / width, (H - top - bottom) / H]))
        x0 += w + gap

    for ax, (arm, title) in zip(axes, arms):
        lo, hi = lims[arm]
        ax.set_xlim(lo, hi)
        ax.set_ylim(n_slots - 0.5, -0.5)
        ax.set_facecolor("none")
        for name, _, color, marker, dy in SERIES:
            for k in rows:
                r = by[(k, arm)]
                assert lo < r[name + "_lo"] <= r[name] <= r[name + "_hi"] < hi, (k, arm, name)
                yy = ypos[k] + dy
                open_ = r[name + "_lo"] <= 0 <= r[name + "_hi"]  # the interval includes zero
                ax.plot([r[name + "_lo"], r[name + "_hi"]], [yy, yy], color=color, lw=1.2, solid_capstyle="butt",
                        zorder=2)
                ax.plot([r[name]], [yy], marker=marker, ms=MS, ls="none", zorder=3,
                        mfc="white" if open_ else color, mec="white" if not open_ else color,
                        mew=1.1 if open_ else WHITE_EDGE)
        for y_a, y_b in spans_y:  # the zero line, interrupted by the header bands
            ax.plot([0, 0], [y_a, y_b], color=INK, lw=0.8, zorder=1.5, solid_capstyle="butt")
        for k in rows:  # faint row guide, so the eye can carry a model name across to the far panel
            ax.axhline(ypos[k], color=RULE, lw=0.5, zorder=0.5)
        ax.set_xticks(range(math.ceil(lo / TICK_STEP) * TICK_STEP, int(hi) + 1, TICK_STEP))
        ax.grid(axis="x", color=RULE, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(axis="x", length=2.5, width=0.6, colors=MUTED, labelsize=FS_SMALL, pad=2)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=8, fontweight="bold", color=INK, loc="left", pad=3)
    axes[0].set_yticks([ypos[k] for k in rows])
    axes[0].set_yticklabels([MODELS[k]["label"] for k in rows], color=INK, fontsize=FS)
    axes[1].set_yticks([])

    # Header band for each group, across the label column, the gap and both panels.
    tr = blended_transform_factory(fig.transFigure, axes[0].transData)
    for y0, text in headers:
        fig.add_artist(Rectangle((0, y0 - 0.5), 1, 1, transform=tr, facecolor=RULE, edgecolor="none", zorder=-1))
        axes[0].text(0.05 / width, y0, text, transform=tr, ha="left", va="center", fontsize=FS, fontweight="bold",
                     color=INK, clip_on=False)

    # One x label centered under the two panels, and one key above them.
    fig.text((left + plot_w / 2 + gap / 2) / width, 0.05 / H,
             "Points on the 0 to 100 scale" if args.panel_only else "Score difference, points on the 0 to 100 scale",
             ha="center", va="bottom", fontsize=FS, color=MUTED)
    handles = [Line2D([], [], color=c, lw=1.2, marker=m, ms=MS, mfc=c, mec="white", mew=WHITE_EDGE)
               for _, _, c, m, _ in SERIES]
    key = dict(frameon=False, fontsize=FS, handletextpad=0.4, labelspacing=0.3, handlelength=2.0, borderaxespad=0.1)
    open_key = Line2D([], [], color=MUTED, lw=1.2, marker="o", ms=MS, mfc="white", mec=MUTED, mew=1.1)
    if args.panel_only:  # one stacked key: the column is too narrow for two side by side
        fig.legend(handles + [open_key], SHORT_SERIES + ["Open marker: interval includes zero"], loc="upper left",
                   bbox_to_anchor=(0.0, 1.0), **key)
    else:
        fig.legend(handles, [s[1] for s in SERIES], loc="upper left", bbox_to_anchor=(0.0, 1.0), **key)
        fig.legend([open_key], ["Open marker: 95% interval includes zero"], loc="upper right",
                   bbox_to_anchor=(1.0, 1.0), **key)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, metadata={"CreationDate": None})
    fig.savefig(os.path.splitext(args.out)[0] + ".png", dpi=250)
    print(f"rows {len(rows)} (panel {len(panel)}, descriptive {len(rest) if not args.panel_only else 0}) -> {args.out}")


if __name__ == "__main__":
    main()
