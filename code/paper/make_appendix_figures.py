#!/usr/bin/env python3
"""Build single-column appendix figures replacing tab_location and tab_e1c_wording.

From the repository root, run
python experiments/llm-recruitment-assessment/paper/make_appendix_figures.py
The figure inputs are the generated TeX data checked by check_e1_claims.py
and check_e1c_claims.py. Matplotlib (including fontTools and Pillow) produces
vector PDFs and 300 dpi PNG previews. No sampling is involved.
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Lab default palette tokens (from default-palette.json).
DEFAULT_PALETTE = {
    "background": "#FFFFFF",
    "mint": "#BFDFD2",
    "coral": "#ED8D5A",
    "teal": "#4198AC",
    "gold": "#ECB66C",
    "gray": "#C9C9C9",
    "ink": "#202923",
    "mutedText": "#67756D",
    "rule": "#DCE6DF",
    "mintStroke": "#365E49",
    "coralStroke": "#B66037",
}

CELL_RE = re.compile(
    r"^\s*(?:\\cellcolor\{(?P<color>[a-zA-Z]+)\}\s*)?"
    r"(?P<est>-?\d+(?:\.\d+)?)\s*"
    r"\[\s*(?P<lo>-?\d+(?:\.\d+)?)\s*,\s*(?P<hi>-?\d+(?:\.\d+)?)\s*\]\s*$"
)
GROUP_RE = re.compile(
    r"^\\multicolumn\{3\}\{@\{\}l\}\{\\textit\{(?P<label>[^}]+)\}\}\s*\\\\\s*$"
)

FIG_WIDTH_IN = 3.03
LOCATION_HEIGHT_IN = 1.96
WORDING_HEIGHT_IN = 2.30
PNG_DPI = 300

ARM_MARKER = {"English": "o", "Years": "s"}
ARM_MARKERSIZE = {"English": 4.2, "Years": 3.8}
UNICODE_MINUS = "\u2212"

# Short display headers matching the two baseline groups in tab_e1c_wording_body.tex.
WORDING_GROUP_ORDER = (
    ("Against no rule (R0)", "vs. no rule (R0)"),
    ("Against the control sentence (R0p)", "vs. control (R0p)"),
)


@dataclass(frozen=True)
class Estimate:
    est: float
    lo: float
    hi: float
    cell_color: str | None = None

    def excludes(self, ref: float) -> bool:
        return self.lo > ref or self.hi < ref

    def sign_relative_to(self, ref: float) -> str:
        if self.lo > ref:
            return "above"
        if self.hi < ref:
            return "below"
        return "includes"


@dataclass(frozen=True)
class PairedRow:
    group: str
    label: str
    english: Estimate
    years: Estimate


def blend_hex(hex_a: str, hex_b: str, t: float) -> str:
    """Linearly blend hex_a toward hex_b by fraction t in [0, 1]."""
    a = to_rgb(hex_a)
    b = to_rgb(hex_b)
    c = tuple(a[i] * (1.0 - t) + b[i] * t for i in range(3))
    return "#{:02X}{:02X}{:02X}".format(*(round(255 * ch) for ch in c))


def load_palette() -> dict[str, str]:
    tokens = dict(DEFAULT_PALETTE)
    # Darken teal and gold toward ink for print legibility and stronger grayscale separation,
    # matching the existing manuscript figures (teal circle vs gold square).
    tokens["englishColor"] = blend_hex(tokens["teal"], tokens["ink"], 0.40)
    tokens["yearsColor"] = blend_hex(tokens["gold"], tokens["ink"], 0.30)
    # Balanced endpoints for the zero-centered diverging matrix in fig_wording.
    tokens["divLow"] = blend_hex(tokens["coral"], tokens["coralStroke"], 0.16)
    tokens["divHigh"] = blend_hex(tokens["mint"], tokens["mintStroke"], 0.48)
    tokens["neutralCell"] = "#F6F7F7"
    tokens["neutralEdge"] = blend_hex(tokens["rule"], tokens["mutedText"], 0.28)
    return tokens


def strip_row_terminator(line: str) -> str:
    line = line.strip()
    if line.endswith("\\\\"):
        line = line[:-2].strip()
    return line


def parse_cell(raw: str, *, context: str, check_cellcolor: bool = False) -> Estimate:
    match = CELL_RE.match(raw)
    if not match:
        raise ValueError(f"Cannot parse cell {raw!r} ({context})")
    est = float(match.group("est"))
    lo = float(match.group("lo"))
    hi = float(match.group("hi"))
    color = match.group("color")
    if not (lo <= est <= hi):
        raise ValueError(f"Interval does not contain estimate in {context}: {est} [{lo}, {hi}]")
    if check_cellcolor:
        sign = Estimate(est, lo, hi, color).sign_relative_to(0.0)
        expected = {"above": "tabmint", "below": "tabcoral", "includes": None}[sign]
        if color != expected:
            raise ValueError(
                f"Cell shading {color!r} disagrees with interval {lo, hi} "
                f"(expected {expected!r}) in {context}"
            )
    return Estimate(est=est, lo=lo, hi=hi, cell_color=color)


def clean_label(raw: str) -> str:
    return re.sub(r"^\\quad\s*", "", raw.strip())


def parse_location_table(path: Path) -> list[PairedRow]:
    rows: list[PairedRow] = []
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        parts = strip_row_terminator(line).split("&")
        if len(parts) != 3:
            raise ValueError(f"{path.name}:{lineno}: expected 3 columns, got {len(parts)}")
        label = clean_label(parts[0])
        group = "thirds" if "third" in label.lower() else "status"
        rows.append(
            PairedRow(
                group=group,
                label=label,
                english=parse_cell(parts[1], context=f"{path.name}:{lineno} English"),
                years=parse_cell(parts[2], context=f"{path.name}:{lineno} Years"),
            )
        )
    if not rows:
        raise ValueError(f"No rows parsed from {path}")
    return rows


def parse_wording_table(path: Path) -> list[PairedRow]:
    rows: list[PairedRow] = []
    current_group: str | None = None
    for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        gmatch = GROUP_RE.match(line)
        if gmatch:
            current_group = gmatch.group("label").strip()
            continue
        if current_group is None:
            raise ValueError(f"{path.name}:{lineno}: data row before group header: {line!r}")
        parts = strip_row_terminator(line).split("&")
        if len(parts) != 3:
            raise ValueError(f"{path.name}:{lineno}: expected 3 columns, got {len(parts)}")
        label = clean_label(parts[0])
        rows.append(
            PairedRow(
                group=current_group,
                label=label,
                english=parse_cell(
                    parts[1], context=f"{path.name}:{lineno} English", check_cellcolor=True
                ),
                years=parse_cell(
                    parts[2], context=f"{path.name}:{lineno} Years", check_cellcolor=True
                ),
            )
        )
    if not rows:
        raise ValueError(f"No rows parsed from {path}")
    return rows


def fmt_tick(val: float) -> str:
    if val == 0:
        return "0"
    text = f"{val:g}"
    return text.replace("-", UNICODE_MINUS)


def fmt_signed(val: float, decimals: int = 1) -> str:
    if abs(val) < 1e-12:
        return f"{0.0:.{decimals}f}"
    sign = "+" if val > 0 else UNICODE_MINUS
    return f"{sign}{abs(val):.{decimals}f}"


def fmt_num(val: float, decimals: int = 1) -> str:
    if abs(val) < 1e-12:
        return f"{0.0:.{decimals}f}"
    text = f"{abs(val):.{decimals}f}"
    return f"{UNICODE_MINUS}{text}" if val < 0 else text


def build_location_figure(rows: list[PairedRow], colors: dict[str, str]) -> plt.Figure:
    """Compare both requirements on the same location scale within each group."""
    labels = {"All candidates": "All", "Qualified": "Meets", "Unqualified": "Falls\nshort",
              "Third, text reveals least": "Least", "Middle third": "Middle",
              "Third, text reveals most": "Most"}
    if [r.label for r in rows] != list(labels):
        raise ValueError("Unexpected location cohorts or order")
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, LOCATION_HEIGHT_IN))
    fig.subplots_adjust(left=0.108, right=0.988, top=0.76, bottom=0.21)
    xs = [0, 1, 2, 3.28, 4.28, 5.28]
    ax.set(xlim=(-0.53, 5.81), ylim=(0.44, 0.91))
    ax.set_xticks(xs, labels.values(), fontsize=6.45, color=colors["ink"])
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.tick_params(length=0, pad=2, labelsize=6.35)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=colors["rule"], lw=0.55)
    ax.axhline(0.5, color=colors["ink"], lw=0.7, ls=(0, (3, 2)))
    ax.axvline(2.64, color=colors["rule"], lw=0.8)
    for x, name in [(1, "Qualification"), (4.28, "Text signal")]:
        ax.text(x, 0.935, name, ha="center", va="bottom", fontsize=7.2,
                color=colors["ink"], weight="bold")
    for arm, offset in [("English", -0.195), ("Years", 0.195)]:
        pts = [getattr(r, arm.lower()) for r in rows]
        color = colors[arm.lower() + "Color"]
        for i, (x, v) in enumerate(zip(xs, pts)):
            if not 0.44 < v.lo <= v.est <= v.hi < 0.91:
                raise ValueError("Location or interval outside axis")
            ax.errorbar(x + offset, v.est, yerr=[[v.est-v.lo], [v.hi-v.est]],
                        marker=ARM_MARKER[arm], color=color, markersize=4.1, lw=1,
                        capsize=2.3, capthick=0.9, label=arm if i == 0 else None)
            ax.text(x + offset, v.hi + 0.018, f"{v.est:.2f}".lstrip("0"),
                    ha="center", va="bottom", fontsize=6.1, color=colors["ink"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.395), ncol=2,
              frameon=False, fontsize=6.7, handletextpad=0.4, borderaxespad=0)
    fig.text(0.54, 0.018, "Score location (0 = falls short, 1 = meets)",
             ha="center", va="bottom", fontsize=6.4, color=colors["ink"])
    return fig


def make_diverging_cmap(colors: dict[str, str]) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "lab_diverging",
        [
            (0.0, colors["divLow"]),
            (0.35, blend_hex(colors["background"], colors["coral"], 0.42)),
            (0.5, colors["background"]),
            (0.65, blend_hex(colors["background"], colors["divHigh"], 0.36)),
            (1.0, colors["divHigh"]),
        ],
        N=256,
    )


def build_wording_figure(rows: list[PairedRow], colors: dict[str, str]) -> plt.Figure:
    """Compact annotated diverging matrix: R1 and U1-U4 rows x (2 baselines x 2 arms)."""
    fig = plt.figure(figsize=(FIG_WIDTH_IN, WORDING_HEIGHT_IN), facecolor=colors["background"])

    # Pivot parsed rows by (label, group) preserving exact row order from the first baseline.
    lookup: dict[tuple[str, str], PairedRow] = {}
    row_order: list[str] = []
    first_group = WORDING_GROUP_ORDER[0][0]
    for row in rows:
        lookup[(row.label, row.group)] = row
        if row.group == first_group:
            row_order.append(row.label)

    # Verify complete 5 x 2 grid.
    for lbl in row_order:
        for grp_raw, _ in WORDING_GROUP_ORDER:
            if (lbl, grp_raw) not in lookup:
                raise ValueError(f"Missing cell for row {lbl!r}, group {grp_raw!r}")

    # Collect symmetric diverging color range across all cells.
    all_vals = [
        datum.est
        for lbl in row_order
        for grp_raw, _ in WORDING_GROUP_ORDER
        for datum in (lookup[(lbl, grp_raw)].english, lookup[(lbl, grp_raw)].years)
    ]
    vmax = max(abs(v) for v in all_vals)
    norm = Normalize(vmin=-vmax, vmax=vmax)
    cmap = make_diverging_cmap(colors)

    # Axes covering the cell grid in normalized data coordinates.
    # Columns: 0 (R0 Eng), 1 (R0 Yrs), [gutter], 2 (R0p Eng), 3 (R0p Yrs).
    col_w = 1.0
    col_gap = 0.045
    group_gap = 0.145
    col_x = [
        0.0,
        col_w + col_gap,
        2 * col_w + col_gap + group_gap,
        3 * col_w + 2 * col_gap + group_gap,
    ]
    total_w = col_x[-1] + col_w

    # Rows from top to bottom with a subtle separation below reference row R1.
    row_h = 0.90
    row_gap = 0.08
    r1_extra_gap = 0.18
    row_y: list[float] = []
    cur_y = 0.0
    for ri, lbl in enumerate(row_order):
        if ri == 1 and row_order[0] == "R1":
            cur_y += r1_extra_gap
        row_y.append(cur_y)
        cur_y += row_h + row_gap
    total_h = cur_y - row_gap

    ax = fig.add_axes([0.112, 0.215, 0.864, 0.575])
    ax.set_xlim(-0.02, total_w + 0.02)
    ax.set_ylim(total_h + 0.02, -0.02)
    ax.axis("off")

    for ri, lbl in enumerate(row_order):
        y0 = row_y[ri]
        is_r1 = lbl == "R1"
        # Row label on the left.
        ax.text(
            -0.08,
            y0 + row_h / 2.0,
            lbl,
            ha="right",
            va="center",
            fontsize=7.0,
            fontweight="bold" if is_r1 else "normal",
            color=colors["ink"],
        )

        # Horizontal dashed rule separating R1 reference row from U1-U4.
        if ri == 1 and row_order[0] == "R1":
            sep = y0 - (row_gap + r1_extra_gap) / 2.0
            ax.plot(
                [-0.36, total_w + 0.01],
                [sep, sep],
                color=colors["rule"],
                linewidth=0.75,
                linestyle=(0, (2.2, 1.8)),
                clip_on=False,
                zorder=1,
            )

        for gi, (grp_raw, _) in enumerate(WORDING_GROUP_ORDER):
            paired = lookup[(lbl, grp_raw)]
            for ai, datum in enumerate((paired.english, paired.years)):
                ci = gi * 2 + ai
                x0 = col_x[ci]
                rel = datum.sign_relative_to(0.0)
                if rel == "includes":
                    facecolor = colors["neutralCell"]
                    edgecolor = colors["neutralEdge"]
                    lw = 0.50
                    est_color = colors["ink"]
                    ci_color = colors["ink"]
                    weight = "normal"
                else:
                    facecolor = cmap(norm(datum.est))
                    edgecolor = colors["mintStroke"] if rel == "above" else colors["coralStroke"]
                    lw = 0.72
                    est_color = colors["ink"]
                    ci_color = blend_hex(colors["ink"], colors["mutedText"], 0.25)
                    weight = "bold"

                ax.add_patch(
                    Rectangle(
                        (x0, y0),
                        col_w,
                        row_h,
                        facecolor=facecolor,
                        edgecolor=edgecolor,
                        linewidth=lw,
                        zorder=2,
                    )
                )
                ax.text(
                    x0 + col_w / 2.0,
                    y0 + row_h * 0.35,
                    fmt_signed(datum.est, 1),
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    fontweight=weight,
                    color=est_color,
                    zorder=3,
                )
                ax.text(
                    x0 + col_w / 2.0,
                    y0 + row_h * 0.74,
                    f"[{fmt_num(datum.lo, 1)}, {fmt_num(datum.hi, 1)}]",
                    ha="center",
                    va="center",
                    fontsize=6.05,
                    color=ci_color,
                    zorder=3,
                )

    # Column headers: baseline super-headers and stable arm sub-headers.
    ax_pos = ax.get_position()

    def data_to_fig(xd: float, yd: float) -> tuple[float, float]:
        x_disp, y_disp = ax.transData.transform((xd, yd))
        xf, yf = fig.transFigure.inverted().transform((x_disp, y_disp))
        return xf, yf

    fig.canvas.draw()
    for gi, (_, grp_short) in enumerate(WORDING_GROUP_ORDER):
        x_left = col_x[gi * 2]
        x_right = col_x[gi * 2 + 1] + col_w
        xf_l, _ = data_to_fig(x_left, 0.0)
        xf_r, _ = data_to_fig(x_right, 0.0)
        xf_mid = 0.5 * (xf_l + xf_r)
        fig.text(
            xf_mid,
            ax_pos.y1 + 0.118,
            grp_short,
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=colors["ink"],
        )
        # Rule tying each baseline header cleanly to its two requirement columns.
        fig.lines.append(
            Line2D(
                [xf_l, xf_r],
                [ax_pos.y1 + 0.104, ax_pos.y1 + 0.104],
                transform=fig.transFigure,
                color=colors["ink"],
                linewidth=0.75,
            )
        )

        for ai, (arm_name, arm_color) in enumerate(
            (("English", colors["englishColor"]), ("Years", colors["yearsColor"]))
        ):
            ci = gi * 2 + ai
            xl_sub, _ = data_to_fig(col_x[ci], 0.0)
            xr_sub, _ = data_to_fig(col_x[ci] + col_w, 0.0)
            xc_f = 0.5 * (xl_sub + xr_sub)
            sub_y = ax_pos.y1 + 0.036
            marker_handle = Line2D(
                [], [], color=arm_color, marker=ARM_MARKER[arm_name],
                markersize=ARM_MARKERSIZE[arm_name] * 0.82, linestyle="none",
                markeredgewidth=0.4, label=arm_name,
            )
            fig.legend(
                handles=[marker_handle],
                loc="lower center",
                bbox_to_anchor=(xc_f, sub_y - 0.010),
                frameon=False,
                handlelength=0.8,
                handletextpad=0.25,
                borderaxespad=0.0,
                prop={"family": "DejaVu Sans", "size": 6.2},
            )
            # Subtle colored tick bar beneath each sub-header matching arm color.
            fig.lines.append(
                Line2D(
                    [xl_sub, xr_sub],
                    [ax_pos.y1 + 0.022, ax_pos.y1 + 0.022],
                    transform=fig.transFigure,
                    color=arm_color,
                    linewidth=1.1,
                )
            )

    # Compact bottom legend: diverging colorbar (for 95% intervals excluding 0) + incl. 0 swatch.
    cax = fig.add_axes([0.112, 0.112, 0.495, 0.040])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor(colors["mutedText"])
    cb.outline.set_linewidth(0.55)
    cb_ticks = [-1.5, -0.5, 0.0, 0.5, 1.5]
    cb.set_ticks(cb_ticks)
    cb.set_ticklabels([fmt_tick(t) for t in cb_ticks])
    cb.ax.tick_params(labelsize=5.6, length=2.0, width=0.55, pad=1.8, colors=colors["ink"])
    fig.text(
        0.50,
        0.018,
        "Change in cost of silence (pts); shaded if 95% CI excludes 0",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=colors["mutedText"],
    )

    # Separate swatch for intervals that include zero.
    sw_ax = fig.add_axes([0.662, 0.112, 0.058, 0.040])
    sw_ax.set_xlim(0, 1)
    sw_ax.set_ylim(0, 1)
    sw_ax.axis("off")
    sw_ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            1.0,
            1.0,
            facecolor=colors["neutralCell"],
            edgecolor=colors["neutralEdge"],
            linewidth=0.65,
            clip_on=False,
        )
    )
    fig.text(
        0.736,
        0.132,
        "95% CI includes 0",
        ha="left",
        va="center",
        fontsize=6.05,
        color=colors["mutedText"],
    )
    return fig


def save_outputs(fig: plt.Figure, out_dir: Path, stem: str, title: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "pdf.compression": 6,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    ):
        fig.savefig(
            pdf_path,
            format="pdf",
            facecolor="white",
            metadata={
                "Title": title,
                "Author": "make_appendix_figures.py",
                "Creator": "make_appendix_figures.py",
                "Producer": "Matplotlib",
                "CreationDate": None,
                "ModDate": None,
            },
        )
        fig.savefig(
            png_path,
            format="png",
            dpi=PNG_DPI,
            facecolor="white",
            metadata={
                "Title": title,
                "Software": "make_appendix_figures.py",
            },
        )
    plt.close(fig)


def main() -> None:
    default = Path(__file__).resolve().parents[3] / "docs/llm-recruitment-assessment/latex/generated"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=default)
    parser.add_argument("--out", type=Path, default=default)
    parser.add_argument("--plot", choices=("location", "wording", "both"), default="both")
    args = parser.parse_args()

    colors = load_palette()
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        if args.plot in ("location", "both"):
            rows = parse_location_table(args.input / "tab_location_body.tex")
            fig = build_location_figure(rows, colors)
            save_outputs(fig, args.out, "fig_location", "Location of the silent score")
        if args.plot in ("wording", "both"):
            rows = parse_wording_table(args.input / "tab_e1c_wording_body.tex")
            fig = build_wording_figure(rows, colors)
            save_outputs(fig, args.out, "fig_wording", "Change in cost of silence across R1 wordings")


if __name__ == "__main__":
    main()
