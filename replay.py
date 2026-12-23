#!/usr/bin/env python3
"""Run from the extracted supplement or repository with python replay.py."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODING = Path("litsearch/coding-pilot-2026-12-05")
HUMAN = Path("litsearch/human-check-2026-12-19")
PAPER = Path("code/paper")
OUT = Path("build")


def verify(checksums, directory):
    lines = checksums.read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        file = directory / name
        content = file.read_bytes()
        if directory == OUT:
            content = content.replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch: {file}")
    print(f"Verified {len(lines)} files against {checksums.name}", flush=True)


def run(script, *args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", script, *args], check=True,
                   stdout=subprocess.DEVNULL)


def check_json(recomputed, reference):
    if json.loads(recomputed.read_text(encoding="utf-8")) != json.loads(reference.read_text(encoding="utf-8")):
        raise SystemExit(f"Recomputed {recomputed} differs from {reference}")
    print(f"Matched {reference.name}", flush=True)


def main():
    os.chdir(ROOT)
    verify(Path("MANIFEST.txt"), Path("."))
    OUT.mkdir(exist_ok=True)
    sampled = CODING / "dual-v4-keys-frame-118.txt"
    cert = CODING / "corpus-stratum/cert-keys.txt"
    adjudications = ",".join(str(CODING / f"adjudication-{key}.json") for key in ("v4", "corpus", "manual"))
    estimates = OUT / "analysis-v4-wholefield-118.json"
    run(CODING / "tools/analyze_dual.py", CODING, adjudications, estimates, sampled, cert)
    check_json(estimates, CODING / estimates.name)
    clear = OUT / "clear-rules-118.json"
    run(CODING / "corpus-stratum/clear_rules.py", CODING, estimates, sampled, cert, clear)
    check_json(clear, CODING / "corpus-stratum" / clear.name)

    for name in ("score-all30.json", "score-excl-seen.json"):
        reference = HUMAN / name
        excluded = json.loads(reference.read_text(encoding="utf-8"))["excluded"]
        flags = ["--exclude", ",".join(excluded)] if excluded else ["--tex", OUT / "tab_humancheck_body.tex"]
        run("litsearch/scripts/score_human_check.py", CODING, HUMAN / "human-codes-2026-12-19.csv", OUT / name, *flags)
        check_json(OUT / name, reference)

    run("litsearch/scripts/compare_fulltext.py", "--render", CODING / "fulltext_compare.json",
        OUT / "tab_fulltext_body.tex")
    run(PAPER / "make_tab_field.py", "--coding", CODING, "--latex", "paper-inputs",
        "--out-tex-dir", OUT, "--out-values-dir", OUT)
    run(PAPER / "make_tables.py", "--analysis", "analysis/e1a", "--out-dir", OUT)
    run("code/e1c/make_wording_table.py", "--analysis", "analysis/e1c", "--out-dir", OUT)
    run(PAPER / "make_tab_rule_changes.py", "--e1a", "analysis/e1a", "--e1d", "analysis/e1d", "--out-tex-dir", OUT)
    run(PAPER / "make_e2_table.py", "--analysis", "analysis/e2", "--out-dir", OUT)
    verify(Path("paper-inputs/tables.sha256"), OUT)

    run(PAPER / "make_fig_candidates.py", "field", "--coding", CODING, "--analysis", estimates,
        "--sampled", sampled, "--cert", cert, "--out", OUT)
    for figure in ("rules", "tristate"):
        run(PAPER / "make_fig_candidates.py", figure, "--e1d", "analysis/e1d", "--out", OUT)
    run(PAPER / "make_fig_models.py", "--analysis", "analysis/e1a", "--panel-only", "--out", OUT / "fig_e1_panel.pdf")
    run(PAPER / "make_appendix_figures.py", "--input", OUT, "--out", OUT, "--plot", "both")
    for figure in ("field", "rules", "tristate", "e1_panel", "location", "wording"):
        for suffix, magic in (("pdf", b"%PDF-"), ("png", b"\x89PNG\r\n\x1a\n")):
            path = OUT / f"fig_{figure}.{suffix}"
            with path.open("rb") as handle:
                if handle.read(len(magic)) != magic:
                    raise SystemExit(f"Invalid figure: {path}")
    print("Rebuilt six figures (PDF and PNG) in build/")


if __name__ == "__main__":
    main()
