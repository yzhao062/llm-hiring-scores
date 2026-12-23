# What Do LLM Hiring Scores Measure? A Critical Survey

The `llm-hiring-scores` repository holds public survey materials for rebuilding selected tables and figures offline.

## Inputs

| Path | Contents |
|---|---|
| `litsearch/coding-pilot-2026-12-05/` | Paper metadata, codebook, categorical codes from two LLM coders, adjudications, reference results |
| `litsearch/human-check-2026-12-19/` | Human codes in Chinese, reference scores |
| `litsearch/query-logs/` | Search queries, counts, run times |
| `analysis/{e1a,e1c,e1d,e2}/` | Saved experiment results |
| `paper-inputs/` | Missing-evidence codes for 20 studies, table checksums |
| `code/`, `litsearch/scripts/` | Analysis and rendering code |

## Run

Use Python 3.12 from the repository root.

```bash
python -m pip install -r requirements.txt
python replay.py
```

Only installation may need network access.

## Outputs

Results go to `build/`. The ten verified table sources use the pattern `tab_*_body.tex`. These files cover `e1_score`, `e1_shortlist`, `e1c_wording`, `e1rules`, `e2`, `field`, `fulltext`, `humancheck`, `location`, `rules`.

The six figures, each in PDF and PNG, are `fig_field`, `fig_rules`, `fig_tristate`, `fig_e1_panel`, `fig_location` and `fig_wording`.

## Successful run

A successful run ends with `Rebuilt six figures (PDF and PNG) in build/`. Input files matched `MANIFEST.txt`, recomputed JSON results matched their references, and table hashes agreed.

The script checks the file type of each figure. Inspect the plots in `build/` to check their layout.

## Experiment code

The prompts and analysis scripts in `code/` document the original experiments. Running those analyses from scratch requires the withheld run inputs. The offline replay uses saved estimates instead. The optional stratified analysis uses scikit-learn. E2 analysis also uses pandas, SciPy and statsmodels.

The human check uses 是 (yes) and 否 (no). For missing evidence the categories are 没写明 (no rule stated), 当作未知 (unknown), 当作不满足 (not met), 当作满足 (met), 拒绝打分或转人工 (abstain or refer), and 不读候选人材料 (not applicable).

## Not included

Private resume text, raw model calls, full paper texts and free-text coding notes are excluded. The replay does not repeat the literature search, coding or model experiments. Nor does it rebuild the overview figure or manuscript.

## License

The [MIT License](LICENSE) applies only to the original code in this repository. It does not cover data, paper content or third-party materials.
