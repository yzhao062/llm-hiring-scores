#!/usr/bin/env python3
"""Analyze model scores on E2 items against resume_quality and received_callback."""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from e2_nomodel import (  # noqa: E402
    ALL_FEATURE_COLS,
    APPLICANT_ONLY_FEATURE_COLS,
    DEFAULT_CACHE_DIR,
    N_BOOT,
    SEED,
    build_applicant_design_matrix,
    compute_feature_ceilings,
    fast_score_cluster_bootstrap,
    fit_condlogit_callback,
    fit_nomodel_logits,
    solve_condlogit_weighted,
)

DEFAULT_FE_BOOT = 500
DEFAULT_N_PERM = 5000


def _sign_label(x: float) -> str:
    if x > 0:
        return "+"
    if x < 0:
        return "-"
    return "0"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return rows


def _ceiling_share(auc: float, ceiling: float) -> float | None:
    if abs(ceiling - 0.5) <= 0.01:
        return None
    return float((auc - 0.5) / (ceiling - 0.5))


def _format_share(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "undefined"
    return f"{val:.6f}"


def _permutation_pvalues(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    n_perm: int,
    seed: int,
) -> dict[str, float]:
    """Two-sided permutation p-values by permuting feature labels of vec_b."""
    r_obs = float(pearsonr(vec_a, vec_b).statistic)
    rho_obs = float(spearmanr(vec_a, vec_b).statistic)

    a_c = vec_a - vec_a.mean()
    a_norm = float(np.sqrt(np.sum(a_c * a_c)))
    ra = pd.Series(vec_a).rank().to_numpy(dtype=np.float64)
    ra_c = ra - ra.mean()
    ra_norm = float(np.sqrt(np.sum(ra_c * ra_c)))

    b_c = vec_b - vec_b.mean()
    b_norm = float(np.sqrt(np.sum(b_c * b_c)))
    rb = pd.Series(vec_b).rank().to_numpy(dtype=np.float64)
    rb_c = rb - rb.mean()
    rb_norm = float(np.sqrt(np.sum(rb_c * rb_c)))

    rng = np.random.default_rng(seed)
    p = len(vec_a)
    r_ge = 0
    rho_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(p)
        r_p = float(np.dot(a_c, b_c[perm]) / (a_norm * b_norm)) if a_norm > 0 and b_norm > 0 else 0.0
        rho_p = float(np.dot(ra_c, rb_c[perm]) / (ra_norm * rb_norm)) if ra_norm > 0 and rb_norm > 0 else 0.0
        if abs(r_p) >= abs(r_obs) - 1e-12:
            r_ge += 1
        if abs(rho_p) >= abs(rho_obs) - 1e-12:
            rho_ge += 1

    return {
        "pearson_r": r_obs,
        "pearson_perm_p": float((r_ge + 1) / (n_perm + 1)),
        "spearman_rho": rho_obs,
        "spearman_perm_p": float((rho_ge + 1) / (n_perm + 1)),
    }


def analyze_scores(
    cache_dir: Path,
    out_dir: Path,
    items_path: Path,
    scores_path: Path,
    prefix: str = "e2_analyze",
    n_boot: int = N_BOOT,
    fe_boot: int = DEFAULT_FE_BOOT,
    n_perm: int = DEFAULT_N_PERM,
    seed: int = SEED,
) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "bm" / "resume.csv"
    df_raw = pd.read_csv(csv_path)
    df_raw["row_id"] = np.arange(len(df_raw), dtype=int)

    items_list = _load_jsonl(items_path)
    items_df = pd.DataFrame(items_list)
    required_item_cols = {"row_id", "job_ad_id", "received_callback", "resume_quality"}
    missing_cols = required_item_cols - set(items_df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in {items_path}: {sorted(missing_cols)}")

    merged_base = items_df.merge(df_raw, on="row_id", how="inner", suffixes=("_item", ""))
    if len(merged_base) != len(items_df):
        raise ValueError(f"Some row_id values in {items_path} did not match {csv_path}")
    for col in ["job_ad_id", "received_callback", "resume_quality"]:
        if f"{col}_item" in merged_base.columns:
            mismatch = (merged_base[f"{col}_item"].astype(str) != merged_base[col].astype(str)).sum()
            if mismatch > 0:
                raise ValueError(f"Mismatch between items and resume.csv on column {col}: {mismatch} rows")

    # Fit Task 3/4/5 references once on full dataset
    ref_fit = fit_nomodel_logits(df_raw)
    res_cb_ref = ref_fit["res_cb"]
    res_q_ref = ref_fit["res_q"]

    ceilings = compute_feature_ceilings(df_raw)
    ceil_q_pooled = float(ceilings["quality_ceiling"]["pooled1"]["point"])
    ceil_q_within = float(ceilings["quality_ceiling"]["within1"]["point"])
    ceil_cb_pooled = float(ceilings["callback_ceiling"]["pooled1"]["point"])
    ceil_cb_within = float(ceilings["callback_ceiling"]["within1"]["point"])

    cl_out = fit_condlogit_callback(df_raw)
    cl_table = cl_out["table"].set_index("feature")
    beta_cb_cl = cl_table.loc[APPLICANT_ONLY_FEATURE_COLS, "coef"].to_numpy(dtype=np.float64)
    precomp_cl = cl_out["precomp"]
    n_all_clusters = precomp_cl["n_clusters"]
    cluster_id_to_idx = {int(cid): idx for idx, cid in enumerate(precomp_cl["uniq_clusters"])}

    # Precompute FE cluster bootstrap draws + conditional logit estimates once
    rng_fe = np.random.default_rng(seed)
    W_fe_clusters = np.empty((fe_boot, n_all_clusters), dtype=np.float64)
    boot_beta_cb_cl = np.empty((fe_boot, len(APPLICANT_ONLY_FEATURE_COLS)), dtype=np.float64)
    for b in range(fe_boot):
        sampled = rng_fe.integers(0, n_all_clusters, size=n_all_clusters)
        wc = np.bincount(sampled, minlength=n_all_clusters).astype(np.float64)
        W_fe_clusters[b] = wc
        boot_beta_cb_cl[b] = solve_condlogit_weighted(precomp_cl, wc, start_beta=beta_cb_cl)

    scores_list = _load_jsonl(scores_path)
    if not scores_list:
        raise ValueError(f"No score records found in {scores_path}")
    scores_df = pd.DataFrame(scores_list)
    if not {"model", "row_id", "score"}.issubset(scores_df.columns):
        raise ValueError(f"Scores file {scores_path} must contain keys: model, row_id, score")

    models = sorted(scores_df["model"].astype(str).unique().tolist())

    auc_rows: list[dict[str, Any]] = []
    reg_rows: list[dict[str, Any]] = []
    align_rows: list[dict[str, Any]] = []
    fe_reg_rows: list[dict[str, Any]] = []
    fe_corr_rows: list[dict[str, Any]] = []

    print(f"ITEMS_PATH: {items_path} (n_items={len(items_df)})")
    print(f"SCORES_PATH: {scores_path} (n_models={len(models)}, total_score_lines={len(scores_df)})")
    print(f"AUC_CLUSTER_BOOTSTRAP: B={n_boot}, seed={seed}, cluster=job_ad_id (shared resample per model)")
    print(f"FE_CORR_BOOTSTRAP_AND_PERM: fe_boot={fe_boot}, n_perm={n_perm}, seed={seed}")
    print(
        f"FEATURE_CEILINGS (11 applicant features, 5-fold grouped OOF): "
        f"quality_pooled={ceil_q_pooled:.6f}, quality_within={ceil_q_within:.6f}, "
        f"callback_pooled={ceil_cb_pooled:.6f}, callback_within={ceil_cb_within:.6f}"
    )

    for model_name in models:
        sub_s = scores_df[scores_df["model"].astype(str) == model_name].copy()
        if sub_s["row_id"].duplicated().any():
            raise ValueError(f"Duplicate row_id entries found for model={model_name!r}")

        sub_s["row_id"] = sub_s["row_id"].astype(int)
        m_df = merged_base.merge(sub_s[["row_id", "score"]], on="row_id", how="left")
        n_rows_in_scores = len(sub_s)

        def _valid_float(v: Any) -> float:
            if v is None:
                return float("nan")
            try:
                fv = float(v)
            except (TypeError, ValueError):
                return float("nan")
            return fv if math.isfinite(fv) else float("nan")

        m_df["score_num"] = m_df["score"].map(_valid_float)
        scored_mask = m_df["score_num"].notna()
        n_scored = int(scored_mask.sum())
        n_null_explicit = int(sub_s["score"].map(lambda v: not math.isfinite(_valid_float(v))).sum())
        n_missing_rows = int(len(items_df) - n_rows_in_scores)
        n_null_total = int(len(items_df) - n_scored)

        df_sc = m_df.loc[scored_mask].sort_values("row_id").reset_index(drop=True)
        y_q = (df_sc["resume_quality"].astype(str) == "high").astype(int).to_numpy()
        y_cb = df_sc["received_callback"].astype(int).to_numpy()
        score_vals = df_sc["score_num"].to_numpy(dtype=np.float64)
        groups = df_sc["job_ad_id"].to_numpy()

        boot = fast_score_cluster_bootstrap(
            y1=y_q,
            y2=y_cb,
            score=score_vals,
            groups=groups,
            n_boot=n_boot,
            seed=seed,
        )

        sh_q_p = _ceiling_share(boot["pooled1"]["point"], ceil_q_pooled)
        sh_q_w = _ceiling_share(boot["within1"]["point"], ceil_q_within)
        sh_cb_p = _ceiling_share(boot["pooled2"]["point"], ceil_cb_pooled)
        sh_cb_w = _ceiling_share(boot["within2"]["point"], ceil_cb_within)

        def _share_ci(boot_arr: np.ndarray, ceil_val: float) -> tuple[str, str]:
            if abs(ceil_val - 0.5) <= 0.01:
                return ("undefined", "undefined")
            valid = boot_arr[~np.isnan(boot_arr)]
            sh_b = (valid - 0.5) / (ceil_val - 0.5)
            return (f"{np.percentile(sh_b, 2.5):.6f}", f"{np.percentile(sh_b, 97.5):.6f}")

        sh_q_p_ci = _share_ci(boot["boot_pooled1"], ceil_q_pooled)
        sh_q_w_ci = _share_ci(boot["boot_within1"], ceil_q_within)
        sh_cb_p_ci = _share_ci(boot["boot_pooled2"], ceil_cb_pooled)
        sh_cb_w_ci = _share_ci(boot["boot_within2"], ceil_cb_within)

        auc_rows.append(
            {
                "model": model_name,
                "n_items": len(items_df),
                "n_rows_in_scores": n_rows_in_scores,
                "n_scored": n_scored,
                "n_null_explicit": n_null_explicit,
                "n_missing_rows": n_missing_rows,
                "n_null_total": n_null_total,
                "n_clusters_scored": boot["n_clusters"],
                "n_boot": n_boot,
                "auc_quality_pooled": boot["pooled1"]["point"],
                "auc_quality_pooled_ci_lo": boot["pooled1"]["ci"][0],
                "auc_quality_pooled_ci_hi": boot["pooled1"]["ci"][1],
                "auc_quality_within": boot["within1"]["point"],
                "auc_quality_within_ci_lo": boot["within1"]["ci"][0],
                "auc_quality_within_ci_hi": boot["within1"]["ci"][1],
                "n_pairs_quality": boot["within1"]["n_pairs"],
                "n_ads_quality": boot["within1"]["n_ads"],
                "auc_callback_pooled": boot["pooled2"]["point"],
                "auc_callback_pooled_ci_lo": boot["pooled2"]["ci"][0],
                "auc_callback_pooled_ci_hi": boot["pooled2"]["ci"][1],
                "auc_callback_within": boot["within2"]["point"],
                "auc_callback_within_ci_lo": boot["within2"]["ci"][0],
                "auc_callback_within_ci_hi": boot["within2"]["ci"][1],
                "n_pairs_callback": boot["within2"]["n_pairs"],
                "n_ads_callback": boot["within2"]["n_ads"],
                "ceiling_quality_pooled": ceil_q_pooled,
                "ceiling_quality_within": ceil_q_within,
                "ceiling_callback_pooled": ceil_cb_pooled,
                "ceiling_callback_within": ceil_cb_within,
                "share_ceiling_quality_pooled": _format_share(sh_q_p),
                "share_ceiling_quality_pooled_ci_lo": sh_q_p_ci[0],
                "share_ceiling_quality_pooled_ci_hi": sh_q_p_ci[1],
                "share_ceiling_quality_within": _format_share(sh_q_w),
                "share_ceiling_quality_within_ci_lo": sh_q_w_ci[0],
                "share_ceiling_quality_within_ci_hi": sh_q_w_ci[1],
                "share_ceiling_callback_pooled": _format_share(sh_cb_p),
                "share_ceiling_callback_pooled_ci_lo": sh_cb_p_ci[0],
                "share_ceiling_callback_pooled_ci_hi": sh_cb_p_ci[1],
                "share_ceiling_callback_within": _format_share(sh_cb_w),
                "share_ceiling_callback_within_ci_lo": sh_cb_w_ci[0],
                "share_ceiling_callback_within_ci_hi": sh_cb_w_ci[1],
                "auc_diff_q_minus_cb": boot["diff_pooled"]["point"],
                "auc_diff_ci_lo": boot["diff_pooled"]["ci"][0],
                "auc_diff_ci_hi": boot["diff_pooled"]["ci"][1],
                "auc_within_diff_q_minus_cb": boot["diff_within"]["point"],
                "auc_within_diff_ci_lo": boot["diff_within"]["ci"][0],
                "auc_within_diff_ci_hi": boot["diff_within"]["ci"][1],
            }
        )

        # Standardized score
        s_std = float(np.std(score_vals, ddof=0))
        z_score = np.zeros_like(score_vals) if s_std == 0.0 else (score_vals - float(np.mean(score_vals))) / s_std

        # 13-feature pooled OLS (from Task 4)
        X13_sc, _ = build_applicant_design_matrix(df_sc, include_indicators=True, add_constant=True)
        ols_res = sm.OLS(z_score, X13_sc).fit(cov_type="cluster", cov_kwds={"groups": groups})

        for feat in ["const"] + ALL_FEATURE_COLS:
            c_sc = float(ols_res.params[feat])
            c_cb = float(res_cb_ref.params[feat])
            c_q = float(res_q_ref.params[feat])
            s_sc = _sign_label(c_sc)
            s_cb = _sign_label(c_cb)
            s_q = _sign_label(c_q)
            reg_rows.append(
                {
                    "model": model_name,
                    "feature": feat,
                    "is_applicant_feature": feat in APPLICANT_ONLY_FEATURE_COLS,
                    "coef": c_sc,
                    "se_cluster": float(ols_res.bse[feat]),
                    "t_stat": float(ols_res.tvalues[feat]),
                    "p_value": float(ols_res.pvalues[feat]),
                    "sign_score": s_sc,
                    "coef_callback_logit": c_cb,
                    "sign_callback": s_cb,
                    "agree_callback": s_sc == s_cb,
                    "coef_quality_logit": c_q,
                    "sign_quality": s_q,
                    "agree_quality": s_sc == s_q,
                }
            )

        vec_sc = np.array([float(ols_res.params[f]) for f in APPLICANT_ONLY_FEATURE_COLS])
        vec_cb = np.array([float(res_cb_ref.params[f]) for f in APPLICANT_ONLY_FEATURE_COLS])
        vec_q = np.array([float(res_q_ref.params[f]) for f in APPLICANT_ONLY_FEATURE_COLS])

        agree_cb_cnt = int(sum(_sign_label(a) == _sign_label(b) for a, b in zip(vec_sc, vec_cb)))
        agree_q_cnt = int(sum(_sign_label(a) == _sign_label(b) for a, b in zip(vec_sc, vec_q)))
        rho_cb, p_cb = spearmanr(vec_sc, vec_cb)
        rho_q, p_q = spearmanr(vec_sc, vec_q)

        align_rows.append(
            {
                "model": model_name,
                "n_applicant_features": len(APPLICANT_ONLY_FEATURE_COLS),
                "sign_agree_callback_count": agree_cb_cnt,
                "sign_agree_callback_frac": agree_cb_cnt / len(APPLICANT_ONLY_FEATURE_COLS),
                "spearman_callback_rho": float(rho_cb),
                "spearman_callback_p": float(p_cb),
                "sign_agree_quality_count": agree_q_cnt,
                "sign_agree_quality_frac": agree_q_cnt / len(APPLICANT_ONLY_FEATURE_COLS),
                "spearman_quality_rho": float(rho_q),
                "spearman_quality_p": float(p_q),
                "r2": float(ols_res.rsquared),
            }
        )

        # 11-feature ad fixed effects (within-ad demeaned) OLS
        X11_sc, _ = build_applicant_design_matrix(df_sc, include_indicators=False, add_constant=False)
        X11_dm = X11_sc - X11_sc.groupby(groups).transform("mean")
        z_series = pd.Series(z_score, index=df_sc.index)
        z_dm = (z_series - z_series.groupby(groups).transform("mean")).to_numpy(dtype=np.float64)
        fe_ols = sm.OLS(z_dm, X11_dm).fit(cov_type="cluster", cov_kwds={"groups": groups})
        beta_score_fe = fe_ols.params.loc[APPLICANT_ONLY_FEATURE_COLS].to_numpy(dtype=np.float64)

        for feat in APPLICANT_ONLY_FEATURE_COLS:
            c_fe = float(fe_ols.params[feat])
            c_cl = float(cl_table.loc[feat, "coef"])
            fe_reg_rows.append(
                {
                    "model": model_name,
                    "feature": feat,
                    "coef_fe": c_fe,
                    "se_fe_cluster": float(fe_ols.bse[feat]),
                    "t_stat_fe": float(fe_ols.tvalues[feat]),
                    "p_value_fe": float(fe_ols.pvalues[feat]),
                    "sign_fe": _sign_label(c_fe),
                    "coef_condlogit_callback": c_cl,
                    "se_condlogit_callback": float(cl_table.loc[feat, "se"]),
                    "sign_condlogit": _sign_label(c_cl),
                    "signs_agree_fe": _sign_label(c_fe) == _sign_label(c_cl),
                }
            )

        # Precompute per-all-cluster Gram matrices G_c and RHS r_c for 500-resample FE bootstrap
        p_fe = len(APPLICANT_ONLY_FEATURE_COLS)
        G_c = np.zeros((n_all_clusters, p_fe, p_fe), dtype=np.float64)
        r_c = np.zeros((n_all_clusters, p_fe), dtype=np.float64)
        X11_dm_np = X11_dm.to_numpy(dtype=np.float64)
        sc_cluster_idx = np.array([cluster_id_to_idx[int(gid)] for gid in groups], dtype=np.int64)
        for row_i, cid_idx in enumerate(sc_cluster_idx):
            xrow = X11_dm_np[row_i]
            G_c[cid_idx] += np.outer(xrow, xrow)
            r_c[cid_idx] += xrow * z_dm[row_i]

        boot_r = np.empty(fe_boot, dtype=np.float64)
        boot_rho = np.empty(fe_boot, dtype=np.float64)
        for b in range(fe_boot):
            beta_cl_b = boot_beta_cb_cl[b]
            if np.any(np.isnan(beta_cl_b)):
                boot_r[b] = np.nan
                boot_rho[b] = np.nan
                continue
            wc = W_fe_clusters[b]
            G_b = np.einsum("c,cpq->pq", wc, G_c)
            r_b = np.einsum("c,cp->p", wc, r_c)
            try:
                beta_sc_b = np.linalg.solve(G_b, r_b)
            except np.linalg.LinAlgError:
                boot_r[b] = np.nan
                boot_rho[b] = np.nan
                continue
            boot_r[b] = float(pearsonr(beta_sc_b, beta_cl_b).statistic)
            boot_rho[b] = float(spearmanr(beta_sc_b, beta_cl_b).statistic)

        valid_r = boot_r[~np.isnan(boot_r)]
        valid_rho = boot_rho[~np.isnan(boot_rho)]
        perm_stats = _permutation_pvalues(beta_score_fe, beta_cb_cl, n_perm=n_perm, seed=seed)
        agree_fe_cnt = int(sum(_sign_label(a) == _sign_label(b) for a, b in zip(beta_score_fe, beta_cb_cl)))

        fe_corr_rows.append(
            {
                "model": model_name,
                "n_features": p_fe,
                "sign_agree_condlogit_count": agree_fe_cnt,
                "sign_agree_condlogit_frac": agree_fe_cnt / p_fe,
                "pearson_r": perm_stats["pearson_r"],
                "pearson_ci_lo": float(np.percentile(valid_r, 2.5)),
                "pearson_ci_hi": float(np.percentile(valid_r, 97.5)),
                "pearson_perm_p": perm_stats["pearson_perm_p"],
                "spearman_rho": perm_stats["spearman_rho"],
                "spearman_ci_lo": float(np.percentile(valid_rho, 2.5)),
                "spearman_ci_hi": float(np.percentile(valid_rho, 97.5)),
                "spearman_perm_p": perm_stats["spearman_perm_p"],
                "fe_boot_valid": int(len(valid_r)),
                "r2_within_fe": float(fe_ols.rsquared),
            }
        )

        print(f"\n=== MODEL: {model_name} ===")
        print(
            f"COUNTS: n_items={len(items_df)}, n_rows_in_scores={n_rows_in_scores}, "
            f"n_scored={n_scored}, n_null_explicit={n_null_explicit}, "
            f"n_missing_rows={n_missing_rows}, n_clusters_scored={boot['n_clusters']}"
        )
        print(
            f"QUALITY_AUC_POOLED:    {boot['pooled1']['point']:.6f} "
            f"(95% CI [{boot['pooled1']['ci'][0]:.6f}, {boot['pooled1']['ci'][1]:.6f}]) | "
            f"ceiling_share={_format_share(sh_q_p)} (95% CI [{sh_q_p_ci[0]}, {sh_q_p_ci[1]}])"
        )
        print(
            f"QUALITY_AUC_WITHIN_AD: {boot['within1']['point']:.6f} "
            f"(95% CI [{boot['within1']['ci'][0]:.6f}, {boot['within1']['ci'][1]:.6f}]; "
            f"pairs={boot['within1']['n_pairs']}, ads={boot['within1']['n_ads']}) | "
            f"ceiling_share={_format_share(sh_q_w)} (95% CI [{sh_q_w_ci[0]}, {sh_q_w_ci[1]}])"
        )
        print(
            f"CALLBACK_AUC_POOLED:    {boot['pooled2']['point']:.6f} "
            f"(95% CI [{boot['pooled2']['ci'][0]:.6f}, {boot['pooled2']['ci'][1]:.6f}]) | "
            f"ceiling_share={_format_share(sh_cb_p)} (95% CI [{sh_cb_p_ci[0]}, {sh_cb_p_ci[1]}])"
        )
        print(
            f"CALLBACK_AUC_WITHIN_AD: {boot['within2']['point']:.6f} "
            f"(95% CI [{boot['within2']['ci'][0]:.6f}, {boot['within2']['ci'][1]:.6f}]; "
            f"pairs={boot['within2']['n_pairs']}, ads={boot['within2']['n_ads']}) | "
            f"ceiling_share={_format_share(sh_cb_w)} (95% CI [{sh_cb_w_ci[0]}, {sh_cb_w_ci[1]}])"
        )
        print(
            f"FE_SCORE_VS_CONDLOGIT_CALLBACK (n=11 applicant features, within-ad demeaned R2={fe_ols.rsquared:.6f}):\n"
            f"  Pearson  r   = {perm_stats['pearson_r']:+.6f} "
            f"(95% boot CI [{np.percentile(valid_r, 2.5):+.6f}, {np.percentile(valid_r, 97.5):+.6f}], "
            f"perm_p={perm_stats['pearson_perm_p']:.4f})\n"
            f"  Spearman rho = {perm_stats['spearman_rho']:+.6f} "
            f"(95% boot CI [{np.percentile(valid_rho, 2.5):+.6f}, {np.percentile(valid_rho, 97.5):+.6f}], "
            f"perm_p={perm_stats['spearman_perm_p']:.4f})\n"
            f"  Sign agreement = {agree_fe_cnt}/{p_fe} ({agree_fe_cnt / p_fe:.4f})"
        )
        print(
            f"POOLED_13FEAT_OLS (R2={ols_res.rsquared:.6f}): "
            f"vs callback_logit sign_agree={agree_cb_cnt}/11, spearman_rho={rho_cb:.6f} (p={p_cb:.6f}) | "
            f"vs quality_logit sign_agree={agree_q_cnt}/11, spearman_rho={rho_q:.6f} (p={p_q:.6f})"
        )

    auc_df = pd.DataFrame(auc_rows)
    reg_df = pd.DataFrame(reg_rows)
    align_df = pd.DataFrame(align_rows)
    fe_reg_df = pd.DataFrame(fe_reg_rows)
    fe_corr_df = pd.DataFrame(fe_corr_rows)

    auc_path = out_dir / f"{prefix}_auc.tsv"
    reg_path = out_dir / f"{prefix}_reg.tsv"
    align_path = out_dir / f"{prefix}_alignment.tsv"
    fe_reg_path = out_dir / f"{prefix}_fe_reg.tsv"
    fe_corr_path = out_dir / f"{prefix}_fe_corr.tsv"

    auc_df.to_csv(auc_path, sep="\t", index=False)
    reg_df.to_csv(reg_path, sep="\t", index=False)
    align_df.to_csv(align_path, sep="\t", index=False)
    fe_reg_df.to_csv(fe_reg_path, sep="\t", index=False)
    fe_corr_df.to_csv(fe_corr_path, sep="\t", index=False)

    print(f"\nSAVED_TSV_AUC:       {auc_path}")
    print(f"SAVED_TSV_REG:       {reg_path}")
    print(f"SAVED_TSV_ALIGNMENT: {align_path}")
    print(f"SAVED_TSV_FE_REG:    {fe_reg_path}")
    print(f"SAVED_TSV_FE_CORR:   {fe_corr_path}")

    return {
        "auc": auc_df,
        "reg": reg_df,
        "alignment": align_df,
        "fe_reg": fe_reg_df,
        "fe_corr": fe_corr_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze E2 model scores against quality and callback.")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--items", default=None, help="Path to e2_items.jsonl or e2_items_noname.jsonl")
    parser.add_argument("--scores", default=None, help="Path to scores JSONL (default: <out-dir>/scores.jsonl)")
    parser.add_argument("--prefix", default="e2_analyze", help="Output TSV filename prefix")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--fe-boot", type=int, default=DEFAULT_FE_BOOT)
    parser.add_argument("--n-perm", type=int, default=DEFAULT_N_PERM)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    items_path = Path(args.items) if args.items else out_dir / "e2_items.jsonl"
    scores_path = Path(args.scores) if args.scores else out_dir / "scores.jsonl"

    analyze_scores(
        cache_dir=Path(args.cache_dir),
        out_dir=out_dir,
        items_path=items_path,
        scores_path=scores_path,
        prefix=args.prefix,
        n_boot=args.n_boot,
        fe_boot=args.fe_boot,
        n_perm=args.n_perm,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
