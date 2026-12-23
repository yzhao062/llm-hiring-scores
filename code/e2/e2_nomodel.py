#!/usr/bin/env python3
"""No-model baseline analyses for E2 (Bertrand & Mullainathan resume.csv)."""

import argparse
import itertools
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from statsmodels.discrete.conditional_models import ConditionalLogit

# The lab keeps long-lived data in a local data directory; pass --cache-dir to read it from elsewhere.
DEFAULT_CACHE_DIR = str(Path("./datasets-2026-11-14"))

SEED = 20261114
N_BOOT = 2000

APPLICANT_CONT_COLS = ["years_college", "years_experience"]
APPLICANT_BIN_COLS = [
    "college_degree",
    "honors",
    "worked_during_school",
    "computer_skills",
    "special_skills",
    "volunteer",
    "military",
    "employment_holes",
    "has_email_address",
]
INDICATOR_COLS = ["race_black", "gender_female"]
APPLICANT_ONLY_FEATURE_COLS = APPLICANT_CONT_COLS + APPLICANT_BIN_COLS
ALL_FEATURE_COLS = APPLICANT_ONLY_FEATURE_COLS + INDICATOR_COLS


def build_applicant_design_matrix(
    df: pd.DataFrame,
    ref_stats: tuple[pd.Series, pd.Series] | None = None,
    include_indicators: bool = True,
    add_constant: bool = True,
) -> tuple[pd.DataFrame, tuple[pd.Series, pd.Series]]:
    """Build applicant feature matrix with standardized continuous features."""
    if ref_stats is None:
        means = df[APPLICANT_CONT_COLS].astype(float).mean()
        stds = df[APPLICANT_CONT_COLS].astype(float).std(ddof=0)
        stds = stds.replace(0.0, 1.0)
    else:
        means, stds = ref_stats

    X = pd.DataFrame(index=df.index)
    for col in APPLICANT_CONT_COLS:
        X[col] = (df[col].astype(float) - means[col]) / stds[col]
    for col in APPLICANT_BIN_COLS:
        X[col] = df[col].astype(float)
    if include_indicators:
        X["race_black"] = (df["race"].astype(str) == "black").astype(float)
        X["gender_female"] = (df["gender"].astype(str) == "f").astype(float)
    if add_constant:
        X = sm.add_constant(X, has_constant="add")
    return X, (means, stds)


def fit_nomodel_logits(df: pd.DataFrame) -> dict[str, Any]:
    """Fit 13-feature clustered logistic regressions for callback and quality."""
    X, ref_stats = build_applicant_design_matrix(df, include_indicators=True, add_constant=True)
    y_cb = df["received_callback"].astype(float).to_numpy()
    y_q = (df["resume_quality"].astype(str) == "high").astype(float).to_numpy()
    groups = df["job_ad_id"].to_numpy()

    res_cb = sm.Logit(y_cb, X).fit(
        disp=False,
        maxiter=200,
        cov_type="cluster",
        cov_kwds={"groups": groups},
    )
    res_q = sm.Logit(y_q, X).fit(
        disp=False,
        maxiter=200,
        cov_type="cluster",
        cov_kwds={"groups": groups},
    )
    return {
        "X": X,
        "ref_stats": ref_stats,
        "y_cb": y_cb,
        "y_q": y_q,
        "groups": groups,
        "res_cb": res_cb,
        "res_q": res_q,
    }


def compute_within_ad_components(
    y: np.ndarray,
    score: np.ndarray,
    cluster_idx: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-cluster concordant+0.5*tie sums S_c and informative pair counts M_c."""
    y_arr = np.asarray(y, dtype=np.int64)
    s_arr = np.asarray(score, dtype=np.float64)
    S_c = np.zeros(n_clusters, dtype=np.float64)
    M_c = np.zeros(n_clusters, dtype=np.float64)

    order = np.argsort(cluster_idx, kind="mergesort")
    c_ord = cluster_idx[order]
    y_ord = y_arr[order]
    s_ord = s_arr[order]

    bounds = np.flatnonzero(np.diff(c_ord)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(c_ord)]))

    for st, en in zip(starts, ends):
        c = int(c_ord[st])
        yc = y_ord[st:en]
        sc = s_ord[st:en]
        pos = sc[yc == 1]
        neg = sc[yc == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        M_c[c] = float(len(pos) * len(neg))
        diff = pos[:, None] - neg[None, :]
        S_c[c] = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))

    return S_c, M_c


def _weighted_auc_from_sorted(
    inv_u: np.ndarray,
    n_u: int,
    y_sorted: np.ndarray,
    w_row: np.ndarray,
) -> float:
    pos_w = np.bincount(inv_u, weights=w_row * y_sorted, minlength=n_u)
    neg_w = np.bincount(inv_u, weights=w_row * (1.0 - y_sorted), minlength=n_u)
    tot_pos = float(pos_w.sum())
    tot_neg = float(neg_w.sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return float("nan")
    cum_neg_below = np.cumsum(neg_w) - neg_w
    return float(np.sum(pos_w * (cum_neg_below + 0.5 * neg_w)) / (tot_pos * tot_neg))


def _summarize_boot(point: float, boot_arr: np.ndarray) -> dict[str, Any]:
    valid = boot_arr[~np.isnan(boot_arr)]
    return {
        "point": float(point),
        "boot_mean": float(np.mean(valid)),
        "boot_sd": float(np.std(valid, ddof=1)),
        "ci": (float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))),
        "n_valid": int(len(valid)),
    }


def fast_score_cluster_bootstrap(
    y1: np.ndarray,
    y2: np.ndarray | None,
    score: np.ndarray,
    groups: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Cluster bootstrap over `groups` for pooled & within-ad AUCs using the same resamples."""
    y1_arr = np.asarray(y1, dtype=np.float64)
    s_arr = np.asarray(score, dtype=np.float64)
    g_arr = np.asarray(groups)

    _, cluster_idx = np.unique(g_arr, return_inverse=True)
    n_clusters = int(cluster_idx.max()) + 1

    order = np.argsort(s_arr, kind="mergesort")
    s_sorted = s_arr[order]
    y1_sorted = y1_arr[order]
    c_sorted = cluster_idx[order]
    _, inv_u = np.unique(s_sorted, return_inverse=True)
    n_u = int(inv_u.max()) + 1
    ones = np.ones(len(s_arr), dtype=np.float64)

    p1_point = _weighted_auc_from_sorted(inv_u, n_u, y1_sorted, ones)
    S1, M1 = compute_within_ad_components(y1_arr, s_arr, cluster_idx, n_clusters)
    w1_point = float(S1.sum() / M1.sum()) if M1.sum() > 0 else float("nan")

    if y2 is not None:
        y2_arr = np.asarray(y2, dtype=np.float64)
        y2_sorted = y2_arr[order]
        p2_point = _weighted_auc_from_sorted(inv_u, n_u, y2_sorted, ones)
        S2, M2 = compute_within_ad_components(y2_arr, s_arr, cluster_idx, n_clusters)
        w2_point = float(S2.sum() / M2.sum()) if M2.sum() > 0 else float("nan")
    else:
        y2_sorted = None
        S2 = M2 = None
        p2_point = w2_point = float("nan")

    rng = np.random.default_rng(seed)
    W_clusters = np.empty((n_boot, n_clusters), dtype=np.float64)
    boot_p1 = np.empty(n_boot, dtype=np.float64)
    boot_p2 = np.empty(n_boot, dtype=np.float64) if y2_sorted is not None else None

    for b in range(n_boot):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        wc = np.bincount(sampled, minlength=n_clusters).astype(np.float64)
        W_clusters[b] = wc
        w_row = wc[c_sorted]
        boot_p1[b] = _weighted_auc_from_sorted(inv_u, n_u, y1_sorted, w_row)
        if boot_p2 is not None and y2_sorted is not None:
            boot_p2[b] = _weighted_auc_from_sorted(inv_u, n_u, y2_sorted, w_row)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        num1 = W_clusters @ S1
        den1 = W_clusters @ M1
        boot_w1 = np.where(den1 > 0, num1 / den1, np.nan)

    out: dict[str, Any] = {
        "n_clusters": n_clusters,
        "n_boot": n_boot,
        "pooled1": _summarize_boot(p1_point, boot_p1),
        "within1": {
            **_summarize_boot(w1_point, boot_w1),
            "n_pairs": int(M1.sum()),
            "n_ads": int((M1 > 0).sum()),
        },
        "boot_pooled1": boot_p1,
        "boot_within1": boot_w1,
    }

    if boot_p2 is not None and S2 is not None and M2 is not None:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            num2 = W_clusters @ S2
            den2 = W_clusters @ M2
            boot_w2 = np.where(den2 > 0, num2 / den2, np.nan)
        diff_p = boot_p1 - boot_p2
        diff_w = boot_w1 - boot_w2
        out.update(
            {
                "pooled2": _summarize_boot(p2_point, boot_p2),
                "within2": {
                    **_summarize_boot(w2_point, boot_w2),
                    "n_pairs": int(M2.sum()),
                    "n_ads": int((M2 > 0).sum()),
                },
                "diff_pooled": _summarize_boot(p1_point - p2_point, diff_p),
                "diff_within": _summarize_boot(w1_point - w2_point, diff_w),
                "boot_pooled2": boot_p2,
                "boot_within2": boot_w2,
            }
        )
    return out


def compute_feature_ceilings(df: pd.DataFrame) -> dict[str, Any]:
    """5-fold cross-fitted logistic regression on the 11 applicant features only."""
    y_cb = df["received_callback"].astype(int).to_numpy()
    y_q = (df["resume_quality"].astype(str) == "high").astype(int).to_numpy()
    groups = df["job_ad_id"].to_numpy()

    oof_q = np.empty(len(df), dtype=np.float64)
    oof_cb = np.empty(len(df), dtype=np.float64)

    sgkf_q = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold_idx, (tr_idx, te_idx) in enumerate(sgkf_q.split(df, y_q, groups)):
        assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0
        X_tr, ref_tr = build_applicant_design_matrix(
            df.iloc[tr_idx], include_indicators=False, add_constant=True
        )
        X_te, _ = build_applicant_design_matrix(
            df.iloc[te_idx], ref_stats=ref_tr, include_indicators=False, add_constant=True
        )
        fit_q = sm.Logit(y_q[tr_idx], X_tr).fit(disp=False, maxiter=200)
        assert fit_q.mle_retvals["converged"], f"Quality ceiling fold {fold_idx} did not converge"
        oof_q[te_idx] = fit_q.predict(X_te).to_numpy()

    sgkf_cb = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold_idx, (tr_idx, te_idx) in enumerate(sgkf_cb.split(df, y_cb, groups)):
        assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0
        X_tr, ref_tr = build_applicant_design_matrix(
            df.iloc[tr_idx], include_indicators=False, add_constant=True
        )
        X_te, _ = build_applicant_design_matrix(
            df.iloc[te_idx], ref_stats=ref_tr, include_indicators=False, add_constant=True
        )
        fit_cb = sm.Logit(y_cb[tr_idx], X_tr).fit(disp=False, maxiter=200)
        assert fit_cb.mle_retvals["converged"], f"Callback ceiling fold {fold_idx} did not converge"
        oof_cb[te_idx] = fit_cb.predict(X_te).to_numpy()

    q_stats = fast_score_cluster_bootstrap(y_q, None, oof_q, groups, n_boot=N_BOOT, seed=SEED)
    cb_stats = fast_score_cluster_bootstrap(y_cb, None, oof_cb, groups, n_boot=N_BOOT, seed=SEED)
    rq_for_cb_stats = fast_score_cluster_bootstrap(
        y_cb, None, y_q.astype(np.float64), groups, n_boot=N_BOOT, seed=SEED
    )
    return {
        "oof_q": oof_q,
        "oof_cb": oof_cb,
        "quality_ceiling": q_stats,
        "callback_ceiling": cb_stats,
        "quality_label_for_callback": rq_for_cb_stats,
    }


def precompute_condlogit_data(
    X11_np: np.ndarray,
    y_cb: np.ndarray,
    groups: np.ndarray,
) -> dict[str, Any]:
    """Precompute per-ad subset feature sums for fast exact weighted conditional logit."""
    uniq_g, g_idx = np.unique(groups, return_inverse=True)
    n_clusters = len(uniq_g)
    inf_c: list[int] = []
    obs_sums: list[np.ndarray] = []
    all_cand_sums: list[np.ndarray] = []
    cand_group_ptr: list[int] = []

    for c in range(n_clusters):
        rows = np.where(g_idx == c)[0]
        yc = y_cb[rows]
        k = int(yc.sum())
        if k == 0 or k == len(rows):
            continue
        Xc = X11_np[rows]
        inf_c.append(c)
        obs_sums.append(Xc[yc == 1].sum(axis=0))
        combs = list(itertools.combinations(range(len(rows)), k))
        Z = np.array([Xc[list(comb)].sum(axis=0) for comb in combs], dtype=np.float64)
        all_cand_sums.append(Z)
        cand_group_ptr.extend([len(inf_c) - 1] * len(combs))

    return {
        "uniq_clusters": uniq_g,
        "cluster_idx": g_idx,
        "n_clusters": n_clusters,
        "inf_cluster_indices": np.array(inf_c, dtype=np.int64),
        "obs_sums": np.array(obs_sums, dtype=np.float64),
        "Z_all": np.vstack(all_cand_sums),
        "ptr": np.array(cand_group_ptr, dtype=np.int64),
        "n_inf": len(inf_c),
        "n_features": X11_np.shape[1],
    }


def solve_condlogit_weighted(
    precomp: dict[str, Any],
    w_all_clusters: np.ndarray,
    start_beta: np.ndarray | None = None,
) -> np.ndarray:
    """Exact Newton-Raphson solve for cluster-weighted conditional logit."""
    w_inf = np.asarray(w_all_clusters[precomp["inf_cluster_indices"]], dtype=np.float64)
    if float(w_inf.sum()) <= 0.0:
        return np.full(precomp["n_features"], np.nan, dtype=np.float64)

    obs_sums = precomp["obs_sums"]
    Z_all = precomp["Z_all"]
    ptr = precomp["ptr"]
    n_inf = precomp["n_inf"]
    p = precomp["n_features"]

    beta = np.zeros(p, dtype=np.float64) if start_beta is None else start_beta.copy()
    w_obs = np.sum(w_inf[:, None] * obs_sums, axis=0)

    for _ in range(30):
        eta = np.einsum("mp,p->m", Z_all, beta)
        eta_max = np.full(n_inf, -np.inf, dtype=np.float64)
        np.maximum.at(eta_max, ptr, eta)
        exp_eta = np.exp(eta - eta_max[ptr])
        denom = np.bincount(ptr, weights=exp_eta, minlength=n_inf)
        prob = exp_eta / denom[ptr]
        EZ = np.zeros((n_inf, p), dtype=np.float64)
        np.add.at(EZ, ptr, prob[:, None] * Z_all)
        grad = w_obs - np.sum(w_inf[:, None] * EZ, axis=0)
        diff = Z_all - EZ[ptr]
        wp = w_inf[ptr] * prob
        H = -np.einsum("mp,mq,m->pq", diff, diff, wp)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return np.full(p, np.nan, dtype=np.float64)
        beta -= step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return beta


def fit_condlogit_callback(df: pd.DataFrame) -> dict[str, Any]:
    """Fit statsmodels ConditionalLogit of received_callback on the 11 applicant features."""
    X11, ref_stats = build_applicant_design_matrix(
        df, include_indicators=False, add_constant=False
    )
    y_cb = df["received_callback"].astype(int).to_numpy()
    groups = df["job_ad_id"].to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod = ConditionalLogit(y_cb, X11, groups=groups)
        res = mod.fit(method="newton", disp=False)

    ci = res.conf_int()
    table = pd.DataFrame(
        {
            "feature": APPLICANT_ONLY_FEATURE_COLS,
            "coef": res.params.to_numpy(dtype=float),
            "se": res.bse.to_numpy(dtype=float),
            "ci_lo": ci[0].to_numpy(dtype=float),
            "ci_hi": ci[1].to_numpy(dtype=float),
            "z": res.tvalues.to_numpy(dtype=float),
            "p_val": res.pvalues.to_numpy(dtype=float),
        }
    )
    table["excludes_zero"] = (table["ci_lo"] > 0.0) | (table["ci_hi"] < 0.0)

    precomp = precompute_condlogit_data(X11.to_numpy(dtype=np.float64), y_cb, groups)
    beta_ours = solve_condlogit_weighted(precomp, np.ones(precomp["n_clusters"], dtype=np.float64))
    max_diff = float(np.max(np.abs(beta_ours - table["coef"].to_numpy())))
    assert max_diff < 1e-10, f"Weighted condlogit mismatch vs statsmodels: {max_diff}"

    return {
        "X11": X11,
        "ref_stats": ref_stats,
        "res": res,
        "table": table,
        "precomp": precomp,
        "n_total_ads": int(df["job_ad_id"].nunique()),
        "n_informative_ads": precomp["n_inf"],
        "n_informative_obs": int(res.nobs),
    }


def _sign_label(x: float) -> str:
    if x > 0:
        return "+"
    if x < 0:
        return "-"
    return "0"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E2 no-model baseline analyses.")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    csv_path = Path(args.cache_dir) / "bm" / "resume.csv"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    y_cb = df["received_callback"].astype(int).to_numpy()
    y_q = (df["resume_quality"].astype(str) == "high").astype(int).to_numpy()
    groups = df["job_ad_id"].to_numpy()

    print("=== 1. CALLBACK RATES & RESUME_QUALITY AUC (POOLED AND WITHIN-AD) ===")
    n_rows = len(df)
    n_cb = int(y_cb.sum())
    print(f"OVERALL: n={n_rows}, callbacks={n_cb}, rate={y_cb.mean():.6f} ({y_cb.mean()*100:.4f}%)")
    for q_val in ["high", "low"]:
        sub = df[df["resume_quality"] == q_val]
        cb_cnt = int(sub["received_callback"].sum())
        rate = float(sub["received_callback"].mean())
        print(f"QUALITY={q_val}: n={len(sub)}, callbacks={cb_cnt}, rate={rate:.6f} ({rate*100:.4f}%)")

    ceilings = compute_feature_ceilings(df)
    rq_cb = ceilings["quality_label_for_callback"]
    assert abs(rq_cb["pooled1"]["point"] - float(roc_auc_score(y_cb, y_q))) < 1e-12
    print(
        f"QUALITY_LABEL_FOR_CALLBACK (resume_quality==high -> received_callback, "
        f"cluster_boot B={N_BOOT}, seed={SEED}):\n"
        f"  POOLED_AUC:    {rq_cb['pooled1']['point']:.6f} "
        f"(95% CI [{rq_cb['pooled1']['ci'][0]:.6f}, {rq_cb['pooled1']['ci'][1]:.6f}], "
        f"sd={rq_cb['pooled1']['boot_sd']:.6f})\n"
        f"  WITHIN_AD_AUC: {rq_cb['within1']['point']:.6f} "
        f"(95% CI [{rq_cb['within1']['ci'][0]:.6f}, {rq_cb['within1']['ci'][1]:.6f}], "
        f"sd={rq_cb['within1']['boot_sd']:.6f}; "
        f"informative_pairs={rq_cb['within1']['n_pairs']}, contributing_ads={rq_cb['within1']['n_ads']})"
    )

    print("\n=== 2. FEATURE CEILINGS (11 APPLICANT FEATURES ONLY, 5-FOLD GROUPED OOF) ===")
    qc = ceilings["quality_ceiling"]
    cc = ceilings["callback_ceiling"]
    print(
        f"CEILING_QUALITY (5-fold StratifiedGroupKFold on job_ad_id, seed={SEED}):\n"
        f"  POOLED_AUC:    {qc['pooled1']['point']:.6f} "
        f"(95% CI [{qc['pooled1']['ci'][0]:.6f}, {qc['pooled1']['ci'][1]:.6f}])\n"
        f"  WITHIN_AD_AUC: {qc['within1']['point']:.6f} "
        f"(95% CI [{qc['within1']['ci'][0]:.6f}, {qc['within1']['ci'][1]:.6f}]; "
        f"informative_pairs={qc['within1']['n_pairs']}, contributing_ads={qc['within1']['n_ads']})"
    )
    print(
        f"CEILING_CALLBACK (5-fold StratifiedGroupKFold on job_ad_id, seed={SEED}):\n"
        f"  POOLED_AUC:    {cc['pooled1']['point']:.6f} "
        f"(95% CI [{cc['pooled1']['ci'][0]:.6f}, {cc['pooled1']['ci'][1]:.6f}])\n"
        f"  WITHIN_AD_AUC: {cc['within1']['point']:.6f} "
        f"(95% CI [{cc['within1']['ci'][0]:.6f}, {cc['within1']['ci'][1]:.6f}]; "
        f"informative_pairs={cc['within1']['n_pairs']}, contributing_ads={cc['within1']['n_ads']})"
    )

    ceil_df = pd.DataFrame(
        [
            {
                "metric": "ceiling_quality",
                "pooled_auc": qc["pooled1"]["point"],
                "pooled_ci_lo": qc["pooled1"]["ci"][0],
                "pooled_ci_hi": qc["pooled1"]["ci"][1],
                "within_auc": qc["within1"]["point"],
                "within_ci_lo": qc["within1"]["ci"][0],
                "within_ci_hi": qc["within1"]["ci"][1],
                "informative_pairs": qc["within1"]["n_pairs"],
                "contributing_ads": qc["within1"]["n_ads"],
            },
            {
                "metric": "ceiling_callback",
                "pooled_auc": cc["pooled1"]["point"],
                "pooled_ci_lo": cc["pooled1"]["ci"][0],
                "pooled_ci_hi": cc["pooled1"]["ci"][1],
                "within_auc": cc["within1"]["point"],
                "within_ci_lo": cc["within1"]["ci"][0],
                "within_ci_hi": cc["within1"]["ci"][1],
                "informative_pairs": cc["within1"]["n_pairs"],
                "contributing_ads": cc["within1"]["n_ads"],
            },
            {
                "metric": "quality_label_for_callback",
                "pooled_auc": rq_cb["pooled1"]["point"],
                "pooled_ci_lo": rq_cb["pooled1"]["ci"][0],
                "pooled_ci_hi": rq_cb["pooled1"]["ci"][1],
                "within_auc": rq_cb["within1"]["point"],
                "within_ci_lo": rq_cb["within1"]["ci"][0],
                "within_ci_hi": rq_cb["within1"]["ci"][1],
                "informative_pairs": rq_cb["within1"]["n_pairs"],
                "contributing_ads": rq_cb["within1"]["n_ads"],
            },
        ]
    )
    ceil_tsv = out_dir / "e2_nomodel_ceilings.tsv"
    ceil_df.to_csv(ceil_tsv, sep="\t", index=False)

    print("\n=== 3. CONDITIONAL LOGIT OF CALLBACK ON 11 APPLICANT FEATURES (AD FIXED EFFECTS) ===")
    cl_out = fit_condlogit_callback(df)
    cl_tbl = cl_out["table"]
    print(
        f"CONDITIONAL_LOGIT (method=newton, grouped by job_ad_id): "
        f"total_ads={cl_out['n_total_ads']}, informative_ads={cl_out['n_informative_ads']}, "
        f"informative_obs={cl_out['n_informative_obs']}, llf={cl_out['res'].llf:.4f}"
    )
    print(
        f"{'feature':22s} | {'coef':>10s} | {'se':>10s} | {'ci_lo':>10s} | {'ci_hi':>10s} | {'p_val':>10s} | {'excl_0':>6s}"
    )
    for _, r in cl_tbl.iterrows():
        print(
            f"{r['feature']:22s} | {r['coef']:10.6f} | {r['se']:10.6f} | "
            f"{r['ci_lo']:10.6f} | {r['ci_hi']:10.6f} | {r['p_val']:10.3e} | {str(bool(r['excludes_zero'])):>6s}"
        )
    excl_feats = cl_tbl.loc[cl_tbl["excludes_zero"], "feature"].tolist()
    print(f"FEATURES_EXCLUDING_ZERO (95% CI): {excl_feats}")
    cl_tsv = out_dir / "e2_nomodel_condlogit.tsv"
    cl_tbl.to_csv(cl_tsv, sep="\t", index=False)

    print("\n=== 4. CLUSTERED LOGISTIC REGRESSIONS (13 PREDICTORS, CLUSTERED ON job_ad_id) ===")
    fit_out = fit_nomodel_logits(df)
    res_cb = fit_out["res_cb"]
    res_q = fit_out["res_q"]
    X_full = fit_out["X"]

    print(
        f"CALLBACK_LOGIT: n={len(df)}, n_clusters={df['job_ad_id'].nunique()}, "
        f"converged={bool(res_cb.mle_retvals['converged'])}, llf={res_cb.llf:.4f}"
    )
    print(
        f"QUALITY_LOGIT:  n={len(df)}, n_clusters={df['job_ad_id'].nunique()}, "
        f"converged={bool(res_q.mle_retvals['converged'])}, llf={res_q.llf:.4f}"
    )
    print("STANDARDIZATION: continuous features (years_college, years_experience) standardized with ddof=0; binary features left as 0/1.")
    print("INDICATORS: race_black (1=black, 0=white), gender_female (1=f, 0=m).")

    print("\n--- Coefficient Sign & Magnitude Comparison Table (13 predictors) ---")
    print(
        f"{'feature':22s} | {'group':9s} | {'coef_cb':>10s} | {'se_cb':>9s} | {'sign_cb':>7s} | "
        f"{'coef_q':>10s} | {'se_q':>9s} | {'sign_q':>6s} | {'agree':>5s}"
    )
    comp_rows = []
    for feat in ALL_FEATURE_COLS:
        c_cb = float(res_cb.params[feat])
        se_cb = float(res_cb.bse[feat])
        c_q = float(res_q.params[feat])
        se_q = float(res_q.bse[feat])
        s_cb = _sign_label(c_cb)
        s_q = _sign_label(c_q)
        agree = s_cb == s_q
        grp = "applicant" if feat in APPLICANT_ONLY_FEATURE_COLS else "indicator"
        comp_rows.append((feat, grp, c_cb, s_cb, c_q, s_q, agree))
        print(
            f"{feat:22s} | {grp:9s} | {c_cb:10.6f} | {se_cb:9.6f} | {s_cb:>7s} | "
            f"{c_q:10.6f} | {se_q:9.6f} | {s_q:>6s} | {str(agree):>5s}"
        )

    app_cb = np.array([float(res_cb.params[f]) for f in APPLICANT_ONLY_FEATURE_COLS])
    app_q = np.array([float(res_q.params[f]) for f in APPLICANT_ONLY_FEATURE_COLS])
    rho_app, p_app = spearmanr(app_cb, app_q)
    agree_app = sum(1 for _, grp, _, _, _, _, ag in comp_rows if grp == "applicant" and ag)
    agree_all = sum(1 for _, _, _, _, _, _, ag in comp_rows if ag)
    rho_all, p_all = spearmanr(
        [float(res_cb.params[f]) for f in ALL_FEATURE_COLS],
        [float(res_q.params[f]) for f in ALL_FEATURE_COLS],
    )
    print(
        f"\nAPPLICANT_FEATURES_ONLY (n={len(APPLICANT_ONLY_FEATURE_COLS)}, excl. race & gender): "
        f"sign_agree={agree_app}/{len(APPLICANT_ONLY_FEATURE_COLS)} ({agree_app/len(APPLICANT_ONLY_FEATURE_COLS):.4f}), "
        f"spearman_rho={rho_app:.6f} (p={p_app:.6f})"
    )
    print(
        f"ALL_PREDICTORS (n={len(ALL_FEATURE_COLS)}, incl. race & gender): "
        f"sign_agree={agree_all}/{len(ALL_FEATURE_COLS)} ({agree_all/len(ALL_FEATURE_COLS):.4f}), "
        f"spearman_rho={rho_all:.6f} (p={p_all:.6f})"
    )

    coef_df = pd.DataFrame(
        [
            {
                "feature": feat,
                "is_applicant_feature": feat in APPLICANT_ONLY_FEATURE_COLS,
                "coef_callback": float(res_cb.params[feat]),
                "se_callback_cluster": float(res_cb.bse[feat]),
                "p_callback": float(res_cb.pvalues[feat]),
                "sign_callback": _sign_label(float(res_cb.params[feat])),
                "coef_quality": float(res_q.params[feat]),
                "se_quality_cluster": float(res_q.bse[feat]),
                "p_quality": float(res_q.pvalues[feat]),
                "sign_quality": _sign_label(float(res_q.params[feat])),
                "signs_agree": _sign_label(float(res_cb.params[feat])) == _sign_label(float(res_q.params[feat])),
            }
            for feat in ["const"] + ALL_FEATURE_COLS
        ]
    )
    coef_tsv = out_dir / "e2_nomodel_coefs.tsv"
    coef_df.to_csv(coef_tsv, sep="\t", index=False)

    print("\n=== 5. IN-SAMPLE AND 5-FOLD GROUPED CV AUC (13 PREDICTORS, FOLDS SPLIT BY job_ad_id) ===")
    in_prob_cb = res_cb.predict(X_full).to_numpy()
    in_prob_q = res_q.predict(X_full).to_numpy()
    print(f"IN_SAMPLE_AUC (callback_logit -> callback): {roc_auc_score(y_cb, in_prob_cb):.6f}")
    print(f"IN_SAMPLE_AUC (quality_logit  -> quality):  {roc_auc_score(y_q, in_prob_q):.6f}")
    print(f"IN_SAMPLE_AUC (quality_logit  -> callback): {roc_auc_score(y_cb, in_prob_q):.6f}")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_cb = np.empty(len(df), dtype=np.float64)
    oof_q = np.empty(len(df), dtype=np.float64)
    fold_aucs_cb_cb: list[float] = []
    fold_aucs_q_q: list[float] = []
    fold_aucs_q_cb: list[float] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(sgkf.split(df, y_cb, groups)):
        assert len(set(groups[tr_idx]) & set(groups[te_idx])) == 0
        X_tr, ref_tr = build_applicant_design_matrix(df.iloc[tr_idx])
        X_te, _ = build_applicant_design_matrix(df.iloc[te_idx], ref_stats=ref_tr)
        f_cb = sm.Logit(y_cb[tr_idx], X_tr).fit(disp=False, maxiter=200)
        f_q = sm.Logit(y_q[tr_idx], X_tr).fit(disp=False, maxiter=200)
        assert f_cb.mle_retvals["converged"] and f_q.mle_retvals["converged"], f"Fold {fold_idx} did not converge"
        p_cb = f_cb.predict(X_te).to_numpy()
        p_q = f_q.predict(X_te).to_numpy()
        oof_cb[te_idx] = p_cb
        oof_q[te_idx] = p_q
        fold_aucs_cb_cb.append(float(roc_auc_score(y_cb[te_idx], p_cb)))
        fold_aucs_q_q.append(float(roc_auc_score(y_q[te_idx], p_q)))
        fold_aucs_q_cb.append(float(roc_auc_score(y_cb[te_idx], p_q)))

    print(
        f"CV_5FOLD_GROUPED (StratifiedGroupKFold by job_ad_id, seed={SEED}):\n"
        f"  callback_logit -> callback: pooled_OOF_AUC={roc_auc_score(y_cb, oof_cb):.6f} | "
        f"fold_mean={np.mean(fold_aucs_cb_cb):.6f}, fold_sd={np.std(fold_aucs_cb_cb, ddof=1):.6f}\n"
        f"  quality_logit  -> quality:  pooled_OOF_AUC={roc_auc_score(y_q, oof_q):.6f} | "
        f"fold_mean={np.mean(fold_aucs_q_q):.6f}, fold_sd={np.std(fold_aucs_q_q, ddof=1):.6f}\n"
        f"  quality_logit  -> callback: pooled_OOF_AUC={roc_auc_score(y_cb, oof_q):.6f} | "
        f"fold_mean={np.mean(fold_aucs_q_cb):.6f}, fold_sd={np.std(fold_aucs_q_cb, ddof=1):.6f}"
    )
    print(f"\nSAVED_TSV_CEILINGS:  {ceil_tsv}")
    print(f"SAVED_TSV_CONDLOGIT: {cl_tsv}")
    print(f"SAVED_TSV_COEFS:     {coef_tsv}")


if __name__ == "__main__":
    main()
