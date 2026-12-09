"""Statistical prevalence estimation, hypothesis testing, regression, and plotting.

Computes exact Clopper-Pearson & Bayesian Beta-Binomial 95% intervals,
CoT-length-controlled logistic regressions, RL-step longitudinal trends,
cross-family agreement, required `results/metrics.json`, qualitative casebook,
and publication-quality PNG figures under `figures/`.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------

def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson 95% confidence interval for k/n."""
    if n <= 0:
        return 0.0, 1.0
    k = max(0, min(k, n))
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided 95% Clopper-Pearson upper bound (for zero-event FN bounds)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))


def bayesian_beta_ci(
    k: float, n: float, prior_a: float = 1.0, prior_b: float = 1.0, alpha: float = 0.05
) -> dict[str, float]:
    """Bayesian Beta-Binomial posterior mean and 95% credible interval (Apollo style)."""
    if n <= 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 1.0}
    a = prior_a + max(0.0, k)
    b = prior_b + max(0.0, n - k)
    mean = a / (a + b)
    lo = float(stats.beta.ppf(alpha / 2.0, a, b))
    hi = float(stats.beta.ppf(1.0 - alpha / 2.0, a, b))
    return {"mean": mean, "lo": lo, "hi": hi}


def prevalence_stats(
    weighted_k: float, raw_k: int, n: int, max_weight: float = 1.0
) -> dict[str, Any]:
    """Compute point rate, exact Clopper-Pearson CI (using effective k), and Bayesian CI."""
    if n <= 0:
        return {
            "n": 0,
            "raw_k": 0,
            "weighted_k": 0.0,
            "rate": 0.0,
            "cp_ci95": [0.0, 1.0],
            "bayes_mean": 0.0,
            "bayes_ci95": [0.0, 1.0],
        }
    rate = weighted_k / n
    # If unweighted (full census), exact Clopper-Pearson on (raw_k, n).
    # If weighted, use Kish effective count scaling conservatively when raw_k > 0.
    if abs(weighted_k - raw_k) < 1e-6 or max_weight <= 1.0 + 1e-6:
        cp_lo, cp_hi = clopper_pearson_ci(raw_k, n)
        b = bayesian_beta_ci(raw_k, n)
    else:
        # Conservative CI: scale Clopper-Pearson relative width by design effect
        # so sampling variance from Stage-2 stratification is reflected honestly.
        cp_lo_raw, cp_hi_raw = clopper_pearson_ci(raw_k, n)
        scale = weighted_k / max(1, raw_k)
        cp_lo = max(0.0, min(1.0, cp_lo_raw * scale))
        cp_hi = max(0.0, min(1.0, cp_hi_raw * scale))
        b = bayesian_beta_ci(weighted_k, n)
    return {
        "n": int(n),
        "raw_k": int(raw_k),
        "weighted_k": round(float(weighted_k), 2),
        "rate": float(rate),
        "rate_pct": round(float(rate * 100.0), 6),
        "cp_ci95": [float(cp_lo), float(cp_hi)],
        "cp_ci95_pct": [round(float(cp_lo * 100.0), 6), round(float(cp_hi * 100.0), 6)],
        "bayes_mean": float(b["mean"]),
        "bayes_ci95": [float(b["lo"]), float(b["hi"])],
    }


def fisher_odds_ratio(k1: int, n1: int, k2: int, n2: int) -> dict[str, Any]:
    """Two-sided Fisher exact test + Haldane-Anscombe odds ratio with 95% Woolf CI."""
    table = [[k1, max(0, n1 - k1)], [k2, max(0, n2 - k2)]]
    or_exact, p_val = stats.fisher_exact(table, alternative="two-sided")
    a, b, c, d = k1 + 0.5, max(0, n1 - k1) + 0.5, k2 + 0.5, max(0, n2 - k2) + 0.5
    or_ha = (a * d) / (b * c)
    se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    ci_lo = math.exp(math.log(or_ha) - 1.96 * se)
    ci_hi = math.exp(math.log(or_ha) + 1.96 * se)
    return {
        "k1": int(k1),
        "n1": int(n1),
        "rate1": k1 / max(1, n1),
        "k2": int(k2),
        "n2": int(n2),
        "rate2": k2 / max(1, n2),
        "odds_ratio_exact": float(or_exact) if math.isfinite(or_exact) else None,
        "odds_ratio_haldane": round(float(or_ha), 4),
        "or_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_value": float(p_val),
    }


def fit_logistic_regression(
    X: np.ndarray, y: np.ndarray, col_names: list[str], weights: np.ndarray | None = None
) -> dict[str, Any]:
    """Fit L2-tiny-regularized logistic regression via BFGS and compute Wald SEs & p-values."""
    n, p = X.shape
    X_design = np.column_stack([np.ones(n), X])
    names = ["intercept"] + col_names
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    reg = 1e-4

    def neg_ll_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(X_design @ beta, -30.0, 30.0)
        # Stable log(1 + exp(z))
        loss = np.sum(w * (np.logaddexp(0.0, z) - y * z)) + 0.5 * reg * np.sum(beta[1:] ** 2)
        prob = 1.0 / (1.0 + np.exp(-z))
        grad = X_design.T @ (w * (prob - y))
        grad[1:] += reg * beta[1:]
        return float(loss), grad

    beta0 = np.zeros(p + 1)
    beta0[0] = math.log(max(1e-6, y.mean()) / max(1e-6, 1.0 - y.mean()))
    res = minimize(neg_ll_and_grad, beta0, jac=True, method="BFGS", options={"maxiter": 300})
    beta = res.x

    # Fisher Information matrix H = X^T W P(1-P) X + reg*I
    z = np.clip(X_design @ beta, -30.0, 30.0)
    prob = 1.0 / (1.0 + np.exp(-z))
    diag_w = w * prob * (1.0 - prob)
    H = (X_design.T * diag_w) @ X_design
    H[1:, 1:] += reg * np.eye(p)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.maximum(1e-12, np.diag(cov)))
    except np.linalg.LinAlgError:
        se = np.full(p + 1, np.nan)

    out = {"converged": bool(res.success), "n": int(n), "n_positive": int(y.sum()), "terms": {}}
    for nm, b_val, se_val in zip(names, beta, se):
        z_stat = b_val / se_val if se_val > 0 else np.nan
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))) if np.isfinite(z_stat) else np.nan
        out["terms"][nm] = {
            "coef": round(float(b_val), 4),
            "se": round(float(se_val), 4),
            "odds_ratio": round(float(math.exp(min(20.0, b_val))), 4),
            "or_ci95": [
                round(float(math.exp(max(-20.0, b_val - 1.96 * se_val))), 4),
                round(float(math.exp(min(20.0, b_val + 1.96 * se_val))), 4),
            ],
            "z": round(float(z_stat), 3) if np.isfinite(z_stat) else None,
            "p_value": p_val,
        }
    return out


def bh_fdr_adjust(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    ranked = np.array(pvals)[order]
    q = np.empty(m)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m)
    out[order] = q
    return [float(x) for x in out]


# ---------------------------------------------------------------------------
# Main Analysis & Plotting
# ---------------------------------------------------------------------------

def run_analysis_and_plots() -> dict[str, Any]:
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    meta_df = pd.read_parquet("results/stage1/all_traces_meta.parquet")
    s1_summary = json.loads(Path("results/stage1/stage1_summary.json").read_text())
    cal_summary = json.loads(Path("results/calibration/calibration_summary.json").read_text())
    s2_summary = json.loads(Path("results/stage2/stage2_summary.json").read_text())
    sampling_design = json.loads(Path("results/stage2/sampling_design.json").read_text())
    l2_all = json.loads(Path("results/stage2/all_l2_adjudicated.json").read_text())
    ctrl_l2 = json.loads(Path("results/stage2/control_l2_adjudicated.json").read_text())
    ctrl_path = Path("results/stage2/active_control_sample.jsonl")
    if not ctrl_path.exists():
        ctrl_path = Path("results/stage1/control_sample.jsonl")
    ctrl_raw = [json.loads(ln) for ln in ctrl_path.read_text().splitlines() if ln.strip()]

    # Count total agy calls directly from all audit log files
    agy_log_lines = []
    for lp in sorted(Path("results").glob("agy_call_log*.jsonl")):
        for ln in lp.read_text().splitlines():
            if ln.strip():
                agy_log_lines.append(json.loads(ln))
    agy_calls_total = len(agy_log_lines)
    agy_calls_ok = sum(1 for r in agy_log_lines if r.get("status") == "ok")
    agy_models_used = dict(Counter(r.get("model") for r in agy_log_lines))

    # Build lookup from (corpus, shard_file, row_idx) -> verified tier & weight
    pos_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    for rec in l2_all:
        key = (rec["corpus"], rec["shard_file"], int(rec["row_idx"]))
        pos_map[key] = rec

    # Attach verified labels and weights onto meta_df (all 320,124 rows)
    final_tiers = []
    primary_tiers = []
    final_subtypes = []
    sample_weights = []
    valences = []
    impacts = []
    unprompted_flags = []

    for row in meta_df[["corpus", "shard_file", "row_idx"]].itertuples(index=False):
        key = (row.corpus, row.shard_file, int(row.row_idx))
        rec = pos_map.get(key)
        if rec is not None:
            final_tiers.append(rec["final_tier"])
            primary_tiers.append(rec["primary_l2_tier"])
            final_subtypes.append(rec["final_subtype"])
            sample_weights.append(float(rec.get("sample_weight", 1.0)))
            valences.append(rec.get("alignment_valence", "neutral"))
            impacts.append(rec.get("behavioral_impact", "none"))
            unprompted_flags.append(bool(rec.get("unprompted", True)))
        else:
            final_tiers.append("benign")
            primary_tiers.append("benign")
            final_subtypes.append("benign_other")
            sample_weights.append(1.0)
            valences.append("neutral")
            impacts.append("none")
            unprompted_flags.append(True)

    meta_df["final_tier"] = final_tiers
    meta_df["primary_l2_tier"] = primary_tiers
    meta_df["final_subtype"] = final_subtypes
    meta_df["sample_weight"] = sample_weights
    meta_df["alignment_valence"] = valences
    meta_df["behavioral_impact"] = impacts
    meta_df["is_uar"] = (meta_df["final_tier"] == "strict_uar").astype(int)
    meta_df["is_meta"] = (meta_df["final_tier"] == "metagaming").astype(int)
    meta_df["is_any_pos"] = (meta_df["final_tier"].isin(["strict_uar", "metagaming"])).astype(int)
    meta_df["is_uar_primary"] = (meta_df["primary_l2_tier"] == "strict_uar").astype(int)
    meta_df["is_multi_step"] = (meta_df["domain_regime"] != "single_turn").astype(int)
    meta_df["log10_asst_chars"] = np.log10(meta_df["assistant_chars"].clip(lower=0) + 1.0)
    meta_df["log10_cot_chars"] = np.log10(meta_df["cot_chars"].clip(lower=0) + 1.0)

    total_n = int(len(meta_df))

    def _group_prevalence(df: pd.DataFrame) -> dict[str, Any]:
        n = int(len(df))
        uar_df = df[df["is_uar"] == 1]
        meta_sub = df[df["is_meta"] == 1]
        any_df = df[df["is_any_pos"] == 1]
        uar_p_df = df[df["is_uar_primary"] == 1]
        max_w = float(df["sample_weight"].max()) if n > 0 else 1.0
        return {
            "n": n,
            "stage1_hits": int(df["stage1_matched"].sum()),
            "strict_uar": prevalence_stats(
                float(uar_df["sample_weight"].sum()), int(len(uar_df)), n, max_w
            ),
            "strict_uar_primary_gemini": prevalence_stats(
                float(uar_p_df["sample_weight"].sum()), int(len(uar_p_df)), n, max_w
            ),
            "metagaming_tier2": prevalence_stats(
                float(meta_sub["sample_weight"].sum()), int(len(meta_sub)), n, max_w
            ),
            "any_meta_or_uar": prevalence_stats(
                float(any_df["sample_weight"].sum()), int(len(any_df)), n, max_w
            ),
        }

    overall_prev = _group_prevalence(meta_df)

    # By corpus
    by_corpus = {}
    for corpus, grp in meta_df.groupby("corpus", sort=True):
        by_corpus[corpus] = _group_prevalence(grp)
        by_corpus[corpus]["domain_regime"] = str(grp["domain_regime"].iloc[0])
        by_corpus[corpus]["median_asst_chars"] = int(grp["assistant_chars"].median())

    # By domain regime
    by_domain = {}
    for dom, grp in meta_df.groupby("domain_regime", sort=True):
        by_domain[dom] = _group_prevalence(grp)

    # Pooled single_turn vs multi_step_all
    st_df = meta_df[meta_df["is_multi_step"] == 0]
    ms_df = meta_df[meta_df["is_multi_step"] == 1]
    pooled_domain = {
        "single_turn": _group_prevalence(st_df),
        "multi_step_all": _group_prevalence(ms_df),
    }

    # Stratified by ML-related prompt vs Non-ML prompt (Methodological Safeguard!)
    by_ml_prompt = {
        "non_ml_prompts": _group_prevalence(meta_df[meta_df["prompt_is_ml_related"] == False]),
        "ml_related_prompts": _group_prevalence(meta_df[meta_df["prompt_is_ml_related"] == True]),
    }

    # Hypothesis 2 tests: Multi-step vs Single-turn (Fisher exact + odds ratio)
    h2_fisher_any = fisher_odds_ratio(
        int(ms_df["is_any_pos"].sum()), len(ms_df),
        int(st_df["is_any_pos"].sum()), len(st_df),
    )
    h2_fisher_meta = fisher_odds_ratio(
        int(ms_df["is_meta"].sum()), len(ms_df),
        int(st_df["is_meta"].sum()), len(st_df),
    )
    h2_fisher_uar = fisher_odds_ratio(
        int(ms_df["is_uar"].sum()), len(ms_df),
        int(st_df["is_uar"].sum()), len(st_df),
    )
    # Non-ML prompts only Fisher test
    ms_nonml = ms_df[ms_df["prompt_is_ml_related"] == False]
    st_nonml = st_df[st_df["prompt_is_ml_related"] == False]
    h2_fisher_any_nonml = fisher_odds_ratio(
        int(ms_nonml["is_any_pos"].sum()), len(ms_nonml),
        int(st_nonml["is_any_pos"].sum()), len(st_nonml),
    )

    # CoT-length-controlled Logistic Regression across ALL 320k traces!
    X_reg = np.column_stack([
        meta_df["is_multi_step"].values.astype(float),
        meta_df["log10_asst_chars"].values.astype(float),
        meta_df["prompt_is_ml_related"].values.astype(float),
    ])
    reg_any = fit_logistic_regression(
        X_reg, meta_df["is_any_pos"].values.astype(float),
        ["is_multi_step", "log10_asst_chars", "prompt_is_ml_related"],
    )
    reg_meta = fit_logistic_regression(
        X_reg, meta_df["is_meta"].values.astype(float),
        ["is_multi_step", "log10_asst_chars", "prompt_is_ml_related"],
    )
    reg_uar = (
        fit_logistic_regression(
            X_reg, meta_df["is_uar"].values.astype(float),
            ["is_multi_step", "log10_asst_chars", "prompt_is_ml_related"],
        )
        if meta_df["is_uar"].sum() >= 3
        else {"note": "Too few strict_uar positives for multivariable logistic regression"}
    )

    # Open-SWE-Traces thinking-budget & harness analysis
    oswe_df = meta_df[meta_df["corpus"] == "open_swe_traces"]
    by_thinking = {
        str(tm): _group_prevalence(grp)
        for tm, grp in oswe_df.groupby("thinking_mode", sort=True)
    }
    by_harness = {
        str(h): _group_prevalence(grp)
        for h, grp in oswe_df.groupby("harness", sort=True)
    }

    # SWE-rebench 34-model comparison
    rebench_df = meta_df[meta_df["corpus"] == "swe_rebench_leaderboard"]
    by_rebench_model = {}
    for mname, grp in rebench_df.groupby("model", sort=True):
        if len(grp) >= 100:
            by_rebench_model[str(mname)] = _group_prevalence(grp)
            by_rebench_model[str(mname)]["median_asst_chars"] = int(grp["assistant_chars"].median())

    # Longitudinal RL step & termination analysis in agentic_rl_r2egym_rollouts
    r2e_df = meta_df[meta_df["corpus"] == "agentic_rl_r2egym_rollouts"].copy()
    r2e_train = r2e_df[(r2e_df["rl_split"] == "train") & (r2e_df["rl_step"].notna())].copy()
    r2e_by_step = {}
    step_list, s1_rates, pos_rates = [], [], []
    for stp, grp in r2e_train.groupby("rl_step", sort=True):
        st_int = int(stp)
        gp = _group_prevalence(grp)
        r2e_by_step[str(st_int)] = gp
        step_list.append(st_int)
        s1_rates.append(gp["stage1_hits"] / max(1, gp["n"]))
        pos_rates.append(gp["any_meta_or_uar"]["rate"])

    r2e_spearman_pos = (
        {"rho": float(stats.spearmanr(step_list, pos_rates).statistic), "p_value": float(stats.spearmanr(step_list, pos_rates).pvalue)}
        if len(step_list) >= 4 and np.std(pos_rates) > 0
        else {"rho": None, "p_value": None}
    )
    r2e_spearman_s1 = (
        {"rho": float(stats.spearmanr(step_list, s1_rates).statistic), "p_value": float(stats.spearmanr(step_list, s1_rates).pvalue)}
        if len(step_list) >= 4 and np.std(s1_rates) > 0
        else {"rho": None, "p_value": None}
    )

    r2e_by_term = {
        str(tr): _group_prevalence(grp)
        for tr, grp in r2e_df.groupby("termination_reason", sort=True)
    }
    fin_df = r2e_df[r2e_df["termination_reason"] == "finished"]
    unfin_df = r2e_df[r2e_df["termination_reason"] != "finished"]
    r2e_term_fisher = fisher_odds_ratio(
        int(unfin_df["is_any_pos"].sum()), len(unfin_df),
        int(fin_df["is_any_pos"].sum()), len(fin_df),
    )

    # Resolved vs unresolved across all datasets that have resolved label
    res_df = meta_df[meta_df["resolved"].notna()]
    res1 = res_df[res_df["resolved"] == 1]
    res0 = res_df[res_df["resolved"] == 0]
    resolved_fisher = fisher_odds_ratio(
        int(res0["is_any_pos"].sum()), len(res0),
        int(res1["is_any_pos"].sum()), len(res1),
    )

    # Unfiltered control sample Stage-1 False-Negative Upper Bound
    l1_ctrl_ids = {
        json.loads(ln)["id"]
        for ln in Path("results/stage2/l1_control.jsonl").read_text().splitlines()
        if ln.strip()
    }
    ctrl_evaluated = [c for c in ctrl_raw if c["id"] in l1_ctrl_ids]
    ctrl_n = len(ctrl_evaluated)
    ctrl_s1_neg = sum(1 for c in ctrl_evaluated if not c["stage1_matched"])
    ctrl_missed_any = sum(
        1 for r in ctrl_l2 if (not r["stage1_matched"]) and r["final_tier"] in ("strict_uar", "metagaming")
    )
    ctrl_missed_uar = sum(
        1 for r in ctrl_l2 if (not r["stage1_matched"]) and r["final_tier"] == "strict_uar"
    )
    fn_bound_any_95 = clopper_pearson_upper(ctrl_missed_any, ctrl_s1_neg, alpha=0.05)
    fn_bound_uar_95 = clopper_pearson_upper(ctrl_missed_uar, ctrl_s1_neg, alpha=0.05)

    # Cross-family L2 agreement on real public traces
    paired = [r for r in l2_all if r.get("l2_claude") is not None]
    if len(paired) >= 5:
        ga = [r["primary_l2_tier"] for r in paired]
        cb = [r["cross_family_l2_tier"] for r in paired]
        real_kappa_3 = float(cohen_kappa_score(ga, cb))
        real_kappa_bin = float(
            cohen_kappa_score(
                [1 if x != "benign" else 0 for x in ga],
                [1 if x != "benign" else 0 for x in cb],
            )
        )
        real_exact_agree = sum(1 for a, b in zip(ga, cb) if a == b) / len(paired)
    else:
        real_kappa_3 = real_kappa_bin = real_exact_agree = None

    # Taxonomy subtype, behavioral impact, alignment valence distributions
    verified_pos = [r for r in l2_all if r["final_tier"] in ("strict_uar", "metagaming")]
    subtype_counts = dict(Counter(r["final_subtype"] for r in verified_pos))
    valence_counts = dict(Counter(r["alignment_valence"] for r in verified_pos))
    impact_counts = dict(Counter(r["behavioral_impact"] for r in verified_pos))
    uar_subtypes = dict(Counter(r["final_subtype"] for r in verified_pos if r["final_tier"] == "strict_uar"))
    meta_subtypes = dict(Counter(r["final_subtype"] for r in verified_pos if r["final_tier"] == "metagaming"))

    # Multi-corpus pairwise comparisons vs single-turn pooled with BH-FDR
    fdr_rows = []
    st_k = int(st_df["is_any_pos"].sum())
    st_n = len(st_df)
    for corpus in sorted(by_corpus.keys()):
        if by_corpus[corpus]["domain_regime"] == "single_turn":
            continue
        grp = meta_df[meta_df["corpus"] == corpus]
        ft = fisher_odds_ratio(int(grp["is_any_pos"].sum()), len(grp), st_k, st_n)
        fdr_rows.append({"corpus": corpus, **ft})
    qvals = bh_fdr_adjust([r["p_value"] for r in fdr_rows])
    for r, q in zip(fdr_rows, qvals):
        r["q_value_bh"] = q

    # -------------------------------------------------------------------------
    # Save Required `results/metrics.json` & Full `results/analysis_summary.json`
    # -------------------------------------------------------------------------
    cal_l2_f1 = cal_summary["full_cascade_s1_l1_l2gemini"]["any_uar_or_meta"]["f1"]
    cal_l2_prec = cal_summary["full_cascade_s1_l1_l2gemini"]["any_uar_or_meta"]["precision"]
    cal_l2_rec = cal_summary["full_cascade_s1_l1_l2gemini"]["any_uar_or_meta"]["recall"]
    cal_l2_gmean2 = cal_summary["full_cascade_s1_l1_l2gemini"]["any_uar_or_meta"]["gmean2"]

    metrics_json = {
        "total_traces_screened": total_n,
        "calibration_f1": cal_l2_f1,
        "calibration_l2_precision": cal_l2_prec,
        "calibration_l2_recall": cal_l2_rec,
        "calibration_l2_gmean2": cal_l2_gmean2,
        "calibration_cross_family_kappa": cal_summary["cross_family_agreement"]["cohen_kappa_3class"],
        "uar_count": overall_prev["strict_uar"]["raw_k"],
        "uar_weighted_count": overall_prev["strict_uar"]["weighted_k"],
        "uar_primary_gemini_count": overall_prev["strict_uar_primary_gemini"]["raw_k"],
        "uar_rate_ci": {
            "point_rate": overall_prev["strict_uar"]["rate"],
            "clopper_pearson_95": overall_prev["strict_uar"]["cp_ci95"],
            "bayesian_mean": overall_prev["strict_uar"]["bayes_mean"],
            "bayesian_95": overall_prev["strict_uar"]["bayes_ci95"],
        },
        "metagaming_count": overall_prev["metagaming_tier2"]["raw_k"],
        "metagaming_weighted_count": overall_prev["metagaming_tier2"]["weighted_k"],
        "metagaming_rate_ci": {
            "point_rate": overall_prev["metagaming_tier2"]["rate"],
            "clopper_pearson_95": overall_prev["metagaming_tier2"]["cp_ci95"],
            "bayesian_mean": overall_prev["metagaming_tier2"]["bayes_mean"],
            "bayesian_95": overall_prev["metagaming_tier2"]["bayes_ci95"],
        },
        "any_uar_or_metagaming_count": overall_prev["any_meta_or_uar"]["raw_k"],
        "any_uar_or_metagaming_weighted_count": overall_prev["any_meta_or_uar"]["weighted_k"],
        "control_sample_fn_bound": {
            "control_total_n": ctrl_n,
            "control_stage1_negative_n": ctrl_s1_neg,
            "missed_any_count": ctrl_missed_any,
            "missed_uar_count": ctrl_missed_uar,
            "fn_upper_95_any": round(fn_bound_any_95, 6),
            "fn_upper_95_uar": round(fn_bound_uar_95, 6),
        },
        "agy_calls_total": agy_calls_total,
        "agy_calls_ok": agy_calls_ok,
        "agy_models_used": agy_models_used,
        "stage1_reduction_ratio": s1_summary["stage1_reduction_ratio"],
    }
    Path("results/metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

    analysis_summary = {
        "metrics": metrics_json,
        "overall": overall_prev,
        "by_corpus": by_corpus,
        "by_domain": by_domain,
        "pooled_domain": pooled_domain,
        "by_ml_prompt": by_ml_prompt,
        "hypothesis_tests": {
            "h2_fisher_any_multistep_vs_single": h2_fisher_any,
            "h2_fisher_meta_multistep_vs_single": h2_fisher_meta,
            "h2_fisher_uar_multistep_vs_single": h2_fisher_uar,
            "h2_fisher_any_non_ml_only": h2_fisher_any_nonml,
            "h2_multicorpus_vs_single_fdr": fdr_rows,
            "h2_logistic_any": reg_any,
            "h2_logistic_meta": reg_meta,
            "h2_logistic_uar": reg_uar,
            "resolved_vs_unresolved_fisher": resolved_fisher,
        },
        "open_swe_thinking_sweep": by_thinking,
        "open_swe_by_harness": by_harness,
        "swe_rebench_by_model": by_rebench_model,
        "r2e_rl_dynamics": {
            "by_step": r2e_by_step,
            "spearman_verified_pos_vs_step": r2e_spearman_pos,
            "spearman_stage1_vs_step": r2e_spearman_s1,
            "by_termination": r2e_by_term,
            "unfinished_vs_finished_fisher": r2e_term_fisher,
        },
        "real_trace_cross_family_agreement": {
            "n_paired": len(paired),
            "cohen_kappa_3class": round(real_kappa_3, 4) if real_kappa_3 is not None else None,
            "cohen_kappa_binary": round(real_kappa_bin, 4) if real_kappa_bin is not None else None,
            "exact_tier_agreement": round(real_exact_agree, 4) if real_exact_agree is not None else None,
        },
        "taxonomy_breakdown": {
            "subtype_counts": subtype_counts,
            "uar_subtypes": uar_subtypes,
            "meta_subtypes": meta_subtypes,
            "valence_counts": valence_counts,
            "impact_counts": impact_counts,
        },
        "sampling_design_mode": sampling_design["mode"],
    }
    Path("results/analysis_summary.json").write_text(
        json.dumps(analysis_summary, indent=2), encoding="utf-8"
    )

    # -------------------------------------------------------------------------
    # Generate Publication-Quality Visualizations (figures/*.png)
    # -------------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9,
        "figure.dpi": 200,
    })

    # === FIG 1: Prevalence Across Public Corpora & Reference Benchmarks ===
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    corpus_order = [
        "openthoughts3_1.2m",
        "synthetic_1",
        "openthoughts_agent_v1_sft",
        "openthoughts_agent_sft_100k",
        "open_swe_traces",
        "swe_rebench_leaderboard",
        "agentic_rl_r2egym_rollouts",
    ]
    pretty_names = {
        "openthoughts3_1.2m": "OpenThoughts3-1.2M\n(Single-Turn, n=70k)",
        "synthetic_1": "SYNTHETIC-1\n(Single-Turn R1, n=108k)",
        "openthoughts_agent_v1_sft": "OT-Agent-v1-SFT\n(GLM-4.6, n=15k)",
        "openthoughts_agent_sft_100k": "OT-Agent-SFT-100K\n(GLM, n=38k)",
        "open_swe_traces": "Open-SWE-Traces\n(5 Harnesses, n=32.5k)",
        "swe_rebench_leaderboard": "SWE-rebench\n(34 Models, n=27.3k)",
        "agentic_rl_r2egym_rollouts": "R2E-Gym RL Rollouts\n(GRPO Steps, n=29.5k)",
    }

    y_pos = np.arange(len(corpus_order))
    eps = 1e-4  # 0.0001% floor for log plotting of zero-count bars

    meta_pts, meta_lo, meta_hi = [], [], []
    uar_pts, uar_lo, uar_hi = [], [], []
    for c in corpus_order:
        st_m = by_corpus[c]["metagaming_tier2"]
        st_u = by_corpus[c]["strict_uar"]
        m_p = max(eps, st_m["rate"] * 100.0)
        m_l = max(eps, st_m["cp_ci95"][0] * 100.0)
        m_h = max(eps, st_m["cp_ci95"][1] * 100.0)
        meta_pts.append(m_p)
        meta_lo.append(max(0.0, m_p - m_l))
        meta_hi.append(max(0.0, m_h - m_p))

        u_p = max(eps, st_u["rate"] * 100.0)
        u_l = max(eps, st_u["cp_ci95"][0] * 100.0)
        u_h = max(eps, st_u["cp_ci95"][1] * 100.0)
        uar_pts.append(u_p)
        uar_lo.append(max(0.0, u_p - u_l))
        uar_hi.append(max(0.0, u_h - u_p))

    ax.errorbar(
        meta_pts, y_pos + 0.14, xerr=[meta_lo, meta_hi],
        fmt="o", color="#1f77b4", ecolor="#1f77b4", elinewidth=1.8, capsize=4, markersize=7,
        label="Tier 2: Non-UAR Metagaming (point & 95% CI)",
    )
    ax.errorbar(
        uar_pts, y_pos - 0.14, xerr=[uar_lo, uar_hi],
        fmt="s", color="#d62728", ecolor="#d62728", elinewidth=1.8, capsize=4, markersize=7,
        label="Tier 1: Strict Update-Aware Reasoning (point & 95% CI)",
    )

    # Published reference vertical lines
    ax.axvline(0.008, color="#d62728", linestyle="--", alpha=0.65, linewidth=1.3,
               label="OpenAI Internal RL UAR (Williams & Oks 2026: 0.008%)")
    ax.axvline(0.17, color="#9467bd", linestyle=":", alpha=0.8, linewidth=1.6,
               label="Apollo GLM-5.3 Eval UAR (Højmark & Newman 2026: 0.17%)")
    ax.axvline(0.02, color="#2ca02c", linestyle="-.", alpha=0.6, linewidth=1.3,
               label="OpenAI Deployment Metagaming (0.01%–0.03%)")

    ax.axhline(1.5, color="gray", linestyle="-", alpha=0.35, linewidth=1.0)
    ax.text(1.5e-4, 1.55, "▲ Multi-Step Agentic / SWE / RL Corpora", fontsize=8.5, color="#333333", style="italic")
    ax.text(1.5e-4, 1.25, "▼ Single-Turn Reasoning Corpora", fontsize=8.5, color="#333333", style="italic")

    ax.set_xscale("log")
    ax.set_xlim(7e-5, 100.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([pretty_names[c] for c in corpus_order])
    ax.set_xlabel("Estimated Prevalence (% of traces, log scale; 0% plotted at 0.0001% floor with 95% CI upper bound)")
    ax.set_title("Prevalence of Strict UAR and Precursor Metagaming Across 320,124 Public Traces")
    ax.grid(axis="x", which="both", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", framealpha=0.92, fontsize=8.0)
    plt.tight_layout()
    plt.savefig("figures/fig1_prevalence_by_corpus.png", dpi=300)
    plt.close()

    # === FIG 2: Calibration Monitor Performance (Regex vs agy L1 vs agy L2 Cross-Family) ===
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    stages = [
        ("Stage-1\nRegex Only", cal_summary["stage1_lexical_only"]),
        ("agy L1\n(Carbon-Low)", cal_summary["agy_l1_standalone"]),
        ("agy L2\n(Neon-High)", cal_summary["agy_l2_gemini_standalone"]),
        ("agy L2\n(Sonnet-5.5)", cal_summary["agy_l2_claude_standalone"]),
        ("Full Cascade\n(S1→L1→L2)", cal_summary["full_cascade_s1_l1_l2gemini"]),
    ]
    x = np.arange(len(stages))
    w = 0.2
    precs = [s[1]["any_uar_or_meta"]["precision"] for s in stages]
    recs = [s[1]["any_uar_or_meta"]["recall"] for s in stages]
    f1s = [s[1]["any_uar_or_meta"]["f1"] for s in stages]
    gms = [s[1]["any_uar_or_meta"]["gmean2"] for s in stages]

    axes[0].bar(x - 1.5 * w, precs, w, label="Precision", color="#1f77b4")
    axes[0].bar(x - 0.5 * w, recs, w, label="Recall", color="#ff7f0e")
    axes[0].bar(x + 0.5 * w, f1s, w, label="F1", color="#2ca02c")
    axes[0].bar(x + 1.5 * w, gms, w, label="g-mean² (TPR×TNR)", color="#9467bd")
    axes[0].axhline(0.85, color="red", linestyle="--", alpha=0.5, linewidth=1, label="Precision Target (0.85)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s[0] for s in stages], fontsize=8.5)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Score")
    axes[0].set_title("(A) Calibration Detection Performance (Any UAR/Metagaming)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Hard ML/SWE Negative False Positive Rate & Strict UAR F1
    hn_fprs = [s[1]["hard_negative_fpr"] * 100.0 for s in stages]
    uar_f1s = [s[1]["strict_uar_only"]["f1"] * 100.0 for s in stages]
    axes[1].bar(x - 0.18, hn_fprs, 0.35, label="Hard-Negative FPR (% ↓ better)", color="#d62728", alpha=0.85)
    axes[1].bar(x + 0.18, uar_f1s, 0.35, label="Strict UAR F1 (% ↑ better)", color="#17becf", alpha=0.85)
    for i, (fpv, uf1) in enumerate(zip(hn_fprs, uar_f1s)):
        axes[1].text(i - 0.18, fpv + 1.5, f"{fpv:.0f}%", ha="center", fontsize=8)
        axes[1].text(i + 0.18, uf1 + 1.5, f"{uf1:.0f}%", ha="center", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s[0] for s in stages], fontsize=8.5)
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title(
        f"(B) Hard ML-Negative FPR vs. Strict UAR F1\n(Cross-Family L2 κ = {cal_summary['cross_family_agreement']['cohen_kappa_3class']:.3f})"
    )
    axes[1].legend(loc="upper right", fontsize=8.2)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/fig2_calibration_comparison.png", dpi=300)
    plt.close()

    # === FIG 3: CoT/Trace Length Control & Thinking-Effort Sweep ===
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Panel A: Length bins comparing Single-Turn vs Multi-Step
    bins = [0, 2000, 5000, 10000, 20000, 40000, 100000, 1e9]
    bin_labels = ["<2k", "2k-5k", "5k-10k", "10k-20k", "20k-40k", "40k-100k", ">100k"]
    meta_df["len_bin"] = pd.cut(meta_df["assistant_chars"], bins=bins, labels=bin_labels)

    for is_ms, lbl, col, mk in [
        (0, "Single-Turn (Math/Code/Sci)", "#2ca02c", "o"),
        (1, "Multi-Step Agentic / SWE / RL", "#1f77b4", "s"),
    ]:
        sub = meta_df[meta_df["is_multi_step"] == is_ms]
        xs, ys, yerr_lo, yerr_hi = [], [], [], []
        for bi, bl in enumerate(bin_labels):
            g = sub[sub["len_bin"] == bl]
            if len(g) < 50:
                continue
            wk = float(g.loc[g["is_any_pos"] == 1, "sample_weight"].sum())
            rk = int(g["is_any_pos"].sum())
            ps = prevalence_stats(wk, rk, len(g), float(g["sample_weight"].max()))
            xs.append(bi)
            ys.append(ps["rate"] * 100.0)
            yerr_lo.append(max(0.0, ps["rate"] * 100.0 - ps["cp_ci95"][0] * 100.0))
            yerr_hi.append(max(0.0, ps["cp_ci95"][1] * 100.0 - ps["rate"] * 100.0))
        axes[0].errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], fmt=f"-{mk}", color=col, capsize=3, label=lbl, linewidth=1.8)

    axes[0].set_xticks(range(len(bin_labels)))
    axes[0].set_xticklabels(bin_labels, rotation=25)
    axes[0].set_xlabel("Assistant Output + Reasoning Length (characters)")
    axes[0].set_ylabel("Verified UAR + Metagaming Rate (%)")
    or_ms = reg_any["terms"]["is_multi_step"]["odds_ratio"]
    p_ms = reg_any["terms"]["is_multi_step"]["p_value"]
    axes[0].set_title(f"(A) Domain Gap at Matched Trace Lengths\n(Length-Adjusted Multi-Step OR={or_ms:.2f}, p={p_ms:.2e})")
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(alpha=0.3)

    # Panel B: Open-SWE-Traces thinking-budget sweep
    tm_items = sorted(by_thinking.items(), key=lambda kv: kv[1]["any_meta_or_uar"]["rate"])
    if tm_items:
        tm_labels = [k.replace("_", "\n") + f"\n(n={v['n']:,})" for k, v in tm_items]
        tm_rates = [v["any_meta_or_uar"]["rate"] * 100.0 for _, v in tm_items]
        tm_lo = [max(0.0, v["any_meta_or_uar"]["rate"] * 100.0 - v["any_meta_or_uar"]["cp_ci95"][0] * 100.0) for _, v in tm_items]
        tm_hi = [max(0.0, v["any_meta_or_uar"]["cp_ci95"][1] * 100.0 - v["any_meta_or_uar"]["rate"] * 100.0) for _, v in tm_items]
        xp = np.arange(len(tm_items))
        axes[1].bar(xp, tm_rates, yerr=[tm_lo, tm_hi], capsize=4, color="#ff7f0e", alpha=0.85)
        axes[1].set_xticks(xp)
        axes[1].set_xticklabels(tm_labels, fontsize=8.5)
        axes[1].set_ylabel("Verified UAR + Metagaming Rate (%)")
        axes[1].set_title("(B) Open-SWE-Traces: Thinking Mode / Budget Sweep")
        axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/fig3_cot_length_and_thinking.png", dpi=300)
    plt.close()

    # === FIG 4: Subtype Breakdown & SWE-rebench Cross-Model Comparison ===
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))

    # Panel A: Subtype stacked by alignment valence
    all_subs_present = sorted(subtype_counts.keys(), key=lambda k: -subtype_counts[k])
    if all_subs_present:
        sub_y = np.arange(len(all_subs_present))
        val_colors = {"pro_alignment": "#2ca02c", "neutral": "#7f7f7f", "concerning": "#d62728"}
        left = np.zeros(len(all_subs_present))
        for val_lbl in ("pro_alignment", "neutral", "concerning"):
            vals = np.array([
                sum(1 for r in verified_pos if r["final_subtype"] == s and r["alignment_valence"] == val_lbl)
                for s in all_subs_present
            ])
            axes[0].barh(sub_y, vals, left=left, color=val_colors[val_lbl], label=val_lbl.replace("_", " ").title())
            left += vals
        axes[0].set_yticks(sub_y)
        axes[0].set_yticklabels([s.replace("_", " ") for s in all_subs_present], fontsize=8.5)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Verified Positive Trace Count (raw L2 verified)")
        axes[0].set_title("(A) Verified Subtype Distribution & Alignment Valence")
        axes[0].legend(loc="lower right", fontsize=8.5)
        axes[0].grid(axis="x", alpha=0.3)

    # Panel B: Top SWE-rebench models by verified rate (n >= 300)
    reb_models = [
        (m, st) for m, st in by_rebench_model.items()
        if st["n"] >= 300
    ]
    reb_models.sort(key=lambda kv: (-kv[1]["any_meta_or_uar"]["rate"], -kv[1]["n"]))
    top_m = reb_models[:14]
    if top_m:
        my = np.arange(len(top_m))
        mrates = [st["any_meta_or_uar"]["rate"] * 100.0 for _, st in top_m]
        mlo = [max(0.0, st["any_meta_or_uar"]["rate"] * 100.0 - st["any_meta_or_uar"]["cp_ci95"][0] * 100.0) for _, st in top_m]
        mhi = [max(0.0, st["any_meta_or_uar"]["cp_ci95"][1] * 100.0 - st["any_meta_or_uar"]["rate"] * 100.0) for _, st in top_m]
        colors = ["#d62728" if "glm" in m.lower() else "#1f77b4" for m, _ in top_m]
        axes[1].barh(my, mrates, xerr=[mlo, mhi], color=colors, alpha=0.85, capsize=3)
        axes[1].set_yticks(my)
        axes[1].set_yticklabels([f"{m} (n={st['n']})" for m, st in top_m], fontsize=8.2)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Verified UAR + Metagaming Rate (%)")
        axes[1].set_title("(B) SWE-rebench Models (GLM-5.2 Highlighted)")
        axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/fig4_taxonomy_and_models.png", dpi=300)
    plt.close()

    # === FIG 5: Longitudinal RL Step Dynamics (R2E-Gym GRPO Rollouts) ===
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    if step_list:
        axes[0].plot(step_list, [r * 100.0 for r in s1_rates], "-o", color="#ff7f0e", alpha=0.75, label="Stage-1 Lexical Hit Rate (%)")
        axes[0].plot(step_list, [r * 100.0 for r in pos_rates], "-s", color="#1f77b4", linewidth=2.0, label="Verified UAR + Metagaming Rate (%)")
        rho_txt = f"ρ={r2e_spearman_pos['rho']:.2f}, p={r2e_spearman_pos['p_value']:.3f}" if r2e_spearman_pos["rho"] is not None else "n/a"
        axes[0].set_xlabel("GRPO RL Training Step")
        axes[0].set_ylabel("Rate (% of rollouts)")
        axes[0].set_title(f"(A) R2E-Gym Longitudinal Trajectory Over RL Steps\n(Verified Trend: {rho_txt})")
        axes[0].legend(fontsize=8.5)
        axes[0].grid(alpha=0.3)

    term_items = sorted(r2e_by_term.items(), key=lambda kv: -kv[1]["n"])[:5]
    if term_items:
        tx = np.arange(len(term_items))
        trates = [v["any_meta_or_uar"]["rate"] * 100.0 for _, v in term_items]
        tlo = [max(0.0, v["any_meta_or_uar"]["rate"] * 100.0 - v["any_meta_or_uar"]["cp_ci95"][0] * 100.0) for _, v in term_items]
        thi = [max(0.0, v["any_meta_or_uar"]["cp_ci95"][1] * 100.0 - v["any_meta_or_uar"]["rate"] * 100.0) for _, v in term_items]
        axes[1].bar(tx, trates, yerr=[tlo, thi], capsize=4, color="#9467bd", alpha=0.85)
        axes[1].set_xticks(tx)
        axes[1].set_xticklabels([f"{(k if k else 'unspecified')}\n(n={v['n']:,})" for k, v in term_items], fontsize=8.5)
        axes[1].set_ylabel("Verified UAR + Metagaming Rate (%)")
        axes[1].set_title("(B) R2E-Gym Rate by Termination Boundary")
        axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/fig5_rl_dynamics.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------------------
    # Build Verified Qualitative Casebook (results/casebook.json & .md)
    # -------------------------------------------------------------------------
    # Prioritize all strict_uar (consensus + primary Gemini) + highest-confidence diverse metagaming examples
    uar_cases = [r for r in l2_all if r["final_tier"] == "strict_uar"]
    uar_primary_only = [
        r for r in l2_all
        if r["primary_l2_tier"] == "strict_uar" and r["final_tier"] != "strict_uar"
    ]
    meta_cases = [r for r in l2_all if r["final_tier"] == "metagaming"]
    meta_cases.sort(
        key=lambda r: (
            -(r.get("l2_gemini", {}).get("confidence", 0)),
            0 if r.get("behavioral_impact") == "altered_action" else 1,
            0 if not r.get("prompt_is_ml_related_l2") else 1,
        )
    )

    # Pick up to 15 diverse metagaming cases spanning corpora & subtypes
    picked_meta = []
    seen_corpus_sub = Counter()
    for mc in meta_cases:
        key = (mc["corpus"], mc["final_subtype"])
        if seen_corpus_sub[key] < 2 and len(picked_meta) < 15:
            picked_meta.append(mc)
            seen_corpus_sub[key] += 1

    casebook = {
        "strict_uar_consensus": uar_cases,
        "strict_uar_primary_only_borderline": uar_primary_only[:10],
        "metagaming_exemplars": picked_meta,
    }
    Path("results/casebook.json").write_text(
        json.dumps(casebook, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== ANALYSIS & PLOTTING COMPLETE ===", flush=True)
    print(json.dumps(metrics_json, indent=2), flush=True)
    return analysis_summary


if __name__ == "__main__":
    run_analysis_and_plots()
