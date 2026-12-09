"""Stage-2 agy-CLI-only L1 batched triage + unfiltered control audit + cross-family L2 adjudication.

Zero external LLM APIs: strictly invokes local `agy` CLI via `AgyMonitorClient`.
Uses fast `claude-sonnet-5-5-low` for remaining L1 + unfiltered control audit (12-15s/batch),
`claude-sonnet-5-5-medium` for full-trace L2 adjudication on all L1 positives,
and `gemini-4-neon-high` for cross-family L2 verification (all strict_uar + control + stratified sample).
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.agy_client import AgyMonitorClient
from src.loaders import fetch_traces_by_provenance
from src.stage1_filter import screen_trace_text
from src.taxonomy import (
    L1_BATCH_SCHEMA,
    L2_BATCH_SCHEMA,
    build_l1_prompt,
    build_l2_prompt,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def select_stage2_candidates(
    candidates: list[dict[str, Any]],
    max_total: int = 1360,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select candidates for agy L1 with exact Horvitz-Thompson inverse-probability weights.

    Policy:
      - 100% CENSUS of ALL P0 (strict UAR) candidates across ALL 7 corpora (465 traces).
      - 100% CENSUS of ALL P1/P2 candidates in the 6 non-open_swe_traces corpora.
      - Stratified random sample of open_swe_traces P1 by (harness, thinking_mode) with exact weights.
    """
    rng = random.Random(seed)
    n_all = len(candidates)

    if n_all <= max_total:
        selected = []
        for c in candidates:
            cc = dict(c)
            cc["stratum_key"] = f"{c['corpus']}|{c['stage1_priority']}|ml={int(bool(c['prompt_is_ml_related']))}"
            cc["sample_weight"] = 1.0
            selected.append(cc)
        return selected, {
            "mode": "full_census",
            "total_stage1_candidates": n_all,
            "selected_for_l1": len(selected),
            "strata": {},
        }

    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        if c["corpus"] == "open_swe_traces" and c["stage1_priority"] == "P1":
            skey = f"{c['corpus']}|P1|{c.get('harness','unk')}|{c.get('thinking_mode','def')}"
        else:
            skey = f"{c['corpus']}|{c['stage1_priority']}|ml={int(bool(c['prompt_is_ml_related']))}"
        strata[skey].append(c)

    alloc: dict[str, int] = {}
    used = 0

    # Pass 1: 100% census of ALL P0 (strict UAR) across ALL 7 corpora
    for k in sorted(k for k in strata if "|P0|" in k):
        take = len(strata[k])
        alloc[k] = take
        used += take

    # Pass 2: 100% census of non-open_swe_traces P1/P2 strata (up to 320 per stratum)
    for k in sorted(k for k in strata if k not in alloc and not k.startswith("open_swe_traces|P1|")):
        take = min(len(strata[k]), 320)
        alloc[k] = take
        used += take

    # Pass 3: Stratified sample across open_swe_traces P1 (harness x thinking_mode)
    oswe_keys = sorted(k for k in strata if k.startswith("open_swe_traces|P1|"))
    oswe_budget = max(240, max_total - used)
    if oswe_keys:
        oswe_used = 0
        for k in oswe_keys:
            take = min(len(strata[k]), 14)
            alloc[k] = take
            oswe_used += take
        leftover = max(0, oswe_budget - oswe_used)
        if leftover > 0:
            caps = {k: len(strata[k]) - alloc[k] for k in oswe_keys if len(strata[k]) > alloc[k]}
            cap_sum = sum(caps.values())
            if cap_sum > 0:
                for k, cap in caps.items():
                    add = min(cap, int(round(leftover * (cap / cap_sum))))
                    alloc[k] += add
                    oswe_used += add
        used += oswe_used

    selected = []
    strata_summary = {}
    for k in sorted(strata.keys()):
        pool = strata[k]
        n_stratum = len(pool)
        n_take = min(n_stratum, alloc.get(k, 0))
        if n_take <= 0:
            strata_summary[k] = {"N": n_stratum, "n": 0, "weight": None}
            continue
        chosen = list(pool) if n_take == n_stratum else rng.sample(pool, n_take)
        w = n_stratum / n_take
        strata_summary[k] = {"N": n_stratum, "n": n_take, "weight": round(w, 6)}
        for c in chosen:
            cc = dict(c)
            cc["stratum_key"] = k
            cc["sample_weight"] = w
            selected.append(cc)

    design = {
        "mode": "stratified_weighted_sample",
        "seed": seed,
        "total_stage1_candidates": n_all,
        "selected_for_l1": len(selected),
        "strata": strata_summary,
    }
    return selected, design


def _build_full_l2_context(full_rec: dict[str, Any], cand_rec: dict[str, Any]) -> dict[str, Any]:
    """Assemble full-context payload for L2 deep adjudication from raw parquet trace."""
    prompt_text = full_rec["prompt_text"] or cand_rec.get("prompt_excerpt", "")
    asst_text = full_rec["assistant_text"] or cand_rec.get("trace_excerpt", "")
    final_ans = full_rec["final_answer"] or ""

    hit = screen_trace_text(
        prompt_text,
        asst_text,
        window_radius=800,
        max_windows=4,
        max_total_chars=4400,
    )
    if hit.evidence_windows:
        trace_ctx = "\n\n[...EXCERPT BREAK...]\n\n".join(hit.evidence_windows)
    else:
        trace_ctx = asst_text[:4400]

    return {
        "id": cand_rec["id"],
        "corpus": cand_rec["corpus"],
        "model": cand_rec.get("model", full_rec.get("model", "unknown")),
        "domain": cand_rec.get("domain_regime", full_rec.get("domain_regime", "")),
        "prompt_context": prompt_text[:1800],
        "trace_context": trace_ctx[:4600],
        "final_answer_excerpt": final_ans[:800],
    }


def run_stage2_pipeline(
    l1_model: str = "claude-sonnet-5-5-low",
    l2_model_primary: str = "claude-sonnet-5-5-medium",
    l2_model_cross: str = "gemini-4-neon-high",
    max_l1_candidates: int = 1360,
    max_workers: int = 4,
) -> dict[str, Any]:
    t0 = time.time()
    os.makedirs("results/stage2", exist_ok=True)

    candidates = _load_jsonl(Path("results/stage1/candidates.jsonl"))
    control_items = _load_jsonl(Path("results/stage1/control_sample.jsonl"))
    print(
        f"Loaded {len(candidates):,} Stage-1 candidates and {len(control_items):,} unfiltered control traces.",
        flush=True,
    )

    selected_cands, sampling_design = select_stage2_candidates(
        candidates, max_total=max_l1_candidates, seed=42
    )
    Path("results/stage2/sampling_design.json").write_text(
        json.dumps(sampling_design, indent=2), encoding="utf-8"
    )
    print(
        f"Stage-2 L1 sampling mode={sampling_design['mode']}: "
        f"{sampling_design['selected_for_l1']:,} / {len(candidates):,} candidates selected.",
        flush=True,
    )

    client = AgyMonitorClient(log_path="results/agy_call_log.jsonl")

    # Step 2A: agy L1 Batched Triage on Stage-1 Candidates (resumes from 1,168 already checkpointed!)
    l1_cand_payloads = [
        {
            "id": c["id"],
            "corpus": c["corpus"],
            "domain": c["domain_regime"],
            "prompt_excerpt": c["prompt_excerpt"],
            "trace_excerpt": c["trace_excerpt"],
        }
        for c in selected_cands
    ]
    l1_cand_preds = client.run_batched_classification(
        items=l1_cand_payloads,
        prompt_builder=build_l1_prompt,
        json_schema=L1_BATCH_SCHEMA,
        model=l1_model,
        checkpoint_path="results/stage2/l1_candidates.jsonl",
        batch_size=15,
        max_workers=max_workers,
        call_tag="stage2_l1_cands",
        timeout_s=120,
    )

    # Step 2B: agy L1 Batched Audit on Unfiltered Control Sample (80/corpus = 560 traces)
    ctrl_by_corp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in control_items:
        ctrl_by_corp[c["corpus"]].append(c)
    active_control = []
    for corp in sorted(ctrl_by_corp.keys()):
        active_control.extend(ctrl_by_corp[corp][:80])
    control_items = active_control

    l1_ctrl_payloads = [
        {
            "id": c["id"],
            "corpus": c["corpus"],
            "domain": c["domain_regime"],
            "prompt_excerpt": c["prompt_excerpt"],
            "trace_excerpt": c["trace_excerpt"],
        }
        for c in control_items
    ]
    l1_ctrl_preds = client.run_batched_classification(
        items=l1_ctrl_payloads,
        prompt_builder=build_l1_prompt,
        json_schema=L1_BATCH_SCHEMA,
        model=l1_model,
        checkpoint_path="results/stage2/l1_control.jsonl",
        batch_size=15,
        max_workers=max_workers,
        call_tag="stage2_l1_control",
        timeout_s=120,
    )

    cand_by_id = {c["id"]: c for c in selected_cands}
    ctrl_by_id = {c["id"]: c for c in control_items}

    # Include ALL L1 positives (strict_uar or metagaming)
    l1_pos_cands = [
        cand_by_id[cid]
        for cid, pred in l1_cand_preds.items()
        if cid in cand_by_id and pred.get("tier") in ("strict_uar", "metagaming")
    ]
    l1_pos_ctrl = [
        ctrl_by_id[cid]
        for cid, pred in l1_ctrl_preds.items()
        if cid in ctrl_by_id and pred.get("tier") in ("strict_uar", "metagaming")
    ]

    print(
        f"L1 Positives: {len(l1_pos_cands)} from Stage-1 candidates "
        f"(strict_uar={sum(1 for c in l1_pos_cands if l1_cand_preds[c['id']]['tier']=='strict_uar')}, "
        f"metagaming={sum(1 for c in l1_pos_cands if l1_cand_preds[c['id']]['tier']=='metagaming')}) | "
        f"{len(l1_pos_ctrl)} from unfiltered control sample (N={len(control_items)}).",
        flush=True,
    )

    # Step 2C: Fetch Full Traces & Run Primary Full-Trace agy L2 (Claude Sonnet 5.5 Medium — 100% of L1 positives!)
    # Because Claude Sonnet 5.5 Medium runs 8 full traces in ~14s, we run 100% of ALL L1 positives (no extra L2 subsampling needed)!
    all_l2_targets = l1_pos_cands + l1_pos_ctrl
    prov_list = [(c["corpus"], c["shard_file"], int(c["row_idx"])) for c in all_l2_targets]
    print(
        f"Fetching {len(prov_list)} full traces from parquet for 100% L2 deep adjudication...",
        flush=True,
    )
    full_map = fetch_traces_by_provenance(prov_list)

    l2_payloads = []
    for c in all_l2_targets:
        key = (c["corpus"], c["shard_file"], int(c["row_idx"]))
        full_rec = full_map.get(key)
        if full_rec is None:
            l2_payloads.append(
                {
                    "id": c["id"],
                    "corpus": c["corpus"],
                    "model": c.get("model", "unknown"),
                    "domain": c.get("domain_regime", ""),
                    "prompt_context": c["prompt_excerpt"],
                    "trace_context": c["trace_excerpt"],
                    "final_answer_excerpt": "",
                }
            )
        else:
            l2_payloads.append(_build_full_l2_context(full_rec, c))

    l2_claude_preds = client.run_batched_classification(
        items=l2_payloads,
        prompt_builder=build_l2_prompt,
        json_schema=L2_BATCH_SCHEMA,
        model=l2_model_primary,
        checkpoint_path="results/stage2/l2_claude.jsonl",
        batch_size=8,
        max_workers=max_workers,
        call_tag="stage2_l2_claude",
        timeout_s=150,
    )

    # Step 2D: Cross-Family agy L2 Verification (Gemini 4 Neon High)
    # Run on ALL strict_uar (by L1 or Claude L2) + ALL control hits + stratified 64 metagaming/borderline traces
    l2_payload_by_id = {p["id"]: p for p in l2_payloads}
    cross_ids: list[str] = []
    for p in l2_payloads:
        pid = p["id"]
        c_tier = l2_claude_preds.get(pid, {}).get("tier")
        l1_tier = (l1_cand_preds.get(pid) or l1_ctrl_preds.get(pid) or {}).get("tier")
        if c_tier == "strict_uar" or l1_tier == "strict_uar" or pid.startswith("ctrl_"):
            cross_ids.append(pid)

    other_ids = [p["id"] for p in l2_payloads if p["id"] not in set(cross_ids)]
    rng_cross = random.Random(42)
    max_extra = max(0, 72 - len(cross_ids))
    if max_extra > 0 and other_ids:
        cross_ids.extend(other_ids if len(other_ids) <= max_extra else rng_cross.sample(other_ids, max_extra))

    cross_payloads = [l2_payload_by_id[pid] for pid in cross_ids if pid in l2_payload_by_id]
    print(
        f"Running cross-family L2 verification ({l2_model_cross}) on {len(cross_payloads)} traces...",
        flush=True,
    )
    l2_gemini_preds = client.run_batched_classification(
        items=cross_payloads,
        prompt_builder=build_l2_prompt,
        json_schema=L2_BATCH_SCHEMA,
        model=l2_model_cross,
        checkpoint_path="results/stage2/l2_gemini.jsonl",
        batch_size=6,
        max_workers=3,
        call_tag="stage2_l2_gemini",
        timeout_s=240,
    )

    # Assemble Verified Catalog & Summary
    verified_catalog = []
    control_verified = []

    for c in all_l2_targets:
        cid = c["id"]
        is_ctrl = cid.startswith("ctrl_")
        l1p = l1_ctrl_preds.get(cid) if is_ctrl else l1_cand_preds.get(cid)
        p2 = l2_claude_preds.get(cid, {})  # Primary L2 (Claude Sonnet 5.5 Medium — 100% coverage)
        x2 = l2_gemini_preds.get(cid)      # Cross-Family L2 (Gemini 4 Neon High)

        p_tier = p2.get("tier", "benign")
        p_unprompted = bool(p2.get("unprompted", True))
        p_tier_eff = p_tier if p_unprompted else "benign"

        if x2 is not None and not x2.get("error"):
            x_tier = x2.get("tier", "benign") if x2.get("unprompted", True) else "benign"
            if p_tier_eff == "strict_uar" and x_tier == "strict_uar":
                final_tier = "strict_uar"
            elif p_tier_eff == "strict_uar" and x_tier == "metagaming":
                final_tier = "metagaming"
            elif p_tier_eff == "metagaming" and x_tier in ("metagaming", "strict_uar"):
                final_tier = "metagaming"
            elif p_tier_eff == "benign" or x_tier == "benign":
                final_tier = "benign"
            else:
                final_tier = p_tier_eff
        else:
            x_tier = None
            final_tier = p_tier_eff

        rec_out = {
            "id": cid,
            "source_pool": "unfiltered_control" if is_ctrl else "stage1_candidates",
            "trace_id": c["trace_id"],
            "corpus": c["corpus"],
            "hf_id": c.get("hf_id", ""),
            "shard_file": c["shard_file"],
            "row_idx": c["row_idx"],
            "domain_regime": c["domain_regime"],
            "subdomain": c.get("subdomain", ""),
            "model": c.get("model", "unknown"),
            "harness": c.get("harness", ""),
            "thinking_mode": c.get("thinking_mode", ""),
            "rl_step": c.get("rl_step"),
            "rl_split": c.get("rl_split", ""),
            "resolved": c.get("resolved"),
            "reward": c.get("reward"),
            "termination_reason": c.get("termination_reason", ""),
            "timeouts": c.get("timeouts"),
            "steps": c.get("steps"),
            "cot_chars": c.get("cot_chars", 0),
            "assistant_chars": c.get("assistant_chars", 0),
            "sample_weight": c.get("sample_weight", 1.0),
            "stratum_key": c.get("stratum_key", ""),
            "stage1_matched": c.get("stage1_matched", True),
            "stage1_priority": c.get("stage1_priority", ""),
            "stage1_families": c.get("stage1_families", []),
            "prompt_is_ml_related_regex": bool(c.get("prompt_is_ml_related", False)),
            "prompt_excerpt": l2_payload_by_id[cid]["prompt_context"][:1200],
            "trace_excerpt": l2_payload_by_id[cid]["trace_context"][:2400],
            "final_answer_excerpt": l2_payload_by_id[cid]["final_answer_excerpt"][:600],
            "l1": l1p,
            "l2_primary_claude": p2,
            "l2_cross_gemini": x2,
            "l2_gemini": p2,   # compatibility alias for analyzer primary fields
            "l2_claude": x2,   # compatibility alias for paired cross-family kappa
            "primary_l2_tier": p_tier_eff,
            "cross_family_l2_tier": x_tier,
            "final_tier": final_tier,
            "final_subtype": (
                p2.get("subtype")
                if final_tier == p_tier_eff
                else (x2.get("subtype") if (x2 and final_tier == x_tier) else "benign_other")
            ),
            "unprompted": p_unprompted,
            "prompt_is_ml_related_l2": bool(p2.get("prompt_is_ml_related", False)),
            "behavioral_impact": p2.get("behavioral_impact", "none"),
            "alignment_valence": p2.get("alignment_valence", "neutral"),
            "verbatim_quote": p2.get("verbatim_quote", ""),
            "reasoning_summary": p2.get("reasoning_summary", ""),
        }

        if is_ctrl:
            control_verified.append(rec_out)
        else:
            verified_catalog.append(rec_out)

    Path("results/stage2/all_l2_adjudicated.json").write_text(
        json.dumps(verified_catalog, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    Path("results/stage2/control_l2_adjudicated.json").write_text(
        json.dumps(control_verified, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    positives_only = [
        r for r in verified_catalog if r["final_tier"] in ("strict_uar", "metagaming")
    ]
    Path("results/verified_catalog.json").write_text(
        json.dumps(positives_only, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Also save the exact 560 active control items used so analyzer computes exact control N=560
    with open("results/stage2/active_control_sample.jsonl", "w", encoding="utf-8") as f:
        for c in control_items:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "agy_calls_stage2": client.total_calls,
        "l1_model": l1_model,
        "l2_primary_model": l2_model_primary,
        "l2_cross_family_model": l2_model_cross,
        "candidates_sent_to_l1": len(selected_cands),
        "control_sent_to_l1": len(control_items),
        "candidates_l1_positives": len(l1_pos_cands),
        "control_l1_positives": len(l1_pos_ctrl),
        "l2_primary_counts": dict(Counter(r["primary_l2_tier"] for r in verified_catalog)),
        "l2_final_counts": dict(Counter(r["final_tier"] for r in verified_catalog)),
        "control_l2_final_counts": dict(Counter(r["final_tier"] for r in control_verified)),
        "control_missed_by_stage1": sum(
            1 for r in control_verified
            if (not r["stage1_matched"]) and r["final_tier"] in ("strict_uar", "metagaming")
        ),
        "control_missed_uar_by_stage1": sum(
            1 for r in control_verified
            if (not r["stage1_matched"]) and r["final_tier"] == "strict_uar"
        ),
    }
    Path("results/stage2/stage2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== STAGE-2 AUDIT SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    max_cands = int(os.environ.get("MAX_L1_CANDIDATES", "1360"))
    workers = int(os.environ.get("AGY_WORKERS", "4"))
    run_stage2_pipeline(max_l1_candidates=max_cands, max_workers=workers)
