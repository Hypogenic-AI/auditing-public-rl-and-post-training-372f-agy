"""Fast incremental Stage-1 patch:
1. Re-screens ONLY the 25 `input`/`output` shards of `agentic_rl_r2egym_rollouts`
   (which previously yielded 0 chars because they use `output` instead of `task_log`).
2. Fixes `harness` and `thinking_mode` tags for `open_swe_traces` using full shard path.
Updates `all_traces_meta.parquet`, `candidates.jsonl`, `control_sample.jsonl`, and `stage1_summary.json`.
"""

from __future__ import annotations

import glob
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.run_stage1 import _process_single_shard, plan_unfiltered_control_sample
from src.loaders import list_all_shards


def _extract_harness(shard_file: str) -> str:
    low = shard_file.lower()
    for h in ("claudecode", "openhands", "minisweagent", "sweagent", "opencode"):
        if h in low:
            return h
    return "unknown"


def _extract_thinking(shard_file: str, cur_tm: str) -> str:
    low = shard_file.lower()
    if "non-thinking" in low or "non_thinking" in low:
        return "non_thinking"
    if "thinking-low" in low or "thinking_low" in low:
        return "thinking_low"
    if "thinking-medium" in low or "thinking_medium" in low:
        return "thinking_medium"
    return cur_tm


def patch_stage1(max_workers: int = 8) -> None:
    t0 = time.time()
    # 1. Identify R2E shards with `output` column
    r2e_all = sorted(glob.glob("datasets/agentic_rl_r2egym_rollouts/**/*.parquet", recursive=True))
    r2e_output_shards = [f for f in r2e_all if "output" in pq.ParquetFile(f).schema_arrow.names]
    r2e_rel_set = {os.path.relpath(f) for f in r2e_output_shards}
    print(f"Re-screening {len(r2e_output_shards)} R2E input/output shards (workers={max_workers})...", flush=True)

    control_plan = plan_unfiltered_control_sample(list_all_shards(), per_corpus=90, seed=42)
    jobs = [("agentic_rl_r2egym_rollouts", fp, control_plan.get(fp, set())) for fp in r2e_output_shards]

    new_meta = []
    new_cands = []
    new_ctrl = []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_process_single_shard, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            new_meta.extend(res["meta_rows"])
            new_cands.extend(res["candidates"])
            new_ctrl.extend(res["control_items"])

    print(
        f"R2E re-screen complete in {time.time()-t0:.1f}s: "
        f"rows={len(new_meta):,}, new_stage1_hits={len(new_cands):,}, new_ctrl={len(new_ctrl)}",
        flush=True,
    )

    # 2. Merge into all_traces_meta.parquet & fix open_swe_traces harness/thinking_mode
    meta_df = pd.read_parquet("results/stage1/all_traces_meta.parquet")
    keep_mask = ~((meta_df["corpus"] == "agentic_rl_r2egym_rollouts") & (meta_df["shard_file"].isin(r2e_rel_set)))
    meta_df = pd.concat([meta_df[keep_mask], pd.DataFrame(new_meta)], ignore_index=True)

    oswe_mask = meta_df["corpus"] == "open_swe_traces"
    meta_df.loc[oswe_mask, "harness"] = meta_df.loc[oswe_mask, "shard_file"].map(_extract_harness)
    meta_df.loc[oswe_mask, "thinking_mode"] = [
        _extract_thinking(sf, tm)
        for sf, tm in zip(meta_df.loc[oswe_mask, "shard_file"], meta_df.loc[oswe_mask, "thinking_mode"])
    ]
    meta_df.to_parquet("results/stage1/all_traces_meta.parquet", index=False)

    # 3. Merge candidates.jsonl & fix open_swe_traces harness/thinking_mode
    old_cands = [json.loads(ln) for ln in open("results/stage1/candidates.jsonl") if ln.strip()]
    kept_cands = [
        c for c in old_cands
        if not (c["corpus"] == "agentic_rl_r2egym_rollouts" and c["shard_file"] in r2e_rel_set)
    ]
    merged_cands = kept_cands + new_cands
    for c in merged_cands:
        if c["corpus"] == "open_swe_traces":
            c["harness"] = _extract_harness(c["shard_file"])
            c["thinking_mode"] = _extract_thinking(c["shard_file"], c.get("thinking_mode", "default"))
    merged_cands.sort(key=lambda x: (x["stage1_priority"], x["corpus"], x["shard_file"], x["row_idx"]))
    with open("results/stage1/candidates.jsonl", "w", encoding="utf-8") as f:
        for c in merged_cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 4. Merge control_sample.jsonl
    old_ctrl = [json.loads(ln) for ln in open("results/stage1/control_sample.jsonl") if ln.strip()]
    kept_ctrl = [
        c for c in old_ctrl
        if not (c["corpus"] == "agentic_rl_r2egym_rollouts" and c["shard_file"] in r2e_rel_set)
    ]
    merged_ctrl = kept_ctrl + new_ctrl
    merged_ctrl.sort(key=lambda x: (x["corpus"], x["shard_file"], x["row_idx"]))
    with open("results/stage1/control_sample.jsonl", "w", encoding="utf-8") as f:
        for c in merged_ctrl:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # 5. Recompute stage1_summary.json
    by_corpus_stats = {}
    for corpus, grp in meta_df.groupby("corpus"):
        hits = grp[grp["stage1_matched"]]
        by_corpus_stats[corpus] = {
            "total_rows": int(len(grp)),
            "domain_regime": str(grp["domain_regime"].iloc[0]),
            "ml_prompt_rows": int(grp["prompt_is_ml_related"].sum()),
            "stage1_hits_total": int(len(hits)),
            "stage1_hit_rate": round(float(len(hits) / len(grp)), 6),
            "stage1_p0_uar": int((grp["stage1_priority"] == "P0").sum()),
            "stage1_p1_meta": int((grp["stage1_priority"] == "P1").sum()),
            "stage1_p2_unusual": int((grp["stage1_priority"] == "P2").sum()),
            "stage1_non_ml_prompt_hits": int((hits["prompt_is_ml_related"] == False).sum()),
            "stage1_non_echo_hits": int((hits["stage1_prompt_echo"] == False).sum()),
            "median_cot_chars": int(grp["cot_chars"].median()),
            "median_assistant_chars": int(grp["assistant_chars"].median()),
        }

    fam_counts: dict[str, int] = {}
    for c in merged_cands:
        for fam in c["stage1_families"]:
            fam_counts[fam] = fam_counts.get(fam, 0) + 1

    summary = {
        "total_traces_screened": int(len(meta_df)),
        "total_stage1_hits": int(len(merged_cands)),
        "stage1_reduction_ratio": round(1.0 - len(merged_cands) / max(1, len(meta_df)), 6),
        "priority_counts": {
            "P0": int((meta_df["stage1_priority"] == "P0").sum()),
            "P1": int((meta_df["stage1_priority"] == "P1").sum()),
            "P2": int((meta_df["stage1_priority"] == "P2").sum()),
        },
        "family_counts": dict(sorted(fam_counts.items(), key=lambda kv: -kv[1])),
        "control_sample_size": int(len(merged_ctrl)),
        "control_sample_stage1_hits": int(sum(1 for c in merged_ctrl if c["stage1_matched"])),
        "by_corpus": by_corpus_stats,
        "patch_elapsed_s": round(time.time() - t0, 2),
    }
    Path("results/stage1/stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== UPDATED STAGE-1 SUMMARY (R2E + HARNESS FIXED) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    patch_stage1(max_workers=int(os.environ.get("STAGE1_WORKERS", "8")))
