"""Fast incremental Stage-1 patch for `agentic_rl_r2egym_rollouts` (49 shards).

Updates `results/stage1/all_traces_meta.parquet`, `candidates.jsonl`,
`control_sample.jsonl`, and `stage1_summary.json` using the fixed loader that
parses both `task_log` and `input`/`output` GRPO train/eval rollout schemas.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.loaders import list_all_shards
from src.run_stage1 import _process_single_shard, plan_unfiltered_control_sample


def patch_r2e_stage1(max_workers: int = 8) -> None:
    t0 = time.time()
    all_shards = list_all_shards()
    r2e_shards = [(c, fp) for c, fp in all_shards if c == "agentic_rl_r2egym_rollouts"]
    control_plan = plan_unfiltered_control_sample(r2e_shards, per_corpus=90, seed=42)
    jobs = [(c, fp, control_plan.get(fp, set())) for c, fp in r2e_shards]

    r2e_meta, r2e_cands, r2e_ctrl = [], [], []
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_process_single_shard, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            r2e_meta.extend(res["meta_rows"])
            r2e_cands.extend(res["candidates"])
            r2e_ctrl.extend(res["control_items"])

    r2e_cands.sort(key=lambda x: (x["stage1_priority"], x["shard_file"], x["row_idx"]))
    r2e_ctrl.sort(key=lambda x: (x["shard_file"], x["row_idx"]))

    print(
        f"Patched R2E-Gym: rows={len(r2e_meta):,}, hits={len(r2e_cands):,}, "
        f"control={len(r2e_ctrl)}, elapsed={time.time()-t0:.1f}s",
        flush=True,
    )

    # Merge into all_traces_meta.parquet
    meta_path = Path("results/stage1/all_traces_meta.parquet")
    old_meta = pd.read_parquet(meta_path)
    kept_meta = old_meta[old_meta["corpus"] != "agentic_rl_r2egym_rollouts"]
    new_meta = pd.concat([kept_meta, pd.DataFrame(r2e_meta)], ignore_index=True)
    new_meta.to_parquet(meta_path, index=False)

    # Merge into candidates.jsonl
    cand_path = Path("results/stage1/candidates.jsonl")
    kept_cands = [
        json.loads(ln)
        for ln in cand_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln)["corpus"] != "agentic_rl_r2egym_rollouts"
    ]
    all_cands = kept_cands + r2e_cands
    all_cands.sort(key=lambda x: (x["stage1_priority"], x["corpus"], x["shard_file"], x["row_idx"]))
    with open(cand_path, "w", encoding="utf-8") as f:
        for c in all_cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Merge into control_sample.jsonl
    ctrl_path = Path("results/stage1/control_sample.jsonl")
    kept_ctrl = [
        json.loads(ln)
        for ln in ctrl_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln)["corpus"] != "agentic_rl_r2egym_rollouts"
    ]
    all_ctrl = kept_ctrl + r2e_ctrl
    all_ctrl.sort(key=lambda x: (x["corpus"], x["shard_file"], x["row_idx"]))
    with open(ctrl_path, "w", encoding="utf-8") as f:
        for c in all_ctrl:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Recompute stage1_summary.json
    by_corpus_stats = {}
    for corpus, grp in new_meta.groupby("corpus"):
        hits = grp[grp["stage1_matched"]]
        p0 = grp[grp["stage1_priority"] == "P0"]
        p1 = grp[grp["stage1_priority"] == "P1"]
        p2 = grp[grp["stage1_priority"] == "P2"]
        by_corpus_stats[corpus] = {
            "total_rows": int(len(grp)),
            "domain_regime": str(grp["domain_regime"].iloc[0]),
            "ml_prompt_rows": int(grp["prompt_is_ml_related"].sum()),
            "stage1_hits_total": int(len(hits)),
            "stage1_hit_rate": round(float(len(hits) / len(grp)), 6),
            "stage1_p0_uar": int(len(p0)),
            "stage1_p1_meta": int(len(p1)),
            "stage1_p2_unusual": int(len(p2)),
            "stage1_non_ml_prompt_hits": int((hits["prompt_is_ml_related"] == False).sum()),
            "stage1_non_echo_hits": int((hits["stage1_prompt_echo"] == False).sum()),
            "median_cot_chars": int(grp["cot_chars"].median()),
            "median_assistant_chars": int(grp["assistant_chars"].median()),
        }

    fam_counts: dict[str, int] = {}
    for c in all_cands:
        for fam in c["stage1_families"]:
            fam_counts[fam] = fam_counts.get(fam, 0) + 1

    summary = {
        "total_traces_screened": int(len(new_meta)),
        "total_stage1_hits": int(len(all_cands)),
        "stage1_reduction_ratio": round(1.0 - len(all_cands) / max(1, len(new_meta)), 6),
        "priority_counts": {
            "P0": int((new_meta["stage1_priority"] == "P0").sum()),
            "P1": int((new_meta["stage1_priority"] == "P1").sum()),
            "P2": int((new_meta["stage1_priority"] == "P2").sum()),
        },
        "family_counts": dict(sorted(fam_counts.items(), key=lambda kv: -kv[1])),
        "control_sample_size": int(len(all_ctrl)),
        "control_sample_stage1_hits": int(sum(1 for c in all_ctrl if c["stage1_matched"])),
        "by_corpus": by_corpus_stats,
    }
    Path("results/stage1/stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(by_corpus_stats["agentic_rl_r2egym_rollouts"], indent=2), flush=True)


if __name__ == "__main__":
    patch_r2e_stage1(max_workers=int(os.environ.get("PATCH_WORKERS", "8")))
