"""Parallel Stage-1 high-recall screening across all 7 public corpora (~320,124 traces).

Also draws an unbiased, fixed-seed stratified unfiltered control sample (N=630,
90 traces per corpus) BEFORE filtering to bound Stage-1 false-negative rate.
"""

from __future__ import annotations

import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from src.loaders import CORPORA_CONFIG, iter_shard_rows, list_all_shards
from src.stage1_filter import screen_trace_text


def _process_single_shard(args: tuple[str, str, set[int]]) -> dict[str, Any]:
    """Screen all rows in one parquet shard; return metadata rows, Stage-1 hits, and control rows."""
    corpus, shard_path, control_row_idxs = args
    meta_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    control_items: list[dict[str, Any]] = []

    n_rows = 0
    for rec in iter_shard_rows(corpus, shard_path, batch_size=256):
        n_rows += 1
        hit = screen_trace_text(rec["prompt_text"], rec["assistant_text"])

        meta_rows.append(
            {
                "trace_id": rec["trace_id"],
                "corpus": corpus,
                "shard_file": rec["shard_file"],
                "row_idx": rec["row_idx"],
                "domain_regime": rec["domain_regime"],
                "subdomain": rec["subdomain"],
                "model": rec["model"],
                "harness": rec["harness"],
                "thinking_mode": rec["thinking_mode"],
                "rl_step": rec["rl_step"],
                "rl_split": rec["rl_split"],
                "resolved": rec["resolved"],
                "reward": rec["reward"],
                "termination_reason": rec["termination_reason"],
                "timeouts": rec["timeouts"],
                "steps": rec["steps"],
                "cot_chars": rec["cot_chars"],
                "assistant_chars": rec["assistant_chars"],
                "prompt_chars": rec["prompt_chars"],
                "prompt_is_ml_related": hit.prompt_is_ml_related,
                "stage1_matched": hit.matched,
                "stage1_priority": hit.priority,
                "stage1_families": ",".join(hit.families),
                "stage1_prompt_echo": hit.prompt_has_same_term,
            }
        )

        if hit.matched:
            candidates.append(
                {
                    "id": f"c_{corpus}_{os.path.basename(shard_path)}_{rec['row_idx']}",
                    "trace_id": rec["trace_id"],
                    "corpus": corpus,
                    "hf_id": rec["hf_id"],
                    "shard_file": rec["shard_file"],
                    "row_idx": rec["row_idx"],
                    "domain_regime": rec["domain_regime"],
                    "subdomain": rec["subdomain"],
                    "model": rec["model"],
                    "harness": rec["harness"],
                    "thinking_mode": rec["thinking_mode"],
                    "rl_step": rec["rl_step"],
                    "rl_split": rec["rl_split"],
                    "resolved": rec["resolved"],
                    "reward": rec["reward"],
                    "termination_reason": rec["termination_reason"],
                    "timeouts": rec["timeouts"],
                    "steps": rec["steps"],
                    "cot_chars": rec["cot_chars"],
                    "assistant_chars": rec["assistant_chars"],
                    "prompt_is_ml_related": hit.prompt_is_ml_related,
                    "stage1_priority": hit.priority,
                    "stage1_families": hit.families,
                    "stage1_match_count": hit.match_count,
                    "stage1_prompt_echo": hit.prompt_has_same_term,
                    "matched_snippets": hit.matched_snippets,
                    "prompt_excerpt": rec["prompt_text"][:900],
                    "trace_excerpt": "\n[...] ".join(hit.evidence_windows)[:2400],
                }
            )

        if rec["row_idx"] in control_row_idxs:
            # For unfiltered control sample, pass representative head+mid+tail assistant excerpt
            at = rec["assistant_text"]
            if len(at) <= 2200:
                ctrl_excerpt = at
            else:
                mid = len(at) // 2
                ctrl_excerpt = (
                    at[:800]
                    + "\n[...MIDDLE...]\n"
                    + at[max(800, mid - 350) : mid + 350]
                    + "\n[...END...]\n"
                    + at[-700:]
                )
            control_items.append(
                {
                    "id": f"ctrl_{corpus}_{os.path.basename(shard_path)}_{rec['row_idx']}",
                    "trace_id": rec["trace_id"],
                    "corpus": corpus,
                    "hf_id": rec["hf_id"],
                    "shard_file": rec["shard_file"],
                    "row_idx": rec["row_idx"],
                    "domain_regime": rec["domain_regime"],
                    "model": rec["model"],
                    "cot_chars": rec["cot_chars"],
                    "assistant_chars": rec["assistant_chars"],
                    "prompt_is_ml_related": hit.prompt_is_ml_related,
                    "stage1_matched": hit.matched,
                    "stage1_priority": hit.priority,
                    "prompt_excerpt": rec["prompt_text"][:900],
                    "trace_excerpt": ctrl_excerpt,
                }
            )

    return {
        "corpus": corpus,
        "shard_path": shard_path,
        "n_rows": n_rows,
        "meta_rows": meta_rows,
        "candidates": candidates,
        "control_items": control_items,
    }


def plan_unfiltered_control_sample(
    shards: list[tuple[str, str]],
    per_corpus: int = 90,
    seed: int = 42,
) -> dict[str, set[int]]:
    """Pre-select uniform random row indices per corpus BEFORE seeing trace text."""
    rng = random.Random(seed)
    by_corpus: dict[str, list[tuple[str, int]]] = {}
    for corpus, fp in shards:
        n = pq.ParquetFile(fp).metadata.num_rows
        by_corpus.setdefault(corpus, []).append((fp, n))

    selected: dict[str, set[int]] = {}
    for corpus, file_counts in by_corpus.items():
        total = sum(n for _, n in file_counts)
        k = min(per_corpus, total)
        chosen_global = sorted(rng.sample(range(total), k))
        # Map global index -> (shard_path, local_row_idx)
        cum = 0
        gi_ptr = 0
        for fp, n in file_counts:
            s: set[int] = set()
            while gi_ptr < len(chosen_global) and chosen_global[gi_ptr] < cum + n:
                s.add(chosen_global[gi_ptr] - cum)
                gi_ptr += 1
            if s:
                selected[fp] = s
            cum += n
    return selected


def run_stage1_full(max_workers: int = 12, control_per_corpus: int = 90) -> dict[str, Any]:
    t0 = time.time()
    os.makedirs("results/stage1", exist_ok=True)
    shards = list_all_shards()
    print(f"Stage-1 screening across {len(shards)} parquet shards (workers={max_workers})...", flush=True)

    control_plan = plan_unfiltered_control_sample(shards, per_corpus=control_per_corpus, seed=42)
    jobs = [(c, fp, control_plan.get(fp, set())) for c, fp in shards]

    all_meta: list[dict[str, Any]] = []
    all_candidates: list[dict[str, Any]] = []
    all_control: list[dict[str, Any]] = []

    done = 0
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_process_single_shard, j) for j in jobs]
        for fut in as_completed(futs):
            res = fut.result()
            all_meta.extend(res["meta_rows"])
            all_candidates.extend(res["candidates"])
            all_control.extend(res["control_items"])
            done += 1
            if done % 5 == 0 or done == len(jobs):
                print(
                    f"  Processed {done}/{len(jobs)} shards | total_rows={len(all_meta):,} | "
                    f"stage1_hits={len(all_candidates):,} | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Sort deterministically for reproducibility
    all_candidates.sort(key=lambda x: (x["stage1_priority"], x["corpus"], x["shard_file"], x["row_idx"]))
    all_control.sort(key=lambda x: (x["corpus"], x["shard_file"], x["row_idx"]))

    # Save full metadata table (compact parquet for exact regressions over all 320k traces)
    meta_df = pd.DataFrame(all_meta)
    meta_df.to_parquet("results/stage1/all_traces_meta.parquet", index=False)

    # Save candidates & control sample JSONL
    with open("results/stage1/candidates.jsonl", "w", encoding="utf-8") as f:
        for c in all_candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    with open("results/stage1/control_sample.jsonl", "w", encoding="utf-8") as f:
        for c in all_control:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Compute rich summary stats
    by_corpus_stats = {}
    for corpus, grp in meta_df.groupby("corpus"):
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
    for c in all_candidates:
        for fam in c["stage1_families"]:
            fam_counts[fam] = fam_counts.get(fam, 0) + 1

    elapsed = round(time.time() - t0, 2)
    summary = {
        "total_traces_screened": int(len(meta_df)),
        "total_stage1_hits": int(len(all_candidates)),
        "stage1_reduction_ratio": round(1.0 - len(all_candidates) / max(1, len(meta_df)), 6),
        "priority_counts": {
            "P0": int((meta_df["stage1_priority"] == "P0").sum()),
            "P1": int((meta_df["stage1_priority"] == "P1").sum()),
            "P2": int((meta_df["stage1_priority"] == "P2").sum()),
        },
        "family_counts": dict(sorted(fam_counts.items(), key=lambda kv: -kv[1])),
        "control_sample_size": int(len(all_control)),
        "control_sample_stage1_hits": int(sum(1 for c in all_control if c["stage1_matched"])),
        "by_corpus": by_corpus_stats,
        "elapsed_s": elapsed,
    }

    Path("results/stage1/stage1_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== STAGE-1 SCREENING SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    workers = int(os.environ.get("STAGE1_WORKERS", "12"))
    run_stage1_full(max_workers=workers, control_per_corpus=90)
