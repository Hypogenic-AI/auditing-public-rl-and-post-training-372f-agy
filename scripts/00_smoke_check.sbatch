#!/bin/bash
#SBATCH --job-name=uar_smoke
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail

echo "=== Host & Environment ==="
hostname
date -u
pwd
ls -ld "$HOME" "$HOME/.gemini" 2>&1 || true
which agy || export PATH="/net/spaces/scratch/chenhao/bin:$PATH"
which agy
agy --version

echo "=== Testing agy -p on compute node ==="
agy -p 'Reply ONLY with JSON: {"ok": true, "msg": "hello"}' \
  --model gemini-4-carbon-low \
  --output-format json \
  --disable-slash-commands \
  --print-timeout 60s

echo "=== Inspecting exact dataset schemas and row counts ==="
.venv/bin/python - <<'PY'
import glob, json, os
import pyarrow.parquet as pq

datasets = {
    "openthoughts3_1.2m": "datasets/openthoughts3_1.2m/**/*.parquet",
    "synthetic_1": "datasets/synthetic_1/**/*.parquet",
    "open_swe_traces": "datasets/open_swe_traces/**/*.parquet",
    "openthoughts_agent_sft_100k": "datasets/openthoughts_agent_sft_100k/**/*.parquet",
    "openthoughts_agent_v1_sft": "datasets/openthoughts_agent_v1_sft/**/*.parquet",
    "swe_rebench_leaderboard": "datasets/swe_rebench_leaderboard/**/*.parquet",
    "agentic_rl_r2egym_rollouts": "datasets/agentic_rl_r2egym_rollouts/**/*.parquet",
    "eval_aware_linuxarena": "datasets/eval_aware_linuxarena/**/*.parquet",
}

summary = {}
for name, pat in datasets.items():
    files = sorted(glob.glob(pat, recursive=True))
    total_rows = 0
    for f in files:
        total_rows += pq.ParquetFile(f).metadata.num_rows
    # Read 2 rows from first file to inspect actual Python types
    pf = pq.ParquetFile(files[0])
    batch = next(pf.iter_batches(batch_size=2)).to_pylist()
    sample_info = {}
    row0 = batch[0]
    for k, v in row0.items():
        t = type(v).__name__
        extra = ""
        if isinstance(v, list) and len(v) > 0:
            extra = f"len={len(v)}, elem0_type={type(v[0]).__name__}"
            if isinstance(v[0], dict):
                extra += f", keys={list(v[0].keys())}"
        elif isinstance(v, dict):
            extra = f"keys={list(v.keys())[:10]}"
        elif isinstance(v, str):
            extra = f"len={len(v)}, head={repr(v[:120])}"
        sample_info[k] = f"{t} ({extra})"
    # Deeper peek for special nested fields
    deep = {}
    if name == "open_swe_traces" and isinstance(row0.get("messages"), list):
        roles = set()
        msg_keys = set()
        for m in row0["messages"][:20]:
            if isinstance(m, dict):
                roles.add(m.get("role"))
                msg_keys.update(m.keys())
        deep["msg_roles"] = sorted(str(r) for r in roles)
        deep["msg_keys"] = sorted(str(k) for k in msg_keys)
    if name == "swe_rebench_leaderboard" and isinstance(row0.get("trajectory"), str):
        try:
            tj = json.loads(row0["trajectory"])
            deep["traj_keys"] = list(tj.keys())
            evs = tj.get("events", [])
            deep["n_events"] = len(evs)
            ev_types = {}
            for e in evs[:50]:
                if isinstance(e, dict):
                    et = e.get("type") or e.get("kind") or str(list(e.keys())[:4])
                    ev_types[et] = ev_types.get(et, 0) + 1
            deep["ev_types_sample"] = ev_types
            if evs:
                deep["ev0_keys"] = list(evs[0].keys()) if isinstance(evs[0], dict) else str(type(evs[0]))
                if len(evs) > 2:
                    deep["ev2_sample"] = str(evs[2])[:300]
        except Exception as e:
            deep["traj_err"] = str(e)
    if name == "agentic_rl_r2egym_rollouts":
        tl = row0.get("task_log", "") or ""
        deep["task_log_len"] = len(tl)
        deep["has_think_tag"] = ("<think>" in tl)
        deep["task_log_mid"] = repr(tl[len(tl)//3 : len(tl)//3 + 350])
        deep["traj_json_len"] = len(row0.get("trajectory_json", "") or "")
    if name in ("openthoughts_agent_sft_100k", "openthoughts_agent_v1_sft"):
        convs = row0.get("conversations", [])
        if isinstance(convs, list) and len(convs) > 1:
            deep["conv_len"] = len(convs)
            deep["conv1_keys"] = list(convs[1].keys()) if isinstance(convs[1], dict) else str(type(convs[1]))
            deep["conv1_sample"] = repr(str(convs[1])[:300])
    if name == "openthoughts3_1.2m":
        convs = row0.get("conversations", [])
        if isinstance(convs, list) and len(convs) > 1:
            deep["conv1_val_head"] = repr(str(convs[1].get("value", ""))[:200])

    summary[name] = {
        "n_files": len(files),
        "total_rows": total_rows,
        "columns": sample_info,
        "deep": deep,
    }
    print(f"\n--- {name}: {total_rows} rows across {len(files)} files ---")
    for k, v in sample_info.items():
        print(f"  {k}: {v}")
    if deep:
        print(f"  DEEP: {json.dumps(deep, indent=2)}")

os.makedirs("results", exist_ok=True)
with open("results/schema_inspection.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\nSaved results/schema_inspection.json")
PY
