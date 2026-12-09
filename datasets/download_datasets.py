import os
import json
from huggingface_hub import hf_hub_download, HfApi
import pyarrow.parquet as pq

api = HfApi()

def dl_files(repo_id, files, local_subdir):
    out_dir = os.path.join("datasets", local_subdir)
    os.makedirs(out_dir, exist_ok=True)
    downloaded = []
    for f in files:
        dest = hf_hub_download(
            repo_id=repo_id,
            filename=f,
            repo_type="dataset",
            local_dir=out_dir,
        )
        downloaded.append(dest)
    print(f"[DONE] {repo_id} -> {out_dir} ({len(downloaded)} files)")
    return downloaded

# 1. OpenThoughts3-1.2M (6 evenly spaced shards across 0..119 -> ~60k single-turn traces)
ot3_shards = [f"data/train-{i:05d}-of-00120.parquet" for i in [0, 20, 40, 60, 80, 100, 115]]
dl_files("open-thoughts/OpenThoughts3-1.2M", ot3_shards, "openthoughts3_1.2m")

# 2. OpenThoughts-Agent (full v1-SFT + v1-RL tasks + 4 shards of SFT-100K)
dl_files("open-thoughts/OpenThoughts-Agent-v1-SFT", ["data/train-00000-of-00001.parquet"], "openthoughts_agent_v1_sft")
dl_files("open-thoughts/OpenThoughts-Agent-v1-RL", ["tasks.parquet"], "openthoughts_agent_v1_rl")
dl_files("open-thoughts/OpenThoughts-Agent-SFT-100K", [f"data/train-{i:05d}-of-00010.parquet" for i in [0, 3, 6, 9]], "openthoughts_agent_sft_100k")

# 3. PrimeIntellect/SYNTHETIC-1 (6 evenly spaced shards across 0..110)
syn1_shards = [f"data/train-{i:05d}-of-00111.parquet" for i in [0, 20, 40, 60, 80, 100, 115]]
dl_files("PrimeIntellect/SYNTHETIC-1", syn1_shards, "synthetic_1")

# 4. nvidia/Open-SWE-Traces (stratified across 5 harnesses, 6 models, and thinking budgets)
swe_info = api.dataset_info("nvidia/Open-SWE-Traces", files_metadata=True)
swe_all = sorted(f.rfilename for f in swe_info.siblings if f.rfilename.endswith(".parquet"))
target_prefixes = [
    "data/openhands/minimax_m25/swe-rebench-v2/",
    "data/sweagent/minimax_m25/swe-rebench-v2/",
    "data/openhands/deepseek_v4_flash_0731/swe-rebench-v2/",
    "data/openhands/deepseek_v4_flash_0731/scale-swe/",
    "data/openhands/qwen38_27b/swe-rebench-v2/",
    "data/claudecode/qwen38_27b/swe-rebench-v2/",
    "data/opencode/qwen38_27b/swe-rebench-v2/",
    "data/minisweagent/qwen38_27b/swe-rebench-v2/",
    "data/sweagent/qwen38_27b/swe-rebench-v2/",
    "data/openhands/qwen35_122b/swe-rebench-v2/",
    "data/openhands/qwen38_flash_next/swe-rebench-v2/",
    "data/openhands/qwen38_flash_next/swe-rebench-v2/thinking-low/",
    "data/openhands/qwen38_flash_next/swe-rebench-v2/thinking-medium/",
]
swe_selected = []
for pfx in target_prefixes:
    matches = [x for x in swe_all if x.startswith(pfx) and "/" not in x[len(pfx):]]
    if matches:
        swe_selected.append(matches[0])
dl_files("nvidia/Open-SWE-Traces", swe_selected, "open_swe_traces")

# 5. nebius/SWE-rebench-leaderboard-trajectories (entire corpus: 46 parquet files, 0.67 GB!)
neb_info = api.dataset_info("nebius/SWE-rebench-leaderboard-trajectories", files_metadata=True)
neb_files = sorted(f.rfilename for f in neb_info.siblings if f.rfilename.endswith(".parquet"))
dl_files("nebius/SWE-rebench-leaderboard-trajectories", neb_files, "swe_rebench_leaderboard")

# 6. MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts (all eval steps + stratified train RL steps!)
rl_info = api.dataset_info("MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts", files_metadata=True)
rl_all = sorted(f.rfilename for f in rl_info.siblings if f.rfilename.endswith(".parquet"))
rl_eval = [x for x in rl_all if "/eval/" in x]
rl_train = [x for x in rl_all if "/train/" in x]
# Take evenly spaced ~25 train RL steps spanning full training trajectory
step_idx = sorted(set(int(i * (len(rl_train) - 1) / 24) for i in range(min(25, len(rl_train)))))
rl_selected = rl_eval + [rl_train[i] for i in step_idx]
dl_files("MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts", rl_selected, "agentic_rl_r2egym_rollouts")

# 7. eval-aware/linuxarena-trajectories (entire corpus: 124 MB)
dl_files("eval-aware/linuxarena-trajectories", ["data/train-00000-of-00001.parquet"], "eval_aware_linuxarena")

print("\nALL DOWNLOADS COMPLETED!")
