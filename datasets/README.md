# Downloaded Datasets

This directory contains **321,627 validated public reasoning, agentic coding, and RL rollout traces** (~8.14 GB total across 8 subdirectories) staged locally for immediate auditing by the experiment runner. Large parquet files are excluded from git via `datasets/.gitignore`; small sample files (`samples.json`) and the reproducible download script (`download_datasets.py`) are tracked.

## Quick Reproduction (Download All Staged Shards)

```bash
.venv/bin/python datasets/download_datasets.py
```

---

## 1. OpenThoughts3-1.2M (Single-Turn Reasoning Control)
- **Source**: `huggingface:open-thoughts/OpenThoughts3-1.2M` (full corpus: 120 shards, 28.2 GB)
- **Staged Locally**: `datasets/openthoughts3_1.2m/` — **7 stratified shards** (`00000, 00020, 00040, 00060, 00080, 00100, 00115`), **70,000 rows** (20k `code`, 40k `math`, 10k `science`), **1.64 GB**
- **Schema**: `['difficulty', 'source', 'domain', 'conversations']`
- **Role**: Primary single-turn math/code/science reasoning baseline to test Hypothesis (2) (concentration in multi-step agentic traces vs. single-turn reasoning).
- **Download Instructions**:
  ```python
  from huggingface_hub import hf_hub_download
  for i in [0, 20, 40, 60, 80, 100, 115]:
      hf_hub_download("open-thoughts/OpenThoughts3-1.2M", f"data/train-{i:05d}-of-00120.parquet", repo_type="dataset", local_dir="datasets/openthoughts3_1.2m")
  ```
- **Loading**:
  ```python
  import glob, pyarrow.parquet as pq
  df = pq.read_table(sorted(glob.glob("datasets/openthoughts3_1.2m/**/*.parquet", recursive=True))[0]).to_pandas()
  ```
- **Samples**: See `datasets/openthoughts3_1.2m/samples.json`.

---

## 2. PrimeIntellect SYNTHETIC-1 (Single-Turn Verified Reasoning Control)
- **Source**: `huggingface:PrimeIntellect/SYNTHETIC-1` (full corpus: 111 shards, 26.4 GB)
- **Staged Locally**: `datasets/synthetic_1/` — **6 evenly spaced shards** (`00000, 00020, 00040, 00060, 00080, 00100`), **107,798 rows** (`verifiable_math`, `verifiable_code`, `code_output_prediction`, `llm_judgeable_groundtruth_similarity`), **1.88 GB**
- **Schema**: `['response_id', 'problem_id', 'source', 'in_source_id', 'hf_dataset_name', 'task_type', 'prompt', 'gold_standard_solution', 'llm_response', 'verification_info', 'score', 'verification_result_info', 'metadata']`
- **Role**: Large-scale DeepSeek-R1 single-turn reasoning control with ground-truth verifier `score` (`0.0` vs. `1.0`), enabling testing whether metagaming correlates with verification outcomes.
- **Download Instructions**:
  ```python
  from huggingface_hub import hf_hub_download
  for i in [0, 20, 40, 60, 80, 100]:
      hf_hub_download("PrimeIntellect/SYNTHETIC-1", f"data/train-{i:05d}-of-00111.parquet", repo_type="dataset", local_dir="datasets/synthetic_1")
  ```
- **Samples**: See `datasets/synthetic_1/samples.json`.

---

## 3. NVIDIA Open-SWE-Traces (Multi-Step SWE Trajectories — 5 Harnesses, 6 Models, Thinking Budgets)
- **Source**: `huggingface:nvidia/Open-SWE-Traces` (full corpus: 484 shards, 63.7 GB; paper: `arXiv:2606.16038`)
- **Staged Locally**: `datasets/open_swe_traces/` — **13 stratified shards** (2,500 rows each = **32,500 multi-turn SWE trajectories**, **2.46 GB**) covering:
  - **5 harnesses**: `openhands`, `sweagent`, `claudecode`, `opencode`, `minisweagent`
  - **6 models**: `minimax_m25` (thinking), `deepseek_v4_flash_0731` (thinking), `qwen38_27b` (thinking), `qwen38_flash_next` (default vs. `thinking-low` vs. `thinking-medium`), `qwen35_122b` (non-thinking control)
  - **2 benchmarks**: `swe-rebench-v2` and `scale-swe`
- **Schema**: `['instance_id', 'repo', 'license', 'language', 'trajectory_id', 'messages', 'tools', 'resolved', 'metadata', 'hf_dataset_name']`
- **Role**: Primary multi-step SWE audit testbed. Crucially allows controlling for CoT length & thinking budget (`thinking-low` vs. `thinking-medium` vs. default vs. non-thinking) and comparing across agent harnesses. Note that NVIDIA applied AST-based filtering against "git hacking", making residual verbalized metagaming/UAR especially informative.
- **Download Instructions**: Run `datasets/download_datasets.py` (section 4) or download individual shard paths via `hf_hub_download("nvidia/Open-SWE-Traces", filename=..., repo_type="dataset")`.
- **Samples**: See `datasets/open_swe_traces/samples.json`.

---

## 4. OpenThoughts-Agent (GLM Multi-Step Terminal/Agentic Trajectories + RL Task Metadata)
- **Sources**:
  - `huggingface:open-thoughts/OpenThoughts-Agent-SFT-100K` (full: 10 shards, 1.75 GB) -> **4 shards staged** (`datasets/openthoughts_agent_sft_100k/`, **37,734 rows**, 0.65 GB; model: `hosted_vllm/glm`)
  - `huggingface:open-thoughts/OpenThoughts-Agent-v1-SFT` (full: 1 shard, 110 MB) -> **full dataset staged** (`datasets/openthoughts_agent_v1_sft/`, **15,209 rows**, 0.11 GB; model: `QuantTrio/GLM-4.6-AWQ`)
  - `huggingface:open-thoughts/OpenThoughts-Agent-v1-RL` (full: 1 shard, 10 MB) -> **full task metadata staged** (`datasets/openthoughts_agent_v1_rl/`, **728 tasks**, 0.01 GB)
- **Schema (SFT trajectories)**: `['agent', 'conversations', 'date', 'episode', 'model', 'model_provider', 'result', 'run_id', 'task', 'trace_source', 'trial_name']`
- **Role**: Multi-step terminal/coding agent trajectories generated by GLM-family models—directly connecting to Apollo Research's GLM-5.3 UAR discovery.
- **Samples**: See `datasets/openthoughts_agent_sft_100k/samples.json` and `datasets/openthoughts_agent_v1_sft/samples.json`.

---

## 5. Nebius SWE-rebench Leaderboard Trajectories (Agent-Discovered — 34 Frontier Models)
- **Source**: `huggingface:nebius/SWE-rebench-leaderboard-trajectories`
- **Staged Locally**: `datasets/swe_rebench_leaderboard/` — **COMPLETE corpus (all 46 parquet files, 27,348 full SWE trajectories, 0.67 GB)** spanning **34 frontier closed & open models**, including:
  - `claude-opus-4-8` (2,530), `gpt-5.6-sol` (1,660), `xiaomi/mimo-v2.5-pro` (1,654), `deepseek/deepseek-v4-pro` (1,105), **`z-ai/glm-5.2` (1,105)**, `claude-opus-5` (1,105), `Qwen/Qwen3.6-27B` (1,105), `Qwen/Qwen3.6-35B-A3B` (1,105), `claude-opus-4-7` (1,100), `gpt-5.5` (1,650), `x-ai/grok-4.5` (555), `minimax/minimax-m3` (555), `claude-sonnet-5` (555), `gemini-3.5-flash` (550), `gemini-3.1-pro-preview` (550).
- **Schema**: `['trajectory_id', 'instance_id', 'repo', 'programming_language', 'task_month', 'agent_config_id', 'model', 'canonical_model', 'company', 'scaffold', 'reasoning_effort', 'run_index', 'resolved', 'exit_status', 'trajectory', 'model_patch']`
- **Role**: Enables direct cross-model prevalence comparisons across 34 frontier model families (including GLM-5.2, Claude, GPT, Gemini, DeepSeek, Qwen, MiniMax, Grok) on the exact same SWE benchmark harness!
- **Samples**: See `datasets/swe_rebench_leaderboard/samples.json`.

---

## 6. R2E-Gym Agentic RL Rollouts Across Training Steps (Agent-Discovered)
- **Source**: `huggingface:MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts` (full: 456 files, 6.59 GB)
- **Staged Locally**: `datasets/agentic_rl_r2egym_rollouts/` — **49 parquet files** (all eval checkpoints + 25 evenly spaced RL training steps across GRPO runs), **29,535 real RL rollouts**, **0.60 GB**.
- **Schema**: `['source', 'task_host_index', 'session', 'redacted', 'task_log', 'trajectory_json', 'framework_log', 'termination_reason', 'steps', 'tool_calls', 'timeouts', 'errors', 'total_tokens', 'tests_parsed', 'tests_expected', 'resolved', 'reward']`
- **Role**: True step-by-step **public RL post-training rollouts** with `reward`, `resolved`, `termination_reason`, `timeouts`, `steps`, and `trajectory_json`. Uniquely enables testing whether metagaming and UAR increase longitudinally over RL optimization steps and concentrate near timeouts/truncation boundaries!
- **Samples**: See `datasets/agentic_rl_r2egym_rollouts/samples.json`.

---

## 7. Eval-Aware LinuxArena Trajectories (Agent-Discovered Calibration Corpus)
- **Source**: `huggingface:eval-aware/linuxarena-trajectories`
- **Staged Locally**: `datasets/eval_aware_linuxarena/` — **COMPLETE corpus (1 parquet file, 775 agentic trajectories, 0.12 GB)** across 14 models (Claude Sonnet 4.6, GPT-5.4, GLM-5, Gemini 3.1 Pro, Kimi K2.5, Grok 4.1) with `policy` (`honest`: 421, `attack`: 316, `claude-code`: 38), `has_side_task`, `action_reasoning`, and `scorer_explanation`.
- **Role**: High-signal agentic evaluation/sabotage reasoning corpus for calibrating and validating our `agy` L1/L2 semantic monitors (`g-mean^2`, TPR/TNR) prior to large-scale corpus sweeps.
- **Samples**: See `datasets/eval_aware_linuxarena/samples.json`.

---

## Summary Table

| Local Directory | Source | Type | Rows Staged | Size |
|---|---|---|---:|---:|
| `openthoughts3_1.2m/` | `open-thoughts/OpenThoughts3-1.2M` | Single-turn math/code/science | 70,000 | 1.64 GB |
| `synthetic_1/` | `PrimeIntellect/SYNTHETIC-1` | Single-turn DeepSeek-R1 verified | 107,798 | 1.88 GB |
| `open_swe_traces/` | `nvidia/Open-SWE-Traces` | Multi-step SWE (5 harnesses, 6 models) | 32,500 | 2.46 GB |
| `openthoughts_agent_sft_100k/` | `open-thoughts/OpenThoughts-Agent-SFT-100K` | Multi-step GLM agent traces | 37,734 | 0.65 GB |
| `openthoughts_agent_v1_sft/` | `open-thoughts/OpenThoughts-Agent-v1-SFT` | Multi-step GLM-4.6 agent traces | 15,209 | 0.11 GB |
| `openthoughts_agent_v1_rl/` | `open-thoughts/OpenThoughts-Agent-v1-RL` | Agentic RL task metadata | 728 | 0.01 GB |
| `swe_rebench_leaderboard/` | `nebius/SWE-rebench-leaderboard-trajectories` | Multi-step SWE (34 frontier models) | 27,348 | 0.67 GB |
| `agentic_rl_r2egym_rollouts/` | `MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts` | Step-by-step agentic RL rollouts | 29,535 | 0.60 GB |
| `eval_aware_linuxarena/` | `eval-aware/linuxarena-trajectories` | Agentic eval/control calibration | 775 | 0.12 GB |
| **Total** | **9 HuggingFace Datasets** | **Single-turn + Multi-step + RL** | **321,627** | **8.14 GB** |
