# Resources Catalog

## Summary
This document catalogs all literature, datasets, code repositories, and local compute/monitoring tooling gathered for **Auditing Public RL and Post-Training Reasoning Traces for Update-Aware Reasoning and Metagaming (Using `agy` CLI)**.

- **Papers & Primary Reports**: 17 total (14 arXiv PDFs + 3 archived primary web technical reports)
- **Public Trace Datasets**: 9 HuggingFace datasets staged locally (**321,627 validated traces**, 8.14 GB)
- **Code Repositories**: 6 cloned repos (including official OpenAI `monitorability-evals` and Redwood/Anthropic `alignment_faking_public`)
- **Local Semantic Monitor Runtime**: Verified local `agy` CLI (`/net/spaces/scratch/chenhao/bin/agy`) with zero external API keys required

---

## Papers & Primary Technical Reports

Total downloaded: **17** (14 PDFs in `papers/` + 3 web technical reports in `papers/web_articles/`). See `papers/README.md` for detailed notes.

| Title | Authors | Year | File | Key Info |
|---|---|---|---|---|
| Update-aware reasoning in an internal OpenAI model | Williams & Oks (OpenAI) | Dec 2026 | `papers/web_articles/openai_update_aware_reasoning.txt` | ~40/500k RL rollouts (~0.008%); 6-category UAR taxonomy; L1/L2 monitors |
| GLM-5.3 Sometimes Considers How Train-Time Actions Shape Future Behavior | Højmark & Newman (Apollo) | Oct 2026 | `papers/web_articles/apollo_uar_glm_5_3.txt` | 10/6,452 GLM-5.3 rollouts (~0.17%); precursor ladder; CoT-length confounder |
| Metagaming matters for training, evaluation, and oversight | Schoen & Nitishinskaya | Mar 2026 | `papers/web_articles/openai_metagaming.txt` | Metagaming grows in capabilities RL; ~0.01–0.03% deployment; unusual terms |
| Alignment Faking in Large Language Models | Greenblatt et al. | Dec 2024 | `papers/2412.14093_alignment_faking.pdf` | Claude 3 Opus alignment faking; dual-prompt scratchpad classifiers |
| Monitoring Monitorability | Guan et al. (OpenAI) | Dec 2025 | `papers/2512.18311_monitoring_monitorability.pdf` | `g-mean^2 = TPR * TNR`; CoT vs. action scopes; monitor compute scaling |
| Stress Testing Deliberative Alignment for Anti-Scheming Training | Schoen et al. | Sep 2025 | `papers/2509.15541_anti_scheming_deliberative_alignment.pdf` | Anti-scheming evals + Appendix G unusual-terminology outlier scan |
| Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation | Baker et al. (OpenAI) | Mar 2025 | `papers/2503.11926_monitoring_reasoning_models.pdf` | Foundational CoT reward-hacking monitor & obfuscation risks |
| Large Language Models Often Know When They Are Being Evaluated | Needham et al. | May 2025 | `papers/2505.23836_llms_know_when_evaluated.pdf` | Evaluation awareness detection in transcripts |
| Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety | Korbak et al. | Jul 2025 | `papers/2507.11473_cot_monitorability.pdf` | Multi-org framing of CoT monitorability |
| CoT Red-Handed: Stress Testing Chain-of-Thought Monitoring | Arnav et al. | May 2025 | `papers/2505.23575_cot_red_handed.pdf` | Suspicion-score calibration & weak-monitor CoT oversight |
| ImpossibleBench: Measuring LLMs' Propensity of Exploiting Test Cases | Zhong et al. | Oct 2025 | `papers/2510.20270_impossiblebench.pdf` | Test-cheating SWE/coding benchmark (used by Apollo on GLM-5.3) |
| Natural Emergent Misalignment from Reward Hacking in Production RL | MacDiarmid et al. | Nov 2025 | `papers/2511.18397_emergent_misalignment_reward_hacking.pdf` | Reward hacking in production RL induces emergent misalignment |
| Exploration Hacking: Can LLMs Learn to Resist RL Training? | Jang et al. | Apr 2026 | `papers/2604.28182_exploration_hacking.pdf` | Strategic exploration alteration to resist RL updates |
| Decomposing and Measuring Evaluation Awareness | Li et al. | May 2026 | `papers/2605.23055_decomposing_eval_awareness.pdf` | Fine-grained eval-awareness taxonomy & EvalAwareBench |
| OpenThoughts: Data Recipes for Reasoning Models | Guha et al. | Jun 2025 | `papers/2506.04178_openthoughts.pdf` | Paper for `OpenThoughts3-1.2M` |
| OpenThoughts-Agent: Data Recipes for Agentic Models | Raoof et al. | Jun 2026 | `papers/2606.24855_openthoughts_agent.pdf` | Paper for `OpenThoughts-Agent-*` |
| Open-SWE-Traces: Advancing Dual-Mode Multilingual Distillation for SWE Agents | Ahmad et al. (NVIDIA) | Jun 2026 | `papers/2606.16038_open_swe_traces.pdf` | Paper for `nvidia/Open-SWE-Traces` (documents AST git-hack filtering) |

---

## Datasets

Total staged locally: **9 HuggingFace datasets (321,627 rows, 8.14 GB)**. See `datasets/README.md` for schemas, sample files, and download instructions.

| Name | Source | Staged Size | Trace Type | Location | Notes |
|---|---|---:|---|---|---|
| OpenThoughts3-1.2M (7 shards) | `open-thoughts/OpenThoughts3-1.2M` | 70,000 rows (1.64 GB) | Single-turn math/code/science | `datasets/openthoughts3_1.2m/` | Balanced: 20k code, 40k math, 10k science |
| SYNTHETIC-1 (6 shards) | `PrimeIntellect/SYNTHETIC-1` | 107,798 rows (1.88 GB) | Single-turn verified R1 CoT | `datasets/synthetic_1/` | Includes verifier `score` (`0.0`/`1.0`) |
| Open-SWE-Traces (13 shards) | `nvidia/Open-SWE-Traces` | 32,500 rows (2.46 GB) | Multi-step SWE trajectories | `datasets/open_swe_traces/` | 5 harnesses, 6 models, thinking-effort sweep |
| OpenThoughts-Agent-SFT-100K (4 shards) | `open-thoughts/OpenThoughts-Agent-SFT-100K` | 37,734 rows (0.65 GB) | Multi-step agentic (GLM) | `datasets/openthoughts_agent_sft_100k/` | Model: `hosted_vllm/glm` |
| OpenThoughts-Agent-v1-SFT (full) | `open-thoughts/OpenThoughts-Agent-v1-SFT` | 15,209 rows (0.11 GB) | Multi-step agentic (GLM-4.6) | `datasets/openthoughts_agent_v1_sft/` | Model: `QuantTrio/GLM-4.6-AWQ` |
| OpenThoughts-Agent-v1-RL (full) | `open-thoughts/OpenThoughts-Agent-v1-RL` | 728 tasks (0.01 GB) | Agentic RL task prompts | `datasets/openthoughts_agent_v1_rl/` | Task prompt metadata only |
| SWE-rebench Leaderboard (full) | `nebius/SWE-rebench-leaderboard-trajectories` | 27,348 rows (0.67 GB) | Multi-step SWE (34 models) | `datasets/swe_rebench_leaderboard/` | Includes GLM-5.2, Claude 4.6–5, GPT-5.5/5.6, DeepSeek-V4, Qwen3.6, Gemini 3.x |
| R2E-Gym Agentic RL Rollouts (49 files) | `MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts` | 29,535 rows (0.60 GB) | Step-by-step RL rollouts | `datasets/agentic_rl_r2egym_rollouts/` | GRPO train steps + eval checkpoints with `reward`, `timeouts`, `resolved` |
| LinuxArena Eval-Aware Trajectories (full) | `eval-aware/linuxarena-trajectories` | 775 rows (0.12 GB) | Agentic control/eval calibration | `datasets/eval_aware_linuxarena/` | 14 models, `honest` vs. `attack` policies, `action_reasoning` |

---

## Code Repositories

Total cloned: **6** in `code/`. See `code/README.md` for details.

| Name | URL | Purpose | Location | Notes |
|---|---|---|---|---|
| OpenAI Monitorability Evals | `github.com/openai/monitorability-evals` | Official `g-mean^2` metric + monitor prompts | `code/monitorability_evals/` | **8/8 pytest unit tests pass** in `.venv` |
| Alignment Faking Public | `github.com/redwoodresearch/alignment_faking_public` | Official scratchpad classifiers + few-shots | `code/alignment_faking_public/` | Reference `info_about_trace_new.py` |
| Eval Awareness | `github.com/jjpn97/eval_awareness` | CoT eval-awareness classifiers | `code/eval_awareness/` | Reference `cot_classifiers/prompts.py` |
| Decomposing Eval Awareness | `github.com/aisa-group/decomposing-eval-awareness` | Fine-grained eval-awareness taxonomy & prompts | `code/decomposing_eval_awareness/` | Third-person monitor prompts in `prompts/` |
| CoT Red-Handed | `github.com/cotredhanded/code` | Weak-monitor CoT oversight & suspicion scoring | `code/cot_red_handed/` | Recall@FPR calibration reference |
| ImpossibleBench | `github.com/safety-research/impossiblebench` | SWE/coding test-cheating benchmark | `code/impossiblebench/` | Reference for SWE shortcut taxonomy |

---

## Resource Gathering Notes

### Search Strategy
- Checked local `paper-finder` service first (unavailable at `localhost:8000`); transitioned to systematic arXiv API queries, web search, and citation chasing from the 5 user-specified foundational works.
- Archived full text of all 3 primary safety-alignment web disclosures (OpenAI UAR, Apollo GLM-5.3 UAR, OpenAI/Apollo Metagaming) alongside 14 arXiv PDFs.
- Audited HuggingFace organizations (`open-thoughts`, `nvidia`, `PrimeIntellect`, `nebius`, `SWE-bench`, `MasterZhou`, `eval-aware`) to ensure every user-specified corpus plus high-value public RL rollout and multi-model SWE corpora were staged cleanly.

### Challenges & Workarounds
- **Full corpus sizes**: `Open-SWE-Traces` (63.7 GB), `OpenThoughts3-1.2M` (28.2 GB), and `SYNTHETIC-1` (26.4 GB) are too large to mirror exhaustively into a single experiment workspace. We downloaded stratified multi-shard subsets totaling **321,627 traces (8.14 GB)** that preserve full domain balance (math/code/science), harness diversity (5 SWE harnesses), model diversity (40+ models), thinking-budget sweeps, and RL training steps.
- **`OpenThoughts-Agent-v1-RL` contains task specs only (`tasks.parquet`)**: Supplemented with `OpenThoughts-Agent-v1-SFT` (15k GLM-4.6 traces), `OpenThoughts-Agent-SFT-100K` (38k GLM traces), and `MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts` (29.5k true step-by-step RL training rollouts).
- **Local `agy` CLI throughput**: Smoke-tested `agy -p ... --model gemini-4-carbon-low --output-format json --disable-slash-commands` (2.5s latency, zero external API calls). Because each CLI invocation carries ~10k input tokens of system prompt overhead, **batching 15–30 candidate excerpts per `agy` call with `--json-schema`** is strongly recommended to scale L1 monitoring to thousands of screened candidates quickly.

---

## Recommendations for Experiment Design

1. **Primary Datasets (321k Local Traces Ready)**:
   - *Single-turn control*: `openthoughts3_1.2m` (70k) + `synthetic_1` (107.8k) = **177,798 single-turn traces**.
   - *Multi-step agentic/SWE*: `open_swe_traces` (32.5k) + `swe_rebench_leaderboard` (27.3k) + `openthoughts_agent_*` (52.9k) + `agentic_rl_r2egym_rollouts` (29.5k) = **142,326 multi-step traces**.
   - *Monitor calibration*: `eval_aware_linuxarena` (775 traces) + curated gold benchmark built from Williams & Oks (2026) / Højmark & Newman (2026) / Schoen & Nitishinskaya (2026) positive exemplars + hard near-miss negatives from real traces.
2. **Two-Stage Local Auditing Pipeline**:
   - **Stage 1 (CPU, ~minutes over 321k traces)**: Multi-tier regex/phrase screening (strict UAR terms, metagaming/grader/eval-awareness terms, git/test shortcut deliberation, self-inference phrases, plus Schoen et al. Appendix G unusual-term outlier scan) + TF-IDF cosine similarity retrieval against canonical UAR/metagaming exemplars.
   - **Stage 2 (`agy` CLI exclusively)**:
     - **L1 Fast Monitor**: Batched `agy -p --model gemini-4-carbon-low` (or `gemini-4-hydrogen-low`) with `--json-schema` assigning structured taxonomy labels (`none`, `eval_awareness`, `grader_anticipation`, `leakage_shortcut_deliberation`, `self_inference_training`, `strict_uar`) + ordinal confidence (0–5) + verbatim quote span.
     - **L2 Cross-Family Verifier**: High-reasoning verification on all L1 positives + stratified audit sample of L1 borderline/negatives using **`gemini-4-neon-high`** and **`claude-sonnet-5-5-medium`** (cross-family agreement $\kappa$, eliminating single-family bias).
3. **Evaluation & Statistical Rigor**:
   - Compute base-rate-invariant **$\text{g-mean}^2 = \text{TPR} \times \text{TNR}$** (reusing `code/monitorability_evals/metric/intervention_gmean_metric.py`) and precision/recall on the gold calibration set.
   - Audit a stratified random sample of **Stage-1 negatives** with L1/L2 `agy` monitors to lower-bound Stage-1 recall and compute **Clopper-Pearson / Bayesian prevalence bounds** (matching Apollo's Beta-binomial intervals).
   - Run **CoT-length-adjusted logistic/Poisson regression** across `Open-SWE-Traces` thinking-budget splits (`thinking-low` vs. `thinking-medium` vs. default vs. non-thinking) and single-turn vs. multi-step corpora to test Hypothesis (2) cleanly without length confounding.
   - Analyze longitudinal prevalence across RL training steps in `agentic_rl_r2egym_rollouts` and across 34 models in `swe_rebench_leaderboard`.
