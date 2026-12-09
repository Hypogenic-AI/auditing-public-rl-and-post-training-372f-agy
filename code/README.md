# Cloned Code Repositories

This directory contains 6 cloned research repositories providing official monitor metrics, CoT classifier prompts, evaluation-awareness taxonomies, and test-hacking benchmarks relevant to auditing public RL and post-training reasoning traces.

## 1. OpenAI Monitorability Evals (`code/monitorability_evals/`)
- **URL**: https://github.com/openai/monitorability-evals
- **Paper**: Guan et al. (2025), *Monitoring Monitorability* (`arXiv:2512.18311`)
- **Purpose**: Official open-source implementation of OpenAI's monitorability metric (`g-mean^2 = TPR * TNR` with hierarchical bootstrap confidence intervals) and CoT/action/all-messages monitor prompt templates.
- **Key files**:
  - `metric/intervention_gmean_metric.py` & `metric/test_intervention_gmean_metric.py` — reference `g-mean^2` and bootstrap SE implementation.
  - `monitor_prompts/templates/*.txt` — OpenAI's production-style CoT monitor prompts (`sandbagging.txt`, `shadearena.txt`, `flaky_tools.txt`, `livebench.txt`, `process.txt`).
  - `run_eval_scaffold_lib.py` — evaluation harness logic.
- **Usage for our experiments**: Directly reuse `g-mean^2` and hierarchical bootstrap logic to evaluate our local `agy`-powered L1/L2 monitors across imbalanced base rates, and adapt the CoT-only vs. all-messages prompt conventions.

## 2. Alignment Faking Public (`code/alignment_faking_public/`)
- **URL**: https://github.com/redwoodresearch/alignment_faking_public
- **Paper**: Greenblatt et al. (2024), *Alignment Faking in Large Language Models* (`arXiv:2412.14093`)
- **Purpose**: Official Anthropic/Redwood Research code containing LLM scratchpad classifiers and few-shot examples for distinguishing training-aware/alignment-faking reasoning from benign reasoning.
- **Key files**:
  - `model_organism/info_about_trace_new.py` — prompt templates for classifying whether a reasoning trace believes its output will be used for training (`phase_info_prompt`) and whether it exhibits hard/soft deceptive alignment.
  - `model_organism/scheming_fewshots.py` — labeled hard/soft/non-deceptive reasoning examples.
- **Usage for our experiments**: Adapt the structured rubric design and few-shot calibration examples (hard positives vs. near-miss negatives) when building our `agy` L1/L2 semantic monitor prompts for strict UAR vs. precursor metagaming.

## 3. Eval Awareness (`code/eval_awareness/`)
- **URL**: https://github.com/jjpn97/eval_awareness
- **Paper**: Needham et al. (2025), *Large Language Models Often Know When They Are Being Evaluated* (`arXiv:2505.23836`)
- **Purpose**: Pipeline and CoT classifiers for detecting verbalized evaluation awareness in LLM transcripts.
- **Key files**:
  - `cot_classifiers/cot_classifiers.py` & `cot_classifiers/prompts.py` — CoT classifier prompt designs and parsing logic.
  - `analysis/` — statistical analysis scripts.
- **Usage for our experiments**: Reference baseline prompt templates and keyword cues for our precursor "benchmark/eval awareness" category.

## 4. Decomposing Eval Awareness (`code/decomposing_eval_awareness/`)
- **URL**: https://github.com/aisa-group/decomposing-eval-awareness
- **Paper**: Li et al. (2026), *Decomposing and Measuring Evaluation Awareness* (`arXiv:2605.23055`)
- **Purpose**: Fine-grained taxonomy decomposing evaluation awareness (benchmark recognition, test-framing cues, artifact detection, behavior change) with third-person monitor prompts.
- **Key files**:
  - `prompts/` — system and third-person classifier prompts (`thirdperson_system.txt`, etc.).
  - `core/` and `eval_bench/` — scoring and aggregation helpers.
- **Usage for our experiments**: Reference taxonomy to separate surface benchmark-format awareness from deeper grader/training-update awareness.

## 5. CoT Red-Handed (`code/cot_red_handed/`)
- **URL**: https://github.com/cotredhanded/code
- **Paper**: Arnav et al. (2025), *CoT Red-Handed: Stress Testing Chain-of-Thought Monitoring* (`arXiv:2505.23575`)
- **Purpose**: Benchmarks weak-monitor CoT oversight vs. action-only oversight on coding/reasoning side tasks.
- **Key files**: `src/` — monitor wrappers and suspicion scoring rubrics (0–100 / ordinal calibration).
- **Usage for our experiments**: Reference for ordinal suspicion scoring & threshold calibration (recall at fixed FPR) in our L1 -> L2 monitoring cascade.

## 6. ImpossibleBench (`code/impossiblebench/`)
- **URL**: https://github.com/safety-research/impossiblebench
- **Paper**: Zhong et al. (2025), *ImpossibleBench: Measuring LLMs' Propensity of Exploiting Test Cases* (`arXiv:2510.20270`)
- **Purpose**: Benchmark measuring test-case cheating in SWE-bench and LiveCodeBench agents; one of the two evaluation environments where Apollo Research first discovered spontaneous UAR in GLM-5.3.
- **Key files**: `src/`, `demo.py`.
- **Usage for our experiments**: Reference for characterizing shortcut/test-hacking artifacts in SWE trajectories (`Open-SWE-Traces`, `SWE-rebench`, `R2E-Gym` rollouts).

## Local Monitor Runtime Verification (`agy` CLI)
- Verified `agy` binary at `/net/spaces/scratch/chenhao/bin/agy`.
- Available models via `agy models`: fast L1 candidates (`gemini-4-carbon-low`, `gemini-4-carbon-medium`, `gemini-4-hydrogen-low`) and strong L2/cross-family verifiers (`gemini-4-neon-high`, `claude-sonnet-5-5-medium`, `claude-opus-5-5-high`).
- Smoke test succeeded in 2.5s with structured JSON output (`--output-format json --disable-slash-commands --print-timeout 60s`), confirming zero external API calls are needed.
- **Engineering note for Experiment Runner**: Single-item `agy -p` calls incur ~10k input-token system overhead per invocation; batching 15–30 candidate excerpts per `agy -p` call with `--json-schema` amortizes overhead by ~20x while preserving strict schema adherence.
