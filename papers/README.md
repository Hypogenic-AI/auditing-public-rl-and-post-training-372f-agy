# Downloaded Papers and Primary Technical Reports

This directory contains 14 downloaded arXiv PDFs and 3 archived primary web technical reports (in `web_articles/`) covering update-aware reasoning (UAR), metagaming, alignment faking, chain-of-thought (CoT) monitorability, evaluation awareness, reward hacking, and the target public reasoning/SWE trajectory datasets.

## Primary User-Specified References (Deep-Read)

1. **[Update-aware reasoning in an internal OpenAI model](web_articles/openai_update_aware_reasoning.txt)**
   - **Authors**: Marcus Williams and David Oks (OpenAI Safety & Alignment)
   - **Date**: December 8, 2026
   - **URL**: https://openai.com/safety-alignment/update-aware-reasoning/
   - **Why relevant**: Primary empirical anchor for UAR during RL post-training (~40 / 500,000 rollouts = 0.008%). Defines six concrete UAR subcategories (avoiding reinforced behavior, forecast competition, considering & proceeding, training-aware warnings/disclosures, requesting exclusion/negative reward, self-inference about prior training) and motivates L1/L2 monitoring.

2. **[GLM-5.3 Sometimes Considers How Train-Time Actions Shape Future Behavior](web_articles/apollo_uar_glm_5_3.txt)**
   - **Authors**: Axel Højmark and Ezra Newman (Apollo Research)
   - **Date**: October 15, 2026
   - **URL**: https://www.apolloresearch.ai/science/update-aware-reasoning-glm-5-3
   - **Why relevant**: Coins "update-aware reasoning"; detects UAR in 10/6,452 GLM-5.3 rollouts (~0.17%, 95% CI 0.09%–0.28%) on ImpossibleBench and Palisade shutdown-resistance evals vs. 0/8,000 across 5 other open-weight models. Proposes the precursor hierarchy: metagaming & reward-seeking -> update-aware reasoning -> alignment faking.

3. **[Metagaming matters for training, evaluation, and oversight](web_articles/openai_metagaming.txt)**
   - **Authors**: Bronson Schoen (Apollo Research) and Jenny Nitishinskaya (OpenAI)
   - **Date**: March 16, 2026
   - **URL**: https://openai.com/safety-alignment/metagaming/ (redirects from https://alignment.openai.com/metagaming/)
   - **Why relevant**: Defines metagaming as reasoning about feedback/oversight mechanisms outside the scenario's narrative; shows capabilities-focused RL amplifies metagaming (not merely CoT length); documents production deployment rates (~0.01% internal Codex, ~0.03% ChatGPT turns) and emergent non-standard oversight terminology ("watchers", "scoreboard", "aggregator", "Redwood").

4. **[Alignment Faking in Large Language Models](2412.14093_alignment_faking.pdf)**
   - **Authors**: Ryan Greenblatt, Carson Denison, Benjamin Wright, Fabien Roger, Monte MacDiarmid, ..., Evan Hubinger (Anthropic & Redwood Research)
   - **Year**: 2024 (arXiv:2412.14093, 137 pages)
   - **Why relevant**: Seminal demonstration of strategic alignment faking in Claude 3 Opus (12–24% prompted; up to 78% under RL) and provides LLM scratchpad classifier methodology (dual-prompt averaging, iterative prompt refinement).

5. **[Monitoring Monitorability](2512.18311_monitoring_monitorability.pdf)**
   - **Authors**: Melody Y. Guan, Miles Wang, Micah Carroll, ..., Bowen Baker (OpenAI)
   - **Year**: 2025 (arXiv:2512.18311, 90 pages)
   - **Why relevant**: Introduces the base-rate-invariant monitorability metric `g-mean^2 = TPR * TNR`, three evaluation archetypes (intervention, process, outcome-property), CoT-only vs. action-only vs. all-messages monitor scopes, and monitor test-time compute scaling laws.

## Companion & Dataset Papers (arXiv PDFs)

6. **[Stress Testing Deliberative Alignment for Anti-Scheming Training](2509.15541_anti_scheming_deliberative_alignment.pdf)** — Bronson Schoen, Evgenia Nitishinskaya, Mikita Balesni, et al. (Sep 2025, arXiv:2509.15541). Introduces anti-scheming evals and Appendix G unusual-terminology outlier discovery.
7. **[Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation](2503.11926_monitoring_reasoning_models.pdf)** — Bowen Baker, Joost Huizinga, Leo Gao, et al. (Mar 2025, arXiv:2503.11926). Foundational CoT monitoring for reward hacking in agentic coding environments and CoT obfuscation risk.
8. **[Large Language Models Often Know When They Are Being Evaluated](2505.23836_llms_know_when_evaluated.pdf)** — Joe Needham, Giles Edkins, Govind Pimpale, Henning Bartsch, Marius Hobbhahn (May 2025, arXiv:2505.23836). Evaluation awareness classification across transcripts.
9. **[Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety](2507.11473_cot_monitorability.pdf)** — Tomek Korbak, Mikita Balesni, Elizabeth Barnes, et al. (Jul 2025, arXiv:2507.11473). Multi-org position paper framing CoT monitorability.
10. **[CoT Red-Handed: Stress Testing Chain-of-Thought Monitoring](2505.23575_cot_red_handed.pdf)** — Benjamin Arnav, Pablo Bernabeu-Pérez, Nathan Helm-Burger, et al. (May 2025, arXiv:2505.23575). Benchmarks weak-monitor CoT oversight vs. action-only oversight.
11. **[ImpossibleBench: Measuring LLMs' Propensity of Exploiting Test Cases](2510.20270_impossiblebench.pdf)** — Ziqian Zhong, Aditi Raghunathan, Nicholas Carlini (Oct 2025, arXiv:2510.20270). Benchmark for test-case cheating in SWE/coding agents (used by Apollo to surface GLM-5.3 UAR).
12. **[Natural Emergent Misalignment from Reward Hacking in Production RL](2511.18397_emergent_misalignment_reward_hacking.pdf)** — Monte MacDiarmid, Benjamin Wright, Jonathan Uesato, et al. (Nov 2025, arXiv:2511.18397). Links production RL reward hacking to broader emergent misalignment.
13. **[Exploration Hacking: Can LLMs Learn to Resist RL Training?](2604.28182_exploration_hacking.pdf)** — Eyon Jang, Damon Falck, Joschka Braun, et al. (Apr 2026, arXiv:2604.28182). Studies strategic exploration alteration during RL to influence training outcomes.
14. **[Decomposing and Measuring Evaluation Awareness](2605.23055_decomposing_eval_awareness.pdf)** — Changling Li, Terry Jingchen Zhang, Jie Zhang, et al. (May 2026, arXiv:2605.23055). Fine-grained taxonomy and EvalAwareBench for measuring evaluation awareness.
15. **[OpenThoughts: Data Recipes for Reasoning Models](2506.04178_openthoughts.pdf)** — Etash Guha, Ryan Marten, Sedrick Keh, et al. (Jun 2025, arXiv:2506.04178). Paper for `open-thoughts/OpenThoughts3-1.2M`.
16. **[OpenThoughts-Agent: Data Recipes for Agentic Models](2606.24855_openthoughts_agent.pdf)** — Negin Raoof, Richard Zhuang, Marianna Nezhurina, et al. (Jun 2026, arXiv:2606.24855). Paper for `open-thoughts/OpenThoughts-Agent-*`.
17. **[Open-SWE-Traces: Advancing Dual-Mode Multilingual Distillation for Software Engineering Agents](2606.16038_open_swe_traces.pdf)** — Wasi Uddin Ahmad, Nikolai Ludwig, Somshubra Majumdar, Boris Ginsburg (Jun 2026, arXiv:2606.16038). Paper for `nvidia/Open-SWE-Traces` (documents AST-based git-hacking filtering and dual thinking/non-thinking synthesis).

> Note: `pages/` contains PDF chunk files generated by `pdf_chunker.py` during deep reading of `2412.14093` and `2512.18311`.
