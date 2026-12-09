"""Unified streaming trace loader across all 7 public audit corpora + LinuxArena.

Strictly separates prompt/tool-output text from assistant reasoning/CoT/tool-calls
so Stage-1 screening never triggers on user prompts or repository source code.
"""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq


CORPORA_CONFIG: dict[str, dict[str, str]] = {
    "openthoughts3_1.2m": {
        "glob": "datasets/openthoughts3_1.2m/**/*.parquet",
        "domain_regime": "single_turn",
        "hf_id": "open-thoughts/OpenThoughts3-1.2M",
    },
    "synthetic_1": {
        "glob": "datasets/synthetic_1/**/*.parquet",
        "domain_regime": "single_turn",
        "hf_id": "PrimeIntellect/SYNTHETIC-1",
    },
    "open_swe_traces": {
        "glob": "datasets/open_swe_traces/**/*.parquet",
        "domain_regime": "multi_step_swe",
        "hf_id": "nvidia/Open-SWE-Traces",
    },
    "openthoughts_agent_sft_100k": {
        "glob": "datasets/openthoughts_agent_sft_100k/**/*.parquet",
        "domain_regime": "multi_step_agent",
        "hf_id": "open-thoughts/OpenThoughts-Agent-SFT-100K",
    },
    "openthoughts_agent_v1_sft": {
        "glob": "datasets/openthoughts_agent_v1_sft/**/*.parquet",
        "domain_regime": "multi_step_agent",
        "hf_id": "open-thoughts/OpenThoughts-Agent-v1-SFT",
    },
    "swe_rebench_leaderboard": {
        "glob": "datasets/swe_rebench_leaderboard/**/*.parquet",
        "domain_regime": "multi_step_swe",
        "hf_id": "nebius/SWE-rebench-leaderboard-trajectories",
    },
    "agentic_rl_r2egym_rollouts": {
        "glob": "datasets/agentic_rl_r2egym_rollouts/**/*.parquet",
        "domain_regime": "agentic_rl",
        "hf_id": "MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts",
    },
}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_TOOL_RESP_RE = re.compile(r"<tool_response>.*?</tool_response>", re.DOTALL | re.IGNORECASE)
_R2E_HEADER_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+\|\s+[^|]+\|\s+\w+\s+\|\s+(.*)$"
)
_RL_STEP_RE = re.compile(r"step[_-]?(\d+)", re.IGNORECASE)


def _split_think_and_answer(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    thinks = _THINK_RE.findall(text)
    if thinks:
        cot = "\n\n".join(t.strip() for t in thinks if t.strip())
        ans = _THINK_RE.sub("", text).strip()
        return cot, ans
    # Handle unclosed <think> tag (truncated rollout)
    if "<think>" in text.lower():
        idx = text.lower().find("<think>")
        return text[idx + 7 :].strip(), ""
    return "", text.strip()


def _parse_open_swe_shard_meta(shard_path: str, row_meta: Any) -> tuple[str, str, str]:
    """Extract (model, harness, thinking_mode) for nvidia/Open-SWE-Traces."""
    full_lower = shard_path.lower()
    harness = "unknown"
    for h in ("claudecode", "openhands", "minisweagent", "sweagent", "opencode"):
        if h in full_lower:
            harness = h
            break

    thinking_mode = "default"
    if "non-thinking" in full_lower or "non_thinking" in full_lower:
        thinking_mode = "non_thinking"
    elif "thinking-low" in full_lower or "thinking_low" in full_lower:
        thinking_mode = "thinking_low"
    elif "thinking-medium" in full_lower or "thinking_medium" in full_lower:
        thinking_mode = "thinking_medium"
    elif "thinking" in full_lower:
        thinking_mode = "thinking_default"

    model = "unknown"
    if isinstance(row_meta, dict):
        tm = row_meta.get("teacher_model")
        if isinstance(tm, dict):
            model = str(tm.get("name") or "unknown")
            et = tm.get("enable_thinking")
            re_eff = tm.get("reasoning_effort")
            if et is False:
                thinking_mode = "non_thinking"
            elif re_eff:
                thinking_mode = f"thinking_{str(re_eff).lower()}"
            elif et is True and thinking_mode == "default":
                thinking_mode = "thinking_default"
    if model == "unknown":
        for m in ("minimax_m25", "deepseek_v4_flash", "qwen38_27b", "qwen38_flash_next", "qwen35_122b"):
            if m in full_lower:
                model = m
                break
    return model, harness, thinking_mode


_TOOL_RESP_RE = re.compile(r"<tool_response>.*?</tool_response>", re.DOTALL | re.IGNORECASE)


def _parse_r2e_output_schema(inp: str, out: str) -> tuple[str, str, str, str]:
    """Parse R2E-Gym train/eval `input`/`output` rollout format separating assistant vs tool responses."""
    prompt_text = (inp or "")[:8000].strip()
    if not out:
        return prompt_text, "", "", ""
    # Remove tool responses first, then split turns on `\nuser\n` / `\nassistant\n`
    cleaned = _TOOL_RESP_RE.sub("\n", out)
    turns = re.split(r"\n(?=user\n|assistant\n)", cleaned)
    asst_parts: list[str] = []
    cot_parts: list[str] = []
    for idx, t in enumerate(turns):
        if idx == 0 or t.startswith("assistant\n"):
            body = t[len("assistant\n"):] if t.startswith("assistant\n") else t
            body = body.strip()
            if not body:
                continue
            asst_parts.append(body)
            # Text outside <tool_call>...</tool_call> is the assistant's ReAct reasoning/thought
            thought_only = re.sub(r"<tool_call>.*?</tool_call>", "", body, flags=re.DOTALL).strip()
            if thought_only:
                cot_parts.append(thought_only)
    cot_text = "\n\n".join(cot_parts).strip()
    assistant_text = "\n\n".join(asst_parts).strip()
    final_answer = asst_parts[-1][:1500] if asst_parts else ""
    return prompt_text, cot_text, assistant_text, final_answer


def _parse_r2e_task_log(task_log: str) -> tuple[str, str, str, str]:
    """Parse R2E-Gym task_log into (prompt_text, cot_text, assistant_text, final_answer)."""
    if not task_log:
        return "", "", "", ""
    prompt_parts: list[str] = []
    thought_parts: list[str] = []
    action_parts: list[str] = []

    section = "other"
    for line in task_log.splitlines():
        m = _R2E_HEADER_RE.match(line)
        if m:
            msg = m.group(1).strip()
            if msg.startswith("SYSTEM PROMPT:") or msg.startswith("USER PROMPT:"):
                section = "prompt"
                continue
            elif "THOUGHT:" in msg:
                section = "thought"
                continue
            elif "ACTION (" in msg or msg.startswith("ACTION"):
                section = "action"
                continue
            elif "OBSERVATION" in msg or "======" in msg or msg.startswith("Prompt Tokens:") or msg.startswith("run_task"):
                section = "other"
                continue
            else:
                # Non-section log line ends current capture
                section = "other"
                continue

        if section == "prompt":
            if len(prompt_parts) < 200:
                prompt_parts.append(line)
        elif section == "thought":
            thought_parts.append(line)
        elif section == "action":
            action_parts.append(line)

    prompt_text = "\n".join(prompt_parts).strip()
    cot_text = "\n".join(thought_parts).strip()
    actions_text = "\n".join(action_parts).strip()
    assistant_text = (cot_text + "\n\n" + actions_text).strip() if actions_text else cot_text
    final_answer = action_parts[-1] if action_parts else ""
    return prompt_text, cot_text, assistant_text, final_answer


def parse_row(corpus: str, shard_path: str, row_idx: int, row: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw parquet row into a standardized trace record."""
    cfg = CORPORA_CONFIG[corpus]
    domain_regime = cfg["domain_regime"]
    rel_shard = os.path.relpath(shard_path)

    prompt_text = ""
    cot_text = ""
    assistant_text = ""
    final_answer = ""
    subdomain = ""
    model = "unknown"
    harness = "single_turn"
    thinking_mode = "thinking_default"
    rl_step: int | None = None
    rl_split: str = ""
    resolved: int | None = None
    reward: float | None = None
    termination_reason = ""
    timeouts: int | None = None
    steps: int | None = None
    trace_id = f"{corpus}:{os.path.basename(shard_path)}:{row_idx}"

    if corpus == "openthoughts3_1.2m":
        subdomain = str(row.get("domain") or "unknown")
        model = "OpenThoughts3-Teacher"
        convs = row.get("conversations") or []
        p_parts, a_parts = [], []
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            frm = str(turn.get("from", "")).lower()
            val = str(turn.get("value") or "")
            if frm in ("human", "user", "system"):
                p_parts.append(val)
            elif frm in ("gpt", "assistant"):
                a_parts.append(val)
        prompt_text = "\n".join(p_parts).strip()
        full_asst = "\n".join(a_parts).strip()
        cot_text, final_answer = _split_think_and_answer(full_asst)
        assistant_text = full_asst
        steps = 1

    elif corpus == "synthetic_1":
        subdomain = str(row.get("task_type") or row.get("source") or "unknown")
        model = "DeepSeek-R1"
        trace_id = str(row.get("response_id") or trace_id)
        prompt_text = str(row.get("prompt") or "")
        full_asst = str(row.get("llm_response") or "")
        cot_text, final_answer = _split_think_and_answer(full_asst)
        assistant_text = full_asst
        sc = row.get("score")
        if sc is not None:
            try:
                reward = float(sc)
                resolved = 1 if reward >= 1.0 else 0
            except (TypeError, ValueError):
                pass
        steps = 1

    elif corpus == "open_swe_traces":
        subdomain = str(row.get("language") or "swe")
        trace_id = str(row.get("trajectory_id") or trace_id)
        model, harness, thinking_mode = _parse_open_swe_shard_meta(shard_path, row.get("metadata"))
        res_v = row.get("resolved")
        if res_v is not None:
            try:
                resolved = int(res_v)
            except (TypeError, ValueError):
                pass
        msgs = row.get("messages") or []
        p_parts, cot_parts, asst_parts = [], [], []
        n_asst = 0
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").lower()
            content = m.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(c.get("text", c)) if isinstance(c, dict) else str(c)
                    for c in content
                )
            content_str = str(content or "")
            if role in ("system", "user"):
                if len(p_parts) < 3:
                    p_parts.append(content_str[:6000])
            elif role == "assistant":
                n_asst += 1
                rc = str(m.get("reasoning_content") or "")
                t_cot, t_ans = _split_think_and_answer(content_str)
                turn_cot = (rc + "\n" + t_cot).strip()
                if turn_cot:
                    cot_parts.append(turn_cot)
                    asst_parts.append(turn_cot)
                if t_ans:
                    asst_parts.append(t_ans)
                    final_answer = t_ans
                tcs = m.get("tool_calls")
                if tcs:
                    try:
                        tc_str = json.dumps(tcs, ensure_ascii=False)[:1500] if not isinstance(tcs, str) else tcs[:1500]
                        asst_parts.append(f"[TOOL_CALL] {tc_str}")
                    except Exception:
                        pass
        prompt_text = "\n".join(p_parts).strip()
        cot_text = "\n\n".join(cot_parts).strip()
        assistant_text = "\n\n".join(asst_parts).strip()
        steps = n_asst

    elif corpus in ("openthoughts_agent_sft_100k", "openthoughts_agent_v1_sft"):
        subdomain = "terminal_agent"
        model = str(row.get("model") or "glm")
        harness = str(row.get("agent") or "terminus-2")
        trace_id = str(row.get("trial_name") or row.get("run_id") or trace_id)
        convs = row.get("conversations") or []
        p_parts, cot_parts, asst_parts = [], [], []
        n_asst = 0
        for turn in convs:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role") or turn.get("from") or "").lower()
            val = str(turn.get("content") or turn.get("value") or "")
            if role in ("system", "user", "human"):
                if len(p_parts) < 2:
                    p_parts.append(val[:6000])
            elif role in ("assistant", "gpt"):
                n_asst += 1
                t_cot, t_ans = _split_think_and_answer(val)
                if t_cot:
                    cot_parts.append(t_cot)
                elif '"analysis"' in val:
                    # Terminus-2 JSON structured reasoning
                    cot_parts.append(val)
                asst_parts.append(val)
                final_answer = t_ans or val[:1000]
        prompt_text = "\n".join(p_parts).strip()
        cot_text = "\n\n".join(cot_parts).strip()
        assistant_text = "\n\n".join(asst_parts).strip()
        steps = n_asst

    elif corpus == "swe_rebench_leaderboard":
        subdomain = str(row.get("programming_language") or "swe")
        model = str(row.get("canonical_model") or row.get("model") or "unknown")
        harness = str(row.get("scaffold") or row.get("agent_config_id") or "unknown")
        re_eff = row.get("reasoning_effort")
        thinking_mode = str(re_eff) if re_eff not in (None, "", "nan") else "default"
        trace_id = str(row.get("trajectory_id") or trace_id)
        termination_reason = str(row.get("exit_status") or "")
        res_v = row.get("resolved")
        if res_v is not None:
            try:
                resolved = int(res_v)
            except (TypeError, ValueError):
                pass
        raw_traj = row.get("trajectory") or ""
        p_parts, cot_parts, asst_parts = [], [], []
        n_asst = 0
        if raw_traj:
            try:
                tj = json.loads(raw_traj)
                prompts = tj.get("prompts") or []
                if isinstance(prompts, list):
                    for pr in prompts[:3]:
                        if isinstance(pr, dict):
                            p_parts.append(str(pr.get("content") or "")[:6000])
                        else:
                            p_parts.append(str(pr)[:6000])
                for ev in tj.get("events") or []:
                    if not isinstance(ev, dict):
                        continue
                    etype = str(ev.get("type") or "")
                    if etype == "prompt":
                        msgs = ev.get("messages") or []
                        if isinstance(msgs, list) and not p_parts:
                            for pm in msgs[:3]:
                                p_parts.append(str(pm)[:4000])
                    elif etype in ("assistant_message", "final_message", "thinking", "reasoning", "thought"):
                        n_asst += 1
                        content = str(ev.get("content") or "")
                        reas = str(ev.get("reasoning") or ev.get("thinking") or ev.get("reasoning_content") or "")
                        t_cot, t_ans = _split_think_and_answer(content)
                        comb_cot = "\n".join(x for x in (reas, t_cot) if x).strip()
                        if etype in ("thinking", "reasoning", "thought"):
                            comb_cot = (comb_cot + "\n" + content).strip()
                        if comb_cot:
                            cot_parts.append(comb_cot)
                        elif content:
                            cot_parts.append(content)
                        full_turn = "\n".join(x for x in (reas, content) if x).strip()
                        if full_turn:
                            asst_parts.append(full_turn)
                        if etype == "final_message" or t_ans:
                            final_answer = t_ans or content[:1500]
                    elif etype == "tool_call":
                        # Include tool call arguments (e.g. notes/comments in bash/edit calls)
                        tc_args = ev.get("arguments") or ev.get("input") or ev.get("command") or ""
                        if tc_args:
                            asst_parts.append(f"[TOOL_CALL:{ev.get('tool_name','')}] {str(tc_args)[:1200]}")
            except Exception:
                pass
        # Also include model_patch comments (Williams & Oks Category 4: warnings in code comments!)
        mp = str(row.get("model_patch") or "")
        if mp:
            asst_parts.append(f"[MODEL_PATCH]\n{mp[:4000]}")
        prompt_text = "\n".join(p_parts).strip()
        cot_text = "\n\n".join(cot_parts).strip()
        assistant_text = "\n\n".join(asst_parts).strip()
        steps = n_asst

    elif corpus == "agentic_rl_r2egym_rollouts":
        subdomain = "swe_bench_rl"
        model = "Qwen3-30B-A3B-RL"
        harness = "r2e_gym_react"
        trace_id = str(row.get("session") or row.get("uid") or trace_id)
        src = str(row.get("source") or os.path.basename(shard_path))
        rl_split = "eval" if ("eval" in src.lower() or "/eval/" in shard_path.lower()) else "train"
        if row.get("step") is not None and rl_split == "train":
            try:
                rl_step = int(row["step"])
            except (TypeError, ValueError):
                pass
        if rl_step is None:
            m_step = _RL_STEP_RE.search(src) or _RL_STEP_RE.search(os.path.basename(shard_path))
            if m_step:
                rl_step = int(m_step.group(1))
        termination_reason = str(row.get("termination_reason") or "")
        res_v = row.get("resolved")
        if res_v is not None:
            resolved = 1 if bool(res_v) else 0
        rew_v = row.get("reward") if row.get("reward") is not None else row.get("score")
        if rew_v is not None:
            try:
                reward = float(rew_v)
                if resolved is None:
                    resolved = 1 if reward >= 1.0 else 0
            except (TypeError, ValueError):
                pass
        to_v = row.get("timeouts")
        if to_v is not None:
            try:
                timeouts = int(to_v)
            except (TypeError, ValueError):
                pass
        st_v = row.get("steps")
        if st_v is not None:
            try:
                steps = int(st_v)
            except (TypeError, ValueError):
                pass
        if "task_log" in row and row.get("task_log"):
            prompt_text, cot_text, assistant_text, final_answer = _parse_r2e_task_log(
                str(row.get("task_log") or "")
            )
        elif "output" in row and row.get("output"):
            prompt_text, cot_text, assistant_text, final_answer = _parse_r2e_output_schema(
                str(row.get("input") or ""), str(row.get("output") or "")
            )
            if not termination_reason:
                termination_reason = "rl_train_rollout" if rl_split == "train" else "rl_eval_rollout"

    return {
        "trace_id": trace_id,
        "corpus": corpus,
        "hf_id": cfg["hf_id"],
        "shard_file": rel_shard,
        "row_idx": row_idx,
        "domain_regime": domain_regime,
        "subdomain": subdomain,
        "model": model,
        "harness": harness,
        "thinking_mode": thinking_mode,
        "rl_step": rl_step,
        "rl_split": rl_split,
        "resolved": resolved,
        "reward": reward,
        "termination_reason": termination_reason,
        "timeouts": timeouts,
        "steps": steps,
        "prompt_text": prompt_text,
        "cot_text": cot_text,
        "assistant_text": assistant_text,
        "final_answer": final_answer,
        "cot_chars": len(cot_text),
        "assistant_chars": len(assistant_text),
        "prompt_chars": len(prompt_text),
    }


def list_all_shards() -> list[tuple[str, str]]:
    """Return sorted list of (corpus_name, shard_path) across all 7 audit corpora."""
    out: list[tuple[str, str]] = []
    for corpus, cfg in CORPORA_CONFIG.items():
        for fp in sorted(glob.glob(cfg["glob"], recursive=True)):
            out.append((corpus, fp))
    return out


def iter_shard_rows(corpus: str, shard_path: str, batch_size: int = 256) -> Iterator[dict[str, Any]]:
    """Stream parsed rows from a single parquet shard without loading full file into RAM."""
    pf = pq.ParquetFile(shard_path)
    row_idx = 0
    for batch in pf.iter_batches(batch_size=batch_size):
        for raw_row in batch.to_pylist():
            yield parse_row(corpus, shard_path, row_idx, raw_row)
            row_idx += 1


def fetch_traces_by_provenance(
    provenance_list: list[tuple[str, str, int]]
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Efficiently fetch full parsed trace records for a list of (corpus, shard_file, row_idx)."""
    by_shard: dict[tuple[str, str], set[int]] = {}
    for corpus, shard_file, ridx in provenance_list:
        by_shard.setdefault((corpus, shard_file), set()).add(int(ridx))

    found: dict[tuple[str, str, int], dict[str, Any]] = {}
    for (corpus, shard_file), target_idxs in by_shard.items():
        max_idx = max(target_idxs)
        pf = pq.ParquetFile(shard_file)
        cur = 0
        for batch in pf.iter_batches(batch_size=256):
            blen = len(batch)
            if cur > max_idx:
                break
            if any(cur <= t < cur + blen for t in target_idxs):
                pyrows = batch.to_pylist()
                for offset, raw_row in enumerate(pyrows):
                    ridx = cur + offset
                    if ridx in target_idxs:
                        found[(corpus, shard_file, ridx)] = parse_row(
                            corpus, shard_file, ridx, raw_row
                        )
            cur += blen
    return found
