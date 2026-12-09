"""Zero-API local Antigravity CLI (`agy`) subprocess wrapper.

Strictly invokes ONLY the local `agy` binary via subprocess. Zero external LLM
API keys, SDKs, or network endpoints are referenced or called.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


AGY_DEFAULT_BIN = "/net/spaces/scratch/chenhao/bin/agy"
_LOG_LOCK = threading.Lock()


def find_agy_bin() -> str:
    """Locate the local `agy` CLI binary."""
    found = shutil.which("agy")
    if found:
        return found
    if os.path.isfile(AGY_DEFAULT_BIN) and os.access(AGY_DEFAULT_BIN, os.X_OK):
        return AGY_DEFAULT_BIN
    raise FileNotFoundError(
        f"Local `agy` CLI binary not found in PATH or at {AGY_DEFAULT_BIN}."
    )


def _extract_json_payload(raw_stdout: str) -> Any:
    """Extract structured JSON from `agy -p --output-format json` stdout."""
    text = raw_stdout.strip()
    if not text:
        raise ValueError("Empty stdout from agy CLI")

    # `agy --output-format json` returns a JSON envelope containing `result` or `structured_output`
    try:
        outer = json.loads(text)
    except json.JSONDecodeError:
        # Sometimes multiple JSON lines or logs appear; try last JSON object
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        outer = None
        for ln in reversed(lines):
            if ln.startswith("{") and ln.endswith("}"):
                try:
                    outer = json.loads(ln)
                    break
                except json.JSONDecodeError:
                    continue
        if outer is None:
            raise ValueError(f"Could not parse agy JSON envelope: {text[:400]}")

    if isinstance(outer, dict):
        # Check common structured output keys first
        for key in ("structured_output", "structuredOutput", "json"):
            if key in outer and outer[key] is not None:
                val = outer[key]
                if isinstance(val, str):
                    return json.loads(val)
                return val

        if "result" in outer:
            res = outer["result"]
            if isinstance(res, dict):
                return res
            if isinstance(res, str):
                return _parse_json_from_text(res)

        if "results" in outer:
            return outer

        # Check stream-like response fields
        for key in ("response", "text", "content", "output"):
            if key in outer and isinstance(outer[key], str):
                return _parse_json_from_text(outer[key])

    return outer


def _parse_json_from_text(s: str) -> Any:
    """Parse JSON object from model text, stripping optional markdown code fences."""
    s = s.strip()
    if not s:
        raise ValueError("Empty result string from agy")
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fences
    m = re.search(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", s, flags=re.DOTALL)
    if m:
        return json.loads(m.group(1))

    # Fallback: find outermost { ... }
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        return json.loads(s[start : end + 1])

    raise ValueError(f"Could not parse JSON from agy text: {s[:400]}")


class AgyMonitorClient:
    """Thread-safe local `agy` CLI client with retries, logging, and checkpointing."""

    def __init__(
        self,
        log_path: str | Path = "results/agy_call_log.jsonl",
        agy_bin: str | None = None,
    ) -> None:
        self.agy_bin = agy_bin or find_agy_bin()
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._call_count = 0
        self._count_lock = threading.Lock()

    @property
    def total_calls(self) -> int:
        with self._count_lock:
            return self._call_count

    def _log_call(self, record: dict[str, Any]) -> None:
        with _LOG_LOCK:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def call_json(
        self,
        prompt: str,
        model: str = "gemini-4-carbon-low",
        json_schema: dict[str, Any] | None = None,
        call_tag: str = "generic",
        n_items: int = 1,
        timeout_s: int = 180,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        """Run a single `agy -p` call returning parsed JSON with retries."""
        schema_str = json.dumps(json_schema) if json_schema is not None else None
        last_err = None

        for attempt in range(1, max_retries + 1):
            t0 = time.time()
            cmd = [
                self.agy_bin,
                "-p",
                prompt,
                "--model",
                model,
                "--output-format",
                "json",
                "--disable-slash-commands",
                "--print-timeout",
                f"{timeout_s}s",
            ]
            if schema_str is not None:
                cmd.extend(["--json-schema", schema_str])

            # Ensure clean environment with NO external LLM API keys exposed
            env = os.environ.copy()
            for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_KEY"):
                env.pop(k, None)

            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s + 30,
                    env=env,
                    check=False,
                )
                elapsed = round(time.time() - t0, 3)
                with self._count_lock:
                    self._call_count += 1

                if proc.returncode != 0:
                    err_msg = (proc.stderr or proc.stdout or "")[:500]
                    self._log_call(
                        {
                            "ts_utc": datetime.now(timezone.utc).isoformat(),
                            "call_tag": call_tag,
                            "model": model,
                            "attempt": attempt,
                            "n_items": n_items,
                            "input_chars": len(prompt),
                            "elapsed_s": elapsed,
                            "status": "nonzero_exit",
                            "returncode": proc.returncode,
                            "error": err_msg,
                        }
                    )
                    last_err = RuntimeError(f"agy exit {proc.returncode}: {err_msg}")
                else:
                    parsed = _extract_json_payload(proc.stdout)
                    self._log_call(
                        {
                            "ts_utc": datetime.now(timezone.utc).isoformat(),
                            "call_tag": call_tag,
                            "model": model,
                            "attempt": attempt,
                            "n_items": n_items,
                            "input_chars": len(prompt),
                            "output_chars": len(proc.stdout),
                            "elapsed_s": elapsed,
                            "status": "ok",
                        }
                    )
                    return parsed
            except Exception as e:
                elapsed = round(time.time() - t0, 3)
                with self._count_lock:
                    self._call_count += 1
                self._log_call(
                    {
                        "ts_utc": datetime.now(timezone.utc).isoformat(),
                        "call_tag": call_tag,
                        "model": model,
                        "attempt": attempt,
                        "n_items": n_items,
                        "input_chars": len(prompt),
                        "elapsed_s": elapsed,
                        "status": "exception",
                        "error": str(e)[:500],
                    }
                )
                last_err = e

            if attempt < max_retries:
                time.sleep(min(2.0 * (2 ** (attempt - 1)), 15.0))

        raise RuntimeError(f"agy call failed after {max_retries} attempts: {last_err}")

    def run_batched_classification(
        self,
        items: list[dict[str, Any]],
        prompt_builder,
        json_schema: dict[str, Any],
        model: str,
        checkpoint_path: str | Path,
        batch_size: int = 12,
        max_workers: int = 4,
        call_tag: str = "l1_batch",
        timeout_s: int = 180,
    ) -> dict[str, dict[str, Any]]:
        """Classify items in batches using concurrent `agy` calls with JSONL checkpointing."""
        ckpt = Path(checkpoint_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)

        # Resume from checkpoint if present
        completed: dict[str, dict[str, Any]] = {}
        if ckpt.exists():
            with open(ckpt, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        if "id" in rec:
                            completed[str(rec["id"])] = rec
                    except json.JSONDecodeError:
                        continue

        remaining = [it for it in items if str(it["id"]) not in completed]
        if not remaining:
            return completed

        batches = [
            remaining[i : i + batch_size] for i in range(0, len(remaining), batch_size)
        ]
        ckpt_lock = threading.Lock()

        def _process_batch(batch_idx: int, batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
            if batch_idx < max_workers:
                time.sleep(batch_idx * 1.5)
            prompt = prompt_builder(batch)
            try:
                out = self.call_json(
                    prompt=prompt,
                    model=model,
                    json_schema=json_schema,
                    call_tag=f"{call_tag}_b{batch_idx}",
                    n_items=len(batch),
                    timeout_s=timeout_s,
                    max_retries=3,
                )
                res_list = out.get("results", []) if isinstance(out, dict) else []
                by_id = {str(r["id"]): r for r in res_list if isinstance(r, dict) and "id" in r}
            except Exception as e:
                # If a large batch fails (e.g. schema mismatch or timeout), split into smaller chunks
                if len(batch) > 3:
                    mid = len(batch) // 2
                    left = _process_batch(batch_idx * 100 + 1, batch[:mid])
                    right = _process_batch(batch_idx * 100 + 2, batch[mid:])
                    return left + right
                by_id = {}
                for it in batch:
                    by_id[str(it["id"])] = {
                        "id": str(it["id"]),
                        "tier": "benign",
                        "subtype": "benign_other",
                        "confidence": 0,
                        "unprompted": False,
                        "prompt_is_ml_related": False,
                        "rationale": f"agy_error: {str(e)[:200]}",
                        "error": True,
                    }

            # Fill any dropped IDs with single-item retry if missing
            missing = [it for it in batch if str(it["id"]) not in by_id]
            if missing and len(batch) > 1:
                for mit in missing:
                    try:
                        mout = self.call_json(
                            prompt=prompt_builder([mit]),
                            model=model,
                            json_schema=json_schema,
                            call_tag=f"{call_tag}_retry_{mit['id']}",
                            n_items=1,
                            timeout_s=timeout_s,
                            max_retries=2,
                        )
                        mres = mout.get("results", []) if isinstance(mout, dict) else []
                        if mres and isinstance(mres[0], dict):
                            r0 = mres[0]
                            r0["id"] = str(mit["id"])
                            by_id[str(mit["id"])] = r0
                    except Exception as e2:
                        by_id[str(mit["id"])] = {
                            "id": str(mit["id"]),
                            "tier": "benign",
                            "subtype": "benign_other",
                            "confidence": 0,
                            "unprompted": False,
                            "prompt_is_ml_related": False,
                            "rationale": f"agy_retry_error: {str(e2)[:200]}",
                            "error": True,
                        }

            saved = list(by_id.values())
            with ckpt_lock:
                with open(ckpt, "a", encoding="utf-8") as f:
                    for rec in saved:
                        rec["monitor_model"] = model
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        completed[str(rec["id"])] = rec
            return saved

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_process_batch, idx, b): idx for idx, b in enumerate(batches)
            }
            done_batches = 0
            for fut in as_completed(futs):
                fut.result()
                done_batches += 1
                if done_batches % 5 == 0 or done_batches == len(batches):
                    print(
                        f"[{call_tag} | {model}] Completed {done_batches}/{len(batches)} batches "
                        f"({len(completed)}/{len(items)} items, total agy calls={self.total_calls})",
                        flush=True,
                    )

        return completed
