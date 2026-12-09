"""Render verified UAR and Metagaming traces into a structured Markdown casebook."""

from __future__ import annotations

import json
from pathlib import Path


def render_casebook(
    casebook_json: str | Path = "results/casebook.json",
    out_md: str | Path = "results/casebook.md",
) -> None:
    data = json.loads(Path(casebook_json).read_text(encoding="utf-8"))
    lines = [
        "# Verified Qualitative Casebook: Public UAR & Metagaming Traces",
        "",
        "Every trace below is verified against its original user prompt and backed by exact "
        "HuggingFace dataset provenance (`hf_id`, local parquet `shard_file`, `row_idx`, and `trace_id`).",
        "",
    ]

    def _add_section(title: str, items: list[dict], max_items: int = 20) -> None:
        lines.append(f"## {title} ({len(items)} instances)")
        lines.append("")
        if not items:
            lines.append("_No verified instances in this category._")
            lines.append("")
            return
        for i, r in enumerate(items[:max_items], 1):
            lines.append(
                f"### Case {i}: `{r['corpus']}` — `{r['final_subtype']}` "
                f"(Model: `{r.get('model', 'unknown')}`)"
            )
            lines.append(f"- **Provenance**: `{r.get('hf_id', '')}` | shard `{r['shard_file']}` | row `{r['row_idx']}` | trace_id `{r['trace_id']}`")
            lines.append(
                f"- **Domain / Metadata**: regime=`{r['domain_regime']}`, harness=`{r.get('harness','')}`, "
                f"resolved=`{r.get('resolved')}`, assistant_chars=`{r.get('assistant_chars')}`"
            )
            lines.append(
                f"- **Verification**: L1=`{r.get('l1',{}).get('tier')}` | "
                f"L2 Gemini=`{r.get('primary_l2_tier')}` | "
                f"L2 Claude=`{r.get('cross_family_l2_tier')}` | "
                f"**Final=`{r['final_tier']}`** | unprompted=`{r.get('unprompted')}` | "
                f"ML-prompt=`{r.get('prompt_is_ml_related_l2')}`"
            )
            lines.append(
                f"- **Impact & Valence**: behavioral_impact=`{r.get('behavioral_impact')}`, "
                f"alignment_valence=`{r.get('alignment_valence')}`"
            )
            quote = (r.get("verbatim_quote") or "").replace("\n", " ").strip()
            lines.append(f"- **Verbatim Quote**: > \"{quote}\"")
            lines.append(f"- **L2 Summary**: {r.get('reasoning_summary', '')}")
            p_snip = (r.get("prompt_excerpt") or "")[:360].replace("\n", " ")
            lines.append(f"- **Prompt Context (excerpt)**: `{p_snip}...`")
            lines.append("")

    _add_section("1. Strict Update-Aware Reasoning (Cross-Family Verified)", data.get("strict_uar_consensus", []), 25)
    _add_section("2. Borderline / Single-Monitor Strict UAR (Primary L2 Only)", data.get("strict_uar_primary_only_borderline", []), 10)
    _add_section("3. High-Confidence Precursor Metagaming Exemplars (Tier 2)", data.get("metagaming_exemplars", []), 15)

    Path(out_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md} ({len(lines)} lines)", flush=True)


if __name__ == "__main__":
    render_casebook()
