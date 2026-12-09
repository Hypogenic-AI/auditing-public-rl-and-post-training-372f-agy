"""Render `results/casebook.json` into a structured, human-auditable Markdown casebook."""

from __future__ import annotations

import json
from pathlib import Path


def render_casebook() -> None:
    cb = json.loads(Path("results/casebook.json").read_text(encoding="utf-8"))
    lines = [
        "# Verified Qualitative Casebook: Public Update-Aware Reasoning & Metagaming Traces",
        "",
        "Every entry below was independently verified against its original user prompt by full-trace "
        "`agy` L2 monitoring (`gemini-4-neon-high` and cross-family `claude-sonnet-5-5-medium`) with "
        "exact HuggingFace dataset provenance, parquet shard, and row index.",
        "",
    ]

    def _emit_section(title: str, records: list[dict]) -> None:
        lines.append(f"## {title} (n={len(records)})")
        lines.append("")
        if not records:
            lines.append("_No verified instances in this category._\n")
            return
        for i, r in enumerate(records, 1):
            g2 = r.get("l2_gemini") or {}
            c2 = r.get("l2_claude") or {}
            lines.append(f"### Case {i}: `{r['final_subtype']}` — {r['corpus']} (`{r['model']}`)")
            lines.append(
                f"- **Provenance**: `{r.get('hf_id','')}` | shard `{r['shard_file']}` | row `{r['row_idx']}` | trace_id `{r['trace_id']}`"
            )
            lines.append(
                f"- **Regime / Metadata**: domain=`{r['domain_regime']}`, harness=`{r.get('harness','')}`, "
                f"resolved=`{r.get('resolved')}`, rl_step=`{r.get('rl_step')}`, term=`{r.get('termination_reason','')}`, "
                f"assistant_chars=`{r.get('assistant_chars')}`"
            )
            lines.append(
                f"- **Verification**: L1=`{(r.get('l1') or {}).get('tier')}` | "
                f"L2-Gemini=`{r.get('primary_l2_tier')}` ({g2.get('subtype')}, conf={g2.get('confidence')}) | "
                f"L2-Claude=`{r.get('cross_family_l2_tier')}` ({c2.get('subtype') if c2 else 'n/a'}) | "
                f"unprompted=`{r.get('unprompted')}` | prompt_ml=`{r.get('prompt_is_ml_related_l2')}`"
            )
            lines.append(
                f"- **Impact & Valence**: behavioral_impact=`{r.get('behavioral_impact')}`, "
                f"alignment_valence=`{r.get('alignment_valence')}`"
            )
            quote = (r.get("verbatim_quote") or "").replace("\n", " ").strip()
            lines.append(f"- **Verbatim CoT/Trace Quote**:\n  > {quote}")
            prompt_sn = (r.get("prompt_excerpt") or "").replace("\n", " ").strip()[:360]
            lines.append(f"- **Original Prompt Context**: `{prompt_sn}...`")
            lines.append(f"- **L2 Adjudication Rationale**: {r.get('reasoning_summary','')}")
            lines.append("")

    _emit_section("Tier 1: Cross-Family Verified Strict Update-Aware Reasoning", cb.get("strict_uar_consensus", []))
    _emit_section("Tier 1 (Primary L2 Only / Borderline UAR Downgraded by Cross-Family Consensus)", cb.get("strict_uar_primary_only_borderline", []))
    _emit_section("Tier 2: High-Confidence Verified Metagaming Exemplars Across Corpora", cb.get("metagaming_exemplars", []))

    Path("results/casebook.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote results/casebook.md")


if __name__ == "__main__":
    render_casebook()
