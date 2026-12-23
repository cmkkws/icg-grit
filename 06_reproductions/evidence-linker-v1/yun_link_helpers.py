"""CPU-only source restoration and evidence markup shared by Yun evaluators."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def _split_multi_grid_wraps(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split multi-grid table-wraps (e.g., C24/C29) into sibling 1-grid wraps so rag_pipeline never drops grid[1:]."""
    out: list[dict[str, Any]] = []
    for b in blocks:
        k = b.get("kind")
        if k == "sec":
            out.append({**b, "blocks": _split_multi_grid_wraps(b.get("blocks") or [])})
        elif k == "table-wrap" and len(b.get("tables") or []) > 1:
            for gi, tbl in enumerate(b["tables"]):
                out.append(
                    {
                        **b,
                        "node_id": f"{b['node_id']}:g{gi}",
                        "label": f"{b.get('label', '')} (part {gi + 1})".strip() if b.get("label") else f"Table part {gi + 1}",
                        "tables": [tbl],
                    }
                )
        else:
            out.append(b)
    return out


def _select_high_precision_links(linked_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only high-precision cross-doc denominator links & FORTAP NRP conflict warnings (avoid noisy `unresolved (none)` spam)."""
    kept: list[dict[str, Any]] = []
    for rec in linked_records:
        if rec["role"] != "analysis_denominator":
            continue
        reason = rec.get("reason") or ""
        if rec["verdict"] == "confirmed" and reason == "scoped_cross_document_denominator_matched_and_verified":
            kept.append(rec)
        elif rec["verdict"] == "unresolved" and "row_percentage_conflicts_with_header_n" in reason:
            kept.append(rec)
    return kept


def _compact_yun_link_markup(kept_links: list[dict[str, Any]]) -> str:
    """Render concise, high-signal Evidence Links block (<= ~60 tokens) for Yun prompt."""
    if not kept_links:
        return ""
    grouped_confirmed: dict[tuple[str, str, str, str, str], list[str]] = defaultdict(list)
    grouped_conflicts: dict[tuple[str, str], str] = {}

    for rec in kept_links:
        tid = rec["value_short_id"].split(":")[0]
        sc = rec.get("scope") or {}
        ent = sc.get("entity") or sc.get("arm") or ""
        phase = sc.get("period_phase") or ""
        if rec["verdict"] == "confirmed":
            evs = ",".join(rec.get("evidence_short_ids") or ())
            key = (tid, ent, phase, str(rec["resolved_value"]), evs)
            grouped_confirmed[key].append(rec["value_short_id"].split(":")[-1])
        else:
            arith = rec.get("arithmetic_check") or {}
            msg = (
                f"{rec['value_short_id']} ({rec.get('value_text', '')}): "
                f"header n conflicts with printed % (implied n~{arith.get('implied_n')})"
            )
            grouped_conflicts[(tid, rec["value_short_id"])] = msg

    lines: list[str] = []
    for (tid, ent, phase, val, evs), cells in list(grouped_confirmed.items())[:8]:
        scope_lbl = " ".join(p for p in (ent, phase if phase != "unspecified" else "") if p).strip()
        lines.append(f"  {tid} [{scope_lbl}] denominator n={val} <- [{evs}]")
    for msg in list(grouped_conflicts.values())[:4]:
        lines.append(f"  [Conflict] {msg}")

    return "[Evidence Links]\n" + "\n".join(lines) if lines else ""
