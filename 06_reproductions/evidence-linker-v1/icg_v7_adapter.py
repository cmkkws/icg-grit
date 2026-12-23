"""ICG Benchmark v7 Adapter: XML -> V0-E2E(`plain_md`) / V0-Rep(`plain_md_matched`) / V1·V3(`coord_row`).

Strictly opt-in module inside `evidence-linker-v1/` (never modifies frozen directories).
Hardened against all P0/P1 audit findings:
- Enforces token budget on ACTUAL rendered combined messages (`system + user + chat_template_margin <= total_budget`).
- Renders plain Markdown tables via full rectangular 2D grid materialization (rowspan/colspan expansion, pipe/newline escaping, constant column-width assertion).
- Supports BOTH fair representation-only ablation (`plain_md_matched`: identical Stage-12 OkapiBM25 retrieval & selected chunks/rows rendered as plain Markdown) AND end-to-end naive baseline (`plain_md`).
- Emits structured `delivered_blocks` (`modality`, `short_ids`, `text`) so quote grounding & source-modality scoring require zero fragile regex parsing.
- Enforces `locked_70` one-shot access guard INSIDE `load_icg_split()` (cannot be bypassed programmatically).
- Verifies XML SHA-256 against frozen manifest record before parsing.
- Enforces v7 Rule 1 (`allow_sd_derivation=False`) via runtime guard helper `assert_no_sd_derivation()`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

LINKER_DIR = Path(__file__).resolve().parent
PROJECT_DIR = LINKER_DIR.parents[1]
FROZEN_RAG_DIR = LINKER_DIR.parent / "attribution-eval-v1"
for _p in (str(LINKER_DIR), str(FROZEN_RAG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from canonical_normalizer import canonicalize_document, parse_yun_xml_preserving_tables  # noqa: E402
from eval_retrieval import OkapiBM25  # noqa: E402
from icg_v7_schema import build_icg_v2_messages, build_icg_v2_schema  # noqa: E402
from icg_v7_scorer import aggregate_icg_v7, score_icg_v7_question  # noqa: E402
import rag_pipeline  # noqa: E402
from rag_pipeline import count_tokens, delivered_cells  # noqa: E402
from stage12_pipeline import chunk_paper_v2, outcome_abbreviations, pack_context_v2  # noqa: E402
from yun_link_helpers import _split_multi_grid_wraps  # noqa: E402

DEFAULT_DEV_JSON = PROJECT_DIR / "05_outputs" / "icg-v7-benchmark-20261214" / "icg_dev_54.json"
DEFAULT_LOCKED_JSON = PROJECT_DIR / "05_outputs" / "icg-v7-benchmark-20261214" / "icg_locked_70.json"

SUPPORTED_MODES = ("coord_row", "plain_md_matched", "plain_md", "plain_md_3track", "plain_md_stage12_backfill")
CHAT_TEMPLATE_MARGIN_TOKENS = 64

TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)
_PROSE_PREFIX_RE = re.compile(r"(?m)^\[(?:p\d+|Title[^\]]*|Abstract|Methods|Results|Discussion|Introduction)[^\]]*\]\s*")
_INLINE_PID_RE = re.compile(r"\[p\d+\]\s*")
DESIGN_QUERY = (
    "randomized allocated assigned enrolled analyzed completed dropout lost follow-up "
    "split-mouth bilateral contralateral paired parallel patients eyes teeth sites quadrants "
    "unit of analysis one eye per patient study eye fellow eye mixed-effects GEE"
)
DENOMINATOR_QUERY = (
    "analyzed analysis completed follow-up dropout dropouts withdrew excluded lost to follow-up "
    "intention-to-treat per-protocol enrolled randomized participants patients eyes teeth sites "
    "implants final sample size CONSORT flow diagram remaining included in analysis"
)
_DENOM_FLOW_RE = re.compile(
    r"\b(?:analy[sz]ed|completed|enrolled|randomi[sz]ed|excluded|withdrew|drop[\s-]?outs?|"
    r"lost to follow[\s-]?up|intention[\s-]?to[\s-]?treat|per[\s-]?protocol|final analysis|"
    r"sample size|flow diagram|CONSORT|available for analysis|included in the analysis|remaining)\b",
    re.I,
)
_DESIGN_UNIT_RE = re.compile(
    r"\b(?:unit of analysis|one eye per patient|1 eye per patient|split[\s-]?mouth|"
    r"within[\s-]?person|fellow eye|contralateral|mixed[\s-]?effects?|GEE|"
    r"generalized estimating|patient[\s-]?level|subject[\s-]?level|randomi[sz]\w+ at the)\b",
    re.I,
)


_QWEN_TOKENIZER: Any = None
_QWEN_TOKENIZER_TRIED: bool = False


def _get_qwen_tokenizer() -> Any:
    """Lazy-load offline Qwen3 tokenizer (same 151,643 BPE vocab as Qwen3.5/Qwen3.8)."""
    global _QWEN_TOKENIZER, _QWEN_TOKENIZER_TRIED
    if _QWEN_TOKENIZER_TRIED:
        return _QWEN_TOKENIZER
    _QWEN_TOKENIZER_TRIED = True
    try:
        from transformers import AutoTokenizer
        for repo in ("Qwen/Qwen3-Embedding-0.6B", "Qwen/Qwen3-Reranker-0.6B"):
            try:
                _QWEN_TOKENIZER = AutoTokenizer.from_pretrained(repo, local_files_only=True)
                break
            except Exception:
                continue
    except Exception:
        _QWEN_TOKENIZER = None
    return _QWEN_TOKENIZER


def count_qwen_tokens(text: str) -> int:
    """Count exact Qwen3 BPE tokens offline (conservative 1.15x cl100k fallback if transformers unavailable)."""
    if not text:
        return 0
    tok = _get_qwen_tokenizer()
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False))
    return int(round(count_tokens(text) * 1.15))


def qwen_tokenizer_backend_name() -> str:
    tok = _get_qwen_tokenizer()
    if tok is not None:
        return f"qwen3_bpe:vocab={tok.vocab_size}"
    return f"fallback_1.15x_{tokenizer_backend_name()}"


def tokenizer_backend_name() -> str:
    """Report whether real tiktoken cl100k_base or regex fallback is active."""
    enc = getattr(rag_pipeline, "_ENC", None)
    if enc is not None:
        return f"tiktoken:{getattr(enc, 'name', 'cl100k_base')}"
    return "regex_fallback"


def assert_no_sd_derivation(config: Mapping[str, Any]) -> None:
    """Runtime guard enforcing ICG v7 Rule 1 (no CI/SE/p-value SD back-calculation)."""
    forbidden_true = ("allow_sd_derivation", "enable_sd_arithmetic", "cochrane_t", "derive_sd_from_ci")
    for k in forbidden_true:
        if config.get(k):
            raise ValueError(
                f"ICG v7 Rule 1 violation: {k}=True is strictly forbidden on ICG benchmarks "
                "(Gold marks CI-only/SE-only SD as not_reported; SE has its own slot)."
            )


def load_icg_split(split_path: Path, *, allow_locked_70_oneshot: bool = False) -> dict[str, Any]:
    """Fail-closed split loader: blocks programmatic AND CLI access to locked_70 without explicit opt-in."""
    resolved = Path(split_path).resolve()
    is_locked_name = "locked_70" in resolved.name.casefold()
    if is_locked_name and not allow_locked_70_oneshot:
        raise PermissionError(
            f"BLOCKED: {resolved.name} is the one-shot frozen evaluation split. "
            "Pass allow_locked_70_oneshot=True / --allow-locked-70-oneshot ONLY for final frozen evaluation."
        )
    data = json.loads(resolved.read_text(encoding="utf-8"))
    cohort = str(data.get("cohort") or "")
    if "locked_70" in cohort.casefold() and not allow_locked_70_oneshot:
        raise PermissionError(
            f"BLOCKED: split cohort {cohort!r} is frozen. "
            "Pass allow_locked_70_oneshot=True / --allow-locked-70-oneshot ONLY for final frozen evaluation."
        )
    return data


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def _escape_md_cell(text: str | None) -> str:
    s = re.sub(r"[\r\n]+", " ", (text or "").strip())
    s = re.sub(r"\s+", " ", s)
    return s.replace("|", r"\|")


def _fit_text_to_tokens(text: str, max_tokens: int, *, counter=count_tokens) -> str:
    """Token-exact prefix truncation via binary search over characters/words (never exceeds max_tokens)."""
    if max_tokens <= 0 or not text:
        return ""
    if counter(text) <= max_tokens:
        return text
    # First binary search over whitespace tokens
    words = text.split()
    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counter(" ".join(words[:mid])) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    if lo > 0:
        return " ".join(words[:lo])
    # Single oversized token fallback: binary search over characters
    c_lo, c_hi = 0, len(text)
    while c_lo < c_hi:
        mid = (c_lo + c_hi + 1) // 2
        if counter(text[:mid]) <= max_tokens:
            c_lo = mid
        else:
            c_hi = mid - 1
    return text[:c_lo]


def _measure_instruction_overhead(
    record: Mapping[str, Any],
    *,
    input_format: str,
    input_mode: str = "excerpt",
    chat_template_margin: int = CHAT_TEMPLATE_MARGIN_TOKENS,
    counter=count_tokens,
) -> int:
    """Measure exact non-context prompt tokens (system + user wrapper + chat template margin)."""
    msgs = build_icg_v2_messages(record, "", input_format=input_format, input_mode=input_mode)
    return counter(msgs[0]["content"]) + counter(msgs[1]["content"]) + chat_template_margin


def measure_combined_prompt_tokens(
    record: Mapping[str, Any],
    context_text: str,
    *,
    input_format: str,
    input_mode: str = "excerpt",
    chat_template_margin: int = CHAT_TEMPLATE_MARGIN_TOKENS,
    counter=count_tokens,
) -> int:
    msgs = build_icg_v2_messages(record, context_text, input_format=input_format, input_mode=input_mode)
    return counter(msgs[0]["content"]) + counter(msgs[1]["content"]) + chat_template_margin


def _render_rectangular_md_grid(
    cells: Sequence[Mapping[str, Any]],
    *,
    row_subset: set[int] | None = None,
    label: str = "",
    caption: str = "",
    notes: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Materialize a rectangular 2D Markdown table preserving column positions, rowspan/colspan, and constant width."""
    if not cells:
        header_line = f"### {label}: {caption}".strip(": ") if (label or caption) else ""
        note_lines = [_escape_md_cell(n.get("text")) for n in notes if (n.get("text") or "").strip()]
        return "\n".join(x for x in (header_line, *note_lines) if x)

    # Compute exact grid bounds across all cells
    max_r = 0
    max_c = 0
    header_rows: set[int] = set()
    for cell in cells:
        r = int(cell["r"])
        c = int(cell["c"])
        rs = max(1, int(cell.get("rs", 1) or 1))
        cs = max(1, int(cell.get("cs", 1) or 1))
        max_r = max(max_r, r + rs)
        max_c = max(max_c, c + cs)
        if cell.get("row_group") in ("thead", "inferred_thead") or cell.get("kind") == "th":
            for rr in range(r, r + rs):
                header_rows.add(rr)
    if not header_rows:
        header_rows.add(0)

    grid: list[list[str]] = [["" for _ in range(max_c)] for _ in range(max_r)]
    filled: list[list[bool]] = [[False for _ in range(max_c)] for _ in range(max_r)]

    for cell in cells:
        r = int(cell["r"])
        c = int(cell["c"])
        rs = max(1, int(cell.get("rs", 1) or 1))
        cs = max(1, int(cell.get("cs", 1) or 1))
        txt = _escape_md_cell(cell.get("text"))
        is_hdr = r in header_rows
        for dr in range(rs):
            for dc in range(cs):
                rr, cc = r + dr, c + dc
                if 0 <= rr < max_r and 0 <= cc < max_c and not filled[rr][cc]:
                    # Preserve owner text across header spans and left-stub vertical spans (col == 0)
                    if (dr == 0 and dc == 0) or is_hdr or (dc == 0 and c == 0):
                        grid[rr][cc] = txt
                    filled[rr][cc] = True

    active_rows = sorted(row_subset) if row_subset is not None else list(range(max_r))
    active_rows = [r for r in active_rows if 0 <= r < max_r]
    if not active_rows:
        return ""

    # Drop columns that are completely empty across all active rows (preserving at least 1 col)
    nonempty_cols = [c for c in range(max_c) if any(grid[r][c] for r in active_rows)]
    if not nonempty_cols:
        nonempty_cols = [0]

    lines: list[str] = []
    if label or caption:
        lines.append(f"### {_escape_md_cell(label)}: {_escape_md_cell(caption)}".strip(": "))

    rendered_rows: list[list[str]] = []
    for r in active_rows:
        row_cells = [grid[r][c] for c in nonempty_cols]
        assert len(row_cells) == len(nonempty_cols), "Non-rectangular Markdown table row!"
        rendered_rows.append(row_cells)

    for idx, row_cells in enumerate(rendered_rows):
        lines.append("| " + " | ".join(row_cells) + " |")
        if idx == 0:
            lines.append("| " + " | ".join("---" for _ in row_cells) + " |")

    for note in notes:
        ntxt = _escape_md_cell(note.get("text"))
        if ntxt:
            lines.append(ntxt)
    return "\n".join(lines)


def _render_plain_md_table(tw: Any) -> str:
    """Render a CanonicalTable (or dict table) as a rectangular pipe Markdown table (P0-2 fixed)."""
    if isinstance(tw, Mapping):
        cap = (tw.get("caption") or "").strip()
        label = (tw.get("label") or tw.get("short_table_id") or "").strip()
        raw_cells = tw.get("cells") or ()
        notes = tw.get("notes") or ()
    else:
        cap = (getattr(tw, "caption", None) or "").strip()
        label = (getattr(tw, "label", None) or getattr(tw, "short_table_id", None) or "").strip()
        raw_cells = getattr(tw, "cells", None) or ()
        notes = getattr(tw, "notes", None) or ()

    norm_cells: list[dict[str, Any]] = []
    for cell in raw_cells:
        if isinstance(cell, Mapping):
            norm_cells.append({
                "r": int(cell.get("row", cell.get("r", 0))),
                "c": int(cell.get("col", cell.get("column", cell.get("c", 0)))),
                "rs": int(cell.get("rowspan", cell.get("rs", 1)) or 1),
                "cs": int(cell.get("colspan", cell.get("cs", 1)) or 1),
                "kind": cell.get("kind", "td"),
                "row_group": cell.get("row_group", ""),
                "text": cell.get("norm_text") or cell.get("raw_text") or cell.get("text") or "",
            })
        else:
            norm_cells.append({
                "r": int(getattr(cell, "row", 0)),
                "c": int(getattr(cell, "col", 0)),
                "rs": int(getattr(cell, "rowspan", 1) or 1),
                "cs": int(getattr(cell, "colspan", 1) or 1),
                "kind": getattr(cell, "kind", "td"),
                "row_group": getattr(cell, "row_group", ""),
                "text": getattr(cell, "norm_text", None) or getattr(cell, "raw_text", None) or "",
            })
    norm_notes = [
        {"text": n.get("text") if isinstance(n, Mapping) else getattr(n, "text", "")}
        for n in notes
    ]
    return _render_rectangular_md_grid(norm_cells, label=label, caption=cap, notes=norm_notes)


def _render_compact_table_plain_md(tw_compact: Mapping[str, Any], payload_text: str) -> str:
    """Render the EXACT rows delivered in a Stage-12 table chunk as a rectangular plain Markdown table."""
    deliv = delivered_cells(payload_text)
    row_subset = {r for _, r, _ in deliv} if deliv else None
    parts: list[str] = []
    label = (tw_compact.get("label") or tw_compact.get("id") or "").strip()
    caption = (tw_compact.get("caption") or "").strip()
    notes = tw_compact.get("notes") or ()
    grids = tw_compact.get("tables") or ()
    for g_idx, grid in enumerate(grids):
        cells = grid.get("cells") or ()
        part = _render_rectangular_md_grid(
            cells,
            row_subset=row_subset,
            label=label if g_idx == 0 else "",
            caption=caption if g_idx == 0 else "",
            notes=notes if g_idx == len(grids) - 1 else (),
        )
        if part:
            parts.append(part)
    return "\n\n".join(parts)


@dataclass
class _PlainChunk:
    chunk_id: str
    search_text: str
    payload_text: str
    modality: str
    order_index: int


def build_plain_md_context(
    canon_doc: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    total_budget: int = 4096,
    prompt_overhead: int = 550,
    input_mode: str = "excerpt",
) -> dict[str, Any]:
    """Build V0-E2E (`plain_md`) end-to-end naive baseline using OkapiBM25 + rectangular tables within exact combined budget."""
    measured_overhead = _measure_instruction_overhead(record, input_format="plain_md", input_mode=input_mode)
    eff_overhead = max(prompt_overhead, measured_overhead)
    max_ctx_tokens = max(0, total_budget - eff_overhead)

    chunks: list[_PlainChunk] = []
    title = (canon_doc.get("title") or "").strip()
    if title:
        chunks.append(_PlainChunk("title", title, f"# {title}", "text", 0))
    for i, p in enumerate(canon_doc.get("paragraphs") or ()):
        txt = (p.get("text") or "").strip()
        if txt:
            chunks.append(_PlainChunk(f"p{i}", txt, txt, "text", len(chunks)))
    for i, tw in enumerate(canon_doc.get("tables") or ()):
        md = _render_plain_md_table(tw)
        if md.strip():
            chunks.append(_PlainChunk(f"t{i}", md, md, "table", len(chunks)))
    for i, fig in enumerate(canon_doc.get("figures") or ()):
        cap = (fig.get("caption") or "").strip()
        if cap:
            txt = f"{fig.get('label') or f'Figure {i+1}'}: {cap}"
            chunks.append(_PlainChunk(f"f{i}", txt, txt, "figure", len(chunks)))

    query = f"{record['question_text']} {record['outcome']} {record['timepoint']} {record['arm_1_name']} {record['arm_2_name']}"
    bm25 = OkapiBM25(chunks)
    scores = bm25.score(query)

    ordered = sorted(
        chunks,
        key=lambda c: (0 if c.chunk_id == "title" else 1, -scores.get(c.chunk_id, 0.0), c.order_index),
    )

    chosen: list[_PlainChunk] = []
    for ch in ordered:
        cand_list = sorted([*chosen, ch], key=lambda c: c.order_index)
        cand_text = "\n\n".join(c.payload_text for c in cand_list)
        if count_tokens(cand_text) <= max_ctx_tokens:
            chosen.append(ch)
        elif not chosen:
            trimmed = _fit_text_to_tokens(ch.payload_text, max_ctx_tokens)
            if trimmed:
                chosen.append(_PlainChunk(ch.chunk_id, ch.search_text, trimmed, ch.modality, ch.order_index))
            break

    chosen.sort(key=lambda c: c.order_index)
    context_text = "\n\n".join(c.payload_text for c in chosen)
    # Final hard safety trim if combined prompt somehow hits boundary
    combined_tok = measure_combined_prompt_tokens(record, context_text, input_format="plain_md", input_mode=input_mode)
    while combined_tok > total_budget and len(chosen) > 1:
        # Drop lowest-scored non-title chunk
        drop_idx = max(range(len(chosen)), key=lambda i: (0 if chosen[i].chunk_id == "title" else 1, -scores.get(chosen[i].chunk_id, 0.0)))
        chosen.pop(drop_idx)
        context_text = "\n\n".join(c.payload_text for c in chosen)
        combined_tok = measure_combined_prompt_tokens(record, context_text, input_format="plain_md", input_mode=input_mode)
    if combined_tok > total_budget and chosen:
        avail = max(0, total_budget - measured_overhead)
        trimmed = _fit_text_to_tokens(chosen[0].payload_text, avail)
        chosen = [_PlainChunk(chosen[0].chunk_id, chosen[0].search_text, trimmed, chosen[0].modality, 0)]
        context_text = trimmed
        combined_tok = measure_combined_prompt_tokens(record, context_text, input_format="plain_md", input_mode=input_mode)

    actual_tok = count_tokens(context_text)
    assert actual_tok <= max_ctx_tokens or combined_tok <= total_budget, (
        f"plain_md exceeded budget: ctx={actual_tok}, combined={combined_tok}, limit={total_budget}"
    )

    delivered_blocks = [
        {"block_id": c.chunk_id, "modality": c.modality, "short_ids": [], "text": c.payload_text}
        for c in chosen
    ]
    return {
        "mode": "plain_md",
        "comparison_scope": "end_to_end_plain_md_baseline",
        "tokenizer_backend": tokenizer_backend_name(),
        "pmid": record["pmid"],
        "pmcid": record["pmcid"],
        "total_budget": total_budget,
        "effective_prompt_overhead": eff_overhead,
        "max_context_tokens": max_ctx_tokens,
        "actual_context_tokens": actual_tok,
        "actual_combined_prompt_tokens": combined_tok,
        "chunks_selected": len(chosen),
        "delivered_blocks": delivered_blocks,
        "context_text": context_text,
        "context_sha256": hashlib.sha256(context_text.encode("utf-8")).hexdigest(),
    }


def _render_pruned_plain_md_table(
    tw: Any,
    *,
    query_terms: Sequence[str],
    max_tokens: int,
    counter=count_tokens,
) -> str | None:
    """Row-prune an oversized CanonicalTable into a rectangular plain Markdown table fitting `max_tokens`."""
    if max_tokens < 48:
        return None
    if isinstance(tw, Mapping):
        cap = (tw.get("caption") or "").strip()
        label = (tw.get("label") or tw.get("short_table_id") or "").strip()
        raw_cells = tw.get("cells") or ()
        notes = tw.get("notes") or ()
    else:
        cap = (getattr(tw, "caption", None) or "").strip()
        label = (getattr(tw, "label", None) or getattr(tw, "short_table_id", None) or "").strip()
        raw_cells = getattr(tw, "cells", None) or ()
        notes = getattr(tw, "notes", None) or ()

    norm_cells: list[dict[str, Any]] = []
    rows_text: dict[int, list[str]] = {}
    header_rows: set[int] = set()
    for cell in raw_cells:
        if isinstance(cell, Mapping):
            r = int(cell.get("row", cell.get("r", 0)))
            c = int(cell.get("col", cell.get("column", cell.get("c", 0))))
            rs = int(cell.get("rowspan", cell.get("rs", 1)) or 1)
            cs = int(cell.get("colspan", cell.get("cs", 1)) or 1)
            kind = cell.get("kind", "td")
            rg = cell.get("row_group", "")
            txt = cell.get("norm_text") or cell.get("raw_text") or cell.get("text") or ""
        else:
            r = int(getattr(cell, "row", 0))
            c = int(getattr(cell, "col", 0))
            rs = int(getattr(cell, "rowspan", 1) or 1)
            cs = int(getattr(cell, "colspan", 1) or 1)
            kind = getattr(cell, "kind", "td")
            rg = getattr(cell, "row_group", "")
            txt = getattr(cell, "norm_text", None) or getattr(cell, "raw_text", None) or ""
        norm_cells.append({"r": r, "c": c, "rs": rs, "cs": cs, "kind": kind, "row_group": rg, "text": txt})
        rows_text.setdefault(r, []).append(txt)
        if kind == "th" or rg == "thead":
            for rr in range(r, r + rs):
                header_rows.add(rr)
    if not norm_cells:
        return None
    if not header_rows:
        header_rows.add(min(rows_text))

    qset = {t.lower() for t in query_terms if len(t) >= 2}
    body_rows = [r for r in sorted(rows_text) if r not in header_rows]
    scored_body: list[tuple[float, int]] = []
    for r in body_rows:
        joined = " ".join(rows_text[r])
        toks = set(_tokenize(joined))
        hits = len(toks & qset)
        has_num = 1.0 if re.search(r"\d", joined) else 0.0
        has_n = 0.5 if re.search(r"\b(?:n\s*=|total|patients?|eyes?|teeth|sites?|mean|sd|median)\b", joined, re.I) else 0.0
        scored_body.append((hits * 3.0 + has_num + has_n, r))
    scored_body.sort(key=lambda x: (-x[0], x[1]))

    norm_notes = [
        {"text": n.get("text") if isinstance(n, Mapping) else getattr(n, "text", "")}
        for n in notes
    ]
    kept = set(header_rows)
    best_md: str | None = None
    for _, r in scored_body:
        cand_rows = kept | {r}
        md = _render_rectangular_md_grid(norm_cells, row_subset=cand_rows, label=label, caption=cap, notes=norm_notes)
        if md and counter(md) <= max_tokens:
            kept = cand_rows
            best_md = md
        elif best_md is not None:
            # Try remaining rows in case a shorter high-value row fits
            continue
    return best_md


def build_plain_md_3track_context(
    canon_doc: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    total_budget: int = 4096,
    prompt_overhead: int = 550,
    input_mode: str = "excerpt",
    denom_budget_cap: int = 650,
    design_budget_cap: int = 450,
    denom_max_chunks: int = 3,
    design_max_chunks: int = 2,
) -> dict[str, Any]:
    """Build 3-Track (`Outcome` + `Denominator` + `Design`) full-budget plain Markdown context.

    Fixes two structural defects identified in Locked-70 forensic audit:
    1. Eliminates `plain_md_matched`'s ~665-token budget under-packing caused by `coord_row` overhead tax.
    2. Protects dedicated Denominator (dropout/completed/analyzed N) and Design (unit of analysis/pairing)
       chunks before filling remaining budget with Outcome tables/prose (with oversized table row-pruning).
    """
    tok_fn = count_qwen_tokens
    measured_overhead = _measure_instruction_overhead(
        record, input_format="plain_md_3track", input_mode=input_mode, counter=tok_fn
    )
    eff_overhead = max(prompt_overhead, measured_overhead)
    max_ctx_tokens = max(0, total_budget - eff_overhead)

    chunks: list[_PlainChunk] = []
    table_objs: dict[str, Any] = {}
    title = (canon_doc.get("title") or "").strip()
    if title:
        chunks.append(_PlainChunk("title", title, f"# {title}", "text", 0))
    for i, p in enumerate(canon_doc.get("paragraphs") or ()):
        txt = (p.get("text") or "").strip()
        if txt:
            chunks.append(_PlainChunk(f"p{i}", txt, txt, "text", len(chunks)))
    for i, tw in enumerate(canon_doc.get("tables") or ()):
        md = _render_plain_md_table(tw)
        if md.strip():
            cid = f"t{i}"
            chunks.append(_PlainChunk(cid, md, md, "table", len(chunks)))
            table_objs[cid] = tw
    for i, fig in enumerate(canon_doc.get("figures") or ()):
        cap = (fig.get("caption") or "").strip()
        if cap:
            txt = f"{fig.get('label') or f'Figure {i+1}'}: {cap}"
            chunks.append(_PlainChunk(f"f{i}", txt, txt, "figure", len(chunks)))

    raw_source = "\n".join(c.payload_text for c in chunks)
    aliases = outcome_abbreviations(record["outcome"], raw_source)
    alias_str = " ".join(sorted(aliases)) if aliases else ""
    outcome_q = f"{record['question_text']} {record['outcome']} {record['timepoint']} {record['arm_1_name']} {record['arm_2_name']} {alias_str}"
    q_terms = list(dict.fromkeys(_tokenize(f"{record['outcome']} {record['timepoint']} {record['arm_1_name']} {record['arm_2_name']} {alias_str}")))

    bm25 = OkapiBM25(chunks)
    outcome_scores = bm25.score(outcome_q)
    denom_bm25 = bm25.score(DENOMINATOR_QUERY)
    design_bm25 = bm25.score(DESIGN_QUERY)

    # Track 2 & Track 3 composite scores (BM25 + high-precision lexical/digit signals)
    denom_scores: dict[str, float] = {}
    design_scores: dict[str, float] = {}
    for c in chunks:
        if c.chunk_id == "title":
            denom_scores[c.chunk_id] = 0.0
            design_scores[c.chunk_id] = 0.0
            continue
        flow_hits = len(_DENOM_FLOW_RE.findall(c.search_text))
        has_digit = bool(re.search(r"\b\d+\b", c.search_text))
        denom_boost = (2.5 * min(flow_hits, 4) + (2.0 if (flow_hits and has_digit) else 0.0))
        denom_scores[c.chunk_id] = denom_bm25.get(c.chunk_id, 0.0) + denom_boost

        unit_hits = len(_DESIGN_UNIT_RE.findall(c.search_text))
        design_scores[c.chunk_id] = design_bm25.get(c.chunk_id, 0.0) + 3.0 * min(unit_hits, 4)

    chosen: dict[str, _PlainChunk] = {}
    protected_ids: set[str] = set()
    denom_protected: list[str] = []
    design_protected: list[str] = []
    pruned_tables: list[str] = []

    def _current_tokens(extra: _PlainChunk | None = None) -> int:
        items = list(chosen.values()) + ([extra] if extra is not None else [])
        items.sort(key=lambda c: c.order_index)
        return tok_fn("\n\n".join(c.payload_text for c in items))

    # 1. Title first
    if chunks and chunks[0].chunk_id == "title":
        if tok_fn(chunks[0].payload_text) <= max_ctx_tokens:
            chosen["title"] = chunks[0]
            protected_ids.add("title")

    # 2. Track 2: Protect top Denominator prose/figure chunks (capped at denom_budget_cap)
    denom_cands = [
        c for c in chunks
        if c.chunk_id not in chosen and c.modality in ("text", "figure") and denom_scores.get(c.chunk_id, 0.0) >= 3.0
    ]
    denom_cands.sort(key=lambda c: (-denom_scores[c.chunk_id], c.order_index))
    denom_used = 0
    for c in denom_cands:
        if len(denom_protected) >= denom_max_chunks:
            break
        ctok = tok_fn(c.payload_text)
        if denom_used + ctok > denom_budget_cap and denom_protected:
            continue
        if _current_tokens(c) <= max_ctx_tokens:
            chosen[c.chunk_id] = c
            protected_ids.add(c.chunk_id)
            denom_protected.append(c.chunk_id)
            denom_used += ctok

    # 3. Track 3: Protect top Design prose chunks (capped at design_budget_cap)
    design_cands = [
        c for c in chunks
        if c.chunk_id not in chosen and c.modality == "text" and design_scores.get(c.chunk_id, 0.0) >= 3.0
    ]
    design_cands.sort(key=lambda c: (-design_scores[c.chunk_id], c.order_index))
    design_used = 0
    for c in design_cands:
        if len(design_protected) >= design_max_chunks:
            break
        ctok = tok_fn(c.payload_text)
        if design_used + ctok > design_budget_cap and design_protected:
            continue
        if _current_tokens(c) <= max_ctx_tokens:
            chosen[c.chunk_id] = c
            protected_ids.add(c.chunk_id)
            design_protected.append(c.chunk_id)
            design_used += ctok

    # 4. Track 1: Fill remaining budget with Outcome-ranked tables & prose (with oversized table row-pruning)
    outcome_cands = [c for c in chunks if c.chunk_id not in chosen]
    outcome_cands.sort(key=lambda c: (-outcome_scores.get(c.chunk_id, 0.0), c.order_index))
    for c in outcome_cands:
        if _current_tokens(c) <= max_ctx_tokens:
            chosen[c.chunk_id] = c
            continue
        # If an oversized table fails to fit whole, attempt row-pruned Markdown table!
        if c.modality == "table" and c.chunk_id in table_objs:
            rem = max_ctx_tokens - _current_tokens() - 4
            if rem >= 120:
                pruned_md = _render_pruned_plain_md_table(
                    table_objs[c.chunk_id], query_terms=q_terms, max_tokens=rem, counter=tok_fn
                )
                if pruned_md:
                    pruned_ch = _PlainChunk(c.chunk_id, pruned_md, pruned_md, "table", c.order_index)
                    if _current_tokens(pruned_ch) <= max_ctx_tokens:
                        chosen[c.chunk_id] = pruned_ch
                        pruned_tables.append(c.chunk_id)

    chosen_list = sorted(chosen.values(), key=lambda c: c.order_index)
    if not chosen_list and chunks:
        trimmed = _fit_text_to_tokens(chunks[0].payload_text, max_ctx_tokens, counter=tok_fn)
        if trimmed:
            chosen_list = [_PlainChunk(chunks[0].chunk_id, chunks[0].search_text, trimmed, chunks[0].modality, 0)]

    context_text = "\n\n".join(c.payload_text for c in chosen_list)
    combined_tok = measure_combined_prompt_tokens(
        record, context_text, input_format="plain_md_3track", input_mode=input_mode, counter=tok_fn
    )
    while combined_tok > total_budget and len(chosen_list) > 1:
        non_prot = [i for i, c in enumerate(chosen_list) if c.chunk_id not in protected_ids]
        pool = non_prot if non_prot else [i for i, c in enumerate(chosen_list) if c.chunk_id != "title"]
        if not pool:
            break
        drop_idx = min(pool, key=lambda i: outcome_scores.get(chosen_list[i].chunk_id, 0.0))
        chosen_list.pop(drop_idx)
        context_text = "\n\n".join(c.payload_text for c in chosen_list)
        combined_tok = measure_combined_prompt_tokens(
            record, context_text, input_format="plain_md_3track", input_mode=input_mode, counter=tok_fn
        )
    if combined_tok > total_budget and chosen_list:
        avail = max(0, total_budget - measured_overhead)
        trimmed = _fit_text_to_tokens(chosen_list[0].payload_text, avail, counter=tok_fn)
        chosen_list = [_PlainChunk(chosen_list[0].chunk_id, chosen_list[0].search_text, trimmed, chosen_list[0].modality, 0)] if trimmed else []
        context_text = trimmed
        combined_tok = measure_combined_prompt_tokens(
            record, context_text, input_format="plain_md_3track", input_mode=input_mode, counter=tok_fn
        )
    if combined_tok > total_budget:
        raise ValueError(
            f"plain_md_3track combined prompt ({combined_tok}) exceeds total_budget ({total_budget}) even after truncation"
        )

    actual_tok = tok_fn(context_text)
    delivered_blocks = [
        {"block_id": c.chunk_id, "modality": c.modality, "short_ids": [], "text": c.payload_text}
        for c in chosen_list
    ]
    return {
        "mode": "plain_md_3track",
        "comparison_scope": "three_track_denominator_protected_plain_md",
        "tokenizer_backend": qwen_tokenizer_backend_name(),
        "pmid": record["pmid"],
        "pmcid": record["pmcid"],
        "total_budget": total_budget,
        "effective_prompt_overhead": eff_overhead,
        "max_context_tokens": max_ctx_tokens,
        "actual_context_tokens": actual_tok,
        "actual_combined_prompt_tokens": combined_tok,
        "cl100k_combined_prompt_tokens": measure_combined_prompt_tokens(
            record, context_text, input_format="plain_md_3track", input_mode=input_mode, counter=count_tokens
        ),
        "chunks_selected": len(chosen_list),
        "track_selections": {
            "denominator_protected": denom_protected,
            "design_protected": design_protected,
            "pruned_tables": pruned_tables,
        },
        "delivered_blocks": delivered_blocks,
        "context_text": context_text,
        "context_sha256": hashlib.sha256(context_text.encode("utf-8")).hexdigest(),
    }


def _extract_delivered_blocks_from_packed(bundle: Any, packed: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build exact structured block metadata from pack_context_v2 selected_payloads (no fragile regex guessing)."""
    ctx = packed["context_text"]
    by_cid = {ch.chunk_id: ch for ch in bundle.chunks}
    sel_payloads = packed.get("selected_payloads") or {}

    # Preserve title block if present before first selected chunk
    ordered_items = sorted(
        [(cid, info) for cid, info in sel_payloads.items() if cid in by_cid],
        key=lambda x: x[1]["start"],
    )
    blocks: list[dict[str, Any]] = []
    if ordered_items:
        first_start = ordered_items[0][1]["start"]
        prefix = ctx[:first_start].strip()
        if prefix:
            blocks.append({"block_id": "title", "modality": "text", "short_ids": [], "text": prefix})
    elif ctx.strip():
        blocks.append({"block_id": "title", "modality": "text", "short_ids": [], "text": ctx.strip()})

    for cid, info in ordered_items:
        ch = by_cid[cid]
        payload = ctx[info["start"]:info["end"]]
        mod = "table" if ch.kind in ("table", "table_stub") else ("figure" if ch.kind == "figure" else "text")
        sids = list(ch.short_ids or ())
        # Also include note IDs [nN] actually delivered inside table payloads
        if mod == "table":
            for nid in re.findall(r"\[(n\d+)\]", payload):
                if nid not in sids:
                    sids.append(nid)
        blocks.append({
            "block_id": cid,
            "modality": mod,
            "short_ids": sids,
            "text": payload,
        })
    return blocks


def build_coord_row_context(
    parsed_doc: Mapping[str, Any],
    body_roles: Mapping[str, str],
    record: Mapping[str, Any],
    *,
    mode: str = "coord_row",
    total_budget: int = 4096,
    prompt_overhead: int = 550,
    include_figures: bool = True,
    input_mode: str = "excerpt",
    trace: dict | None = None,
    preserve_group: bool = False,
) -> dict[str, Any]:
    """Build `coord_row` (V1/V3) OR `plain_md_matched` (V0-Rep fair representation ablation) within exact combined budget."""
    # For matched representation ablation, lock pack_context_v2 overhead to the exact coord_row overhead
    # so both modes select 100% identical chunks & packed_node_ids before serialization.
    coord_overhead = _measure_instruction_overhead(record, input_format="coord_row", input_mode=input_mode)
    measured_overhead = _measure_instruction_overhead(record, input_format=mode, input_mode=input_mode)
    eff_overhead = max(prompt_overhead, coord_overhead, measured_overhead)

    bundle = chunk_paper_v2(
        parsed_doc,
        body_roles=body_roles,
        include_graphic_table_stubs=True,
        include_figures=include_figures,
    )
    bm25 = OkapiBM25(bundle.chunks)
    outcome_q = f"{record['question_text']} {record['outcome']} {record['timepoint']} {record['arm_1_name']} {record['arm_2_name']}"
    outcome_scores = bm25.score(outcome_q)
    design_scores = bm25.score(DESIGN_QUERY)

    q_terms = list(dict.fromkeys(_tokenize(f"{record['outcome']} {record['timepoint']} {record['arm_1_name']} {record['arm_2_name']}")))
    raw_source = "\n".join(ch.payload_text for ch in bundle.chunks)
    aliases = outcome_abbreviations(record["outcome"], raw_source)

    # Pack with exact measured overhead; if combined prompt exceeds total_budget (e.g. token boundary merge), repack tighter
    cur_overhead = eff_overhead
    for _ in range(4):
        prune_log = [] if trace is not None else None
        packed = pack_context_v2(
            bundle,
            outcome_scores,
            design_scores,
            total_budget=total_budget,
            prompt_overhead=cur_overhead,
            methods_min_chunks=1,
            query_terms=q_terms,
            prune_oversized_tables=True,
            row_outcome_aliases=aliases,
            row_prune_trace=prune_log,
            preserve_group=preserve_group,
        )
        if trace is not None:
            trace.update(candidates={c.chunk_id: c.payload_text for c in bundle.chunks},
                         selected=packed["selected_payloads"], packed=packed["context_text"],
                         pruning=prune_log)
        if mode == "coord_row":
            combined_tok = measure_combined_prompt_tokens(
                record, packed["context_text"], input_format="coord_row", input_mode=input_mode
            )
            if combined_tok <= total_budget:
                break
            cur_overhead += (combined_tok - total_budget) + 8
        else:
            break

    if mode == "coord_row":
        delivered_blocks = _extract_delivered_blocks_from_packed(bundle, packed)
        combined_tok = measure_combined_prompt_tokens(
            record, packed["context_text"], input_format="coord_row", input_mode=input_mode
        )
        return {
            "mode": "coord_row",
            "comparison_scope": "stage12_coord_row",
            "tokenizer_backend": tokenizer_backend_name(),
            "pmid": record["pmid"],
            "pmcid": record["pmcid"],
            "total_budget": total_budget,
            "effective_prompt_overhead": cur_overhead,
            "max_context_tokens": packed["max_context_tokens"],
            "actual_context_tokens": packed["actual_context_tokens"],
            "actual_combined_prompt_tokens": combined_tok,
            "chunks_selected": packed["chunks_selected"],
            "methods_protected": packed["methods_protected"],
            "packed_node_ids": packed["packed_node_ids"],
            "delivered_blocks": delivered_blocks,
            "context_text": packed["context_text"],
            "context_sha256": hashlib.sha256(packed["context_text"].encode("utf-8")).hexdigest(),
        }

    # `plain_md_matched`: IDENTICAL Stage-12 selected chunks/rows rendered as rectangular plain Markdown!
    by_cid = {ch.chunk_id: ch for ch in bundle.chunks}
    sel_payloads = packed.get("selected_payloads") or {}
    ordered_items = sorted(
        [(cid, info) for cid, info in sel_payloads.items() if cid in by_cid],
        key=lambda x: x[1]["start"],
    )
    plain_blocks: list[dict[str, Any]] = []
    if bundle.title_text:
        plain_blocks.append({
            "block_id": "title",
            "modality": "text",
            "short_ids": [],
            "rank_score": 1e9,
            "text": f"# {bundle.title_text}",
        })
    for cid, info in ordered_items:
        ch = by_cid[cid]
        raw_payload = packed["context_text"][info["start"]:info["end"]]
        if ch.kind == "table" and ch.table_compact is not None:
            rendered = _render_compact_table_plain_md(ch.table_compact, raw_payload)
            mod = "table"
        elif ch.kind == "table_stub":
            rendered = re.sub(r"^\[[^\]]+\]\s*", "", raw_payload).strip()
            rendered = re.sub(r"(?m)^\[n\d+\]\s*", "", rendered)
            mod = "table"
        elif ch.kind == "figure":
            rendered = re.sub(r"^\[f\d+\s*\|\s*([^\]]+)\]\s*", r"\1: ", raw_payload).strip()
            mod = "figure"
        else:
            rendered = _INLINE_PID_RE.sub("", _PROSE_PREFIX_RE.sub("", raw_payload)).strip()
            mod = "text"
        if rendered:
            plain_blocks.append({
                "block_id": cid,
                "modality": mod,
                "short_ids": [],
                "rank_score": outcome_scores.get(cid, 0.0),
                "text": rendered,
            })

    # Enforce identical combined prompt budget (trim lowest-scored non-title blocks only if MD expansion overflows)
    max_ctx_tokens = max(0, total_budget - eff_overhead)
    ctx_text = "\n\n".join(b["text"] for b in plain_blocks)
    combined_tok = measure_combined_prompt_tokens(record, ctx_text, input_format="plain_md_matched", input_mode=input_mode)
    while combined_tok > total_budget and len(plain_blocks) > 1:
        drop_idx = min(
            (i for i in range(len(plain_blocks)) if plain_blocks[i]["block_id"] != "title"),
            key=lambda i: plain_blocks[i]["rank_score"],
        )
        plain_blocks.pop(drop_idx)
        ctx_text = "\n\n".join(b["text"] for b in plain_blocks)
        combined_tok = measure_combined_prompt_tokens(record, ctx_text, input_format="plain_md_matched", input_mode=input_mode)
    if combined_tok > total_budget and plain_blocks:
        avail = max(0, total_budget - measured_overhead)
        plain_blocks[0]["text"] = _fit_text_to_tokens(plain_blocks[0]["text"], avail)
        ctx_text = plain_blocks[0]["text"]
        combined_tok = measure_combined_prompt_tokens(record, ctx_text, input_format="plain_md_matched", input_mode=input_mode)

    delivered_blocks = [
        {"block_id": b["block_id"], "modality": b["modality"], "short_ids": [], "text": b["text"]}
        for b in plain_blocks
    ]
    return {
        "mode": "plain_md_matched",
        "comparison_scope": "representation_only_matched_retrieval",
        "tokenizer_backend": tokenizer_backend_name(),
        "pmid": record["pmid"],
        "pmcid": record["pmcid"],
        "total_budget": total_budget,
        "effective_prompt_overhead": eff_overhead,
        "max_context_tokens": max_ctx_tokens,
        "actual_context_tokens": count_tokens(ctx_text),
        "actual_combined_prompt_tokens": combined_tok,
        "chunks_selected": len(delivered_blocks),
        "methods_protected": packed["methods_protected"],
        "packed_node_ids": packed["packed_node_ids"],
        "delivered_blocks": delivered_blocks,
        "context_text": ctx_text,
        "context_sha256": hashlib.sha256(ctx_text.encode("utf-8")).hexdigest(),
    }


def build_stage12_backfill_context(
    parsed_doc: Mapping[str, Any],
    body_roles: Mapping[str, str],
    record: Mapping[str, Any],
    *,
    total_budget: int = 4096,
    prompt_overhead: int = 550,
    include_figures: bool = True,
    input_mode: str = "excerpt",
    trace: dict | None = None,
    preserve_group: bool = False,
) -> dict[str, Any]:
    """Build Stage-12 (`plain_md_matched`) base + real Qwen3-budget Denominator/Design Backfill.

    Preserves 100% of Stage-12's Primary/SD outcome tables & chunks, and uses ONLY the
    freed Qwen3 token headroom (~400-665 tokens after stripping `[r,c]` coordinates) to
    backfill unselected Denominator (dropout/completed/analyzed N) and Design paragraphs.
    """
    base_ctx = build_coord_row_context(
        parsed_doc,
        body_roles,
        record,
        mode="plain_md_matched",
        total_budget=total_budget,
        prompt_overhead=prompt_overhead,
        include_figures=include_figures,
        input_mode=input_mode,
        trace=trace,
        preserve_group=preserve_group,
    )
    tok_fn = count_qwen_tokens
    measured_overhead = _measure_instruction_overhead(
        record, input_format="plain_md_stage12_backfill", input_mode=input_mode, counter=tok_fn
    )
    eff_overhead = max(prompt_overhead, measured_overhead)
    max_ctx_tokens = max(0, total_budget - eff_overhead)

    base_blocks: list[dict[str, Any]] = [dict(b) for b in (base_ctx.get("delivered_blocks") or ())]
    # Ensure base itself respects real Qwen3 combined budget (trim lowest-priority non-title/table block if > total_budget)
    base_text = "\n\n".join(b["text"] for b in base_blocks)
    combined_tok = measure_combined_prompt_tokens(
        record, base_text, input_format="plain_md_stage12_backfill", input_mode=input_mode, counter=tok_fn
    )
    while combined_tok > total_budget and len(base_blocks) > 1:
        # Drop last non-title non-table block first, else last non-title block
        non_tbl = [i for i in range(len(base_blocks)) if base_blocks[i]["block_id"] != "title" and base_blocks[i]["modality"] != "table"]
        pool = non_tbl if non_tbl else [i for i in range(len(base_blocks)) if base_blocks[i]["block_id"] != "title"]
        if not pool:
            break
        base_blocks.pop(pool[-1])
        base_text = "\n\n".join(b["text"] for b in base_blocks)
        combined_tok = measure_combined_prompt_tokens(
            record, base_text, input_format="plain_md_stage12_backfill", input_mode=input_mode, counter=tok_fn
        )

    # Build deduplicated candidate pool of prose/figure chunks from canonicalize_document
    canon_doc = canonicalize_document(parsed_doc, body_roles=body_roles, include_figures=include_figures)
    existing_norm = re.sub(r"\s+", " ", base_text).lower()
    existing_tok_sets = [set(_tokenize(b["text"])) for b in base_blocks if b.get("text")]

    cands: list[_PlainChunk] = []
    for i, p in enumerate(canon_doc.get("paragraphs") or ()):
        txt = (p.get("text") or "").strip()
        if not txt or len(txt) < 20:
            continue
        norm = re.sub(r"\s+", " ", txt).lower()
        # Skip if already delivered verbatim or with >=70% token overlap in any Stage-12 block
        if norm in existing_norm or (len(norm) >= 60 and norm[:60] in existing_norm):
            continue
        ctoks = set(_tokenize(txt))
        if ctoks and any(len(ctoks & es) / len(ctoks) >= 0.70 for es in existing_tok_sets if es):
            continue
        cands.append(_PlainChunk(f"bf_p{i}", txt, txt, "text", i))
    for i, fig in enumerate(canon_doc.get("figures") or ()):
        cap = (fig.get("caption") or "").strip()
        if not cap:
            continue
        txt = f"{fig.get('label') or f'Figure {i+1}'}: {cap}"
        norm = re.sub(r"\s+", " ", txt).lower()
        if norm in existing_norm:
            continue
        cands.append(_PlainChunk(f"bf_f{i}", txt, txt, "figure", 10000 + i))

    backfilled_ids: list[str] = []
    if cands and combined_tok < total_budget - 32:
        bm25 = OkapiBM25(cands)
        denom_bm25 = bm25.score(DENOMINATOR_QUERY)
        design_bm25 = bm25.score(DESIGN_QUERY)
        scored_cands: list[tuple[float, _PlainChunk]] = []
        for c in cands:
            flow_hits = len(_DENOM_FLOW_RE.findall(c.search_text))
            has_digit = bool(re.search(r"\b\d+\b", c.search_text))
            unit_hits = len(_DESIGN_UNIT_RE.findall(c.search_text))
            score = (
                denom_bm25.get(c.chunk_id, 0.0) * 1.4
                + (3.0 * min(flow_hits, 4) + (2.5 if (flow_hits and has_digit) else 0.0))
                + design_bm25.get(c.chunk_id, 0.0) * 0.6
                + 2.0 * min(unit_hits, 3)
            )
            if score >= 3.0:
                scored_cands.append((score, c))
        scored_cands.sort(key=lambda x: (-x[0], x[1].order_index))

        # Backfill into unused Qwen3 token headroom (up to 4 chunks)
        added_blocks: list[dict[str, Any]] = []
        for _, c in scored_cands:
            if len(added_blocks) >= 4:
                break
            cand_blocks = [*base_blocks, *added_blocks, {"block_id": c.chunk_id, "modality": c.modality, "short_ids": [], "text": c.payload_text}]
            cand_text = "\n\n".join(b["text"] for b in cand_blocks)
            cand_tok = measure_combined_prompt_tokens(
                record, cand_text, input_format="plain_md_stage12_backfill", input_mode=input_mode, counter=tok_fn
            )
            if cand_tok <= total_budget:
                added_blocks.append({"block_id": c.chunk_id, "modality": c.modality, "short_ids": [], "text": c.payload_text})
                backfilled_ids.append(c.chunk_id)
                combined_tok = cand_tok
        # Insert backfilled denominator/design context right after title (if any) or at end
        if added_blocks:
            if base_blocks and base_blocks[0].get("block_id") == "title":
                final_blocks = [base_blocks[0], *base_blocks[1:], *added_blocks]
            else:
                final_blocks = [*base_blocks, *added_blocks]
        else:
            final_blocks = base_blocks
    else:
        final_blocks = base_blocks

    ctx_text = "\n\n".join(b["text"] for b in final_blocks)
    combined_tok = measure_combined_prompt_tokens(
        record, ctx_text, input_format="plain_md_stage12_backfill", input_mode=input_mode, counter=tok_fn
    )
    while combined_tok > total_budget and len(final_blocks) > 1:
        final_blocks.pop()
        ctx_text = "\n\n".join(b["text"] for b in final_blocks)
        combined_tok = measure_combined_prompt_tokens(
            record, ctx_text, input_format="plain_md_stage12_backfill", input_mode=input_mode, counter=tok_fn
        )
    if combined_tok > total_budget:
        avail = max(0, total_budget - measured_overhead)
        trimmed = _fit_text_to_tokens(ctx_text, avail, counter=tok_fn)
        final_blocks = [{"block_id": "trimmed", "modality": "text", "short_ids": [], "text": trimmed}] if trimmed else []
        ctx_text = trimmed
        combined_tok = measure_combined_prompt_tokens(
            record, ctx_text, input_format="plain_md_stage12_backfill", input_mode=input_mode, counter=tok_fn
        )
    if combined_tok > total_budget:
        raise ValueError(
            f"plain_md_stage12_backfill combined prompt ({combined_tok}) exceeds total_budget ({total_budget})"
        )

    return {
        "mode": "plain_md_stage12_backfill",
        "comparison_scope": "stage12_plus_qwen_denominator_backfill",
        "tokenizer_backend": qwen_tokenizer_backend_name(),
        "pmid": record["pmid"],
        "pmcid": record["pmcid"],
        "total_budget": total_budget,
        "effective_prompt_overhead": eff_overhead,
        "max_context_tokens": max_ctx_tokens,
        "actual_context_tokens": tok_fn(ctx_text),
        "actual_combined_prompt_tokens": combined_tok,
        "cl100k_combined_prompt_tokens": measure_combined_prompt_tokens(
            record, ctx_text, input_format="plain_md_stage12_backfill", input_mode=input_mode, counter=count_tokens
        ),
        "chunks_selected": len(final_blocks),
        "methods_protected": base_ctx.get("methods_protected", 0),
        "packed_node_ids": base_ctx.get("packed_node_ids", []),
        "backfilled_chunk_ids": backfilled_ids,
        "delivered_blocks": final_blocks,
        "context_text": ctx_text,
        "context_sha256": hashlib.sha256(ctx_text.encode("utf-8")).hexdigest(),
    }


def build_context_for_record(
    record: Mapping[str, Any],
    *,
    mode: str = "coord_row",
    total_budget: int = 4096,
    prompt_overhead: int = 550,
    include_figures: bool = True,
    input_mode: str = "excerpt",
    verify_xml_sha256: bool = True,
    trace: dict | None = None,
    preserve_group: bool = False,
    table_ocr: tuple[Mapping[str, Any], Path] | None = None,
) -> dict[str, Any]:
    """Verify XML integrity, parse JATS XML, and build context in `coord_row`, `plain_md_matched`, or `plain_md`."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode: {mode!r} (expected one of {SUPPORTED_MODES})")
    xml_path = PROJECT_DIR / record["xml_relpath"]
    if not xml_path.exists():
        raise FileNotFoundError(f"XML file not found: {xml_path}")
    raw_bytes = xml_path.read_bytes()
    if verify_xml_sha256 and record.get("xml_sha256"):
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != record["xml_sha256"]:
            raise RuntimeError(
                f"XML SHA-256 mismatch for {record['question_id']} ({xml_path.name}): "
                f"expected {record['xml_sha256']}, got {actual_sha}"
            )
    raw_xml = raw_bytes.decode("utf-8", errors="replace")
    parsed_doc, roles = parse_yun_xml_preserving_tables(
        raw_xml,
        record["pmcid"],
        separate_table_footnotes=True,
        preserve_figures=include_figures,
    )
    if table_ocr is not None:
        from image_table_context import restore_image_tables
        inventory, predictions = table_ocr
        restored = restore_image_tables(parsed_doc, inventory, predictions,
                                        xml_sha256=hashlib.sha256(raw_bytes).hexdigest())
        if trace is not None:
            trace["table_ocr"] = restored
    for region in parsed_doc.get("regions") or ():
        region["blocks"] = _split_multi_grid_wraps(region.get("blocks") or ())

    if mode == "plain_md":
        canon_doc = canonicalize_document(parsed_doc, body_roles=roles, include_figures=include_figures)
        return build_plain_md_context(
            canon_doc, record, total_budget=total_budget, prompt_overhead=prompt_overhead, input_mode=input_mode
        )
    if mode == "plain_md_3track":
        canon_doc = canonicalize_document(parsed_doc, body_roles=roles, include_figures=include_figures)
        return build_plain_md_3track_context(
            canon_doc, record, total_budget=total_budget, prompt_overhead=prompt_overhead, input_mode=input_mode
        )
    if mode == "plain_md_stage12_backfill":
        return build_stage12_backfill_context(
            parsed_doc,
            roles,
            record,
            total_budget=total_budget,
            prompt_overhead=prompt_overhead,
            include_figures=include_figures,
            input_mode=input_mode,
            trace=trace,
            preserve_group=preserve_group,
        )
    return build_coord_row_context(
        parsed_doc,
        roles,
        record,
        mode=mode,
        total_budget=total_budget,
        prompt_overhead=prompt_overhead,
        include_figures=include_figures,
        input_mode=input_mode,
        trace=trace,
        preserve_group=preserve_group,
    )


def gold_record_as_perfect_prediction(record: Mapping[str, Any], *, input_format: str = "coord_row") -> dict[str, Any]:
    """Construct a synthetic perfect prediction directly from Gold (ONLY for scorer/schema self-tests)."""
    out: dict[str, Any] = {"shared_participant": record["within_person_paired"]}
    for ak in ("arm_1", "arm_2"):
        ga = record["gold_arms"][ak]
        recs = []
        for gr in ga["value_records"]:
            recs.append({
                "statistic": gr["statistic"],
                "value_status": gr["value_status"],
                "value": gr["value"],
                "evidence_quote": str(gr["value"]) if gr["value_status"] == "reported" else None,
                "evidence_ref_ids": [],
            })
        out[ak] = {
            "arm_name": ga["arm_name"],
            "aggregation_unit": dict(ga["aggregation_unit"]),
            "measurement_unit": dict(ga["measurement_unit"]),
            "value_records": recs,
        }
    return out


def dry_run_split(
    split_path: Path,
    *,
    mode: str = "coord_row",
    total_budget: int = 4096,
    limit: int | None = None,
    output_dir: Path | None = None,
    allow_locked_70_oneshot: bool = False,
) -> dict[str, Any]:
    """Zero-GPU end-to-end verification: SHA-256 check, XML parse, context pack, combined budget enforcement, schema/prompt build, self-score."""
    assert_no_sd_derivation({"allow_sd_derivation": False})
    data = load_icg_split(split_path, allow_locked_70_oneshot=allow_locked_70_oneshot)
    records = data["records"][:limit] if limit else data["records"]

    contexts: dict[str, dict[str, Any]] = {}
    ctx_lens: list[int] = []
    combined_lens: list[int] = []
    over_budget: list[tuple[str, int]] = []
    combined_over_budget: list[tuple[str, int]] = []
    self_scores: list[dict[str, Any]] = []

    for rec in records:
        ctx = build_context_for_record(rec, mode=mode, total_budget=total_budget)
        contexts[rec["question_id"]] = ctx
        tok = ctx["actual_context_tokens"]
        comb = ctx["actual_combined_prompt_tokens"]
        ctx_lens.append(tok)
        combined_lens.append(comb)
        if tok > ctx["max_context_tokens"]:
            over_budget.append((rec["question_id"], tok))
        if comb > total_budget:
            combined_over_budget.append((rec["question_id"], comb))

        build_icg_v2_schema(rec["arm_1_name"], rec["arm_2_name"], rec["required_statistics"], input_format=mode)
        msgs = build_icg_v2_messages(rec, ctx["context_text"], input_format=mode, input_mode="excerpt")
        if len(msgs) != 2 or msgs[0]["role"] != "system" or msgs[1]["role"] != "user":
            raise RuntimeError(f"Malformed messages on {rec['question_id']}")

        perf = gold_record_as_perfect_prediction(rec, input_format=mode)
        sc = score_icg_v7_question(
            perf, rec, context_text=None, delivered_blocks=None, input_format=mode
        )
        if not (sc["valid_structure"] and sc["strict_core_em"] == 1 and sc["full_attribution_em"] == 1):
            raise RuntimeError(f"Self-score failed on {rec['question_id']}: {sc}")
        self_scores.append(sc)

    if over_budget or combined_over_budget:
        raise RuntimeError(
            f"Budget overflow detected in mode={mode}: ctx_over={over_budget[:5]}, combined_over={combined_over_budget[:5]}"
        )

    agg = aggregate_icg_v7(self_scores)
    summary = {
        "split_file": Path(split_path).name,
        "cohort": data.get("cohort"),
        "mode": mode,
        "comparison_scope": contexts[records[0]["question_id"]]["comparison_scope"] if records else None,
        "tokenizer_backend": tokenizer_backend_name(),
        "total_budget": total_budget,
        "chat_template_margin_tokens": CHAT_TEMPLATE_MARGIN_TOKENS,
        "allow_sd_derivation": False,
        "processed_questions": len(records),
        "context_over_budget_count": len(over_budget),
        "combined_over_budget_count": len(combined_over_budget),
        "context_tokens": {
            "min": min(ctx_lens) if ctx_lens else 0,
            "mean": round(sum(ctx_lens) / len(ctx_lens), 2) if ctx_lens else 0,
            "median": sorted(ctx_lens)[len(ctx_lens) // 2] if ctx_lens else 0,
            "max": max(ctx_lens) if ctx_lens else 0,
        },
        "combined_prompt_tokens": {
            "min": min(combined_lens) if combined_lens else 0,
            "mean": round(sum(combined_lens) / len(combined_lens), 2) if combined_lens else 0,
            "median": sorted(combined_lens)[len(combined_lens) // 2] if combined_lens else 0,
            "max": max(combined_lens) if combined_lens else 0,
        },
        "self_score_sanity": agg["headline"],
        "v1_compat_sanity": agg["v1_compat_subset"],
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"contexts_{mode}.json").write_text(
            json.dumps({"cohort": data.get("cohort"), "mode": mode, "contexts": contexts}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (output_dir / f"dry_run_summary_{mode}.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="ICG Benchmark v7 Zero-GPU context builder & dry-run validator.")
    ap.add_argument("--split", choices=("dev_54", "locked_70"), default="dev_54")
    ap.add_argument("--mode", choices=SUPPORTED_MODES, default="coord_row")
    ap.add_argument("--total-budget", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--allow-locked-70-oneshot", action="store_true", help="Required guard to access locked_70 split.")
    args = ap.parse_args()

    split_path = DEFAULT_LOCKED_JSON if args.split == "locked_70" else DEFAULT_DEV_JSON
    summary = dry_run_split(
        split_path,
        mode=args.mode,
        total_budget=args.total_budget,
        limit=args.limit,
        output_dir=args.output_dir,
        allow_locked_70_oneshot=args.allow_locked_70_oneshot,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
