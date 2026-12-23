"""Structural Chunker (Coord-Row + Small-to-Big), Abstract Query Enricher, and 2K/4K/8K Budget Packer."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Mapping, Sequence

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text)) if text else 0

except ImportError:

    def count_tokens(text: str) -> int:
        return len(re.findall(r"\w+|[^\w\s]", text)) if text else 0


PAREN_ABBR_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9\-\s/]{2,60}?)\s*\(\s*(?:[^();]{0,30};\s*)?([A-Za-z][A-Za-z0-9\-/]{1,15})\s*\)"
)
GROUP_LABEL_RE = re.compile(
    r"\b(Group\s+[A-Z0-9]+|Arm\s+[A-Z0-9]+)\s*(?:\(([^)]{2,45})\)|[:\-]?\s+([A-Z][A-Za-z0-9+\-\s/]{1,35}))"
)
DESIGN_CUE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bsplit[- ]mouth\b", "split-mouth"),
    (r"\bpaired[- ]eye\b|\bcontralateral[- ]eye\b|\bfellow[- ]eye\b", "paired-eye contralateral"),
    (r"\bparallel[- ]group\b", "parallel-group"),
    (r"\bintention[- ]to[- ]treat\b|\bITT\b", "intention-to-treat ITT"),
    (r"\bper[- ]protocol\b|\bPP\b", "per-protocol PP"),
    (r"\brandomi[zs]ed\b", "randomized allocation"),
)
NON_BIBR_XREF = {"table", "fig", "sec", "app"}
NUMBER_ONLY_RE = re.compile(r"^[+−\-]?\d+(?:[.,]\d+)?(?:\s*[±(]\s*[+−\-]?\d+(?:[.,]\d+)?(?:\s*[-–−,]\s*[+−\-]?\d+(?:[.,]\d+)?)?\s*\)?)?(?:\s*%|[*†‡a-z])?$")


def clean_ws(text: str | None) -> str:
    return " ".join((text or "").split())


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", clean_ws(text))
    return [p for p in parts if p]


def _compress_runs(nums: Sequence[int]) -> list[str]:
    if not nums:
        return []
    ordered = sorted(set(nums))
    runs: list[str] = []
    start = end = ordered[0]
    for x in ordered[1:]:
        if x == end + 1:
            end = x
        else:
            runs.append(f"{start}" if start == end else f"{start}-{end}")
            start = end = x
    runs.append(f"{start}" if start == end else f"{start}-{end}")
    return runs


@dataclass
class Chunk:
    """Single retrievable prose or Small-to-Big table unit with dual ID lineage."""

    chunk_id: str
    kind: str
    section_role: str
    section_path: str
    order_index: int
    search_text: str
    payload_text: str
    token_count: int
    node_ids: tuple[str, ...]
    short_ids: tuple[str, ...]
    table_compact: dict[str, Any] | None = None
    xref_targets: tuple[str, ...] = ()


@dataclass
class PaperBundle:
    """Chunked paper with bidirectional global <-> compact ID maps and Title/Abstract metadata."""

    pmid: str
    title_text: str
    abstract_text: str
    chunks: list[Chunk]
    nid_to_short: dict[str, str]
    short_to_nid: dict[str, str]
    cell_rc_to_nid: dict[tuple[str, int, int], str] = field(default_factory=dict)


def _table_wrap_to_compact(
    tw: dict[str, Any],
    tid: str,
    nid_to_short: dict[str, str],
    cell_rc_to_nid: dict[tuple[str, int, int], str],
) -> dict[str, Any]:
    """Build compact intermediate table structure with 100% lossless cell & inverse-header coordinates."""
    caption_raw = tw.get("caption")
    cap_txt = caption_raw.get("text") if isinstance(caption_raw, dict) else (caption_raw or "")
    notes_out = []
    for n in tw.get("notes") or []:
        ntxt = clean_ws(n.get("text"))
        if ntxt:
            nsid = nid_to_short.get(n.get("node_id") or "", "")
            notes_out.append({"id": nsid or "fn", "label": clean_ws(n.get("label")), "text": ntxt})

    tables_out = []
    for tbl in tw.get("tables") or []:
        coord_by_nid: dict[str, list[int]] = {}
        for c in tbl.get("cells") or []:
            r, col = int(c.get("row", 0)), int(c.get("column", 0))
            nid = c.get("node_id")
            if nid:
                coord_by_nid[nid] = [r, col]
                cell_rc_to_nid[(tid, r, col)] = nid

        col_hdr_sig_by_col: dict[int, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
        row_hdr_sig_by_row: dict[int, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
        explicit_overrides: list[dict[str, Any]] = []
        cells_out: list[dict[str, Any]] = []

        for c in tbl.get("cells") or []:
            r, col = int(c.get("row", 0)), int(c.get("column", 0))
            c_obj: dict[str, Any] = {
                "r": r,
                "c": col,
                "kind": c.get("kind") or "td",
                "text": clean_ws(c.get("text")),
            }
            if (c.get("rowspan") or 1) > 1:
                c_obj["rs"] = int(c["rowspan"])
            if (c.get("colspan") or 1) > 1:
                c_obj["cs"] = int(c["colspan"])
            cells_out.append(c_obj)

            h = c.get("headers") or {}
            col_refs = []
            for hk in ("column_candidates", "unmarked_first_row_candidates"):
                for v in h.get(hk) or []:
                    rc = coord_by_nid.get(v)
                    col_refs.append((hk, tuple(rc) if rc is not None else v))
            if col_refs:
                col_hdr_sig_by_col[col][tuple(col_refs)].append(r)

            row_refs = []
            for v in h.get("row_candidates") or []:
                rc = coord_by_nid.get(v)
                row_refs.append(tuple(rc) if rc is not None else v)
            if row_refs:
                row_hdr_sig_by_row[r][tuple(row_refs)].append(col)

            exp_refs = [coord_by_nid.get(v, v) for v in (h.get("explicit") or [])]
            if exp_refs:
                explicit_overrides.append({"rc": [r, col], "explicit": exp_refs})

        col_headers_inv = [
            {"c": col, "rows": _compress_runs(r_list), "hdr": [list(rc) if isinstance(rc, tuple) else rc for (_, rc) in sig]}
            for col in sorted(col_hdr_sig_by_col)
            for sig, r_list in col_hdr_sig_by_col[col].items()
        ]
        row_headers_inv = [
            {"r": r, "cols": _compress_runs(c_list), "hdr": [list(rc) if isinstance(rc, tuple) else rc for rc in sig]}
            for r in sorted(row_hdr_sig_by_row)
            for sig, c_list in row_hdr_sig_by_row[r].items()
        ]

        t_obj: dict[str, Any] = {
            "rows": tbl.get("row_count"),
            "cols": tbl.get("column_count"),
            "cells": cells_out,
        }
        if col_headers_inv:
            t_obj["col_headers"] = col_headers_inv
        if row_headers_inv:
            t_obj["row_headers"] = row_headers_inv
        if explicit_overrides:
            t_obj["explicit_headers"] = explicit_overrides
        tables_out.append(t_obj)

    return {
        "kind": "table-wrap",
        "id": tid,
        "label": clean_ws(tw.get("label")),
        "caption": clean_ws(cap_txt),
        "tables": tables_out,
        "notes": notes_out,
    }


DEMOGRAPHIC_CAPTION_RE = re.compile(
    r"\b(?:baseline|demographic|participant|patient|sample)\s+(?:characteristic|profile|data|feature)s?\b|"
    r"\bcharacteristics?\s+of\s+(?:the\s+)?(?:participants?|patients?|subjects?|sample)\b",
    re.I,
)
DEMOGRAPHIC_ROW_RE = re.compile(
    r"^\s*(?:age|sex|gender|male|female|men|women|ethnicity|race|white|black|asian|hispanic|caucasian|"
    r"education(?:al)?|school|university|college|marital|married|single|income|employment|employed|"
    r"unemployed|occupation|smoking|smoker|current\s+smoker|alcohol|bmi|body\s+mass\s+index|weight|height)\b",
    re.I,
)
TEST_STAT_COL_RE = re.compile(
    r"\b(?:t[- ]?value|f[- ]?value|z[- ]?value|t[- ]?stat(?:istic)?|z[- ]?stat(?:istic)?|"
    r"chi[- ]?square|χ2|degrees?\s+of\s+freedom|^df$)\b",
    re.I,
)
P_VALUE_COL_RE = re.compile(r"^\s*(?:p|p[- ]?value|p[- ]?val|sig\.?|significance)\s*[*†‡§#]?\s*$", re.I)
TOTAL_OR_DIFF_COL_RE = re.compile(
    r"^\s*(?:total|overall|all\s+(?:patients|participants|subjects)|combined)(?:\s*\([^)]*\))?\s*$|"
    r"\b(?:between[- ]?group\s+difference|mean\s+difference|difference\s+in\s+(?:ls\s+)?means?|"
    r"std\.?\s*dev(?:iation)?\s+difference|stander\s+deviation\s+difference)\b",
    re.I,
)
MISSING_VAL_RE = re.compile(r"^\s*(?:[-–—−]+|n/?a|nd|nr|\.+)?\s*$", re.I)
GENERIC_ABBR_CLAUSE_RE = re.compile(
    r"^\s*(?:SD|SE|SEM|CI|IQR|NS|NA|NR|ANOVA|MANOVA|ANCOVA|OR|RR|HR|MD|SMD|df)\s*[:=]\s*[^;]{2,45}$",
    re.I,
)
CRITICAL_NOTE_CUE_RE = re.compile(
    r"\b(?:itt|mitt|per[- ]?protocol|intent(?:ion)?[- ]to[- ]treat|eye|eyes|tooth|teeth|site|sites|"
    r"socket|sockets|patient|patients|cluster|adjusted|mmhg|logmar|n\s*=|\d+%|\d+/\d+)\b",
    re.I,
)


def prune_table_compact(
    tw_compact: Mapping[str, Any],
    *,
    query_text: str = "",
    min_tokens_to_prune: int = 0,
    is_ocr_table: bool = False,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Apply 5 safe, query-aware non-target pruning rules to a compact Coord-Row table without mutating input.

    Rules:
      1. Demographic/baseline rows in Table 1 (unless query asks for demographics/baseline).
      2. Test statistic (t/F/Z/chi2/df) & P-value columns (unless query asks for p-value/test stats).
      3. Pure generic statistical abbreviation legend footnotes (preserving unit/ITT/arm/numeric notes).
      4. Total/Overall & Between-group difference columns (preserving >=2 arm data columns; unless query asks).
      5. All-missing/dash (`-`/`NA`) data rows & columns (disabled for OCR tables to respect blank non-inference).
    """
    stats = {
        "pruned_demo_rows": 0,
        "pruned_stat_cols": 0,
        "pruned_total_diff_cols": 0,
        "pruned_empty_rows": 0,
        "pruned_empty_cols": 0,
        "pruned_boilerplate_notes": 0,
    }
    if min_tokens_to_prune > 0 and count_tokens(serialize_table_coord_row(tw_compact)) <= min_tokens_to_prune:
        return dict(tw_compact), stats

    q_low = (query_text or "").casefold()
    q_tokens = {w for w in re.findall(r"[a-z0-9]{3,}", q_low) if w not in ("the", "and", "for", "with", "from", "group", "control", "intervention")}
    allow_prune_demo = not bool(re.search(r"\b(?:baseline|age|sex|gender|ethnicity|race|education|bmi|smoking|demographic)\b", q_low))
    allow_prune_pstat = not bool(re.search(r"\b(?:p[- ]?value|significant|significance|t[- ]?value|f[- ]?value|chi[- ]?square)\b", q_low))
    allow_prune_total_diff = not bool(re.search(r"\b(?:total|overall|difference|mean\s+difference|odds\s+ratio|risk\s+ratio|effect\s+size)\b", q_low))

    cap_txt = clean_ws(tw_compact.get("caption"))
    is_demo_caption = bool(DEMOGRAPHIC_CAPTION_RE.search(cap_txt))

    new_tables: list[dict[str, Any]] = []
    for t in tw_compact.get("tables") or ():
        cells = list(t.get("cells") or ())
        if not cells:
            new_tables.append(dict(t))
            continue

        header_rows = {int(c["r"]) for c in cells if c.get("kind") == "th"}
        if not header_rows:
            header_rows = {0}
        max_col = max((int(c["c"]) + int(c.get("cs", 1)) - 1 for c in cells), default=0)

        # Build column header text lookup
        col_hdr_text: dict[int, str] = defaultdict(str)
        for c in cells:
            if int(c["r"]) in header_rows:
                for dc in range(int(c.get("cs", 1))):
                    col_hdr_text[int(c["c"]) + dc] = (col_hdr_text[int(c["c"]) + dc] + " " + clean_ws(c.get("text"))).strip()

        # Columns spanning multiple tbody columns should not be partially pruned
        tbody_spanned_cols: set[int] = set()
        for c in cells:
            if int(c["r"]) not in header_rows and int(c.get("cs", 1)) > 1:
                for dc in range(int(c["cs"])):
                    tbody_spanned_cols.add(int(c["c"]) + dc)

        drop_cols: set[int] = set()
        # Rule 2: test-stat & p-value columns
        if allow_prune_pstat:
            for col in range(1, max_col + 1):
                ht = col_hdr_text.get(col, "")
                if ht and (TEST_STAT_COL_RE.search(ht) or P_VALUE_COL_RE.match(ht)):
                    drop_cols.add(col)
                    stats["pruned_stat_cols"] += 1

        # Rule 4: Total/Overall & Between-group difference columns (only if >=2 data cols remain)
        if allow_prune_total_diff:
            cand_td_cols = []
            for col in range(1, max_col + 1):
                if col in drop_cols or col in tbody_spanned_cols:
                    continue
                ht = col_hdr_text.get(col, "")
                if ht and TOTAL_OR_DIFF_COL_RE.search(ht):
                    cand_td_cols.append(col)
            remaining_data_cols = [c for c in range(1, max_col + 1) if c not in drop_cols and c not in cand_td_cols]
            if len(remaining_data_cols) >= 2:
                for col in cand_td_cols:
                    drop_cols.add(col)
                    stats["pruned_total_diff_cols"] += 1

        # Rule 5 (columns): all-missing/dash data columns (disabled on OCR tables)
        if not is_ocr_table:
            by_col_data: dict[int, list[str]] = defaultdict(list)
            for c in cells:
                if int(c["r"]) not in header_rows and int(c["c"]) > 0:
                    by_col_data[int(c["c"])].append(clean_ws(c.get("text")))
            for col in range(1, max_col + 1):
                if col in drop_cols or col in tbody_spanned_cols:
                    continue
                vals = by_col_data.get(col, [])
                if vals and all(MISSING_VAL_RE.match(v) for v in vals):
                    if len([c for c in range(1, max_col + 1) if c not in drop_cols and c != col]) >= 2:
                        drop_cols.add(col)
                        stats["pruned_empty_cols"] += 1

        # Determine data rows to drop (Rule 1 demographic rows + Rule 5 all-missing rows)
        by_row: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for c in cells:
            by_row[int(c["r"])].append(c)

        drop_rows: set[int] = set()
        demo_row_hits: list[int] = []
        for r, rcells in sorted(by_row.items()):
            if r in header_rows:
                continue
            row_text_all = " ".join(clean_ws(c.get("text")) for c in rcells)
            # Never drop a row that overlaps with query outcome tokens
            row_toks = set(re.findall(r"[a-z0-9]{3,}", row_text_all.casefold()))
            if q_tokens and (q_tokens & row_toks):
                continue

            c0_txt = clean_ws(next((c.get("text") for c in rcells if int(c["c"]) == 0), ""))
            # Rule 1: demographic row
            if allow_prune_demo and c0_txt and DEMOGRAPHIC_ROW_RE.match(c0_txt):
                demo_row_hits.append(r)
                continue

            # Rule 5 (rows): all remaining data cells empty/dash (skip subheader rows that only have col 0)
            if not is_ocr_table:
                data_cells_in_row = [c for c in rcells if int(c["c"]) > 0 and int(c["c"]) not in drop_cols]
                if data_cells_in_row and all(MISSING_VAL_RE.match(clean_ws(c.get("text"))) for c in data_cells_in_row):
                    if not any(int(c.get("rs", 1)) > 1 for c in rcells):
                        drop_rows.add(r)
                        stats["pruned_empty_rows"] += 1

        # Apply Rule 1 demographic pruning (only if caption is demographic or >=3 demographic rows detected)
        if allow_prune_demo and (is_demo_caption or len(demo_row_hits) >= 3):
            for r in demo_row_hits:
                if not any(int(c.get("rs", 1)) > 1 for c in by_row[r]):
                    drop_rows.add(r)
                    stats["pruned_demo_rows"] += 1

        # Filter cells, col_headers, row_headers, explicit_headers cleanly
        kept_cells = [c for c in cells if int(c["r"]) not in drop_rows and int(c["c"]) not in drop_cols]
        kept_col_hdrs = [ch for ch in (t.get("col_headers") or ()) if int(ch["c"]) not in drop_cols]
        kept_row_hdrs = [rh for rh in (t.get("row_headers") or ()) if int(rh["r"]) not in drop_rows]
        kept_exp = [eh for eh in (t.get("explicit_headers") or ()) if int(eh["rc"][0]) not in drop_rows and int(eh["rc"][1]) not in drop_cols]

        nt = dict(t)
        nt["cells"] = kept_cells
        if kept_col_hdrs:
            nt["col_headers"] = kept_col_hdrs
        elif "col_headers" in nt:
            nt.pop("col_headers", None)
        if kept_row_hdrs:
            nt["row_headers"] = kept_row_hdrs
        elif "row_headers" in nt:
            nt.pop("row_headers", None)
        if kept_exp:
            nt["explicit_headers"] = kept_exp
        elif "explicit_headers" in nt:
            nt.pop("explicit_headers", None)
        new_tables.append(nt)

    # Rule 3: prune pure generic statistical abbreviation legend footnotes (keep all critical notes!)
    new_notes: list[dict[str, Any]] = []
    for n in tw_compact.get("notes") or ():
        ntxt = clean_ws(n.get("text"))
        if not ntxt:
            continue
        if CRITICAL_NOTE_CUE_RE.search(ntxt):
            new_notes.append(dict(n))
            continue
        clauses = [cl.strip() for cl in re.split(r"[;.]\s+", ntxt.rstrip(".")) if cl.strip()]
        if clauses and all(GENERIC_ABBR_CLAUSE_RE.match(cl) for cl in clauses):
            stats["pruned_boilerplate_notes"] += 1
            continue
        new_notes.append(dict(n))

    pruned_tw = dict(tw_compact)
    pruned_tw["tables"] = new_tables
    pruned_tw["notes"] = new_notes
    return pruned_tw, stats


def serialize_table_coord_row(
    tw_compact: Mapping[str, Any],
    row_subset: set[int] | None = None,
    *,
    prune_non_target: bool = False,
    query_text: str = "",
    is_ocr_table: bool = False,
) -> str:
    """Render compact table into lossless Coord-Row text (or query-aware 5-rule pruned Coord-Row when prune_non_target=True)."""
    if prune_non_target:
        tw_compact, _ = prune_table_compact(tw_compact, query_text=query_text, is_ocr_table=is_ocr_table)
    tid = tw_compact.get("id", "t?")
    header = f"[{tid}] {tw_compact.get('label', '')}: {tw_compact.get('caption', '')}".strip()
    lines = [header]

    for t in tw_compact.get("tables") or []:
        lines.append(f"grid: {t.get('rows')}x{t.get('cols')}")
        for ch in t.get("col_headers") or []:
            hdr_str = ", ".join(f"[{h[0]},{h[1]}]" if isinstance(h, list) else str(h) for h in ch["hdr"])
            lines.append(f"  col {ch['c']} rows({','.join(ch['rows'])}) <- {hdr_str}")
        row_hdrs = [
            rh for rh in (t.get("row_headers") or ())
            if row_subset is None or rh["r"] in row_subset
        ]
        default_row_runs: dict[str, list[int]] = defaultdict(list)
        non_default_row_hdrs: list[Mapping[str, Any]] = []
        for rh in row_hdrs:
            r_num = int(rh["r"])
            if rh["hdr"] == [[r_num, 0]]:
                default_row_runs[",".join(rh["cols"])].append(r_num)
            else:
                non_default_row_hdrs.append(rh)
        for cols_key, r_nums in default_row_runs.items():
            lines.append(f"  row_hdr default: rows({','.join(_compress_runs(r_nums))}) cols({cols_key}) <- [r,0]")
        for rh in non_default_row_hdrs:
            hdr_str = ", ".join(f"[{h[0]},{h[1]}]" if isinstance(h, list) else str(h) for h in rh["hdr"])
            lines.append(f"  row {rh['r']} cols({','.join(rh['cols'])}) <- {hdr_str}")
        for eh in t.get("explicit_headers") or []:
            if row_subset is None or eh["rc"][0] in row_subset:
                lines.append(f"  cell [{eh['rc'][0]},{eh['rc'][1]}] explicit <- {eh['explicit']}")

        by_row: dict[int, list[str]] = defaultdict(list)
        for c in t.get("cells") or []:
            if row_subset is not None and c["r"] not in row_subset:
                continue
            tags = []
            if c.get("kind") and c["kind"] != "td":
                tags.append(str(c["kind"]))
            if c.get("rs", 1) > 1:
                tags.append(f"rs={c['rs']}")
            if c.get("cs", 1) > 1:
                tags.append(f"cs={c['cs']}")
            tag_s = f"({' '.join(tags)})" if tags else ""
            by_row[int(c["r"])].append(f"[{c['r']},{c['c']}]{tag_s} {clean_ws(c.get('text'))}")
        for r_idx in sorted(by_row):
            lines.append(f"  r{r_idx}: " + " | ".join(by_row[r_idx]))

    for n in tw_compact.get("notes") or []:
        lines.append(f"  [{n.get('id', 'fn')}] {n.get('text', '')}")
    return "\n".join(lines)


def build_table_search_index(tw_compact: Mapping[str, Any], section_path: str, max_tokens: int = 400) -> str:
    """Build Small retrieval text (<= max_tokens) from sec path + caption + th headers + notes + non-numeric row labels."""
    parts = [f"[{section_path} | {tw_compact.get('id', '')}]"]
    label_cap = f"{tw_compact.get('label', '')}: {tw_compact.get('caption', '')}".strip(": ")
    if label_cap:
        parts.append(label_cap)

    th_texts: list[str] = []
    label_texts: list[str] = []
    for t in tw_compact.get("tables") or []:
        for c in t.get("cells") or []:
            txt = clean_ws(c.get("text"))
            if not txt:
                continue
            if c.get("kind") == "th":
                th_texts.append(txt)
            elif c.get("c") == 0 or not NUMBER_ONLY_RE.match(txt):
                label_texts.append(txt)

    if th_texts:
        parts.append("Headers: " + " | ".join(dict.fromkeys(th_texts)))
    if label_texts:
        parts.append("Rows: " + " | ".join(dict.fromkeys(label_texts)))
    for n in tw_compact.get("notes") or []:
        parts.append(f"Note {n.get('id', '')}: {n.get('text', '')}")

    combined = "\n".join(parts)
    if count_tokens(combined) <= max_tokens:
        return combined
    trimmed = "\n".join(parts[:3])
    note_lines = "\n".join(parts[4:]) if len(parts) > 4 else ""
    base_tok = count_tokens(trimmed + "\n" + note_lines)
    if label_texts and base_tok < max_tokens:
        kept_rows: list[str] = []
        for lbl in dict.fromkeys(label_texts):
            cand = trimmed + "\nRows: " + " | ".join([*kept_rows, lbl]) + ("\n" + note_lines if note_lines else "")
            if count_tokens(cand) > max_tokens:
                break
            kept_rows.append(lbl)
        out = trimmed
        if kept_rows:
            out += "\nRows: " + " | ".join(kept_rows)
        if note_lines:
            out += "\n" + note_lines
        return out
    words = combined.split()
    while words and count_tokens(" ".join(words)) > max_tokens:
        words.pop()
    return " ".join(words)


def split_table_row_blocks(
    tw_compact: Mapping[str, Any],
    max_tokens: int,
    query_terms: Sequence[str] = (),
) -> list[str]:
    """Split an oversized Coord-Row table into budget-fitting row blocks duplicating header rows & notes."""
    full_text = serialize_table_coord_row(tw_compact)
    if count_tokens(full_text) <= max_tokens:
        return [full_text]

    tbl = (tw_compact.get("tables") or [None])[0]
    if tbl is None:
        return [full_text]

    cells = tbl.get("cells") or []
    header_rows = {int(c["r"]) for c in cells if c.get("kind") == "th"}
    all_rows = sorted({int(c["r"]) for c in cells})
    data_rows = [r for r in all_rows if r not in header_rows]
    if not data_rows:
        return [full_text]

    blocks: list[tuple[float, str]] = []
    idx = 0
    q_low = [q.casefold() for q in query_terms if len(q) >= 2]
    while idx < len(data_rows):
        current_rows: list[int] = []
        while idx < len(data_rows):
            candidate_rows = set(header_rows) | set(current_rows) | {data_rows[idx]}
            rendered = serialize_table_coord_row(tw_compact, row_subset=candidate_rows)
            if count_tokens(rendered) > max_tokens and current_rows:
                break
            current_rows.append(data_rows[idx])
            idx += 1
            if count_tokens(rendered) > max_tokens:
                break
        final_set = set(header_rows) | set(current_rows)
        final_text = serialize_table_coord_row(tw_compact, row_subset=final_set)
        low_text = final_text.casefold()
        overlap = sum(1.0 for term in q_low if term in low_text)
        blocks.append((overlap, final_text))

    if q_low:
        blocks.sort(key=lambda item: item[0], reverse=True)
    return [b[1] for b in blocks]


def chunk_paper(
    doc: Mapping[str, Any],
    body_roles: Mapping[str, str] | None = None,
    sub_roles: Mapping[str, str] | None = None,
    *,
    merge_target: int = 200,
    max_chunk_tokens: int = 450,
    sentence_overlap: int = 1,
    table_index_max_tokens: int = 400,
) -> PaperBundle:
    """Convert parsed PMID*.json into Small-to-Big prose & Coord-Row table chunks preserving sec boundaries."""
    body_roles = body_roles or {}
    pmid = str(doc.get("pmid") or "")
    title_text = clean_ws((doc.get("title") or {}).get("normalized_text") or (doc.get("title") or {}).get("text"))

    nid_to_short: dict[str, str] = {}
    short_to_nid: dict[str, str] = {}
    cell_rc_to_nid: dict[tuple[str, int, int], str] = {}
    counters: dict[str, int] = defaultdict(int)

    def alloc_short(prefix: str, nid: str | None) -> str:
        counters[prefix] += 1
        sid = f"{prefix}{counters[prefix]}"
        if nid:
            nid_to_short[nid] = sid
            short_to_nid[sid] = nid
        return sid

    def pre_assign(blocks: Sequence[Mapping[str, Any]] | None) -> None:
        for b in blocks or ():
            k = b.get("kind")
            nid = b.get("node_id")
            if k == "sec":
                alloc_short("s", nid)
                pre_assign(b.get("blocks"))
            elif k == "p":
                alloc_short("p", nid)
                pre_assign(b.get("blocks"))
            elif k == "table-wrap":
                alloc_short("t", nid)
                for n in b.get("notes") or ():
                    if clean_ws(n.get("text")):
                        alloc_short("n", n.get("node_id"))

    for reg in doc.get("regions") or ():
        if reg.get("xml_tag") != "back" and reg.get("kind") != "back":
            pre_assign(reg.get("blocks"))

    chunks: list[Chunk] = []
    abs_paras: list[str] = []
    order_counter = 0

    def emit_prose_group(
        paras: list[tuple[str, str, str, tuple[str, ...]]],
        role: str,
        sec_path: str,
    ) -> None:
        nonlocal order_counter
        if not paras:
            return
        hdr_budget = count_tokens(f"[{sec_path} | p999,p1000]") + 24
        body_cap = max(160, max_chunk_tokens - hdr_budget)
        expanded: list[tuple[str, str, str, tuple[str, ...]]] = []

        def _force_split_long(long_text: str) -> list[str]:
            words = long_text.split()
            pieces: list[str] = []
            wbuf: list[str] = []
            for w in words:
                cand = " ".join([*wbuf, w])
                if wbuf and count_tokens(cand) > body_cap:
                    pieces.append(" ".join(wbuf))
                    overlap_w = wbuf[-25:] if len(wbuf) > 25 else []
                    wbuf = [*overlap_w, w]
                else:
                    wbuf.append(w)
            if wbuf:
                pieces.append(" ".join(wbuf))
            return pieces

        for nid, sid, txt, xrefs in paras:
            if count_tokens(txt) <= body_cap:
                expanded.append((nid, sid, txt, xrefs))
            else:
                sents = []
                for raw_sent in split_sentences(txt):
                    if count_tokens(raw_sent) > body_cap:
                        sents.extend(_force_split_long(raw_sent))
                    else:
                        sents.append(raw_sent)
                buf: list[str] = []
                for sent in sents:
                    cand = " ".join([*buf, sent])
                    if buf and count_tokens(cand) > body_cap:
                        expanded.append((nid, sid, " ".join(buf), xrefs))
                        buf = buf[-sentence_overlap:] + [sent] if sentence_overlap and count_tokens(buf[-1]) < body_cap // 2 else [sent]
                    else:
                        buf.append(sent)
                if buf:
                    expanded.append((nid, sid, " ".join(buf), xrefs))

        grouped: list[list[tuple[str, str, str, tuple[str, ...]]]] = []
        cur: list[tuple[str, str, str, tuple[str, ...]]] = []
        cur_tok = 0
        for item in expanded:
            it_tok = count_tokens(item[2])
            if not cur:
                cur = [item]
                cur_tok = it_tok
            elif cur_tok < merge_target and cur_tok + it_tok + hdr_budget <= max_chunk_tokens:
                cur.append(item)
                cur_tok += it_tok
            else:
                grouped.append(cur)
                cur = [item]
                cur_tok = it_tok
        if cur:
            grouped.append(cur)

        for grp in grouped:
            sids = tuple(dict.fromkeys(x[1] for x in grp))
            nids = tuple(dict.fromkeys(x[0] for x in grp))
            xrefs = tuple(dict.fromkeys(xr for x in grp for xr in x[3]))
            body_lines = [f"[{x[1]}] {x[2]}" for x in grp]
            header = f"[{sec_path} | {','.join(sids)}]"
            full_text = header + "\n" + "\n".join(body_lines)
            order_counter += 1
            chunks.append(
                Chunk(
                    chunk_id=f"c_{order_counter}",
                    kind="prose",
                    section_role=role,
                    section_path=sec_path,
                    order_index=order_counter,
                    search_text=full_text,
                    payload_text=full_text,
                    token_count=count_tokens(full_text),
                    node_ids=nids,
                    short_ids=sids,
                    xref_targets=xrefs,
                )
            )

    def walk_container(blocks: Sequence[Mapping[str, Any]], role: str, path_parts: list[str]) -> None:
        nonlocal order_counter
        pending_paras: list[tuple[str, str, str, tuple[str, ...]]] = []

        def flush() -> None:
            if pending_paras:
                emit_prose_group(pending_paras, role, " > ".join(path_parts))
                pending_paras.clear()

        for b in blocks:
            k = b.get("kind")
            nid = b.get("node_id") or ""
            if k == "p":
                txt = clean_ws(b.get("normalized_text") or b.get("text"))
                if txt:
                    if role == "Abstract":
                        abs_paras.append(txt)
                    sid = nid_to_short.get(nid, nid)
                    xrefs = tuple(
                        nid_to_short.get(tn["node_id"], tn["node_id"])
                        for inl in (b.get("inline") or ())
                        if inl.get("xml_tag") == "xref"
                        and (inl.get("attributes") or {}).get("ref-type", "") in NON_BIBR_XREF
                        for tgt in (inl.get("targets") or ())
                        for tn in (tgt.get("nodes") or ())
                        if tn.get("node_id")
                    )
                    pending_paras.append((nid, sid, txt, xrefs))
                if b.get("blocks"):
                    flush()
                    walk_container(b.get("blocks") or (), role, path_parts)
            elif k == "sec":
                flush()
                sec_title = clean_ws(b.get("title")) or "Section"
                next_role = body_roles.get(nid) or role
                if next_role == "Body-other" and b.get("is_body_top_level"):
                    low = sec_title.lower()
                    if "conclusion" in low:
                        next_role = "Conclusion"
                    elif "summary" in low:
                        next_role = "Introduction"
                next_path = [*path_parts, sec_title] if not (len(path_parts) == 1 and path_parts[0] == sec_title) else path_parts
                walk_container(b.get("blocks") or (), next_role, next_path)
            elif k == "table-wrap":
                flush()
                if b.get("tables"):
                    tid = nid_to_short.get(nid, nid)
                    tw_comp = _table_wrap_to_compact(b, tid, nid_to_short, cell_rc_to_nid)
                    payload = serialize_table_coord_row(tw_comp)
                    sec_path = " > ".join(path_parts)
                    search_txt = build_table_search_index(tw_comp, sec_path, max_tokens=table_index_max_tokens)
                    note_nids = [n.get("node_id") for n in (b.get("notes") or ()) if n.get("node_id") and clean_ws(n.get("text"))]
                    order_counter += 1
                    chunks.append(
                        Chunk(
                            chunk_id=f"c_{order_counter}",
                            kind="table",
                            section_role=role,
                            section_path=sec_path,
                            order_index=order_counter,
                            search_text=search_txt,
                            payload_text=payload,
                            token_count=count_tokens(payload),
                            node_ids=tuple(dict.fromkeys([nid, *note_nids])),
                            short_ids=(tid,),
                            table_compact=tw_comp,
                        )
                    )

        flush()

    for reg in doc.get("regions") or ():
        tag = reg.get("xml_tag") or reg.get("region") or ""
        if tag == "back" or reg.get("kind") == "back":
            continue
        if reg.get("region") == "abstract":
            walk_container(reg.get("blocks") or (), "Abstract", ["Abstract"])
        elif tag == "floats-group":
            walk_container(reg.get("blocks") or (), "floats-group", ["Tables/Floats"])
        else:
            walk_container(reg.get("blocks") or (), "Introduction", ["Body"])

    return PaperBundle(
        pmid=pmid,
        title_text=title_text,
        abstract_text="\n".join(abs_paras),
        chunks=chunks,
        nid_to_short=nid_to_short,
        short_to_nid=short_to_nid,
        cell_rc_to_nid=cell_rc_to_nid,
    )


def extract_abstract_aliases(title_text: str, abstract_text: str) -> dict[str, Any]:
    """Method #1: Extract parenthetical abbreviation pairs & study-design cues from Title+Abstract (0 LLM tokens)."""
    joined = f"{title_text}\n{abstract_text}"
    full_to_abbr: dict[str, list[str]] = defaultdict(list)
    abbr_set: list[str] = []

    for full_raw, abbr_raw in PAREN_ABBR_RE.findall(joined):
        full_clean = clean_ws(full_raw)
        abbr_clean = abbr_raw.strip()
        if len(abbr_clean) < 2 or abbr_clean.isdigit():
            continue
        full_to_abbr[full_clean.casefold()].append(abbr_clean)
        abbr_set.append(abbr_clean)

    for grp, desc_a, desc_b in GROUP_LABEL_RE.findall(joined):
        desc = clean_ws(desc_a or desc_b)
        if desc:
            full_to_abbr[desc.casefold()].append(grp.strip())
            abbr_set.append(grp.strip())

    design_cues: list[str] = []
    for pat, label in DESIGN_CUE_PATTERNS:
        if re.search(pat, joined, re.I):
            design_cues.append(label)

    return {
        "full_to_abbr": {k: list(dict.fromkeys(v)) for k, v in full_to_abbr.items()},
        "all_abbrs": list(dict.fromkeys(abbr_set)),
        "design_cues": list(dict.fromkeys(design_cues)),
    }


def _match_aliases(target_texts: Sequence[str], alias_info: Mapping[str, Any]) -> list[str]:
    matched: list[str] = []
    full_map: Mapping[str, Sequence[str]] = alias_info.get("full_to_abbr", {})
    all_abbrs: Sequence[str] = alias_info.get("all_abbrs", ())
    joined = " ".join(target_texts).casefold()
    for full_phrase, abbrs in full_map.items():
        words = [w for w in re.findall(r"[a-z0-9]{3,}", full_phrase) if w not in ("with", "without", "and", "the", "for")]
        if full_phrase in joined or (words and sum(w in joined for w in words) >= min(2, len(words))):
            matched.extend(abbrs)
    for abbr in all_abbrs:
        if re.search(rf"\b{re.escape(abbr)}\b", " ".join(target_texts)):
            matched.append(abbr)
    return list(dict.fromkeys(matched))


def build_queries(
    question_text: str,
    *,
    outcome: str = "",
    when: str = "",
    arm_1: str = "",
    arm_2: str = "",
    condition: str = "",
    title_text: str = "",
    abstract_text: str = "",
) -> dict[str, str]:
    """Construct Single Query and Title+Abstract-enriched Multi-Query (Q_outcome, Q_design)."""
    alias_info = extract_abstract_aliases(title_text, abstract_text) if (title_text or abstract_text) else {}
    outcome_aliases = _match_aliases([outcome], alias_info) if outcome else []
    arm_aliases = _match_aliases([arm_1, arm_2], alias_info) if (arm_1 or arm_2) else []
    design_cues = list(alias_info.get("design_cues", ()))

    q_outcome_parts = [p for p in (outcome, when, arm_1, arm_2, condition, *outcome_aliases, *arm_aliases, "table results mean SD median IQR") if p]
    q_design_parts = [
        p
        for p in (
            arm_1,
            arm_2,
            condition,
            *arm_aliases,
            *design_cues,
            "unit of analysis patient eye tooth site randomized allocation intention-to-treat per-protocol sample size",
        )
        if p
    ]
    return {
        "single": clean_ws(question_text),
        "q_outcome": clean_ws(" ".join(dict.fromkeys(q_outcome_parts))),
        "q_design": clean_ws(" ".join(dict.fromkeys(q_design_parts))),
        "matched_aliases": ", ".join(dict.fromkeys([*outcome_aliases, *arm_aliases])),
        "design_cues": ", ".join(design_cues),
    }


def rrf_fuse(
    ranked_lists: Sequence[tuple[float, Sequence[str]]],
    *,
    k: int = 60,
) -> dict[str, float]:
    """Compute weighted Reciprocal Rank Fusion scores across ranked chunk_id lists."""
    scores: dict[str, float] = defaultdict(float)
    for weight, chunk_ids in ranked_lists:
        for rank, cid in enumerate(chunk_ids, start=1):
            scores[cid] += weight / (k + rank)
    return dict(scores)


def delivered_cells(context_text: str) -> set[tuple[str, int, int]]:
    """Read cell definitions, excluding coordinates mentioned only by header links."""
    cells: set[tuple[str, int, int]] = set()
    for block in context_text.split("\n\n"):
        lines = block.splitlines()
        if not lines:
            continue
        table = re.match(r"^\[(t\d+)\]", lines[0])
        if not table:
            continue
        for line in lines[1:]:
            row = re.match(r"^  r(\d+): (.*)$", line)
            if row:
                cells.update(
                    (table[1], int(r), int(c))
                    for r, c in re.findall(r"(?:^| \| )\[(\d+),(\d+)\]", row[2])
                    if r == row[1]
                )
    return cells


def pack_context(
    bundle: PaperBundle,
    outcome_scores: Mapping[str, float],
    design_scores: Mapping[str, float] | None = None,
    *,
    total_budget: int = 4096,
    prompt_overhead: int = 550,
    methods_min_chunks: int = 1,
    query_terms: Sequence[str] = (),
) -> dict[str, Any]:
    """Pack Title + protected Methods quota + highest-scored chunks within token budget, then re-order."""
    design_scores = design_scores or outcome_scores
    max_ctx_tokens = max(256, total_budget - prompt_overhead)

    title_block = f"[Title | PMID{bundle.pmid}] {bundle.title_text}"
    title_tokens = count_tokens(title_block)
    remaining = max_ctx_tokens - title_tokens

    selected_texts: dict[str, tuple[int, str, tuple[str, ...]]] = {}

    def try_add_chunk(chunk: Chunk, allow_table_split: bool = True) -> bool:
        nonlocal remaining
        if chunk.chunk_id in selected_texts:
            return True
        join_margin = 4
        if chunk.token_count + join_margin <= remaining:
            selected_texts[chunk.chunk_id] = (chunk.order_index, chunk.payload_text, chunk.node_ids)
            remaining -= chunk.token_count + 2
            return True
        if allow_table_split and chunk.kind == "table" and chunk.table_compact is not None and remaining >= 200:
            blocks = split_table_row_blocks(chunk.table_compact, max_tokens=remaining - join_margin, query_terms=query_terms)
            if blocks:
                block_tokens = count_tokens(blocks[0])
                if block_tokens + join_margin <= remaining:
                    selected_texts[chunk.chunk_id] = (chunk.order_index, blocks[0], chunk.node_ids)
                    remaining -= block_tokens + 2
                    return True
        return False

    methods_chunks = [c for c in bundle.chunks if c.section_role == "Methods"]
    methods_chunks.sort(key=lambda c: (-design_scores.get(c.chunk_id, 0.0), c.order_index))
    protected_added = 0
    for mc in methods_chunks:
        if protected_added >= methods_min_chunks:
            break
        if try_add_chunk(mc, allow_table_split=False):
            protected_added += 1

    ranked_all = sorted(bundle.chunks, key=lambda c: (-outcome_scores.get(c.chunk_id, 0.0), c.order_index))
    for chunk in ranked_all:
        if remaining < 80:
            break
        added = try_add_chunk(chunk, allow_table_split=True)
        if added and chunk.kind == "table":
            tid = chunk.short_ids[0] if chunk.short_ids else ""
            if tid:
                citing = [
                    p
                    for p in ranked_all
                    if p.kind == "prose" and tid in p.xref_targets and p.chunk_id not in selected_texts
                ]
                if citing and citing[0].token_count <= remaining:
                    try_add_chunk(citing[0], allow_table_split=False)

    ordered_parts = [title_block]
    packed_node_ids: set[str] = set()
    for _, txt, nids in sorted(selected_texts.values(), key=lambda item: item[0]):
        ordered_parts.append(txt)
        packed_node_ids.update(nids)

    context_text = "\n\n".join(ordered_parts)
    return {
        "pmid": bundle.pmid,
        "total_budget": total_budget,
        "max_context_tokens": max_ctx_tokens,
        "actual_context_tokens": count_tokens(context_text),
        "chunks_selected": len(selected_texts),
        "methods_protected": protected_added,
        "packed_node_ids": sorted(packed_node_ids),
        "packed_cells": sorted(delivered_cells(context_text)),
        "ranked_chunk_ids": [chunk.chunk_id for chunk in ranked_all],
        "selected_chunk_ids": list(selected_texts),
        "context_text": context_text,
    }


def pack_oracle_context(bundle: PaperBundle, required_node_ids: Iterable[str]) -> dict[str, Any]:
    """Select exact chunks covering ground-truth source/unit/arm/time nodes in natural document order."""
    req = set(required_node_ids)
    cell_table_nids: set[str] = set()
    for (tid, _r, _c), nid in bundle.cell_rc_to_nid.items():
        if nid in req and tid in bundle.short_to_nid:
            cell_table_nids.add(bundle.short_to_nid[tid])
    all_target_nids = req | cell_table_nids

    chosen = [c for c in bundle.chunks if set(c.node_ids) & all_target_nids]
    title_block = f"[Title | PMID{bundle.pmid}] {bundle.title_text}"
    parts = [title_block, *[c.payload_text for c in sorted(chosen, key=lambda c: c.order_index)]]
    ctx = "\n\n".join(parts)
    return {
        "pmid": bundle.pmid,
        "chunks_selected": len(chosen),
        "actual_context_tokens": count_tokens(ctx),
        "packed_node_ids": sorted({nid for c in chosen for nid in c.node_ids}),
        "context_text": ctx,
    }
