"""Comprehensive Table Structure EDA across ICG Dev 93 (+26 TeleOCR) and Yun 110-paper (656-question) corpora.

Read-only on all pre-existing repository files. Writes JSON summary to 06_reproductions/evidence-linker-v1/results/table_eda_summary.json.
"""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ATTR_DIR = PROJECT / "06_reproductions" / "attribution-eval-v1"
PARSED_DEV_93 = PROJECT / "05_outputs" / "02_논문파싱_및_구조화" / "papers"
OCR_ENRICHED_93 = PROJECT / "06_reproductions" / "image-table-ocr-26" / "jats-enriched" / "papers"
YUN_JSONL = PROJECT / "06_reproductions" / "paper-aligned-v2" / "prepared" / "yun.jsonl"
YUN_XML_DIR = PROJECT / "06_reproductions" / "yun-2024" / "upstream" / "evaluation" / "data" / "abstract_and_results_xml_files"
OUT_JSON = HERE / "results" / "table_eda_summary.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ATTR_DIR))

from canonical_normalizer import (
    INLINE_N_RE,
    canonicalize_document,
    clean_ws,
    parse_yun_xml_preserving_tables,
)
from rag_pipeline import _table_wrap_to_compact, count_tokens, serialize_table_coord_row


def pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


def dist_stats(vals: list[int | float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0}
    s = sorted(vals)
    n = len(s)
    def q(p: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
        return s[idx]
    return {
        "count": n,
        "min": s[0],
        "p25": q(0.25),
        "median": round(statistics.median(s), 1),
        "mean": round(sum(s) / n, 1),
        "p75": q(0.75),
        "p90": q(0.90),
        "max": s[-1],
    }


def _coord_tokens_for_doc_tables(doc: dict[str, Any]) -> dict[str, int]:
    """Compute exact Coord-Row token count per table-wrap node_id (non-back regions)."""
    tok_by_tw: dict[str, int] = {}
    nid_to_short: dict[str, str] = {}
    cell_rc: dict[tuple[str, int, int], str] = {}
    t_cnt = 0
    n_cnt = 0

    def walk(blocks: list[dict[str, Any]]) -> None:
        nonlocal t_cnt, n_cnt
        for b in blocks:
            k = b.get("kind")
            if k == "table-wrap" and b.get("tables"):
                t_cnt += 1
                tid = f"t{t_cnt}"
                nid_to_short[b.get("node_id") or tid] = tid
                for n in b.get("notes") or ():
                    if clean_ws(n.get("text")):
                        n_cnt += 1
                        nid_to_short[n.get("node_id") or f"n{n_cnt}"] = f"n{n_cnt}"
                twc = _table_wrap_to_compact(b, tid, nid_to_short, cell_rc)
                txt = serialize_table_coord_row(twc)
                tok_by_tw[str(b.get("node_id") or tid)] = count_tokens(txt)
            elif b.get("blocks"):
                walk(b.get("blocks") or [])

    for reg in doc.get("regions") or ():
        if reg.get("xml_tag") != "back" and reg.get("kind") != "back":
            walk(reg.get("blocks") or [])
    return tok_by_tw


def analyze_corpus_tables(docs: list[tuple[str, dict[str, Any], dict[str, str]]], corpus_name: str) -> dict[str, Any]:
    rows_list: list[int] = []
    cols_list: list[int] = []
    cells_list: list[int] = []
    tokens_list: list[int] = []
    notes_per_tbl: list[int] = []

    header_types = Counter()
    struct_flags = Counter()
    denom_modes = Counter()
    stat_formats = Counter()
    token_buckets = Counter()
    row_buckets = Counter()
    unit_in_table = Counter()
    examples_by_type: dict[str, list[dict[str, Any]]] = {}

    total_grids = 0
    total_cells = 0
    total_merged_cells = 0
    total_numeric_cells = 0
    total_negative_cells = 0

    for doc_id, doc, body_roles in docs:
        canon = canonicalize_document(doc, body_roles=body_roles)
        tok_by_tw = _coord_tokens_for_doc_tables(doc)

        for tbl in canon["tables"]:
            total_grids += 1
            rows_list.append(tbl.row_count)
            cols_list.append(tbl.col_count)
            n_cells = len(tbl.cells)
            cells_list.append(n_cells)
            total_cells += n_cells
            total_merged_cells += tbl.merged_cell_count
            notes_per_tbl.append(len(tbl.notes))

            tok = tok_by_tw.get(tbl.table_wrap_id, 0)
            tokens_list.append(tok)

            if tok <= 500:
                token_buckets["<=500"] += 1
            elif tok <= 1000:
                token_buckets["501-1000"] += 1
            elif tok <= 1500:
                token_buckets["1001-1500"] += 1
            elif tok <= 2500:
                token_buckets["1501-2500"] += 1
            elif tok <= 3546:
                token_buckets["2501-3546"] += 1
            else:
                token_buckets[">3546 (exceeds 4K ctx)"] += 1

            if tbl.row_count <= 5:
                row_buckets["<=5 rows"] += 1
            elif tbl.row_count <= 10:
                row_buckets["6-10 rows"] += 1
            elif tbl.row_count <= 20:
                row_buckets["11-20 rows"] += 1
            elif tbl.row_count <= 35:
                row_buckets["21-35 rows"] += 1
            else:
                row_buckets[">35 rows"] += 1

            # Mutually exclusive header archetype
            has_multi_thead = tbl.has_explicit_thead and len(tbl.inferred_header_rows) >= 2
            has_colspan_in_hdr = any(c.colspan > 1 for c in tbl.cells if c.row in tbl.inferred_header_rows)
            if not tbl.has_explicit_thead:
                htype = "no_thead (inferred)"
            elif has_multi_thead and has_colspan_in_hdr:
                htype = "multi_row_merged_thead"
            elif has_multi_thead:
                htype = "multi_row_unmerged_thead"
            else:
                htype = "single_row_thead"
            header_types[htype] += 1

            # Structural traits
            has_tbody_rowspan = any(c.rowspan > 1 and c.row not in tbl.inferred_header_rows for c in tbl.cells)
            has_subheader_row = any(c.row_group == "subheader" for c in tbl.cells)
            has_bullet_subrow = any(c.norm_text.startswith("- ") or c.norm_text.startswith("•") for c in tbl.cells)
            has_notes = len(tbl.notes) > 0
            has_merged = tbl.merged_cell_count > 0
            is_ocr = tbl.status == "ocr_parsed"

            if has_merged:
                struct_flags["has_any_merged_cell"] += 1
            if has_tbody_rowspan:
                struct_flags["has_tbody_rowspan"] += 1
            if has_subheader_row:
                struct_flags["has_tbody_subheader_row"] += 1
            if has_bullet_subrow:
                struct_flags["has_indented_or_bullet_subrow"] += 1
            if has_notes:
                struct_flags["has_footnotes"] += 1
            if is_ocr:
                struct_flags["is_ocr_parsed"] += 1

            # Denominator reporting style inside table
            hdr_texts = [c.norm_text for c in tbl.cells if c.row in tbl.inferred_header_rows]
            has_hdr_n = any(INLINE_N_RE.search(t) or re.search(r"[A-Za-z]N\s*=\s*\d+", t) for t in hdr_texts)
            has_dedicated_n_col = any(re.fullmatch(r"n|sample\s+size", t.strip(), re.I) for t in hdr_texts)
            has_stub_n = any(INLINE_N_RE.search(c.norm_text) for c in tbl.cells if c.col == 0 and c.row not in tbl.inferred_header_rows)
            has_note_pop = any(re.search(r"\b(?:itt|mitt|per[- ]protocol|intent[- ]to[- ]treat|n\s*=)\b", n["text"], re.I) for n in tbl.notes)

            if has_hdr_n:
                denom_modes["n_in_col_header"] += 1
            if has_dedicated_n_col:
                denom_modes["dedicated_n_column"] += 1
            if has_stub_n:
                denom_modes["n_in_row_stub"] += 1
            if has_note_pop:
                denom_modes["pop_or_n_in_footnote"] += 1
            if not (has_hdr_n or has_dedicated_n_col or has_stub_n):
                denom_modes["no_explicit_n_in_table"] += 1

            # Stat formats & negative values
            num_cells = [c for c in tbl.cells if c.is_numeric_data]
            total_numeric_cells += len(num_cells)
            neg_cells = [c for c in num_cells if c.norm_text.startswith("-")]
            total_negative_cells += len(neg_cells)

            if any("±" in c.raw_text for c in num_cells):
                stat_formats["mean_pm_sd"] += 1
            if any(c.scope.value_role == "event_count_pct" for c in num_cells):
                stat_formats["count_pct"] += 1
            if any(re.search(r"\(\s*\d", c.norm_text) and c.scope.value_role == "mean_sd" for c in num_cells):
                stat_formats["paren_sd_or_iqr"] += 1
            if any(c.scope.value_role == "p_value" for c in tbl.cells):
                stat_formats["has_p_value_col"] += 1
            if any(c.scope.value_role == "ci" for c in tbl.cells):
                stat_formats["has_ci"] += 1
            if neg_cells:
                stat_formats["has_negative_values"] += 1

            # Unit mention inside table (caption + headers + notes)
            table_meta_txt = " ".join([tbl.caption, *hdr_texts, *(n["text"] for n in tbl.notes)])
            unit_hits = []
            for ulbl, upat in (
                ("patient", r"\b(?:patients?|participants?|subjects?|individuals?)\b"),
                ("eye", r"\b(?:eyes?|ocular|OD|OS)\b"),
                ("tooth", r"\b(?:teeth|tooth|canines?|molars?)\b"),
                ("site_or_socket", r"\b(?:sites?|sockets?|defects?|surfaces?)\b"),
                ("sample_or_facility", r"\b(?:samples?|facilities|clinics?|CHCs?|CDCs?)\b"),
            ):
                if re.search(upat, table_meta_txt, re.I):
                    unit_hits.append(ulbl)
            if not unit_hits:
                unit_in_table["no_unit_in_table_meta"] += 1
            elif len(unit_hits) > 1:
                unit_in_table["multiple_units_mixed_in_table"] += 1
            else:
                unit_in_table[unit_hits[0]] += 1

            # Collect top representative examples
            for ex_key, cond in (
                ("largest_tables", tok >= 1500),
                ("multi_row_merged_thead", htype == "multi_row_merged_thead" and tbl.col_count >= 6),
                ("tbody_rowspan", has_tbody_rowspan),
                ("no_thead", htype == "no_thead (inferred)"),
            ):
                if cond:
                    examples_by_type.setdefault(ex_key, []).append(
                        {
                            "doc_id": doc_id,
                            "label": tbl.label or tbl.short_table_id,
                            "rows": tbl.row_count,
                            "cols": tbl.col_count,
                            "cells": n_cells,
                            "merged": tbl.merged_cell_count,
                            "tokens": tok,
                            "caption": tbl.caption[:90],
                        }
                    )

    for k in examples_by_type:
        examples_by_type[k].sort(key=lambda x: x["tokens"], reverse=True)
        examples_by_type[k] = examples_by_type[k][:5]

    return {
        "corpus": corpus_name,
        "papers": len(docs),
        "total_grids": total_grids,
        "tables_per_paper_mean": round(total_grids / len(docs), 2) if docs else 0.0,
        "total_cells": total_cells,
        "total_merged_cells": total_merged_cells,
        "merged_cell_pct": pct(total_merged_cells, total_cells),
        "total_numeric_cells": total_numeric_cells,
        "total_negative_cells": total_negative_cells,
        "rows_dist": dist_stats(rows_list),
        "cols_dist": dist_stats(cols_list),
        "cells_dist": dist_stats(cells_list),
        "coord_row_tokens_dist": dist_stats(tokens_list),
        "notes_per_table_dist": dist_stats(notes_per_tbl),
        "header_types": {k: {"n": v, "pct": pct(v, total_grids)} for k, v in header_types.most_common()},
        "struct_flags": {k: {"n": v, "pct": pct(v, total_grids)} for k, v in struct_flags.most_common()},
        "denom_modes": {k: {"n": v, "pct": pct(v, total_grids)} for k, v in denom_modes.most_common()},
        "stat_formats": {k: {"n": v, "pct": pct(v, total_grids)} for k, v in stat_formats.most_common()},
        "unit_in_table": {k: {"n": v, "pct": pct(v, total_grids)} for k, v in unit_in_table.most_common()},
        "token_buckets": {k: {"n": token_buckets[k], "pct": pct(token_buckets[k], total_grids)} for k in ("<=500", "501-1000", "1001-1500", "1501-2500", "2501-3546", ">3546 (exceeds 4K ctx)")},
        "row_buckets": {k: {"n": row_buckets[k], "pct": pct(row_buckets[k], total_grids)} for k in ("<=5 rows", "6-10 rows", "11-20 rows", "21-35 rows", ">35 rows")},
        "top_examples": examples_by_type,
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # 1) ICG Dev 93 native text tables
    icg_native_docs = []
    for p in sorted(PARSED_DEV_93.glob("PMID*.json")):
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
        icg_native_docs.append((f"PMID{doc['pmid']}", doc, {}))

    # 2) ICG Dev 93 with 26 TeleOCR tables merged in
    icg_ocr_only_docs = []
    for p in sorted(OCR_ENRICHED_93.glob("PMID*.json")):
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
        # Keep only ocr_parsed tables for separate OCR EDA
        ocr_doc = {
            "pmid": doc["pmid"],
            "title": doc.get("title"),
            "regions": [],
        }
        def filter_ocr(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for b in blocks:
                if b.get("kind") == "table-wrap" and b.get("status") == "ocr_parsed":
                    out.append(b)
                elif b.get("blocks"):
                    ch = filter_ocr(b.get("blocks") or [])
                    if ch:
                        out.append({**b, "blocks": ch})
            return out
        for reg in doc.get("regions") or ():
            ch = filter_ocr(reg.get("blocks") or [])
            if ch:
                ocr_doc["regions"].append({**reg, "blocks": ch})
        if ocr_doc["regions"]:
            icg_ocr_only_docs.append((f"PMID{doc['pmid']}", ocr_doc, {}))

    # 3) Yun 110 unique papers (all 656 extraction questions)
    raw_rows = [json.loads(l) for l in YUN_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    yun_pmcids = sorted({str(r["row"]["pmcid"]) for r in raw_rows if r["task"] in ("binary_outcomes", "continuous_outcomes")})
    yun_docs = []
    yun_xml_structure_stats = Counter()
    for pmcid in yun_pmcids:
        raw = (YUN_XML_DIR / f"PMC{pmcid}.xml").read_text(encoding="utf-8")
        doc, body_roles = parse_yun_xml_preserving_tables(raw, pmcid)
        yun_docs.append((f"PMC{pmcid}", doc, body_roles))
        yun_xml_structure_stats["source_table_tags"] += len(re.findall(r"<table(?:\s|>)", raw, re.I))
        yun_xml_structure_stats["source_table_wrap_tags"] += len(re.findall(r"<table-wrap(?:\s|>)", raw, re.I))
        yun_xml_structure_stats["source_graphic_tags"] += len(re.findall(r"<graphic(?:\s|/?>)", raw, re.I))

    icg_eda = analyze_corpus_tables(icg_native_docs, "ICG Dev 93 (Native JATS)")
    ocr_eda = analyze_corpus_tables(icg_ocr_only_docs, "ICG Dev 93 (TeleOCR 26 Image Tables)")
    yun_eda = analyze_corpus_tables(yun_docs, "Yun 110 Papers (656 Questions, DOM-D-LoS Restored)")
    yun_eda["xml_raw_tag_counts"] = dict(yun_xml_structure_stats)

    result = {
        "icg_native_93": icg_eda,
        "icg_teleocr_26": ocr_eda,
        "yun_110_restored": yun_eda,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        k: {
            "papers": v["papers"],
            "total_grids": v["total_grids"],
            "rows_dist": v["rows_dist"],
            "cols_dist": v["cols_dist"],
            "tokens_dist": v["coord_row_tokens_dist"],
            "header_types": v["header_types"],
            "struct_flags": v["struct_flags"],
            "denom_modes": v["denom_modes"],
            "stat_formats": v["stat_formats"],
            "unit_in_table": v["unit_in_table"],
            "token_buckets": v["token_buckets"],
            "row_buckets": v["row_buckets"],
        }
        for k, v in result.items()
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
