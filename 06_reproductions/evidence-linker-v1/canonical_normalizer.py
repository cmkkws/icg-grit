"""Candidate 1: Canonical Table-Tree, Footnote-Scope, Yun DOM-D-LoS Restorer & XBRL 4-Axis Clinical Scope Schema.

Read-only with respect to all pre-existing repository files.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from html.parser import HTMLParser
import re
from typing import Any, Mapping, Sequence


VOID_TAGS = frozenset({"br", "hr", "col", "img", "graphic", "break"})

MINUS_CHARS_RE = re.compile(r"[\u2212\u2013\u2014\u2010\u2011]")
SPACED_THOUSANDS_RE = re.compile(r"(?<!\d)(\d{1,3})\s(\d{3})(?!\d)")
COUNT_PCT_RE = re.compile(
    r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*\(\s*(\d+(?:[.,]\d+)?)\s*%?\s*\)\s*(?:[*†‡§#a-z\^0-9]+)?\s*$",
    re.I,
)
MEAN_PM_SD_RE = re.compile(
    r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*(?:±|\+/-)\s*(\d+(?:[.,]\d+)?)\s*(?:[*†‡§#a-z\^0-9]+)?\s*$",
    re.I,
)
MEAN_PAREN_SD_RE = re.compile(
    r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*\(\s*(\d+(?:[.,]\d+)?)\s*\)(?:\s+([+-]?\d+(?:[.,]\d+)?))?\s*$"
)
PLAIN_NUMBER_RE = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*(%?)?\s*(?:[*†‡§#]+)?\s*$")
PURE_NUMBER_OR_DASH_RE = re.compile(
    r"^\s*(?:[-–—]+|n/?a|ns|[+-]?\d[\d\s.,]*(?:\s*(?:±|\+/-)\s*\d[\d.,]*)?(?:\s*\([^)]*\))?\s*%?\s*(?:[*†‡§#^a-z0-9]+)?)\s*$",
    re.I,
)
INLINE_N_RE = re.compile(r"\b[Nn]\s*=\s*(\d[\d\s,]*\d|\d)\b")
INLINE_FOOTNOTE_MARKER_RE = re.compile(r"(?:\^([a-z0-9*†‡§#]+)|([*†‡§#]+))\s*$")
NOTE_LEADING_MARKER_RE = re.compile(r"^\s*(?:\^?([*†‡§#]+)|([a-z])(?:\)|\.|\s|:))\s*", re.I)

TIMEPOINT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:before|pre[- ]?training|pre[- ]?operative|pre[- ]?treatment|baseline)\b", re.I),
    re.compile(r"\b(?:after|post[- ]?training|post[- ]?operative|post[- ]?treatment|follow[- ]?up)\b", re.I),
    re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+20\d{2}\b", re.I),
    re.compile(r"\b\d+(?:\.\d+)?\s*[- ]?(?:hour|hr|h|day|d|week|wk|w|month|mo|m|year|yr|y)s?\b", re.I),
    re.compile(r"\b(?:D\d+|T\d+(?:\s*[-–]\s*T(?:\d+|f|final))?)\b", re.I),
    re.compile(r"\b\d+(?:st|nd|rd|th)\s+(?:postoperative\s+)?(?:day|week|month|year)\b", re.I),
)

ANALYSIS_POP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mITT", re.compile(r"\bmITT\b|modified\s+intention[- ]to[- ]treat", re.I)),
    ("ITT", re.compile(r"\bITT\b|intent(?:ion)?[- ]to[- ]treat", re.I)),
    ("PP", re.compile(r"\bPP\b|per[- ]protocol", re.I)),
)

DURATION_CUE_RE = re.compile(
    r"\b(?:change\s+from\s+baseline|baseline\s+to|mean\s+change|improvement|difference\s+in|retraction|reduction|decrease|increase|delta|Δ|T\d+\s*-\s*T)\b",
    re.I,
)
INSTANT_CUE_RE = re.compile(
    r"\b(?:baseline|at\s+week\s+\d+|at\s+\d+\s*(?:week|month|day)|follow[- ]?up|post[- ]?treatment|final\s+score|postoperative\s+day)\b",
    re.I,
)

UNIT_LEXICON: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tooth", re.compile(r"\b(?:teeth|tooth|canines?|molars?|premolars?|incisors?|cuspids?)\b", re.I)),
    ("socket", re.compile(r"\b(?:sockets?|extraction\s+sites?|alveol(?:us|i))\b", re.I)),
    ("site", re.compile(r"\b(?:sites?|defects?|surfaces?|quadrants?|recession\s+sites?)\b", re.I)),
    ("eye", re.compile(r"\b(?:eyes?|ocular|fellow[- ]eye|contralateral[- ]eye|paired[- ]eye|OD|OS)\b", re.I)),
    ("sample", re.compile(r"\b(?:blood\s+samples?|specimens?|registrations?|samples?)\b", re.I)),
    ("facility", re.compile(r"\b(?:facilities|facility|clinics?|centres?|centers?|hospitals?|CHCs?|CDCs?|PHCFs?)\b", re.I)),
    ("patient", re.compile(r"\b(?:patients?|participants?|subjects?|individuals?|adults?|children|cases?)\b", re.I)),
)


def clean_ws(text: str | None) -> str:
    return " ".join((text or "").split())


def normalize_numeric_signs(text: str | None) -> str:
    """FiNER-inspired sign & digit preservation (protects Unicode minus U+2212 in C17, etc.)."""
    if not text:
        return ""
    s = clean_ws(text)
    s = MINUS_CHARS_RE.sub("-", s)
    return s


def parse_number_token(raw: str) -> float | None:
    s = normalize_numeric_signs(raw).replace(",", "")
    s = SPACED_THOUSANDS_RE.sub(r"\1\2", s)
    try:
        return float(s)
    except ValueError:
        return None


def parse_int_token(raw: str) -> int | None:
    val = parse_number_token(raw)
    if val is None or not val.is_integer():
        return None
    return int(val)


@dataclass
class ScopeSignature:
    """XBRL 4-axis inspired clinical scope tuple."""

    arm: str = ""
    entity: str = ""
    outcome: str = ""
    timepoint: str = ""
    period_phase: str = ""  # pre | post | baseline | unspecified
    analysis_population: str = "unspecified"  # ITT | mITT | PP | unspecified
    aggregation_level: str = "unspecified"  # patient | eye | tooth | site | socket | sample | facility | unspecified
    estimator_type: str = "unspecified"  # instant | duration | unspecified
    value_role: str = "unknown"  # event_count_pct | event_count | mean_sd | median_iqr | analysis_n | p_value | ci | text

    def to_dict(self) -> dict[str, str]:
        return {
            "arm": self.arm,
            "entity": self.entity,
            "outcome": self.outcome,
            "timepoint": self.timepoint,
            "period_phase": self.period_phase,
            "analysis_population": self.analysis_population,
            "aggregation_level": self.aggregation_level,
            "estimator_type": self.estimator_type,
            "value_role": self.value_role,
        }


@dataclass
class CanonicalCell:
    """Normalized 2D table cell with full header tree lineage, footnotes, OCR flags & scope."""

    node_id: str
    short_id: str
    table_id: str
    grid_index: int
    row: int
    col: int
    rowspan: int
    colspan: int
    kind: str  # th | td
    row_group: str  # thead | tbody | inferred_thead | subheader
    raw_text: str
    norm_text: str
    top_header_path: list[str] = field(default_factory=list)
    top_header_ids: list[str] = field(default_factory=list)
    left_header_path: list[str] = field(default_factory=list)
    left_header_ids: list[str] = field(default_factory=list)
    footnote_ids: list[str] = field(default_factory=list)
    footnote_texts: list[str] = field(default_factory=list)
    is_numeric_data: bool = False
    is_ocr_blank: bool = False
    ocr_flags: dict[str, Any] = field(default_factory=dict)
    parsed_numeric: dict[str, Any] = field(default_factory=dict)
    scope: ScopeSignature = field(default_factory=ScopeSignature)


@dataclass
class CanonicalTable:
    """Single canonicalized 2D grid (splitting multi-grid table-wraps cleanly)."""

    table_wrap_id: str
    grid_id: str
    short_table_id: str
    grid_index: int
    label: str
    caption: str
    section_path: str
    row_count: int
    col_count: int
    status: str  # parsed | ocr_parsed | graphic_table
    has_explicit_thead: bool
    inferred_header_rows: list[int]
    merged_cell_count: int
    notes: list[dict[str, Any]]
    ocr_meta: dict[str, Any]
    cells: list[CanonicalCell]
    cell_by_rc: dict[tuple[int, int], CanonicalCell] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Part A: Yun DOM-D-LoS XML Restorer (fixes <p>/table-wrap, wrapperless <table>, multi-grid)
# ---------------------------------------------------------------------------


class _YunDomBuilder(HTMLParser):
    def __init__(self, separate_table_footnotes: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.separate_table_footnotes = separate_table_footnotes
        self.root: dict[str, Any] = {"tag": "root", "attrs": {}, "children": []}
        self.stack: list[dict[str, Any]] = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        node = {"tag": t, "attrs": {k.lower(): v or "" for k, v in attrs}, "children": []}
        if t == "graphic" and "xlink:href" not in node["attrs"]:
            # XML serializers may bind the XLink namespace to an arbitrary prefix.
            for key, value in node["attrs"].items():
                if key.endswith(":href"):
                    decl = "xmlns:" + key.split(":", 1)[0]
                    uri = next((n["attrs"][decl] for n in [node, *reversed(self.stack)]
                                if decl in n["attrs"]), None)
                    if uri == "http://www.w3.org/1999/xlink":
                        node["attrs"]["xlink:href"] = value
                        break
        if self.separate_table_footnotes and t == "xref" and node["attrs"].get("ref-type") == "table-fn":
            node["table_footnote"] = True
        self.stack[-1]["children"].append(node)
        if t not in VOID_TAGS:
            self.stack.append(node)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i]["tag"] == t:
                del self.stack[i:]
                break

    def handle_data(self, data: str) -> None:
        if data:
            self.stack[-1]["children"].append({"tag": "#text", "text": data})


_EMBEDDED_BLOCK_TAGS = {"table-wrap", "table", "abstract", "sec"}


def _node_text_excluding_tables(node: dict[str, Any], *, exclude_tags=_EMBEDDED_BLOCK_TAGS) -> str:
    tag = node.get("tag")
    if tag == "#text":
        return node.get("text", "")
    if tag in exclude_tags:
        return ""
    parts: list[str] = []
    for ch in node.get("children", ()):
        ct = ch.get("tag")
        if ct in exclude_tags:
            continue
        if ct == "sup":
            t = _node_text_excluding_tables(ch, exclude_tags=exclude_tags).strip()
            if t:
                parts.append(f"^{t}")
        elif ct in ("break", "br"):
            parts.append(" ")
        else:
            parts.append(_node_text_excluding_tables(ch, exclude_tags=exclude_tags))
    return "".join(parts)


def _node_text_full(node: dict[str, Any], *, separate_table_footnotes: bool = False) -> str:
    tag = node.get("tag")
    if tag == "#text":
        return node.get("text", "")
    parts: list[str] = []
    for ch in node.get("children", ()):
        ct = ch.get("tag")
        if ct == "sup":
            t = _node_text_full(ch, separate_table_footnotes=separate_table_footnotes).strip()
            if t:
                parts.append(f" {t}" if separate_table_footnotes and t.startswith("^") else f"^{t}")
        elif separate_table_footnotes and ch.get("table_footnote"):
            marker = _node_text_full(ch).strip().removeprefix("^")
            if marker:
                parts.append(f" ^{marker}")
        elif ct in ("break", "br"):
            parts.append(" ")
        else:
            parts.append(_node_text_full(ch, separate_table_footnotes=separate_table_footnotes))
    return "".join(parts)


def _find_direct(node: dict[str, Any], tags: set[str]) -> list[dict[str, Any]]:
    return [c for c in node.get("children", ()) if c.get("tag") in tags]


def _find_descendants_stopping_at(node: dict[str, Any], target_tags: set[str], stop_tags: set[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ch in node.get("children", ()):
        ct = ch.get("tag")
        if ct in target_tags:
            out.append(ch)
        if ct != "#text" and ct not in stop_tags:
            out.extend(_find_descendants_stopping_at(ch, target_tags, stop_tags))
    return out


def _convert_yun_table_node(tbl_node: dict[str, Any], pmcid: str, path_prefix: str) -> dict[str, Any]:
    rows_spec: list[tuple[bool, dict[str, Any]]] = []
    for ch in tbl_node.get("children", ()):
        ct = ch.get("tag")
        if ct == "thead":
            for tr in _find_direct(ch, {"tr"}):
                rows_spec.append((True, tr))
        elif ct in ("tbody", "tfoot"):
            for tr in _find_direct(ch, {"tr"}):
                rows_spec.append((False, tr))
        elif ct == "tr":
            rows_spec.append((False, ch))

    occupied: dict[tuple[int, int], str] = {}
    cells: list[dict[str, Any]] = []
    row_to_header_nids: dict[int, list[str]] = defaultdict(list)
    col_to_header_nids: dict[int, list[str]] = defaultdict(list)
    max_cols = 0

    for r_idx, (in_thead, tr) in enumerate(rows_spec):
        c_idx = 0
        cell_nodes = _find_direct(tr, {"td", "th"})
        for cell_order, cell in enumerate(cell_nodes):
            while (r_idx, c_idx) in occupied:
                c_idx += 1
            try:
                rs = max(1, int(cell["attrs"].get("rowspan", "1") or 1))
            except ValueError:
                rs = 1
            try:
                cs = max(1, int(cell["attrs"].get("colspan", "1") or 1))
            except ValueError:
                cs = 1
            nid = f"PMC{pmcid}:{path_prefix}/{r_idx}/{c_idx}"
            is_th = in_thead or cell.get("tag") == "th"
            kind = "th" if is_th else "td"
            txt = clean_ws(_node_text_full(cell, separate_table_footnotes=True))

            for dr in range(rs):
                for dc in range(cs):
                    occupied[(r_idx + dr, c_idx + dc)] = nid
                    if is_th:
                        col_to_header_nids[c_idx + dc].append(nid)
                    if cell_order == 0 and not is_th and txt:
                        row_to_header_nids[r_idx + dr].append(nid)

            cells.append(
                {
                    "node_id": nid,
                    "row": r_idx,
                    "column": c_idx,
                    "kind": kind,
                    "row_group": "thead" if in_thead else "tbody",
                    "text": txt,
                    "normalized_text": normalize_numeric_signs(txt),
                    "rowspan": rs,
                    "colspan": cs,
                    "headers": {
                        "column_candidates": list(dict.fromkeys(col_to_header_nids.get(c_idx, ()))) if not is_th else [],
                        "row_candidates": list(dict.fromkeys(row_to_header_nids.get(r_idx, ()))) if (not is_th and cell_order > 0) else [],
                    },
                }
            )
            c_idx += cs
            max_cols = max(max_cols, c_idx)

    return {
        "status": "parsed",
        "row_count": len(rows_spec),
        "column_count": max_cols,
        "cells": cells,
    }


def _convert_yun_table_wrap(node: dict[str, Any], pmcid: str, path: str) -> dict[str, Any]:
    tw_id = node["attrs"].get("id", "")
    nid = f"PMC{pmcid}:tw:{tw_id}" if tw_id else f"PMC{pmcid}:{path}"
    label_n = next((c for c in node.get("children", ()) if c.get("tag") == "label"), None)
    cap_n = next((c for c in node.get("children", ()) if c.get("tag") == "caption"), None)
    foot_n = next((c for c in node.get("children", ()) if c.get("tag") == "table-wrap-foot"), None)
    notes = []
    if foot_n:
        for n_i, fn_p in enumerate(_find_descendants_stopping_at(foot_n, {"p", "fn"}, {"table"})):
            ftxt = clean_ws(_node_text_full(fn_p))
            if ftxt and not any(x["text"] == ftxt for x in notes):
                lbl = ""
                lbl_n = next((c for c in fn_p.get("children", ()) if c.get("tag") == "label"), None)
                if lbl_n:
                    lbl = clean_ws(_node_text_full(lbl_n))
                notes.append({"node_id": f"{nid}/fn{n_i}", "label": lbl, "text": ftxt})
        if not notes:
            ftxt = clean_ws(_node_text_full(foot_n))
            if ftxt:
                notes.append({"node_id": f"{nid}/fn0", "label": "", "text": ftxt})

    # Find top-level <table> elements inside this table-wrap (preserves multi-grid wrappers like C24/C29!)
    raw_tables = _find_descendants_stopping_at(node, {"table"}, {"table"})
    tables = [_convert_yun_table_node(tbl, pmcid, f"{path}/t{ti}") for ti, tbl in enumerate(raw_tables)]
    graphics = _find_descendants_stopping_at(node, {"graphic"}, {"table-wrap", "table", "fig"})
    return {
        "kind": "table-wrap",
        "node_id": nid,
        "xml_id": tw_id or None,
        "status": "parsed" if tables else "graphic_table",
        "label": clean_ws(_node_text_full(label_n)) if label_n else "",
        "caption": {"text": clean_ws(_node_text_full(cap_n))} if cap_n else {"text": ""},
        "tables": tables,
        "notes": notes,
        "graphics": [
            {"node_id": f"{nid}:graphic:{index}", "xml_path": None,
             "attributes": {"{http://www.w3.org/1999/xlink}href": graphic["attrs"].get("xlink:href")
                            or graphic["attrs"].get("href")}}
            for index, graphic in enumerate(graphics)
        ],
    }


def _convert_yun_fig(node: dict[str, Any], pmcid: str, path: str) -> dict[str, Any]:
    nid = f"PMC{pmcid}:{path}"
    label = next((c for c in node.get("children", ()) if c.get("tag") == "label"), None)
    caption = next((c for c in node.get("children", ()) if c.get("tag") == "caption"), None)
    graphics = _find_descendants_stopping_at(node, {"graphic"}, {"fig", "table-wrap", "table"})
    return {"kind": "fig", "node_id": nid, "xml_id": node["attrs"].get("id") or None,
            "label": clean_ws(_node_text_full(label)) if label else "",
            "caption": {"text": clean_ws(_node_text_full(caption)) if caption else ""},
            "graphics": [{"node_id": f"{nid}:graphic:{i}", "xml_path": None,
                          "attributes": {"{http://www.w3.org/1999/xlink}href": g["attrs"].get("xlink:href") or g["attrs"].get("href")}}
                         for i, g in enumerate(graphics)]}


def _convert_yun_block_preserving_tables(
    node: dict[str, Any],
    pmcid: str,
    path: str,
    body_roles: dict[str, str],
    preserve_figures: bool = False,
) -> list[dict[str, Any]]:
    """DOM-D-LoS restorer: preserves <table-wrap> nested inside <p> AND wrapperless <table> elements."""
    tag = node.get("tag")
    if tag == "fig" and preserve_figures:
        result = [_convert_yun_fig(node, pmcid, path)]
        nested = _find_descendants_stopping_at(node, {"fig"}, {"fig", "table-wrap", "table"})
        for i, child in enumerate(nested):
            result.extend(_convert_yun_block_preserving_tables(child, pmcid, f"{path}/fig{i}", body_roles, True))
        return result
    if tag in {"sec", "abstract"}:
        title_node = next((c for c in node.get("children", ()) if c.get("tag") == "title"), None)
        title_txt = clean_ws(_node_text_full(title_node)) if title_node else ("Abstract" if tag == "abstract" else "")
        nid = f"PMC{pmcid}:{path}"
        low = f"{title_txt} {node['attrs'].get('sec-type', '')}".lower()
        if "method" in low:
            body_roles[nid] = "Methods"
        elif "result" in low:
            body_roles[nid] = "Results"
        elif "conclusion" in low:
            body_roles[nid] = "Conclusion"
        elif any(k in low for k in ("background", "intro", "purpose", "aim")):
            body_roles[nid] = "Introduction"
        elif tag == "abstract":
            body_roles[nid] = "Abstract"

        blocks: list[dict[str, Any]] = []
        idx = 0
        for child_index, ch in enumerate(node.get("children", ())):
            if ch.get("tag") == "#text":
                if clean_ws(ch.get("text")):
                    paragraph = {"tag": "p", "children": [ch]}
                    blocks.extend(_convert_yun_block_preserving_tables(paragraph, pmcid, f"{path}/text{child_index}", body_roles, preserve_figures))
                continue
            if ch.get("tag") == "title":
                continue
            blocks.extend(_convert_yun_block_preserving_tables(ch, pmcid, f"{path}/{idx}", body_roles, preserve_figures))
            idx += 1
        return [{"kind": "sec", "node_id": nid, "title": title_txt, "blocks": blocks}]

    if tag == "p":
        nid = f"PMC{pmcid}:{path}"
        embedded_tags = _EMBEDDED_BLOCK_TAGS | {"fig"} if preserve_figures else _EMBEDDED_BLOCK_TAGS
        embedded = _find_descendants_stopping_at(node, embedded_tags, embedded_tags)
        txt = clean_ws(_node_text_excluding_tables(node, exclude_tags=embedded_tags))
        inline = []
        for xr in _find_descendants_stopping_at(node, {"xref"}, embedded_tags):
            rid = xr["attrs"].get("rid", "")
            rtype = xr["attrs"].get("ref-type", "table")
            if rid:
                inline.append(
                    {
                        "xml_tag": "xref",
                        "attributes": {"ref-type": rtype},
                        "targets": [{"nodes": [{"node_id": f"PMC{pmcid}:tw:{rid}"}]}],
                    }
                )
        out: list[dict[str, Any]] = []
        if txt or inline:
            out.append({"kind": "p", "node_id": nid, "text": txt, "normalized_text": normalize_numeric_signs(txt), "inline": inline})
        wi = ti = si = 0
        for block in embedded:
            if block["tag"] == "table-wrap":
                out.append(_convert_yun_table_wrap(block, pmcid, f"{path}/etw{wi}"))
                wi += 1
                continue
            if block["tag"] != "table":
                out.extend(_convert_yun_block_preserving_tables(block, pmcid, f"{path}/es{si}", body_roles, preserve_figures))
                si += 1
                continue
            tbl_obj = _convert_yun_table_node(block, pmcid, f"{path}/bt{ti}")
            out.append(
                {
                    "kind": "table-wrap",
                    "node_id": f"PMC{pmcid}:{path}/bare_tw{ti}",
                    "xml_id": None,
                    "status": "parsed",
                    "label": "",
                    "caption": {"text": ""},
                    "tables": [tbl_obj],
                    "notes": [],
                    "wrapperless": True,
                }
            )
            ti += 1
        return out

    if tag == "table-wrap":
        return [_convert_yun_table_wrap(node, pmcid, path)]

    if tag == "table":
        tbl_obj = _convert_yun_table_node(node, pmcid, f"{path}/t0")
        return [
            {
                "kind": "table-wrap",
                "node_id": f"PMC{pmcid}:{path}/bare_tw",
                "xml_id": None,
                "status": "parsed",
                "label": "",
                "caption": {"text": ""},
                "tables": [tbl_obj],
                "notes": [],
                "wrapperless": True,
            }
        ]

    out_other: list[dict[str, Any]] = []
    for idx, ch in enumerate(node.get("children", ())):
        if ch.get("tag") != "#text":
            out_other.extend(_convert_yun_block_preserving_tables(ch, pmcid, f"{path}/{idx}", body_roles, preserve_figures))
    return out_other


def parse_yun_xml_preserving_tables(raw_xml: str, pmcid: str, *, separate_table_footnotes: bool = False, preserve_figures: bool = False) -> tuple[dict[str, Any], dict[str, str]]:
    """Parse Yun XML fragment into JATS-compatible doc preserving 100% of XML <table> grids."""
    parser = _YunDomBuilder(separate_table_footnotes)
    parser.feed(raw_xml)
    parser.close()

    body_roles: dict[str, str] = {}
    regions: list[dict[str, Any]] = []
    body_blocks: list[dict[str, Any]] = []

    for idx, ch in enumerate(parser.root.get("children", ())):
        tag = ch.get("tag")
        if tag == "#text":
            continue
        if tag == "abstract":
            abs_blocks: list[dict[str, Any]] = []
            for a_i, ac in enumerate(ch.get("children", ())):
                if ac.get("tag") != "#text":
                    abs_blocks.extend(_convert_yun_block_preserving_tables(ac, pmcid, f"abs/{a_i}", body_roles, preserve_figures))
            regions.append({"region": "abstract", "xml_tag": "abstract", "blocks": abs_blocks})
        else:
            body_blocks.extend(_convert_yun_block_preserving_tables(ch, pmcid, f"b/{idx}", body_roles, preserve_figures))

    if body_blocks:
        regions.append({"region": "body", "xml_tag": "body", "blocks": body_blocks})

    doc = {
        "pmid": pmcid,
        "title": {"text": f"PMC{pmcid} (Abstract + Results)", "normalized_text": f"PMC{pmcid} (Abstract + Results)"},
        "regions": regions,
    }
    if separate_table_footnotes:
        from sd_arithmetic import separate_numeric_footnotes

        def normalize_cells(blocks):
            for block in blocks:
                if block.get("block_type") == "table_wrap" or "tables" in block:
                    labels = {note.get("label") for note in block.get("notes", ())}
                    for table in block.get("tables", ()):
                        for cell in table.get("cells", ()):
                            cell["text"] = separate_numeric_footnotes(cell["text"], known_labels=labels)
                normalize_cells(block.get("blocks", ()))

        for region in regions:
            normalize_cells(region["blocks"])
    return doc, body_roles


# ---------------------------------------------------------------------------
# Part B: HiTab/TUTA Coordinate Tree, Milošević Footnote Scope & XBRL Scope
# ---------------------------------------------------------------------------


def _parse_numeric_cell(text: str) -> tuple[bool, str, dict[str, Any]]:
    norm = normalize_numeric_signs(text)
    if not norm or norm in ("-", "--", "NA", "N/A", "NS"):
        return False, "text", {}

    m = COUNT_PCT_RE.match(norm)
    if m:
        cnt = parse_number_token(m.group(1))
        pct = parse_number_token(m.group(2))
        if cnt is not None and pct is not None:
            return True, "event_count_pct", {"count": cnt, "pct": pct}

    m = MEAN_PM_SD_RE.match(norm)
    if m:
        mean = parse_number_token(m.group(1))
        sd = parse_number_token(m.group(2))
        if mean is not None and sd is not None:
            return True, "mean_sd", {"mean": mean, "sd": sd}

    m = MEAN_PAREN_SD_RE.match(norm)
    if m:
        first = parse_number_token(m.group(1))
        second = parse_number_token(m.group(2))
        third = parse_number_token(m.group(3)) if m.group(3) else None
        if first is not None and second is not None:
            payload: dict[str, Any] = {"primary": first, "paren": second}
            if third is not None:
                payload["tertiary"] = third
            return True, "mean_sd", payload

    m = PLAIN_NUMBER_RE.match(norm)
    if m:
        val = parse_number_token(m.group(1))
        if val is not None:
            role = "percentage" if m.group(2) == "%" else "numeric_scalar"
            return True, role, {"value": val}

    if re.search(r"\d", norm) and PURE_NUMBER_OR_DASH_RE.match(norm):
        return True, "numeric_complex", {"raw": norm}

    return False, "text", {}


def _extract_timepoint(text: str) -> tuple[str, str]:
    found: list[str] = []
    for pat in TIMEPOINT_PATTERNS:
        for m in pat.finditer(text):
            tok = clean_ws(m.group(0))
            if tok and tok.lower() not in [f.lower() for f in found]:
                found.append(tok)
    low = text.lower()
    phase = "unspecified"
    if re.search(r"\b(?:before|pre[- ]?training|pre[- ]?operative|pre[- ]?treatment)\b", low):
        phase = "pre"
    elif re.search(r"\b(?:after|post[- ]?training|post[- ]?operative|post[- ]?treatment)\b", low):
        phase = "post"
    elif re.search(r"\bbaseline\b", low):
        phase = "baseline"
    return " | ".join(found[:3]), phase


def _extract_analysis_pop(text: str) -> str:
    for label, pat in ANALYSIS_POP_PATTERNS:
        if pat.search(text):
            return label
    return "unspecified"


def _extract_estimator_type(text: str) -> str:
    if DURATION_CUE_RE.search(text):
        return "duration"
    if INSTANT_CUE_RE.search(text):
        return "instant"
    return "unspecified"


def _extract_unit_hint(text: str) -> str:
    for unit, pat in UNIT_LEXICON:
        if pat.search(text):
            return unit
    return "unspecified"


def _extract_facility_or_entity(text: str) -> str:
    m = re.search(r"\b((?:CHC|CDC|PHCF|Center|Centre|Clinic|Hospital)\s+[A-Z0-9]+)\b", text)
    if m:
        return clean_ws(m.group(1))
    return ""


def _build_footnote_index(notes: Sequence[Mapping[str, Any]], short_table_id: str) -> list[dict[str, Any]]:
    indexed: list[dict[str, Any]] = []
    for idx, n in enumerate(notes):
        ntxt = clean_ws(n.get("text"))
        if not ntxt:
            continue
        nid = n.get("node_id") or f"{short_table_id}:fn{idx}"
        short_id = n.get("short_id") or f"n{idx + 1}"
        label = clean_ws(n.get("label"))
        marker = label
        if not marker:
            m = NOTE_LEADING_MARKER_RE.match(ntxt)
            if m:
                marker = (m.group(1) or m.group(2) or "").strip()
        indexed.append(
            {
                "node_id": nid,
                "short_id": short_id,
                "dual_aliases": list(dict.fromkeys([short_id, f"{short_table_id}:{short_id}", nid])),
                "marker": marker,
                "text": ntxt,
                "norm_text": normalize_numeric_signs(ntxt),
            }
        )
    return indexed


def _detect_header_rows(cells: Sequence[Mapping[str, Any]], row_count: int) -> tuple[bool, list[int]]:
    explicit = sorted({
        int(c["row"]) for c in cells
        if c.get("row_group") in {"thead", "inferred_thead"} or (not c.get("row_group") and c.get("kind") == "th")
    })
    if explicit:
        return True, explicit
    # Milošević et al. (2019) data-type transition fallback for no-thead tables (22 ICG tables)
    by_row: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for c in cells:
        by_row[int(c["row"])].append(c)
    inferred: list[int] = []
    for r in range(min(3, row_count)):
        row_cells = by_row.get(r, [])
        if not row_cells:
            continue
        non_empty = [clean_ws(c.get("text")) for c in row_cells if clean_ws(c.get("text"))]
        if not non_empty:
            continue
        numeric_hits = sum(1 for t in non_empty if _parse_numeric_cell(t)[0])
        if numeric_hits == 0:
            inferred.append(r)
        else:
            break
    return False, inferred or ([0] if row_count > 0 else [])


_ARM_HEADER_RE = re.compile(r"\b(?:groups?|arms?|interventions?|treatments?)\b", re.I)
_SHORT_ARM_PAIRS = ({"i", "c"}, {"t", "c"})
_LONG_ARM_PAIRS = (
    {"intervention", "control"}, {"treatment", "control"}, {"placebo", "active"},
)


def complementary_arm_markers(left: str, right: str, *, allow_short: bool) -> bool:
    def marker(text: str) -> str:
        return re.sub(r"^(?:arm|group)\s+|\s+(?:arm|group)$", "", clean_ws(text).casefold())

    pair = {marker(left), marker(right)}
    return pair in _LONG_ARM_PAIRS or (allow_short and pair in _SHORT_ARM_PAIRS)


def blank_arm_stubs(left: Mapping[int, str], right: Mapping[int, str]) -> tuple[int, ...]:
    """Find leading labels omitted from the continuation of an arm pair."""
    for col in sorted(left.keys() & right.keys()):
        if col == 0 or not complementary_arm_markers(left[col], right[col], allow_short=True):
            continue
        upstream = range(col)
        if any(right.get(c) and right[c] != left.get(c) for c in upstream):
            continue
        return tuple(
            c for c in range(min(2, col))
            if left.get(c) and not right.get(c) and not _parse_numeric_cell(left[c])[0]
        )
    return ()


def normalize_table_wrap(
    tw: Mapping[str, Any],
    *,
    short_table_id: str,
    section_path: str,
    nid_to_short: Mapping[str, str],
) -> list[CanonicalTable]:
    """Canonicalize every 2D grid inside a table-wrap into CanonicalTable objects (HiTab + Milošević + XBRL)."""
    tw_nid = str(tw.get("node_id") or short_table_id)
    label = clean_ws(tw.get("label"))
    cap_raw = tw.get("caption")
    caption = clean_ws(cap_raw.get("text") if isinstance(cap_raw, dict) else (cap_raw or ""))
    status = str(tw.get("status") or "parsed")
    ocr_meta = dict(tw.get("ocr") or {})
    notes_raw = []
    for n in tw.get("notes") or ():
        ntxt = clean_ws(n.get("text"))
        if ntxt:
            nnid = n.get("node_id") or ""
            notes_raw.append(
                {
                    "node_id": nnid,
                    "short_id": nid_to_short.get(nnid, ""),
                    "label": clean_ws(n.get("label")),
                    "text": ntxt,
                }
            )
    notes_idx = _build_footnote_index(notes_raw, short_table_id)

    # Identify caption-level footnote markers (table-wide scope, e.g., PMID21851642 Table 2* -> [n4])
    table_wide_fn_ids: list[str] = []
    table_wide_fn_texts: list[str] = []
    cap_marker_m = INLINE_FOOTNOTE_MARKER_RE.search(caption)
    cap_marker = (cap_marker_m.group(1) or cap_marker_m.group(2)) if cap_marker_m else ""
    for fn in notes_idx:
        if not fn["marker"] or (cap_marker and fn["marker"] == cap_marker):
            table_wide_fn_ids.append(fn["node_id"])
            table_wide_fn_texts.append(fn["text"])

    canonical_tables: list[CanonicalTable] = []
    raw_tables = tw.get("tables") or ()
    for g_idx, tbl in enumerate(raw_tables):
        raw_cells = tbl.get("cells") or ()
        row_count = int(tbl.get("row_count") or (max((int(c["row"]) + int(c.get("rowspan", 1)) for c in raw_cells), default=0)))
        col_count = int(tbl.get("column_count") or (max((int(c["column"]) + int(c.get("colspan", 1)) for c in raw_cells), default=0)))
        has_thead, header_rows = _detect_header_rows(raw_cells, row_count)
        header_row_set = set(header_rows)

        # Build 2D occupancy slot map for exact rowspan/colspan expansion
        slot_owner: dict[tuple[int, int], Mapping[str, Any]] = {}
        merged_count = 0
        for c in raw_cells:
            r, col = int(c["row"]), int(c["column"])
            rs = max(1, int(c.get("rowspan") or 1))
            cs = max(1, int(c.get("colspan") or 1))
            if rs > 1 or cs > 1:
                merged_count += 1
            for dr in range(rs):
                for dc in range(cs):
                    slot_owner[(r + dr, col + dc)] = c

        # Detect tbody section subheaders (colspan >= col_count-1 or single non-numeric row header)
        by_row: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
        for c in raw_cells:
            by_row[int(c["row"])].append(c)

        row_text = {
            r: {int(c["column"]): clean_ws(c.get("text")) for c in cells}
            for r, cells in by_row.items()
        }
        subheader_rows: set[int] = set()
        for r in range(row_count):
            if r in header_row_set:
                continue
            rcells = sorted(by_row.get(r, []), key=lambda x: int(x["column"]))
            non_empty = [c for c in rcells if clean_ws(c.get("text"))]
            if len(non_empty) == 1:
                only = non_empty[0]
                is_num, _, _ = _parse_numeric_cell(clean_ws(only.get("text")))
                if not is_num and (int(only.get("colspan") or 1) >= max(2, col_count - 1) or int(only["column"]) == 0):
                    # Ensure row has no numeric values in other slots
                    if len(rcells) == 1 or all(not clean_ws(x.get("text")) for x in rcells if x is not only):
                        subheader_rows.add(r)

        # Track active tbody group headers & parent bullet rows (e.g., "Request form errors" -> "- No test requested")
        active_group_label: str = ""
        active_group_id: str = ""
        active_parent_row_label: str = ""
        active_parent_row_id: str = ""

        # Collect column header chains per column (top_tree)
        col_top_paths: dict[int, tuple[list[str], list[str]]] = {}
        for col in range(col_count):
            texts: list[str] = []
            ids: list[str] = []
            seen_ids: set[str] = set()
            for hr in sorted(header_row_set):
                owner = slot_owner.get((hr, col))
                if owner is None:
                    continue
                onid = str(owner.get("node_id") or f"{tw_nid}:g{g_idx}:{hr},{col}")
                otxt = normalize_numeric_signs(owner.get("text"))
                if onid not in seen_ids and otxt:
                    seen_ids.add(onid)
                    texts.append(otxt)
                    ids.append(onid)
            col_top_paths[col] = (texts, ids)

        canon_cells: list[CanonicalCell] = []
        cell_by_rc: dict[tuple[int, int], CanonicalCell] = {}

        for r in range(row_count):
            rcells = sorted(by_row.get(r, []), key=lambda x: int(x["column"]))
            if r in subheader_rows:
                first_non = next((c for c in rcells if clean_ws(c.get("text"))), None)
                if first_non is not None:
                    active_group_label = normalize_numeric_signs(first_non.get("text"))
                    active_group_id = str(first_non.get("node_id") or "")
                    active_parent_row_label = ""
                    active_parent_row_id = ""

            # Determine row-level stub hierarchy (left_tree) across col 0 (and col 1 if col 0 is merged time/group)
            inherited = {}
            if not {r - 1, r} & (header_row_set | subheader_rows):
                inherited = {
                    col: slot_owner[(r - 1, col)]
                    for col in blank_arm_stubs(row_text.get(r - 1, {}), row_text.get(r, {}))
                    if not clean_ws((slot_owner.get((r, col)) or {}).get("text"))
                }
            row_left_texts: list[str] = []
            row_left_ids: list[str] = []
            if active_group_label and r not in header_row_set and r not in subheader_rows:
                row_left_texts.append(active_group_label)
                if active_group_id:
                    row_left_ids.append(active_group_id)

            c0_owner = inherited.get(0) or slot_owner.get((r, 0))
            c0_txt = normalize_numeric_signs(c0_owner.get("text")) if c0_owner else ""
            c0_nid = str(c0_owner.get("node_id") or "") if c0_owner else ""
            if 0 in inherited and not c0_nid:
                c0_nid = f"{tw_nid}:g{g_idx}:{r - 1},0"
            if r not in header_row_set and r not in subheader_rows and c0_txt:
                if c0_txt.startswith("- ") or c0_txt.startswith("•"):
                    if active_parent_row_label:
                        row_left_texts.append(active_parent_row_label)
                        if active_parent_row_id:
                            row_left_ids.append(active_parent_row_id)
                else:
                    active_parent_row_label = c0_txt
                    active_parent_row_id = c0_nid
                row_left_texts.append(c0_txt)
                if c0_nid:
                    row_left_ids.append(c0_nid)

            # Check col 1 stub when col 0 spans multiple rows (e.g., PMID38582881: col0="T0-Tf" rs=2, col1="C.RetS.C")
            c1_owner = inherited.get(1) or slot_owner.get((r, 1))
            c0_spans_rows = c0_owner and int(c0_owner.get("rowspan") or 1) > 1
            if (1 in inherited or c0_spans_rows) and c1_owner and c1_owner is not c0_owner:
                c1_txt = normalize_numeric_signs(c1_owner.get("text"))
                is_c1_num, _, _ = _parse_numeric_cell(c1_txt)
                if c1_txt and not is_c1_num and r not in header_row_set:
                    row_left_texts.append(c1_txt)
                    if c1_owner.get("node_id"):
                        row_left_ids.append(str(c1_owner["node_id"]))
                    elif 1 in inherited:
                        row_left_ids.append(f"{tw_nid}:g{g_idx}:{r - 1},1")

            for c in rcells:
                col = int(c["column"])
                rs = max(1, int(c.get("rowspan") or 1))
                cs = max(1, int(c.get("colspan") or 1))
                nid = str(c.get("node_id") or f"{tw_nid}:g{g_idx}:{r},{col}")
                raw_txt = clean_ws(c.get("text"))
                norm_txt = normalize_numeric_signs(raw_txt)
                is_hdr = r in header_row_set
                rgrp = "thead" if (is_hdr and has_thead) else ("inferred_thead" if is_hdr else ("subheader" if r in subheader_rows else "tbody"))
                is_num, val_role, parsed_num = _parse_numeric_cell(norm_txt)
                is_ocr_blank = (status == "ocr_parsed" or tbl.get("status") == "ocr_parsed") and not raw_txt

                top_texts, top_ids = ([], []) if is_hdr else col_top_paths.get(col, ([], []))
                include_left_path = not is_hdr and (col > 0 or 0 in inherited)
                left_texts = list(dict.fromkeys(row_left_texts)) if include_left_path else []
                left_ids = list(dict.fromkeys(row_left_ids)) if include_left_path else []

                # Resolve cell/row/col/table footnote scope bindings
                fn_ids = list(table_wide_fn_ids)
                fn_texts = list(table_wide_fn_texts)
                scope_text_for_markers = " ".join([norm_txt, *top_texts, *left_texts])
                for fn in notes_idx:
                    mk = fn["marker"]
                    if not mk:
                        continue
                    if (
                        re.search(rf"(?:\^{re.escape(mk)}|{re.escape(mk)})(?:\s|$)", scope_text_for_markers)
                        and fn["node_id"] not in fn_ids
                    ):
                        fn_ids.append(fn["node_id"])
                        fn_texts.append(fn["text"])

                # Build XBRL 4-axis Clinical ScopeSignature for data cells
                # Prefer cell-local headers (top_texts + left_texts) for timepoint/phase before falling back to table caption
                # (prevents caption text like "before and after..." from overriding a column header's specific phase!)
                local_hdr_ctx = " | ".join([*top_texts, *left_texts])
                combined_ctx = " | ".join([caption, *top_texts, *left_texts, *fn_texts])
                tp_str, phase = _extract_timepoint(local_hdr_ctx)
                if not tp_str and phase == "unspecified":
                    tp_str, phase = _extract_timepoint(caption)
                apop = _extract_analysis_pop(combined_ctx)
                est_type = _extract_estimator_type(local_hdr_ctx)
                if est_type == "unspecified":
                    est_type = _extract_estimator_type(caption)
                unit_hint = _extract_unit_hint(combined_ctx)
                entity = _extract_facility_or_entity(local_hdr_ctx)

                # Arm heuristic: deepest non-timepoint/non-stat header in top_texts or col1 stub
                arm_parts: list[str] = []
                for ht in top_texts:
                    if not re.fullmatch(r"(?:mean|sd|median|iqr|p|p[- ]?value|n|%|n\s*\(%\)|95%\s*ci|lower|upper|std\.\s*deviation)", ht.strip(), re.I):
                        arm_parts.append(ht)
                if c0_owner and int(c0_owner.get("rowspan") or 1) > 1 and c1_owner and col >= 2:
                    c1_t = normalize_numeric_signs(c1_owner.get("text"))
                    if c1_t and not _parse_numeric_cell(c1_t)[0]:
                        arm_parts.append(c1_t)
                arm_str = " > ".join(dict.fromkeys(arm_parts)) if arm_parts else (left_texts[0] if left_texts else "")
                outcome_str = " > ".join(left_texts) if left_texts else caption

                # Detect p-value / CI column overrides
                if any(re.search(r"\bp[- ]?value\b|^p$", ht.strip(), re.I) for ht in top_texts):
                    val_role = "p_value"
                elif any(re.search(r"\b95%\s*ci\b|\bconfidence\s+interval\b", ht, re.I) for ht in [*top_texts, *left_texts]):
                    val_role = "ci"
                elif any(re.fullmatch(r"n|sample\s+size", ht.strip(), re.I) for ht in top_texts) and is_num:
                    val_role = "analysis_n"

                scope = ScopeSignature(
                    arm=arm_str,
                    entity=entity,
                    outcome=outcome_str,
                    timepoint=tp_str,
                    period_phase=phase,
                    analysis_population=apop,
                    aggregation_level=unit_hint,
                    estimator_type=est_type,
                    value_role=val_role,
                )

                cell_ocr_flags = {}
                if status == "ocr_parsed" or tbl.get("status") == "ocr_parsed":
                    cell_ocr_flags = {
                        "ocr_parsed": True,
                        "engine": ocr_meta.get("engine", "TeleOCR"),
                        "is_ocr_blank": is_ocr_blank,
                        "review_status": ocr_meta.get("review_status", "unverified"),
                        "table_findings": ocr_meta.get("findings", []),
                        "ragged_rows": tbl.get("ragged_rows", []),
                    }

                cc = CanonicalCell(
                    node_id=nid,
                    short_id=f"{short_table_id}:[{r},{col}]",
                    table_id=tw_nid,
                    grid_index=g_idx,
                    row=r,
                    col=col,
                    rowspan=rs,
                    colspan=cs,
                    kind="th" if is_hdr else "td",
                    row_group=rgrp,
                    raw_text=raw_txt,
                    norm_text=norm_txt,
                    top_header_path=list(top_texts),
                    top_header_ids=list(top_ids),
                    left_header_path=list(left_texts),
                    left_header_ids=list(left_ids),
                    footnote_ids=fn_ids,
                    footnote_texts=fn_texts,
                    is_numeric_data=(not is_hdr and r not in subheader_rows and is_num),
                    is_ocr_blank=is_ocr_blank,
                    ocr_flags=cell_ocr_flags,
                    parsed_numeric=parsed_num,
                    scope=scope,
                )
                canon_cells.append(cc)
                cell_by_rc[(r, col)] = cc

        grid_id = f"{tw_nid}:grid{g_idx}" if len(raw_tables) > 1 else tw_nid
        canonical_tables.append(
            CanonicalTable(
                table_wrap_id=tw_nid,
                grid_id=grid_id,
                short_table_id=short_table_id,
                grid_index=g_idx,
                label=label,
                caption=caption,
                section_path=section_path,
                row_count=row_count,
                col_count=col_count,
                status=status if not tbl.get("status") else str(tbl.get("status")),
                has_explicit_thead=has_thead,
                inferred_header_rows=header_rows,
                merged_cell_count=merged_count,
                notes=notes_idx,
                ocr_meta=ocr_meta,
                cells=canon_cells,
                cell_by_rc=cell_by_rc,
            )
        )

    return canonical_tables


def canonicalize_document(
    doc: Mapping[str, Any],
    *,
    body_roles: Mapping[str, str] | None = None,
    include_figures: bool = False,
) -> dict[str, Any]:
    """Canonicalize an entire JATS/OCR/Yun document into structured prose + CanonicalTable list."""
    body_roles = body_roles or {}
    pmid = str(doc.get("pmid") or "")
    title_text = clean_ws((doc.get("title") or {}).get("normalized_text") or (doc.get("title") or {}).get("text"))

    nid_to_short: dict[str, str] = {}
    short_to_nid: dict[str, str] = {}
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
            elif k == "fig" and include_figures:
                alloc_short("f", nid)

    for reg in doc.get("regions") or ():
        if reg.get("xml_tag") != "back" and reg.get("kind") != "back":
            pre_assign(reg.get("blocks"))

    paragraphs: list[dict[str, Any]] = []
    tables: list[CanonicalTable] = []
    figures: list[dict[str, Any]] = []

    def walk(blocks: Sequence[Mapping[str, Any]], role: str, path_parts: list[str]) -> None:
        for b in blocks:
            k = b.get("kind")
            nid = str(b.get("node_id") or "")
            if k == "p":
                txt = clean_ws(b.get("normalized_text") or b.get("text"))
                if txt:
                    sid = nid_to_short.get(nid, nid)
                    xrefs = [
                        nid_to_short.get(tn["node_id"], tn["node_id"])
                        for inl in (b.get("inline") or ())
                        if inl.get("xml_tag") == "xref"
                        for tgt in (inl.get("targets") or ())
                        for tn in (tgt.get("nodes") or ())
                        if tn.get("node_id")
                    ]
                    paragraphs.append(
                        {
                            "node_id": nid,
                            "short_id": sid,
                            "section_role": role,
                            "section_path": " > ".join(path_parts),
                            "text": txt,
                            "norm_text": normalize_numeric_signs(txt),
                            "xref_targets": list(dict.fromkeys(xrefs)),
                        }
                    )
                if b.get("blocks"):
                    walk(b.get("blocks") or (), role, path_parts)
            elif k == "sec":
                sec_title = clean_ws(b.get("title")) or "Section"
                next_role = body_roles.get(nid) or role
                low = sec_title.lower()
                if next_role in ("Introduction", "Body-other", ""):
                    if "method" in low or "material" in low or "patient" in low or "subject" in low:
                        next_role = "Methods"
                    elif "result" in low:
                        next_role = "Results"
                    elif "conclusion" in low or "discussion" in low:
                        next_role = "Discussion"
                next_path = [*path_parts, sec_title] if not (len(path_parts) == 1 and path_parts[0] == sec_title) else path_parts
                walk(b.get("blocks") or (), next_role, next_path)
            elif k == "fig" and include_figures:
                from image_table_context import extract_figure_graphics
                def text_of(block):
                    value = block.get("normalized_text") or block.get("text") or ""
                    if isinstance(value, dict):
                        value = value.get("text") or ""
                    return clean_ws(" ".join([str(value), *(text_of(child) for child in block.get("blocks") or ())]))
                label = b.get("label") or next((text_of(c) for c in b.get("blocks") or () if c.get("kind") == "label"), "")
                caption = b.get("caption") or next((text_of(c) for c in b.get("blocks") or () if c.get("kind") == "caption"), "")
                if isinstance(caption, dict):
                    caption = caption.get("text") or ""
                figures.append({"node_id": nid, "short_id": nid_to_short.get(nid, nid),
                                "section_role": role, "section_path": " > ".join(path_parts),
                                "label": clean_ws(label), "caption": clean_ws(caption),
                                "graphics": extract_figure_graphics(b), "ocr": b.get("ocr")})
            elif k == "table-wrap":
                if b.get("tables"):
                    tid = nid_to_short.get(nid, nid)
                    tables.extend(
                        normalize_table_wrap(
                            b,
                            short_table_id=tid,
                            section_path=" > ".join(path_parts),
                            nid_to_short=nid_to_short,
                        )
                    )

    for reg in doc.get("regions") or ():
        tag = reg.get("xml_tag") or reg.get("region") or ""
        if tag == "back" or reg.get("kind") == "back":
            continue
        if reg.get("region") == "abstract":
            walk(reg.get("blocks") or (), "Abstract", ["Abstract"])
        elif tag == "floats-group":
            walk(reg.get("blocks") or (), "floats-group", ["Tables/Floats"])
        else:
            walk(reg.get("blocks") or (), "Introduction", ["Body"])

    return {
        "pmid": pmid,
        "title": title_text,
        "paragraphs": paragraphs,
        "tables": tables,
        "nid_to_short": nid_to_short,
        "short_to_nid": short_to_nid,
        **({"figures": figures} if include_figures else {}),
    }
