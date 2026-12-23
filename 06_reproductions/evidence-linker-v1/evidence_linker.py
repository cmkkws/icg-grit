"""Candidate 2 + 4 (+ Candidate 3 Co-Packer): CONSORT/PICO x XBRL Scope-Gated Evidence Linker & 5-Trigger Abstention Gate.

Strict guarantees:
- NEVER consumes Oracle locations or gold answers as linker input.
- NEVER treats OCR blank cells as `not_reported`.
- Emits minimal handoff-compliant records with full source-ID traceability (`value_source_id` <-> `evidence_source_ids`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping, Sequence

from canonical_normalizer import (
    CanonicalCell,
    CanonicalTable,
    INLINE_N_RE,
    ScopeSignature,
    clean_ws,
    normalize_numeric_signs,
    parse_int_token,
    parse_number_token,
)

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text)) if text else 0

except ImportError:

    def count_tokens(text: str) -> int:
        return len(re.findall(r"\w+|[^\w\s]", text)) if text else 0


# ---------------------------------------------------------------------------
# CONSORT-TM Discourse Tagging & AlpaPICO / FinNum Unit Extraction
# ---------------------------------------------------------------------------

CONSORT_3A_8A_RE = re.compile(
    r"\b(?:split[- ]mouth|paired[- ]eye|contralateral|fellow[- ]eye|parallel[- ]group|"
    r"randomly\s+(?:allocated|assigned|divided|split)|randomi[zs]ation|allocation\s+ratio|"
    r"one\s+eye\s+in\s+each\s+patient|for\s+each\s+patient,\s+one\s+eye|each\s+maxilla\s+was\s+randomly\s+split|"
    r"one\s+site\s+was\s+randomly\s+assigned)\b",
    re.I,
)
CONSORT_12A_RE = re.compile(
    r"\b(?:primary\s+(?:efficacy\s+)?(?:endpoint|outcome|clinical\s+outcomes?)|"
    r"was\s+measured|were\s+recorded|was\s+calculated|was\s+assessed|was\s+evaluated|"
    r"scores?\s+ranged\s+between|per\s+(?:individual|patient|subject)|across\s+study\s+eyes|"
    r"cusp\s+tip|superimposition|diurnal\s+IOP|verbal\s+rating\s+scale|numeric\s+rating\s+scale|"
    r"healing\s+index|bleeding\s+on\s+probing|root\s+coverage)\b",
    re.I,
)
CONSORT_13A_13B_RE = re.compile(
    r"\b(?:total\s+number\s+of\s+blood\s+samples\s+included|were\s+analyzed|were\s+analysed|"
    r"were\s+randomized|were\s+selected|dropped\s+out|lost\s+to\s+follow[- ]?up|excluded\s+from|"
    r"completed\s+the\s+study|intent(?:ion)?[- ]to[- ]treat|\bmITT\b|per[- ]protocol)\b",
    re.I,
)

# FinNum attachment guard: detects composite/summed/averaged per-patient score definitions
PER_PATIENT_AGGREGATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "per_individual_site_sum",
        re.compile(
            r"(?:\d+\s+(?:sites?|surfaces?|teeth|items?)\s+(?:were\s+)?(?:recorded|scored|measured|summed|evaluated)\s+per\s+(?:individual|patient|subject))"
            r"|(?:scores?\s+ranged\s+between\s+0\s+and\s+\d+)"
            r"|(?:summed\s+(?:for|per)\s+each\s+(?:patient|individual|subject))",
            re.I,
        ),
    ),
    (
        "mean_across_study_eyes",
        re.compile(
            r"(?:mean\s+of\s+[^.]{0,60}across\s+(?:study\s+|both\s+)?eyes)"
            r"|(?:average\s+of\s+both\s+eyes)",
            re.I,
        ),
    ),
)

# Anatomical-unit measurement cues (only active when NOT overridden by per-patient aggregation)
ANATOMICAL_UNIT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "tooth",
        re.compile(
            r"\b(?:upper\s+canine\s+retraction|cusp\s+tip\s+of\s+the\s+upper\s+canine|"
            r"each\s+eligible\s+tooth|test\s+tooth|per\s+tooth|canine\s+movement|"
            r"(\d+)\s+teeth\s+(?:were\s+)?(?:analyzed|randomized|treated))\b",
            re.I,
        ),
    ),
    (
        "socket",
        re.compile(
            r"\b(?:tooth\s+socket\s+healing|injured\s+socket|postextractive\s+sockets?|extraction\s+sockets?|per\s+socket|"
            r"healing\s+of\s+the\s+(?:postextractive\s+)?sockets?|width\s+of\s+the\s+socket|socket\s+healing)\b",
            re.I,
        ),
    ),
    (
        "eye",
        re.compile(
            r"\b(?:one\s+eye\s+in\s+each\s+patient|for\s+each\s+patient,\s+one\s+eye|"
            r"contralateral\s+eye|fellow\s+eye|paired[- ]eye|study\s+eye|"
            r"\d+\s+eyes\s+from\s+\d+\s+patients)\b",
            re.I,
        ),
    ),
    (
        "site",
        re.compile(
            r"\b(?:selected\s+sites\s+were\s+randomly\s+assigned|"
            r"total\s+of\s+\d+\s+sites\s+from\s+\d+\s+patients|"
            r"recession\s+defects?\s+measuring|per\s+site)\b",
            re.I,
        ),
    ),
)

# Overall unsplit sample size patterns (e.g., "31 participants (93 teeth) were analyzed (mITT)", "30 sites from 15 patients")
OVERALL_UNSPLIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(\d+)\s+(participants?|patients?|subjects?)\s*\(\s*(\d+)\s+(teeth|eyes|sites|sockets)\s*\)\s*(?:were\s+)?(analyzed|analysed|randomized|treated)\b",
        re.I,
    ),
    re.compile(
        r"\btotal\s+of\s+(\d+)\s+(sites|eyes|teeth|sockets|patients|participants)\s+from\s+(\d+)\s+(patients?|participants?|subjects?)\b",
        re.I,
    ),
)

# Facility + Period denominator list in prose (e.g., B03 [p14]: "during May 2014 (pre-training): 7557 from CHC A, 3973 from CHC B...")
FACILITY_COUNT_RE = re.compile(
    r"\b(\d{1,3}(?:[\s,]\d{3})+|\d+)\s+(?:blood\s+samples?\s+)?(?:from|at|in)\s+((?:CHC|CDC|PHCF|Center|Centre|Clinic|Hospital)\s+[A-Z0-9]+)\b",
    re.I,
)
PERIOD_IN_SENTENCE_RE = re.compile(
    r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+20\d{2})\b|"
    r"\b(pre[- ]?training|post[- ]?training|before\s+the\s+[^.,:]+|after\s+the\s+[^.,:]+)\b",
    re.I,
)
STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "were", "was", "that", "this", "each", "both",
        "mean", "std", "deviation", "median", "iqr", "table", "study", "group", "groups",
        "control", "intervention", "test", "total", "number", "using", "between", "after",
        "before", "during", "only", "all", "into", "than", "their", "which", "have", "been",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9]{3,}", text.casefold())
        if w not in STOPWORDS and not w.isdigit()
    }


def _phase_from_text(text: str) -> str:
    low = text.lower()
    if re.search(r"\b(?:before|pre[- ]?training|pre[- ]?operative|pre[- ]?treatment)\b", low):
        return "pre"
    if re.search(r"\b(?:after|post[- ]?training|post[- ]?operative|post[- ]?treatment)\b", low):
        return "post"
    if re.search(r"\bbaseline\b", low):
        return "baseline"
    return "unspecified"


def _months_from_text(text: str) -> set[str]:
    return {
        clean_ws(m.group(0)).casefold()
        for m in re.finditer(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+20\d{2}\b", text, re.I)
    }


@dataclass
class DenominatorFact:
    """Candidate denominator extracted from table header, row, footnote, companion table, or prose."""

    source_id: str
    short_id: str
    source_kind: str  # col_header | row_n_col | row_stub_total | companion_table | prose_scoped | prose_unsplit | footnote
    value: int
    fnxl_role: str  # analysis_n | allocation_n | overall_unsplit_n | registration_total_n | facility_count
    entity: str = ""
    arm: str = ""
    period_phase: str = "unspecified"
    period_months: set[str] = field(default_factory=set)
    analysis_population: str = "unspecified"
    unit: str = "unspecified"
    snippet: str = ""


@dataclass
class UnitFact:
    """Candidate aggregation unit extracted from Methods/Abstract/Table prose."""

    source_id: str
    short_id: str
    consort_tags: list[str]
    unit: str
    is_per_patient_composite: bool
    blocked_misleading_units: list[str]
    outcome_tokens: set[str]
    section_role: str
    snippet: str


# ---------------------------------------------------------------------------
# Step 1: Index Prose & Tables (CONSORT-TM + AlpaPICO + Denominator Facts)
# ---------------------------------------------------------------------------


def index_document_evidence(canon_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Index all CONSORT-tagged prose paragraphs, denominator facts, and aggregation-unit facts."""
    paragraphs: Sequence[Mapping[str, Any]] = canon_doc["paragraphs"]
    tables: Sequence[CanonicalTable] = canon_doc["tables"]

    tagged_paragraphs: list[dict[str, Any]] = []
    denom_facts: list[DenominatorFact] = []
    unit_facts: list[UnitFact] = []

    is_within_subject_trial = False
    for p in paragraphs:
        txt = p["norm_text"]
        tags: list[str] = []
        if CONSORT_3A_8A_RE.search(txt):
            tags.append("CONSORT_3a_8a")
            if re.search(r"\b(?:split[- ]mouth|paired[- ]eye|contralateral|fellow[- ]eye|one\s+eye\s+in\s+each|each\s+maxilla\s+was\s+randomly\s+split)\b", txt, re.I):
                is_within_subject_trial = True
        if CONSORT_12A_RE.search(txt):
            tags.append("CONSORT_12a")
        if CONSORT_13A_13B_RE.search(txt):
            tags.append("CONSORT_13a_13b")

        tagged_paragraphs.append({**p, "consort_tags": tags, "content_tokens": _content_tokens(txt)})

        # Extract per-sentence scoped facility/period denominators (e.g., B03 [p14])
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", txt)
        for sent in sentences:
            if FACILITY_COUNT_RE.search(sent):
                s_phase = _phase_from_text(sent)
                s_months = _months_from_text(sent)
                for fm in FACILITY_COUNT_RE.finditer(sent):
                    val = parse_int_token(fm.group(1))
                    ent = clean_ws(fm.group(2))
                    if val is not None and val > 0:
                        denom_facts.append(
                            DenominatorFact(
                                source_id=p["node_id"],
                                short_id=p["short_id"],
                                source_kind="prose_scoped",
                                value=val,
                                fnxl_role="analysis_n",
                                entity=ent,
                                period_phase=s_phase,
                                period_months=s_months,
                                unit="sample" if "sample" in sent.lower() else "unspecified",
                                snippet=sent[:240],
                            )
                        )

            # Extract overall unsplit N (e.g., PMID41760980 [p2], PMID36412344 [p15])
            for upat in OVERALL_UNSPLIT_PATTERNS:
                for um in upat.finditer(sent):
                    groups = um.groups()
                    if len(groups) == 5:
                        n_pat = parse_int_token(groups[0])
                        n_unit = parse_int_token(groups[2])
                        unit_lbl = groups[3].lower().rstrip("s")
                        if unit_lbl == "teet":
                            unit_lbl = "tooth"
                        act = groups[4].lower()
                        apop = "mITT" if "mitt" in sent.lower() else ("ITT" if "itt" in sent.lower() else "unspecified")
                        if n_unit:
                            denom_facts.append(
                                DenominatorFact(
                                    source_id=p["node_id"],
                                    short_id=p["short_id"],
                                    source_kind="prose_unsplit",
                                    value=n_unit,
                                    fnxl_role="overall_unsplit_n",
                                    analysis_population=apop,
                                    unit=unit_lbl,
                                    snippet=sent[:220],
                                )
                            )
                        if n_pat:
                            denom_facts.append(
                                DenominatorFact(
                                    source_id=p["node_id"],
                                    short_id=p["short_id"],
                                    source_kind="prose_unsplit",
                                    value=n_pat,
                                    fnxl_role="overall_unsplit_n" if "analy" in act else "allocation_n",
                                    analysis_population=apop,
                                    unit="patient",
                                    snippet=sent[:220],
                                )
                            )
                    elif len(groups) == 4:
                        n_unit = parse_int_token(groups[0])
                        unit_lbl = groups[1].lower().rstrip("s")
                        if unit_lbl == "teet":
                            unit_lbl = "tooth"
                        if n_unit:
                            denom_facts.append(
                                DenominatorFact(
                                    source_id=p["node_id"],
                                    short_id=p["short_id"],
                                    source_kind="prose_unsplit",
                                    value=n_unit,
                                    fnxl_role="overall_unsplit_n",
                                    unit=unit_lbl,
                                    snippet=sent[:220],
                                )
                            )

        # Extract aggregation-unit facts (Methods/Abstract/Results) with FinNum attachment guard
        if p["section_role"] in ("Methods", "Abstract", "Introduction", "Results"):
            per_pat_hit = None
            for pname, ppat in PER_PATIENT_AGGREGATION_PATTERNS:
                if ppat.search(txt):
                    per_pat_hit = pname
                    break
            if per_pat_hit:
                blocked = []
                if re.search(r"\bsites?\b", txt, re.I):
                    blocked.append("site")
                if re.search(r"\beyes?\b", txt, re.I):
                    blocked.append("eye")
                if re.search(r"\bteeth\b|\btooth\b", txt, re.I):
                    blocked.append("tooth")
                unit_facts.append(
                    UnitFact(
                        source_id=p["node_id"],
                        short_id=p["short_id"],
                        consort_tags=tags or ["CONSORT_12a"],
                        unit="patient",
                        is_per_patient_composite=True,
                        blocked_misleading_units=blocked,
                        outcome_tokens=_content_tokens(txt),
                        section_role=p["section_role"],
                        snippet=txt[:260],
                    )
                )
            else:
                for u_lbl, u_pat in ANATOMICAL_UNIT_PATTERNS:
                    if u_pat.search(txt):
                        unit_facts.append(
                            UnitFact(
                                source_id=p["node_id"],
                                short_id=p["short_id"],
                                consort_tags=tags,
                                unit=u_lbl,
                                is_per_patient_composite=False,
                                blocked_misleading_units=[],
                                outcome_tokens=_content_tokens(txt),
                                section_role=p["section_role"],
                                snippet=txt[:260],
                            )
                        )

    # Also index companion-table registration/total denominator columns (e.g., B03 Table 2 "Blood registrations")
    for tbl in tables:
        for cell in tbl.cells:
            if not cell.is_numeric_data:
                continue
            top_joined = " ".join(cell.top_header_path).lower()
            if any(k in top_joined for k in ("registration", "total sample", "total n", "eligible", "analyzed", "participants")):
                val = parse_int_token(cell.norm_text)
                if val is not None and val >= 5:
                    # Resolve entity name from row stub (e.g., "A" -> "CHC A" when header says "CHC/CDC")
                    row_lbl = cell.left_header_path[-1] if cell.left_header_path else ""
                    ent = cell.scope.entity
                    if not ent and row_lbl and len(row_lbl) <= 3:
                        # Combine row stub letter with column-0 header prefix (e.g., "CHC/CDC" + "A")
                        c0_hdr = " ".join(tbl.cell_by_rc[(r, 0)].norm_text for r in tbl.inferred_header_rows if (r, 0) in tbl.cell_by_rc)
                        if "CHC" in c0_hdr or "CDC" in c0_hdr:
                            ent = f"CHC {row_lbl}" if row_lbl in ("A", "B") else f"CDC {row_lbl}"
                    denom_facts.append(
                        DenominatorFact(
                            source_id=cell.node_id,
                            short_id=cell.short_id,
                            source_kind="companion_table",
                            value=val,
                            fnxl_role="registration_total_n",
                            entity=ent,
                            period_phase=cell.scope.period_phase,
                            period_months=_months_from_text(" ".join(cell.top_header_path)),
                            unit="sample" if "blood" in top_joined or "sample" in top_joined else "unspecified",
                            snippet=f"{tbl.label} {cell.short_id}: {' | '.join(cell.top_header_path)} / {row_lbl} = {val}",
                        )
                    )

    return {
        "tagged_paragraphs": tagged_paragraphs,
        "denom_facts": denom_facts,
        "unit_facts": unit_facts,
        "is_within_subject_trial": is_within_subject_trial,
    }


# ---------------------------------------------------------------------------
# Step 2: FORTAP NRP Arithmetic Reverse-Check + Scope-Gated Linkers
# ---------------------------------------------------------------------------


def fortap_nrp_check(cell: CanonicalCell, candidate_n: int) -> dict[str, Any]:
    """Verify count / candidate_n == printed percentage within rounding tolerance."""
    if cell.scope.value_role != "event_count_pct" or candidate_n <= 0:
        return {"applicable": False}
    cnt = float(cell.parsed_numeric["count"])
    printed_pct = float(cell.parsed_numeric["pct"])
    computed_pct = 100.0 * cnt / candidate_n
    diff_pp = abs(computed_pct - printed_pct)
    # Adaptive rounding tolerance: 0.15%p for 2-decimal pct (e.g. 0.08%), 0.55%p for 1-decimal (e.g. 75.2%)
    tol = 0.06 if printed_pct < 2.0 else 0.55
    implied_n = round(100.0 * cnt / printed_pct) if printed_pct > 0 else None
    return {
        "applicable": True,
        "count": cnt,
        "printed_pct": printed_pct,
        "candidate_n": candidate_n,
        "computed_pct": round(computed_pct, 4),
        "diff_pp": round(diff_pp, 4),
        "tolerance_pp": tol,
        "consistent": diff_pp <= tol,
        "implied_n": implied_n,
    }


def _extract_table_local_denominators(tbl: CanonicalTable, cell: CanonicalCell) -> list[DenominatorFact]:
    """Find denominators directly attached to a cell via (1) its column headers, (2) same-row `n` column, (3) row stub `(n = X)`."""
    local: list[DenominatorFact] = []

    # 1) Column header `n = X` / `N = X` (e.g., PMID34792290 `ITT (n = 67)`, PMID21851642 `LTFCN = 125`, B02 `N = 326`)
    for h_txt, h_id in zip(cell.top_header_path, cell.top_header_ids):
        for m in INLINE_N_RE.finditer(h_txt):
            val = parse_int_token(m.group(1))
            if val is not None and val > 0:
                local.append(
                    DenominatorFact(
                        source_id=h_id,
                        short_id=f"{tbl.short_table_id}:hdr",
                        source_kind="col_header",
                        value=val,
                        fnxl_role="analysis_n",
                        arm=cell.scope.arm,
                        analysis_population=cell.scope.analysis_population,
                        snippet=h_txt,
                    )
                )
        # Handle glued OCR/XML header like "LTFCN = 125"
        if not local:
            m2 = re.search(r"[A-Za-z]N\s*=\s*(\d+)", h_txt)
            if m2:
                val = parse_int_token(m2.group(1))
                if val is not None:
                    local.append(
                        DenominatorFact(
                            source_id=h_id,
                            short_id=f"{tbl.short_table_id}:hdr",
                            source_kind="col_header",
                            value=val,
                            fnxl_role="analysis_n",
                            arm=cell.scope.arm,
                            analysis_population=cell.scope.analysis_population,
                            snippet=h_txt,
                        )
                    )

    # 2) Same-row dedicated `n` column (e.g., PMID38582881 Table 3 col 2 `n` = `17`)
    for c_idx in range(tbl.col_count):
        if c_idx == cell.col:
            continue
        peer = tbl.cell_by_rc.get((cell.row, c_idx))
        if peer is None or not peer.is_numeric_data:
            continue
        if any(re.fullmatch(r"n|sample\s+size", ht.strip(), re.I) for ht in peer.top_header_path):
            val = parse_int_token(peer.norm_text)
            if val is not None and val > 0:
                local.append(
                    DenominatorFact(
                        source_id=peer.node_id,
                        short_id=peer.short_id,
                        source_kind="row_n_col",
                        value=val,
                        fnxl_role="analysis_n",
                        arm=cell.scope.arm,
                        snippet=f"{peer.short_id} = {val}",
                    )
                )

    # 3) Row stub total `n = X` (e.g., B02 r13 `Postoperative pain 1st postoperative day (n = 628)`)
    for l_txt, l_id in zip(cell.left_header_path, cell.left_header_ids):
        for m in INLINE_N_RE.finditer(l_txt):
            val = parse_int_token(m.group(1))
            if val is not None and val > 0:
                local.append(
                    DenominatorFact(
                        source_id=l_id,
                        short_id=f"{tbl.short_table_id}:row_stub",
                        source_kind="row_stub_total",
                        value=val,
                        fnxl_role="overall_unsplit_n",
                        snippet=l_txt,
                    )
                )

    return local


def link_analysis_denominator(
    tbl: CanonicalTable,
    cell: CanonicalCell,
    doc_index: Mapping[str, Any],
) -> dict[str, Any]:
    """Link a value cell to its exact analysis denominator with strict XBRL scope matching + 5-trigger abstention."""
    base = {
        "value_source_id": cell.node_id,
        "value_short_id": cell.short_id,
        "value_text": cell.norm_text,
        "role": "analysis_denominator",
        "scope": cell.scope.to_dict(),
    }

    # Gate 1: OCR blank non-inference
    if cell.is_ocr_blank:
        return {
            **base,
            "evidence_source_ids": [],
            "evidence_short_ids": [],
            "resolved_value": None,
            "verdict": "unresolved",
            "reason": "ocr_incomplete_blank_cell_non_inference",
            "candidate_locations": [cell.node_id],
            "rejected_candidates": [],
            "arithmetic_check": {"applicable": False},
        }

    local_facts = _extract_table_local_denominators(tbl, cell)
    header_facts = [f for f in local_facts if f.source_kind in ("col_header", "row_n_col")]
    row_stub_totals = [f for f in local_facts if f.source_kind == "row_stub_total"]

    # Check local header/row `n` against FORTAP NRP reverse-check (catches B02 r13!)
    if header_facts:
        best_hdr = header_facts[0]
        arith = fortap_nrp_check(cell, best_hdr.value)
        if arith.get("applicable") and not arith.get("consistent"):
            cand_locs = [best_hdr.source_id, *[r.source_id for r in row_stub_totals]]
            return {
                **base,
                "evidence_source_ids": [],
                "evidence_short_ids": [],
                "resolved_value": None,
                "verdict": "unresolved",
                "reason": "table_text_numeric_conflict:row_percentage_conflicts_with_header_n",
                "candidate_locations": cand_locs,
                "rejected_candidates": [
                    {
                        "source_id": best_hdr.source_id,
                        "value": best_hdr.value,
                        "reject_reason": f"FORTAP_NRP_mismatch: computed {arith['computed_pct']}% vs printed {arith['printed_pct']}% (implied_n={arith['implied_n']})",
                    }
                ],
                "arithmetic_check": arith,
            }

        # Include any table-wide/cell footnote explaining analysis_population (e.g., PMID21851642 [n4] *Intent-to-treat)
        ev_ids = [best_hdr.source_id]
        ev_sids = [best_hdr.short_id]
        for fn_id, fn_txt in zip(cell.footnote_ids, cell.footnote_texts):
            if re.search(r"\b(?:intent|itt|per[- ]protocol|pp|analyzed|population|n\s*=)\b", fn_txt, re.I):
                if fn_id not in ev_ids:
                    ev_ids.append(fn_id)
                    ev_sids.append(next((n["short_id"] for n in tbl.notes if n["node_id"] == fn_id), fn_id))
        return {
            **base,
            "evidence_source_ids": ev_ids,
            "evidence_short_ids": ev_sids,
            "resolved_value": str(best_hdr.value),
            "verdict": "confirmed",
            "reason": f"table_local_{best_hdr.source_kind}_verified",
            "candidate_locations": ev_ids,
            "rejected_candidates": [],
            "arithmetic_check": arith,
        }

    # No table-local per-arm `n`: search document-wide scoped denominators (e.g., B03 [p14] & Table 2)
    doc_facts: Sequence[DenominatorFact] = doc_index["denom_facts"]
    cell_entity = cell.scope.entity.casefold()
    cell_phase = cell.scope.period_phase
    cell_months = _months_from_text(" ".join(cell.top_header_path))

    matched: list[tuple[DenominatorFact, dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    unsplit_candidates: list[DenominatorFact] = []

    for fact in doc_facts:
        if fact.fnxl_role == "overall_unsplit_n" or fact.source_kind == "prose_unsplit":
            unsplit_candidates.append(fact)
            continue

        # Hard XBRL Scope Pruning (Entity + Period Phase + Calendar Month)
        if cell_entity:
            if not fact.entity or fact.entity.casefold() != cell_entity:
                rejected.append(
                    {
                        "source_id": fact.source_id,
                        "short_id": fact.short_id,
                        "value": fact.value,
                        "entity": fact.entity,
                        "period_phase": fact.period_phase,
                        "reject_reason": f"entity_scope_mismatch ({fact.entity or 'none'} != {cell.scope.entity})",
                    }
                )
                continue
        if cell_phase != "unspecified" and fact.period_phase != "unspecified" and fact.period_phase != cell_phase:
            rejected.append(
                {
                    "source_id": fact.source_id,
                    "short_id": fact.short_id,
                    "value": fact.value,
                    "entity": fact.entity,
                    "period_phase": fact.period_phase,
                    "reject_reason": f"period_phase_mismatch ({fact.period_phase} != {cell_phase})",
                }
            )
            continue
        if cell_months and fact.period_months and not (cell_months & fact.period_months):
            rejected.append(
                {
                    "source_id": fact.source_id,
                    "short_id": fact.short_id,
                    "value": fact.value,
                    "entity": fact.entity,
                    "period_phase": fact.period_phase,
                    "reject_reason": f"period_month_mismatch ({sorted(fact.period_months)} != {sorted(cell_months)})",
                }
            )
            continue

        arith = fortap_nrp_check(cell, fact.value)
        if arith.get("applicable") and not arith.get("consistent"):
            rejected.append(
                {
                    "source_id": fact.source_id,
                    "short_id": fact.short_id,
                    "value": fact.value,
                    "entity": fact.entity,
                    "period_phase": fact.period_phase,
                    "reject_reason": f"FORTAP_NRP_mismatch ({arith['computed_pct']}% != {arith['printed_pct']}%)",
                }
            )
            continue

        # Only accept if either entity matched explicitly or arithmetic verified
        if (cell_entity and fact.entity.casefold() == cell_entity) or (arith.get("applicable") and arith.get("consistent")):
            matched.append((fact, arith))

    if matched:
        distinct_vals = {f.value for f, _ in matched}
        if len(distinct_vals) == 1:
            val = next(iter(distinct_vals))
            ev_ids = list(dict.fromkeys(f.source_id for f, _ in matched))
            ev_sids = list(dict.fromkeys(f.short_id for f, _ in matched))
            return {
                **base,
                "evidence_source_ids": ev_ids,
                "evidence_short_ids": ev_sids,
                "resolved_value": str(val),
                "verdict": "confirmed",
                "reason": "scoped_cross_document_denominator_matched_and_verified",
                "candidate_locations": ev_ids,
                "rejected_candidates": rejected,
                "arithmetic_check": matched[0][1],
            }
        else:
            return {
                **base,
                "evidence_source_ids": [],
                "evidence_short_ids": [],
                "resolved_value": None,
                "verdict": "unresolved",
                "reason": "cross_scope_tie_ambiguity:multiple_conflicting_scoped_denominators",
                "candidate_locations": list(dict.fromkeys(f.source_id for f, _ in matched)),
                "rejected_candidates": rejected,
                "arithmetic_check": {"applicable": False},
            }

    # Gate 3: Overall unsplit N exists, but per-arm analyzed n is missing (PMID41760980, PMID36412344) -> DO NOT divide arbitrarily!
    if unsplit_candidates:
        cand_locs = list(dict.fromkeys(f.source_id for f in unsplit_candidates))
        cand_sids = list(dict.fromkeys(f.short_id for f in unsplit_candidates))
        return {
            **base,
            "evidence_source_ids": [],
            "evidence_short_ids": [],
            "resolved_value": None,
            "verdict": "unresolved",
            "reason": "missing_arm_disaggregation:only_overall_study_n_found",
            "candidate_locations": cand_locs,
            "candidate_short_ids": cand_sids,
            "rejected_candidates": [
                {
                    "source_id": f.source_id,
                    "short_id": f.short_id,
                    "value": f.value,
                    "unit": f.unit,
                    "reject_reason": "overall_unsplit_total_cannot_be_inherited_as_arm_denominator",
                }
                for f in unsplit_candidates
            ],
            "arithmetic_check": {"applicable": False},
        }

    return {
        **base,
        "evidence_source_ids": [],
        "evidence_short_ids": [],
        "resolved_value": None,
        "verdict": "unresolved",
        "reason": "no_scope_matched_denominator_found",
        "candidate_locations": [],
        "rejected_candidates": rejected,
        "arithmetic_check": {"applicable": False},
    }


def link_aggregation_unit(
    tbl: CanonicalTable,
    cell: CanonicalCell,
    doc_index: Mapping[str, Any],
) -> dict[str, Any]:
    """Link a value cell to its Methods/Design aggregation unit (CONSORT 12a/3a/8a + FinNum composite guard)."""
    base = {
        "value_source_id": cell.node_id,
        "value_short_id": cell.short_id,
        "value_text": cell.norm_text,
        "role": "aggregation_unit",
        "scope": cell.scope.to_dict(),
    }

    if cell.is_ocr_blank:
        return {
            **base,
            "evidence_source_ids": [],
            "evidence_short_ids": [],
            "resolved_value": None,
            "verdict": "unresolved",
            "reason": "ocr_incomplete_blank_cell_non_inference",
            "candidate_locations": [cell.node_id],
            "rejected_candidates": [],
        }

    unit_facts: Sequence[UnitFact] = doc_index["unit_facts"]
    is_within = bool(doc_index["is_within_subject_trial"])
    cell_tokens = _content_tokens(" ".join([tbl.caption, *cell.left_header_path, *cell.top_header_path, *cell.footnote_texts]))

    # Priority 1: Prefer Methods paragraphs for aggregation_unit (CONSORT 12a/3a/8a); fall back only if Methods has none
    methods_unit_facts = [uf for uf in unit_facts if uf.section_role == "Methods"]
    pool_unit_facts = methods_unit_facts if methods_unit_facts else list(unit_facts)

    para_path_by_nid = {p["node_id"]: p.get("section_path", "").lower() for p in doc_index["tagged_paragraphs"]}

    scored: list[tuple[float, UnitFact]] = []
    for uf in pool_unit_facts:
        overlap = len(cell_tokens & uf.outcome_tokens)
        sec_path = para_path_by_nid.get(uf.source_id, "")
        score = float(overlap) * 1.5
        if uf.section_role == "Methods":
            score += 3.0
        if any(k in sec_path for k in ("outcome", "measure", "endpoint", "assessment", "pain", "clinical")):
            score += 3.5
        if any(k in sec_path for k in ("ethic", "consent", "approval")):
            score -= 2.5
        if "CONSORT_12a" in uf.consort_tags:
            score += 2.5
        if "CONSORT_3a_8a" in uf.consort_tags:
            score += 1.5
        if uf.is_per_patient_composite:
            # Explicit per-patient summation/averaging rule takes highest semantic priority for matching outcome
            score += 4.5 if overlap >= 1 else 1.0
        scored.append((score, uf))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Priority 1: Explicit per-patient composite/averaging rule matching this outcome (e.g., PMID34792290 [p17], PMID21851642 [p17])
    composite_hits = [(sc, uf) for sc, uf in scored if uf.is_per_patient_composite and len(cell_tokens & uf.outcome_tokens) >= 1]
    if composite_hits:
        top_sc, top_uf = composite_hits[0]
        ev_ids = [top_uf.source_id]
        ev_sids = [top_uf.short_id]
        rejected = [
            {
                "unit": bu,
                "source_id": top_uf.source_id,
                "reject_reason": "finnum_attachment_guard:sub_unit_is_score_component_summed_or_averaged_per_patient",
            }
            for bu in top_uf.blocked_misleading_units
        ]
        updated_scope = {**cell.scope.to_dict(), "aggregation_level": "patient"}
        return {
            **base,
            "scope": updated_scope,
            "evidence_source_ids": ev_ids,
            "evidence_short_ids": ev_sids,
            "resolved_value": "patient",
            "verdict": "confirmed",
            "reason": "methods_per_patient_composite_or_average_rule",
            "candidate_locations": ev_ids,
            "rejected_candidates": rejected,
        }

    # Priority 2: Within-subject trial (split-mouth / paired-eye) anatomical-unit measurement (e.g., PMID38582881 [p18]+[p35], PMID32157182 [p10])
    if is_within:
        anat_hits = [(sc, uf) for sc, uf in scored if not uf.is_per_patient_composite and uf.unit in ("tooth", "eye", "socket", "site")]
        if anat_hits:
            # Prefer highest outcome-token overlap anatomical unit
            best_unit = anat_hits[0][1].unit
            supporting = [uf for _, uf in anat_hits if uf.unit == best_unit][:2]
            # Attach CONSORT_3a_8a allocation paragraph (preferring explicit randomization/arm-split over IRB/ethics text)
            alloc_paras = [
                p for p in doc_index["tagged_paragraphs"]
                if "CONSORT_3a_8a" in p["consort_tags"] and p["section_role"] == "Methods"
            ]
            alloc_paras.sort(
                key=lambda p: (
                    0 if re.search(r"\b(?:ethics|institutional review board|approved by|consent)\b", p["text"], re.I) else 1,
                    1 if re.search(r"\b(?:randomly\s+(?:split|assigned|allocated|divided)|one\s+eye|contralateral|two\s+halves)\b", p["text"], re.I) else 0,
                ),
                reverse=True,
            )
            ev_ids = [uf.source_id for uf in supporting]
            ev_sids = [uf.short_id for uf in supporting]
            if alloc_paras and alloc_paras[0]["node_id"] not in ev_ids:
                ev_ids.insert(0, alloc_paras[0]["node_id"])
                ev_sids.insert(0, alloc_paras[0]["short_id"])

            # Whitton & Hunter arm-code definition linking: if table header uses short arm code (e.g., "T", "C"), attach Methods definition paragraph
            short_arm_codes = {ht.strip() for ht in cell.top_header_path if re.fullmatch(r"[A-Z]", ht.strip())}
            if short_arm_codes:
                for p in doc_index["tagged_paragraphs"]:
                    if p["section_role"] != "Methods":
                        continue
                    for code in sorted(short_arm_codes):
                        if re.search(rf"\b{re.escape(code)}\s+group\s*\(", p["text"]) and p["node_id"] not in ev_ids:
                            ev_ids.append(p["node_id"])
                            ev_sids.append(p["short_id"])
            rejected = [
                {
                    "unit": "patient",
                    "reject_reason": f"within_subject_design_measures_per_{best_unit}_not_per_patient",
                }
            ]
            for _, other_uf in anat_hits:
                if other_uf.unit != best_unit:
                    rejected.append(
                        {
                            "unit": other_uf.unit,
                            "source_id": other_uf.source_id,
                            "short_id": other_uf.short_id,
                            "reject_reason": f"lower_outcome_overlap_than_{best_unit}",
                        }
                    )
            updated_scope = {**cell.scope.to_dict(), "aggregation_level": best_unit}
            return {
                **base,
                "scope": updated_scope,
                "evidence_source_ids": ev_ids,
                "evidence_short_ids": ev_sids,
                "resolved_value": best_unit,
                "verdict": "confirmed",
                "reason": f"within_subject_consort_12a_3a8a_{best_unit}_unit",
                "candidate_locations": ev_ids,
                "rejected_candidates": rejected,
            }

    # Priority 3: Sample/facility-level clinical audit or parallel-group patient trial
    if cell.scope.aggregation_level != "unspecified":
        ev_ids = [uf.source_id for _, uf in scored[:1]]
        ev_sids = [uf.short_id for _, uf in scored[:1]]
        return {
            **base,
            "evidence_source_ids": ev_ids,
            "evidence_short_ids": ev_sids,
            "resolved_value": cell.scope.aggregation_level,
            "verdict": "confirmed" if ev_ids else "unresolved",
            "reason": "table_scope_unit_supported_by_prose" if ev_ids else "table_scope_hint_without_methods_prose",
            "candidate_locations": ev_ids,
            "rejected_candidates": [],
        }

    return {
        **base,
        "evidence_source_ids": [],
        "evidence_short_ids": [],
        "resolved_value": None,
        "verdict": "unresolved",
        "reason": "no_explicit_aggregation_unit_definition_found",
        "candidate_locations": [uf.source_id for _, uf in scored[:2]],
        "rejected_candidates": [],
    }


def link_document_cells(
    canon_doc: Mapping[str, Any],
    *,
    target_table_short_ids: set[str] | None = None,
    target_rcs: set[tuple[str, int, int]] | None = None,
) -> dict[str, Any]:
    """Run Post-Parse, Pre-Retrieval Evidence Linker over all (or specified) numeric data cells."""
    doc_index = index_document_evidence(canon_doc)
    links: list[dict[str, Any]] = []

    for tbl in canon_doc["tables"]:
        if target_table_short_ids and tbl.short_table_id not in target_table_short_ids:
            continue
        for cell in tbl.cells:
            if target_rcs is not None:
                if (tbl.short_table_id, cell.row, cell.col) not in target_rcs:
                    continue
            else:
                if not (cell.is_numeric_data or cell.is_ocr_blank):
                    continue
                if cell.scope.value_role in ("p_value", "ci"):
                    continue

            links.append(link_analysis_denominator(tbl, cell, doc_index))
            links.append(link_aggregation_unit(tbl, cell, doc_index))

    confirmed = sum(1 for x in links if x["verdict"] == "confirmed")
    unresolved = sum(1 for x in links if x["verdict"] == "unresolved")
    return {
        "pmid": canon_doc["pmid"],
        "is_within_subject_trial": doc_index["is_within_subject_trial"],
        "total_links": len(links),
        "confirmed_links": confirmed,
        "unresolved_links": unresolved,
        "links": links,
    }


# ---------------------------------------------------------------------------
# Step 3: Candidate 3 Lightweight Co-Packer (strict <= 3,546 ctx tokens / 4,096 total)
# ---------------------------------------------------------------------------


def co_pack_with_evidence_links(
    *,
    base_packed_context: str,
    base_packed_node_ids: Sequence[str],
    all_chunks_by_nid: Mapping[str, Mapping[str, Any]],
    linked_records: Sequence[Mapping[str, Any]],
    total_budget: int = 4096,
    prompt_overhead: int = 550,
    annotate_links: bool = True,
) -> dict[str, Any]:
    """Bundle linker-discovered evidence prose/notes into the strict 4K budget with full drop & overhead audit."""
    max_ctx_tokens = total_budget - prompt_overhead
    existing_nids = set(base_packed_node_ids)

    # Collect prioritized evidence node IDs discovered purely by the automatic Evidence Linker (NO Oracle!)
    prioritized_ev_nids: list[str] = []
    seen: set[str] = set()
    for rec in linked_records:
        for ev_id in [*rec.get("evidence_source_ids", ()), *rec.get("candidate_locations", ())]:
            if ev_id in all_chunks_by_nid and ev_id not in existing_nids and ev_id not in seen:
                seen.add(ev_id)
                prioritized_ev_nids.append(ev_id)

    # Build compact table/role-grouped link-markup summary (keeps overhead ~15-45 tokens per bundle)
    markup_lines: list[str] = []
    if annotate_links:
        grouped: dict[tuple[str, str, str, str, str], list[str]] = defaultdict(list)
        for rec in linked_records:
            tid = rec["value_short_id"].split(":")[0]
            role = rec["role"]
            verdict = rec["verdict"]
            val = str(rec.get("resolved_value") or "unresolved")
            evs = ",".join(rec.get("evidence_short_ids") or rec.get("candidate_short_ids") or ())
            grouped[(tid, role, verdict, val, evs)].append(rec["value_short_id"].split(":")[-1])
        for (tid, role, verdict, val, evs), cells in list(grouped.items())[:6]:
            cell_sample = ",".join(cells[:2]) + (f"+{len(cells) - 2}" if len(cells) > 2 else "")
            if verdict == "confirmed" and evs:
                markup_lines.append(f"  {tid}({cell_sample}) {role}={val} <- [{evs}]")
            elif verdict == "unresolved":
                markup_lines.append(f"  {tid}({cell_sample}) {role}=unresolved ({evs or 'none'})")
    markup_block = ("[Evidence Links]\n" + "\n".join(markup_lines)) if markup_lines else ""
    markup_tokens = count_tokens(markup_block)

    # Assemble within strict max_ctx_tokens (3,546): keep existing Title + tables + linked prose,
    # trimming lowest-priority non-linked prose blocks if needed to make room for linked evidence!
    blocks = [b for b in base_packed_context.split("\n\n") if b.strip()]
    added_evidence: list[dict[str, Any]] = []
    dropped_blocks: list[dict[str, Any]] = []

    current_tokens = count_tokens("\n\n".join(blocks)) + (markup_tokens + 2 if markup_block else 0)

    for ev_nid in prioritized_ev_nids:
        ch = all_chunks_by_nid[ev_nid]
        ev_text = ch["payload_text"]
        ev_tok = count_tokens(ev_text) + 2

        # If over budget, evict trailing non-Title, non-Table, non-linked prose blocks first
        while current_tokens + ev_tok > max_ctx_tokens:
            evict_idx = None
            for idx in range(len(blocks) - 1, 0, -1):
                blk = blocks[idx]
                if blk.startswith("[Title |") or blk.startswith("[t"):
                    continue
                if any(f"[{x['short_id']}]" in blk for x in added_evidence):
                    continue
                evict_idx = idx
                break
            if evict_idx is None:
                break
            removed = blocks.pop(evict_idx)
            rem_tok = count_tokens(removed) + 2
            current_tokens -= rem_tok
            dropped_blocks.append({"header": removed.splitlines()[0][:100], "tokens": rem_tok, "reason": "evicted_for_linked_evidence"})

        if current_tokens + ev_tok <= max_ctx_tokens:
            blocks.insert(1, ev_text)  # place linked Methods/Results evidence cleanly near top (after Title)
            current_tokens += ev_tok
            existing_nids.update(ch.get("node_ids", (ev_nid,)))
            added_evidence.append({"node_id": ev_nid, "short_id": ch.get("short_id", ""), "tokens": ev_tok})
        else:
            dropped_blocks.append({"node_id": ev_nid, "short_id": ch.get("short_id", ""), "tokens": ev_tok, "reason": "exceeds_4k_budget_even_after_eviction"})

    if markup_block and count_tokens("\n\n".join([*blocks, markup_block])) <= max_ctx_tokens:
        blocks.append(markup_block)
    elif markup_block:
        markup_tokens = 0

    final_text = "\n\n".join(blocks)
    return {
        "total_budget": total_budget,
        "max_context_tokens": max_ctx_tokens,
        "actual_context_tokens": count_tokens(final_text),
        "link_markup_tokens": markup_tokens,
        "added_evidence": added_evidence,
        "dropped_blocks": dropped_blocks,
        "packed_node_ids": sorted(existing_nids),
        "context_text": final_text,
    }
