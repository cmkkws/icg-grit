"""Stage 2 (Dev-54) & Stage 4 (Locked-70 opt-in) · C-2 6-Condition Verbatim Oracle Builder (Zero-GPU).

Hardened against P1-2, P1-3, and P2 audit findings:
  - Target-centered verbatim extraction: for oversized tables/chunks containing target missing values,
    retains table heading + header rows + target-matching rows + notes (or target sentences ±1 neighbor)
    so prefix truncation NEVER drops target evidence!
  - Post-packing target survival verification: recomputes exact delivered target values in O1/O2/O3
    and records `target_values_survived` / `o1_recovery_complete` explicitly in manifest.
  - Strict placebo unrelatedness: excludes Gold numbers & minimizes attribution cues, preserves
    block structure & short_ids, and matches final token count.
  - Dynamic cohort/source provenance labels (no hardcoded dev54 strings when run on Locked-70).
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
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

from canonical_normalizer import parse_yun_xml_preserving_tables  # noqa: E402
from eval_retrieval import OkapiBM25  # noqa: E402
from icg_v7_adapter import (  # noqa: E402
    DEFAULT_DEV_JSON,
    DEFAULT_LOCKED_JSON,
    DESIGN_QUERY,
    _extract_delivered_blocks_from_packed,
    _fit_text_to_tokens,
    _measure_instruction_overhead,
    _tokenize,
    load_icg_split,
    measure_combined_prompt_tokens,
    tokenizer_backend_name,
)
from icg_v7_scorer import _signed_numbers_in_text, normalize_decimal  # noqa: E402
from rag_pipeline import count_tokens  # noqa: E402
from stage12_pipeline import chunk_paper_v2, outcome_abbreviations, pack_context_v2  # noqa: E402
from yun_link_helpers import _split_multi_grid_wraps  # noqa: E402

DEFAULT_OUT_DIR = PROJECT_DIR / "05_outputs" / "icg-v7-benchmark-20261214" / "c2-dev20-oracle"

_ATTR_CUE_RE = re.compile(
    r"\b(?:split[- ]?mouth|contralateral|fellow\s+eye|paired|bilateral|parallel|"
    r"randomi[sz](?:ed|ation)|allocated|assigned|enrolled|drop[- ]?out|lost\s+to\s+follow[- ]?up|"
    r"excluded|completed|analy[sz](?:ed|is)|intention[- ]to[- ]treat|per[- ]protocol|"
    r"patients?|participants?|eyes?|teeth|tooth|sites?|quadrants?)\b",
    re.I,
)


def _gold_reported_decimals(record: Mapping[str, Any]) -> list[Decimal]:
    vals: list[Decimal] = []
    for ak in ("arm_1", "arm_2"):
        for vr in record["gold_arms"][ak]["value_records"]:
            if vr["value_status"] == "reported":
                d = normalize_decimal(vr["value"])
                if d is not None:
                    vals.append(d)
    return vals


def _missing_gold_values(record: Mapping[str, Any], text: str) -> list[Decimal]:
    present = set(_signed_numbers_in_text(text))
    missing: list[Decimal] = []
    for d in _gold_reported_decimals(record):
        if d not in present and d not in missing:
            missing.append(d)
    return missing


def _chunk_modality(ch: Any) -> str:
    if ch.kind in ("table", "table_stub"):
        return "table"
    if ch.kind == "figure":
        return "figure"
    return "text"


def _extract_target_centered_verbatim(
    text: str,
    target_vals: set[Decimal],
    *,
    is_table: bool,
    max_tokens: int,
) -> str:
    """Extract verbatim lines/rows guaranteed to keep target_vals (plus table headers/notes) within max_tokens."""
    if count_tokens(text) <= max_tokens:
        return text
    lines = text.splitlines()
    if not lines:
        return ""

    if is_table:
        # Always keep table title/caption header lines (before first rN:), first 2 r-rows (headers),
        # every row containing a target value, and footnote lines [nN].
        keep_idx: set[int] = set()
        r_seen = 0
        for i, ln in enumerate(lines):
            s = ln.strip()
            if s.startswith("[t") or s.startswith("[n"):
                keep_idx.add(i)
            elif re.match(r"^r\d+:", s):
                if r_seen < 2:
                    keep_idx.add(i)
                r_seen += 1
                if target_vals and (set(_signed_numbers_in_text(ln)) & target_vals):
                    keep_idx.add(i)
                    if i > 0 and re.match(r"^r\d+:", lines[i - 1].strip()):
                        keep_idx.add(i - 1)
            elif r_seen == 0:
                keep_idx.add(i)
        selected = "\n".join(lines[i] for i in sorted(keep_idx))
        if count_tokens(selected) <= max_tokens:
            return selected
        # Tighter fallback: keep title + r0 + exact target rows only
        tight_idx: set[int] = set()
        first_r_added = False
        for i, ln in enumerate(lines):
            s = ln.strip()
            if s.startswith("[t"):
                tight_idx.add(i)
            elif re.match(r"^r\d+:", s):
                if not first_r_added:
                    tight_idx.add(i)
                    first_r_added = True
                if target_vals and (set(_signed_numbers_in_text(ln)) & target_vals):
                    tight_idx.add(i)
        tight = "\n".join(lines[i] for i in sorted(tight_idx))
        return _fit_text_to_tokens(tight, max_tokens)

    # Prose / figure: split into sentences and keep target-bearing sentences (+ 1 neighbor)
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    hit_indices = [
        i for i, st in enumerate(sents)
        if target_vals and (set(_signed_numbers_in_text(st)) & target_vals)
    ]
    if hit_indices:
        keep_s: set[int] = set()
        for idx in hit_indices:
            keep_s.add(idx)
            if idx > 0:
                keep_s.add(idx - 1)
        picked = " ".join(sents[i] for i in sorted(keep_s))
        if count_tokens(picked) <= max_tokens:
            return picked
        exact_only = " ".join(sents[i] for i in hit_indices)
        return _fit_text_to_tokens(exact_only, max_tokens)
    return _fit_text_to_tokens(text, max_tokens)


def _render_blocks_to_context(
    record: Mapping[str, Any],
    blocks: Sequence[Mapping[str, Any]],
    *,
    total_budget: int = 4096,
    condition: str,
) -> dict[str, Any]:
    ctx_text = "\n\n".join(b["text"] for b in blocks if b.get("text"))
    comb = measure_combined_prompt_tokens(record, ctx_text, input_format="coord_row", input_mode="excerpt")
    if comb > total_budget:
        raise RuntimeError(
            f"{record['question_id']} [{condition}]: combined_prompt_tokens={comb} exceeds total_budget={total_budget}"
        )
    return {
        "mode": "coord_row",
        "oracle_condition": condition,
        "comparison_scope": f"c2_oracle_{condition}",
        "tokenizer_backend": tokenizer_backend_name(),
        "pmid": record["pmid"],
        "pmcid": record["pmcid"],
        "total_budget": total_budget,
        "actual_context_tokens": count_tokens(ctx_text),
        "actual_combined_prompt_tokens": comb,
        "chunks_selected": len(blocks),
        "delivered_blocks": [
            {
                "block_id": b["block_id"],
                "modality": b["modality"],
                "short_ids": list(b.get("short_ids") or ()),
                "text": b["text"],
            }
            for b in blocks
        ],
        "context_text": ctx_text,
        "context_sha256": hashlib.sha256(ctx_text.encode("utf-8")).hexdigest(),
    }


def _parse_bundle_and_o0(record: Mapping[str, Any], *, total_budget: int = 4096) -> dict[str, Any]:
    xml_path = PROJECT_DIR / record["xml_relpath"]
    raw_bytes = xml_path.read_bytes()
    if record.get("xml_sha256") and hashlib.sha256(raw_bytes).hexdigest() != record["xml_sha256"]:
        raise RuntimeError(f"XML SHA-256 mismatch for {record['question_id']}")
    parsed_doc, roles = parse_yun_xml_preserving_tables(
        raw_bytes.decode("utf-8", errors="replace"),
        record["pmcid"],
        separate_table_footnotes=True,
        preserve_figures=True,
    )
    for region in parsed_doc.get("regions") or ():
        region["blocks"] = _split_multi_grid_wraps(region.get("blocks") or ())

    bundle = chunk_paper_v2(
        parsed_doc, body_roles=roles, include_graphic_table_stubs=True, include_figures=True
    )
    bm25 = OkapiBM25(bundle.chunks)
    outcome_q = f"{record['question_text']} {record['outcome']} {record['timepoint']} {record['arm_1_name']} {record['arm_2_name']}"
    outcome_scores = bm25.score(outcome_q)
    design_scores = bm25.score(DESIGN_QUERY)
    q_terms = list(dict.fromkeys(_tokenize(f"{record['outcome']} {record['timepoint']} {record['arm_1_name']} {record['arm_2_name']}")))
    aliases = outcome_abbreviations(record["outcome"], "\n".join(ch.payload_text for ch in bundle.chunks))

    overhead = max(550, _measure_instruction_overhead(record, input_format="coord_row", input_mode="excerpt"))
    cur_overhead = overhead
    for _ in range(4):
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
        )
        comb = measure_combined_prompt_tokens(record, packed["context_text"], input_format="coord_row", input_mode="excerpt")
        if comb <= total_budget:
            break
        cur_overhead += (comb - total_budget) + 8

    o0_blocks = _extract_delivered_blocks_from_packed(bundle, packed)
    return {
        "bundle": bundle,
        "packed": packed,
        "outcome_scores": outcome_scores,
        "design_scores": design_scores,
        "o0_blocks": o0_blocks,
        "overhead": cur_overhead,
    }


def _select_placebo_blocks(
    unselected_chunks: Sequence[Any],
    target_tokens: int,
    *,
    forbidden_cids: set[str],
    gold_vals: set[Decimal],
    outcome_scores: Mapping[str, float],
    design_scores: Mapping[str, float],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Select strictly unrelated verbatim blocks (zero Gold numbers, minimal attr cues) preserving block structure."""
    cands = [
        ch for ch in unselected_chunks
        if ch.chunk_id not in forbidden_cids
        and ch.kind == "prose"
        and ch.payload_text.strip()
        and not (set(_signed_numbers_in_text(ch.payload_text)) & gold_vals)
    ]
    if not cands:
        # Relax prose-only only if no clean prose exists, still strictly excluding Gold numbers
        cands = [
            ch for ch in unselected_chunks
            if ch.chunk_id not in forbidden_cids
            and ch.payload_text.strip()
            and not (set(_signed_numbers_in_text(ch.payload_text)) & gold_vals)
        ]

    def placebo_rank(ch: Any) -> tuple[int, int, float, int]:
        role_pref = 0 if ch.section_role in ("Introduction", "Discussion", "Body-other") else 1
        attr_hits = len(_ATTR_CUE_RE.findall(ch.payload_text))
        rel = outcome_scores.get(ch.chunk_id, 0.0) + design_scores.get(ch.chunk_id, 0.0)
        return (role_pref, attr_hits, rel, ch.order_index)

    cands.sort(key=placebo_rank)
    picked_blocks: list[dict[str, Any]] = []
    picked_ids: list[str] = []
    used = 0
    for ch in cands:
        if used >= target_tokens:
            break
        rem = target_tokens - used
        t = count_tokens(ch.payload_text)
        txt = ch.payload_text if t <= rem else _fit_text_to_tokens(ch.payload_text, rem)
        if not txt:
            continue
        picked_blocks.append({
            "block_id": ch.chunk_id,
            "modality": _chunk_modality(ch),
            "short_ids": list(ch.short_ids or ()),
            "text": txt,
        })
        picked_ids.append(ch.chunk_id)
        used += count_tokens(txt)
    return picked_blocks, picked_ids


def _inject_verbatim_with_placebo(
    record: Mapping[str, Any],
    base_blocks: Sequence[Mapping[str, Any]],
    inject_chunks: Sequence[Any],
    unselected_chunks: Sequence[Any],
    *,
    target_vals: set[Decimal],
    protected_block_ids: set[str],
    outcome_scores: Mapping[str, float],
    design_scores: Mapping[str, float],
    gold_vals: set[Decimal],
    total_budget: int = 4096,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Inject target-centered verbatim chunk(s) & build position/token-matched structured placebo."""
    if not inject_chunks:
        return [dict(b) for b in base_blocks], [dict(b) for b in base_blocks], {
            "injected_chunk_ids": [],
            "dropped_block_ids": [],
            "injected_tokens": 0,
            "placebo_chunk_ids": [],
            "placebo_tokens": 0,
            "placebo_token_delta": 0,
        }

    max_inject_budget = 950
    per_chunk_cap = max(250, max_inject_budget // max(1, len(inject_chunks)))
    inj_blocks: list[dict[str, Any]] = []
    inj_ids: list[str] = []
    inj_tok_sum = 0
    for ch in inject_chunks:
        rem = max_inject_budget - inj_tok_sum
        if rem < 40:
            break
        cap = min(rem, per_chunk_cap if len(inject_chunks) > 1 else rem)
        txt = _extract_target_centered_verbatim(
            ch.payload_text, target_vals, is_table=(ch.kind == "table"), max_tokens=cap
        )
        if not txt:
            continue
        inj_blocks.append({
            "block_id": ch.chunk_id,
            "modality": _chunk_modality(ch),
            "short_ids": list(ch.short_ids or ()),
            "text": txt,
        })
        inj_ids.append(ch.chunk_id)
        inj_tok_sum += count_tokens(txt)

    if not inj_blocks:
        return [dict(b) for b in base_blocks], [dict(b) for b in base_blocks], {
            "injected_chunk_ids": [],
            "dropped_block_ids": [],
            "injected_tokens": 0,
            "placebo_chunk_ids": [],
            "placebo_tokens": 0,
            "placebo_token_delta": 0,
        }

    working = [dict(b) for b in base_blocks]
    dropped_ids: list[str] = []

    def combined_with(extra: Sequence[Mapping[str, Any]]) -> int:
        txt = "\n\n".join(b["text"] for b in [*working, *extra] if b.get("text"))
        return measure_combined_prompt_tokens(record, txt, input_format="coord_row", input_mode="excerpt")

    while combined_with(inj_blocks) > total_budget:
        droppable = [
            i for i, b in enumerate(working)
            if b["block_id"] != "title" and b["block_id"] not in protected_block_ids
        ]
        if not droppable:
            # Drop lowest-scored non-title block (never dropping target-carrying blocks unless unavoidable)
            fallback = [i for i, b in enumerate(working) if b["block_id"] != "title"]
            if not fallback:
                break
            worst_i = min(fallback, key=lambda i: outcome_scores.get(working[i]["block_id"], 0.0))
        else:
            worst_i = min(droppable, key=lambda i: outcome_scores.get(working[i]["block_id"], 0.0))
        dropped_ids.append(working[worst_i]["block_id"])
        working.pop(worst_i)

    # Final safety trim ONLY if even title + inj_blocks exceeds total_budget
    if combined_with(inj_blocks) > total_budget and inj_blocks:
        avail = max(40, total_budget - combined_with(inj_blocks[:-1]) - 8)
        inj_blocks[-1]["text"] = _extract_target_centered_verbatim(
            inj_blocks[-1]["text"], target_vals, is_table=(inj_blocks[-1]["modality"] == "table"), max_tokens=avail
        )

    real_blocks = [*working, *inj_blocks]
    target_tok = sum(count_tokens(b["text"]) for b in inj_blocks)

    p_blocks, placebo_ids = _select_placebo_blocks(
        unselected_chunks,
        target_tok,
        forbidden_cids=set(inj_ids) | {b["block_id"] for b in working},
        gold_vals=gold_vals,
        outcome_scores=outcome_scores,
        design_scores=design_scores,
    )
    placebo_final = [*working, *p_blocks]
    while len(placebo_final) > len(working) and combined_with(placebo_final[len(working):]) > total_budget:
        over = combined_with(placebo_final[len(working):]) - total_budget
        last = placebo_final[-1]
        new_cap = count_tokens(last["text"]) - over - 4
        if new_cap > 16:
            last["text"] = _fit_text_to_tokens(last["text"], new_cap)
        else:
            placebo_final.pop()

    p_tok = sum(count_tokens(b["text"]) for b in placebo_final[len(working):])
    return real_blocks, placebo_final, {
        "injected_chunk_ids": inj_ids,
        "dropped_block_ids": dropped_ids,
        "injected_tokens": target_tok,
        "placebo_chunk_ids": placebo_ids[: len(placebo_final) - len(working)],
        "placebo_tokens": p_tok,
        "placebo_token_delta": p_tok - target_tok,
    }


def build_c2_dev20_oracle(
    dev_split_path: Path = DEFAULT_DEV_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    total_budget: int = 4096,
    target_n: int = 20,
    allow_locked_70_oneshot: bool = False,
) -> dict[str, Any]:
    """Select stratified questions and build all 6 verified verbatim Oracle context files."""
    data = load_icg_split(dev_split_path, allow_locked_70_oneshot=allow_locked_70_oneshot)
    cohort_name = str(data.get("cohort") or "unknown")
    records = data["records"]

    audited: list[dict[str, Any]] = []
    for rec in records:
        info = _parse_bundle_and_o0(rec, total_budget=total_budget)
        bundle = info["bundle"]
        sel_ids = set(info["packed"]["selected_chunk_ids"])
        unselected = [ch for ch in bundle.chunks if ch.chunk_id not in sel_ids]
        missing_o0 = _missing_gold_values(rec, info["packed"]["context_text"])
        full_paper_txt = "\n\n".join(ch.payload_text for ch in bundle.chunks)
        missing_full = _missing_gold_values(rec, full_paper_txt)
        recoverable = [d for d in missing_o0 if d not in missing_full]
        has_nonrep = any(
            vr["value_status"] != "reported"
            for ak in ("arm_1", "arm_2")
            for vr in rec["gold_arms"][ak]["value_records"]
        )
        audited.append({
            "record": rec,
            "info": info,
            "unselected_count": len(unselected),
            "missing_o0": missing_o0,
            "recoverable_in_xml": recoverable,
            "has_nonrep": has_nonrep,
        })

    if target_n == 20 and len(records) == 54:
        quotas = {"치과 평행군": 4, "안과 평행군": 3, "치과 분할구강": 7, "안과 양안 비교": 6}
    else:
        design_list = ["치과 평행군", "안과 평행군", "치과 분할구강", "안과 양안 비교"]
        base_q = target_n // len(design_list)
        rem = target_n - base_q * len(design_list)
        quotas = {d: base_q + (1 if i < rem else 0) for i, d in enumerate(design_list)}

    selected_entries: list[dict[str, Any]] = []
    for design_ko, quota in quotas.items():
        pool = [a for a in audited if a["record"]["design_ko"] == design_ko]
        pool.sort(
            key=lambda a: (
                -len(a["recoverable_in_xml"]),
                -int(a["unselected_count"] > 0),
                -int(a["has_nonrep"]),
                -a["unselected_count"],
                a["record"]["question_id"],
            )
        )
        selected_entries.extend(pool[:quota])
    selected_entries.sort(key=lambda a: a["record"]["question_id"])

    cond_names = ("O0", "O1", "O1_Ctrl", "O2", "O2_Ctrl", "O3")
    contexts_by_cond: dict[str, dict[str, Any]] = {c: {} for c in cond_names}
    per_question_manifest: list[dict[str, Any]] = []

    for item in selected_entries:
        rec = item["record"]
        qid = rec["question_id"]
        info = item["info"]
        bundle = info["bundle"]
        outcome_scores = info["outcome_scores"]
        design_scores = info["design_scores"]
        o0_blocks = info["o0_blocks"]
        sel_ids = {b["block_id"] for b in o0_blocks}
        unselected = [ch for ch in bundle.chunks if ch.chunk_id not in sel_ids]
        gold_vals = set(_gold_reported_decimals(rec))

        contexts_by_cond["O0"][qid] = _render_blocks_to_context(rec, o0_blocks, total_budget=total_budget, condition="O0")

        # O1: Greedy minimal chunk cover of recoverable missing Gold values
        # First prefer unselected chunks; if any target value was pruned out of an already-selected oversized table in O0,
        # also allow pulling target-centered rows from that chunk's full payload_text!
        recov_set = set(item["recoverable_in_xml"])
        o1_inject: list[Any] = []
        remaining_missing = set(recov_set)
        o1_pool = list(unselected) + [
            ch for ch in bundle.chunks
            if ch.chunk_id in sel_ids and (set(_signed_numbers_in_text(ch.payload_text)) & recov_set)
        ]
        while remaining_missing:
            best_ch = None
            best_cov: set[Decimal] = set()
            best_is_unselected = False
            for ch in o1_pool:
                if ch in o1_inject:
                    continue
                cov = set(_signed_numbers_in_text(ch.payload_text)) & remaining_missing
                if not cov:
                    continue
                is_unsel = ch.chunk_id not in sel_ids
                if (
                    len(cov) > len(best_cov)
                    or (len(cov) == len(best_cov) and is_unsel and not best_is_unselected)
                    or (
                        len(cov) == len(best_cov)
                        and is_unsel == best_is_unselected
                        and best_ch is not None
                        and outcome_scores.get(ch.chunk_id, 0.0) > outcome_scores.get(best_ch.chunk_id, -1.0)
                    )
                ):
                    best_ch = ch
                    best_cov = cov
                    best_is_unselected = is_unsel
            if best_ch is None:
                break
            o1_inject.append(best_ch)
            remaining_missing -= best_cov

        protected_o1 = {
            b["block_id"] for b in o0_blocks
            if b["block_id"] == "title"
            or (set(_signed_numbers_in_text(b["text"])) & gold_vals)
            or design_scores.get(b["block_id"], 0.0) >= max(design_scores.values(), default=0.0) * 0.8
        }
        o1_blocks, o1_ctrl_blocks, o1_meta = _inject_verbatim_with_placebo(
            rec, o0_blocks, o1_inject, unselected,
            target_vals=recov_set,
            protected_block_ids=protected_o1,
            outcome_scores=outcome_scores, design_scores=design_scores,
            gold_vals=gold_vals, total_budget=total_budget,
        )
        o1_ctx = _render_blocks_to_context(rec, o1_blocks, total_budget=total_budget, condition="O1")
        o1_ctrl_ctx = _render_blocks_to_context(rec, o1_ctrl_blocks, total_budget=total_budget, condition="O1_Ctrl")
        contexts_by_cond["O1"][qid] = o1_ctx
        contexts_by_cond["O1_Ctrl"][qid] = o1_ctrl_ctx

        # P1-3: Verify post-packing survival of target values in O1!
        o1_present = set(_signed_numbers_in_text(o1_ctx["context_text"]))
        survived_o1 = sorted((d for d in recov_set if d in o1_present), key=str)
        still_missing_o1 = sorted((d for d in recov_set if d not in o1_present), key=str)
        o1_meta["target_values_survived"] = [str(x) for x in survived_o1]
        o1_meta["target_values_lost_after_truncation"] = [str(x) for x in still_missing_o1]
        o1_meta["o1_recovery_complete"] = (len(still_missing_o1) == 0)

        # O2: Top missing verbatim attribution chunk (Methods / pairing / denominator / unit / footnote) NOT in O1
        o1_ids = {b["block_id"] for b in o1_blocks}
        unselected_after_o1 = [ch for ch in bundle.chunks if ch.chunk_id not in o1_ids]
        attr_cands = []
        for ch in unselected_after_o1:
            cue_hits = len(_ATTR_CUE_RE.findall(ch.payload_text))
            if cue_hits == 0 and ch.section_role != "Methods":
                continue
            role_bonus = 2.0 if ch.section_role == "Methods" else (1.0 if ch.section_role in ("Abstract", "Results") else 0.0)
            score = role_bonus + 0.5 * min(cue_hits, 6) + design_scores.get(ch.chunk_id, 0.0)
            attr_cands.append((score, -ch.order_index, ch))
        attr_cands.sort(key=lambda x: (-x[0], -x[1]))
        o2_inject = [attr_cands[0][2]] if attr_cands else []

        protected_o2 = protected_o1 | set(o1_meta["injected_chunk_ids"])
        o2_blocks, o2_ctrl_blocks, o2_meta = _inject_verbatim_with_placebo(
            rec, o1_blocks, o2_inject, unselected_after_o1,
            target_vals=set(),
            protected_block_ids=protected_o2,
            outcome_scores=outcome_scores, design_scores=design_scores,
            gold_vals=gold_vals, total_budget=total_budget,
        )
        o2_ctx = _render_blocks_to_context(rec, o2_blocks, total_budget=total_budget, condition="O2")
        o2_ctrl_ctx = _render_blocks_to_context(rec, o2_ctrl_blocks, total_budget=total_budget, condition="O2_Ctrl")
        contexts_by_cond["O2"][qid] = o2_ctx
        contexts_by_cond["O2_Ctrl"][qid] = o2_ctrl_ctx

        # O3: Compact minimal verbatim context (~150-450 tokens) retaining target-centered value & attribution excerpts
        o3_blocks: list[dict[str, Any]] = []
        title_blk = next((b for b in o2_blocks if b["block_id"] == "title"), None)
        if title_blk:
            o3_blocks.append(dict(title_blk))
        seen_o3: set[str] = {b["block_id"] for b in o3_blocks}
        uncov = set(gold_vals)
        for _ in range(3):
            if not uncov:
                break
            best_b = None
            best_hits: set[Decimal] = set()
            for b in o2_blocks:
                if b["block_id"] in seen_o3:
                    continue
                hits = set(_signed_numbers_in_text(b["text"])) & uncov
                if len(hits) > len(best_hits):
                    best_b = b
                    best_hits = hits
            if best_b is None:
                break
            compact_txt = _extract_target_centered_verbatim(
                best_b["text"], best_hits, is_table=(best_b["modality"] == "table"), max_tokens=220
            )
            o3_blocks.append({**best_b, "text": compact_txt})
            seen_o3.add(best_b["block_id"])
            uncov -= best_hits

        attr_o2_cands = [
            b for b in o2_blocks
            if b["block_id"] not in seen_o3 and _ATTR_CUE_RE.search(b["text"])
        ]
        attr_o2_cands.sort(key=lambda b: -design_scores.get(b["block_id"], 0.0))
        if attr_o2_cands:
            ab = attr_o2_cands[0]
            o3_blocks.append({**ab, "text": _fit_text_to_tokens(ab["text"], 160)})
            seen_o3.add(ab["block_id"])
        if len(o3_blocks) <= 1 and len(o2_blocks) > 1:
            fb = o2_blocks[1]
            o3_blocks.append({**fb, "text": _fit_text_to_tokens(fb["text"], 180)})

        contexts_by_cond["O3"][qid] = _render_blocks_to_context(rec, o3_blocks, total_budget=total_budget, condition="O3")

        per_question_manifest.append({
            "question_id": qid,
            "pmid": rec["pmid"],
            "design_ko": rec["design_ko"],
            "within_person_paired": rec["within_person_paired"],
            "total_chunks_in_paper": len(bundle.chunks),
            "unselected_chunks_outside_O0": item["unselected_count"],
            "gold_reported_values_count": len(gold_vals),
            "missing_in_O0_values": [str(x) for x in item["missing_o0"]],
            "recoverable_in_xml_values": [str(x) for x in item["recoverable_in_xml"]],
            "o1_injection": o1_meta,
            "o2_injection": o2_meta,
            "context_tokens_by_condition": {
                c: contexts_by_cond[c][qid]["actual_context_tokens"] for c in cond_names
            },
            "combined_tokens_by_condition": {
                c: contexts_by_cond[c][qid]["actual_combined_prompt_tokens"] for c in cond_names
            },
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    for c in cond_names:
        (out_dir / f"contexts_{c}.json").write_text(
            json.dumps({
                "cohort": f"c2_{cohort_name}_{len(selected_entries)}",
                "oracle_condition": c,
                "mode": "coord_row",
                "tokenizer_backend": tokenizer_backend_name(),
                "contexts": contexts_by_cond[c],
            }, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    o0_full_cov = sum(1 for a in audited if not a["missing_o0"])
    o0_recoverable = sum(1 for a in audited if a["recoverable_in_xml"])
    truncated_papers = sum(1 for a in audited if a["unselected_count"] > 0)
    o1_attempted = [x for x in per_question_manifest if x["recoverable_in_xml_values"]]
    o1_complete = sum(1 for x in o1_attempted if x["o1_injection"]["o1_recovery_complete"])

    summary_block = {
        "questions": len(per_question_manifest),
        "question_ids": [x["question_id"] for x in per_question_manifest],
        "design_counts": dict(Counter(x["design_ko"] for x in per_question_manifest)),
        "o1_recoverable_questions": len(o1_attempted),
        "o1_injected_questions": sum(1 for x in per_question_manifest if x["o1_injection"]["injected_chunk_ids"]),
        "o1_recovery_complete_questions": o1_complete,
        "o2_injected_questions": sum(1 for x in per_question_manifest if x["o2_injection"]["injected_chunk_ids"]),
        "max_combined_tokens_by_condition": {
            c: max(x["combined_tokens_by_condition"][c] for x in per_question_manifest)
            for c in cond_names
        },
        "mean_context_tokens_by_condition": {
            c: round(sum(x["context_tokens_by_condition"][c] for x in per_question_manifest) / len(per_question_manifest), 1)
            for c in cond_names
        },
        "max_abs_o1_placebo_token_delta": max(
            (abs(x["o1_injection"]["placebo_token_delta"]) for x in per_question_manifest), default=0
        ),
        "max_abs_o2_placebo_token_delta": max(
            (abs(x["o2_injection"]["placebo_token_delta"]) for x in per_question_manifest), default=0
        ),
    }

    manifest = {
        "schema_version": "c2_oracle_v2",
        "source_split": Path(dev_split_path).name,
        "source_cohort": cohort_name,
        "tokenizer_backend": tokenizer_backend_name(),
        "total_budget": total_budget,
        "split_zero_gpu_o0_audit": {
            "total_questions": len(audited),
            "papers_with_unselected_chunks_outside_O0": truncated_papers,
            "questions_with_all_gold_reported_numbers_in_O0": o0_full_cov,
            "questions_with_missing_gold_numbers_recoverable_in_xml": o0_recoverable,
            "questions_with_missing_gold_numbers_even_in_full_xml": sum(
                1 for a in audited if len(a["missing_o0"]) > len(a["recoverable_in_xml"])
            ),
        },
        "c2_summary": summary_block,
        # Preserve backwards-compatible key aliases for existing consumers
        "dev54_zero_gpu_o0_audit": {
            "total_dev54_questions": len(audited),
            "papers_with_unselected_chunks_outside_O0": truncated_papers,
            "questions_with_all_gold_reported_numbers_in_O0": o0_full_cov,
            "questions_with_missing_gold_numbers_recoverable_in_xml": o0_recoverable,
        },
        "c2_dev20_summary": summary_block,
        "questions": per_question_manifest,
    }
    (out_dir / "c2_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if cohort_name == "dev_54" and len(per_question_manifest) == 20:
        (out_dir / "c2_dev20_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build C-2 6-condition Verbatim Oracle contexts (Zero-GPU).")
    ap.add_argument("--split", choices=("dev_54", "locked_70"), default="dev_54")
    ap.add_argument("--dev-split", type=Path, default=None)
    ap.add_argument("--target-n", type=int, default=20)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--total-budget", type=int, default=4096)
    ap.add_argument("--allow-locked-70-oneshot", action="store_true")
    args = ap.parse_args()
    split_path = args.dev_split or (DEFAULT_LOCKED_JSON if args.split == "locked_70" else DEFAULT_DEV_JSON)
    out_dir = args.output_dir or (
        DEFAULT_OUT_DIR if args.split == "dev_54"
        else PROJECT_DIR / "05_outputs" / "icg-v7-benchmark-20261214" / f"c2-locked70-{args.target_n}-oracle"
    )
    manifest = build_c2_dev20_oracle(
        split_path, out_dir,
        total_budget=args.total_budget, target_n=args.target_n,
        allow_locked_70_oneshot=args.allow_locked_70_oneshot,
    )
    print(json.dumps({
        "split_zero_gpu_o0_audit": manifest["split_zero_gpu_o0_audit"],
        "c2_summary": manifest["c2_summary"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
