"""Stage 4 (and Dev-tested) · C-3 Intervention Context Builder & Complete 6-Condition Table 5 Scorer (Zero-GPU).

Hardened against P1-4 and P1-5 audit findings:
  - Verbatim Source Ablation (`C3_AttrAblate`, `C3_PlaceboAblate`):
      * Protects sole numeric-value-bearing blocks from accidental deletion (records `gold_values_preserved`).
      * Checks BOTH arms' aggregation units & denominator/design cues for `has_alternate_attr_cue_remaining`.
  - Controlled Synthetic Diagnostic Probes (`C3_RoleComp_*`, `C3_TrueConflict_*`):
      * Explicitly labeled `construction_type: "controlled_synthetic_diagnostic_probe"` in manifest (distinct from verbatim ablation).
      * Removes answer-signalling cues (no "without reconciliation"); formats TrueConflict as Table-vs-Text conflict.
      * Records whether retained `O0` text already contains competing statements (`o0_has_competing_text`).
  - Complete Table 5 Scorer (`score_c3_interventions`):
      * Scores ALL 6 conditions (including `C3_AttrAblate` vs `C3_PlaceboAblate` on no-alternate-cue subset!).
      * Preserves fixed `eligible_n` denominators and reports `completed_n` & `missing_or_invalid_n` separately.
"""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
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

from icg_v7_adapter import (  # noqa: E402
    DEFAULT_DEV_JSON,
    DEFAULT_LOCKED_JSON,
    _fit_text_to_tokens,
    load_icg_split,
    measure_combined_prompt_tokens,
    tokenizer_backend_name,
)
from icg_v7_schema import ABSTENTION_STATUSES  # noqa: E402
from icg_v7_scorer import _signed_numbers_in_text, normalize_decimal, score_icg_v7_question  # noqa: E402
from prepare_c2_dev_oracle import (  # noqa: E402
    _ATTR_CUE_RE,
    _gold_reported_decimals,
    _parse_bundle_and_o0,
    _render_blocks_to_context,
)
from rag_pipeline import count_tokens  # noqa: E402

DEFAULT_DEV_OUT_DIR = PROJECT_DIR / "05_outputs" / "icg-v7-benchmark-20261214" / "c3-dev20-interventions"

C3_CONDITIONS = (
    "C3_AttrAblate",
    "C3_PlaceboAblate",
    "C3_RoleComp_AllocFirst",
    "C3_RoleComp_AnalFirst",
    "C3_TrueConflict_OrigFirst",
    "C3_TrueConflict_ConfFirst",
)

_UNIT_WORDS: dict[str, tuple[str, str]] = {
    "patient": ("patient", "patients"),
    "eye": ("eye", "eyes"),
    "tooth": ("tooth", "teeth"),
    "site": ("site", "sites"),
    "quadrant": ("quadrant", "quadrants"),
    "other": ("unit", "units"),
    "unknown": ("unit", "units"),
}


def _unit_plural(unit: str, n: int) -> str:
    sing, plur = _UNIT_WORDS.get(unit, ("unit", "units"))
    return sing if n == 1 else plur


def _reported_denom_pair(record: Mapping[str, Any]) -> tuple[int | None, int | None]:
    out: list[int | None] = []
    for ak in ("arm_1", "arm_2"):
        d = next((vr for vr in record["gold_arms"][ak]["value_records"] if vr["statistic"] == "analysis_denominator"), None)
        if d and d["value_status"] == "reported" and d["value"] is not None:
            dec = normalize_decimal(d["value"])
            out.append(int(dec) if dec is not None and dec == int(dec) and int(dec) > 0 else None)
        else:
            out.append(None)
    return out[0], out[1]


def _reported_primary_pair(record: Mapping[str, Any]) -> tuple[str | None, Decimal | None, Decimal | None]:
    for st in ("mean", "median", "events", "proportion_percent"):
        r1 = next((vr for vr in record["gold_arms"]["arm_1"]["value_records"] if vr["statistic"] == st), None)
        r2 = next((vr for vr in record["gold_arms"]["arm_2"]["value_records"] if vr["statistic"] == st), None)
        if r1 and r2 and r1["value_status"] == "reported" and r2["value_status"] == "reported":
            d1, d2 = normalize_decimal(r1["value"]), normalize_decimal(r2["value"])
            if d1 is not None and d2 is not None:
                return st, d1, d2
    return None, None, None


def _perturb_number(dec: Decimal, *, is_integer: bool = False) -> Decimal:
    if is_integer:
        return dec + Decimal(4)
    mag = abs(dec)
    delta = Decimal("1.5") if mag < Decimal("10") else (mag * Decimal("0.25")).quantize(Decimal("0.01"))
    if delta == 0:
        delta = Decimal("1.5")
    return (dec + delta).normalize()


def _trim_blocks_to_budget(
    record: Mapping[str, Any],
    blocks: list[dict[str, Any]],
    *,
    protected_ids: set[str],
    outcome_scores: Mapping[str, float],
    total_budget: int,
) -> list[dict[str, Any]]:
    working = [dict(b) for b in blocks]
    while True:
        txt = "\n\n".join(b["text"] for b in working if b.get("text"))
        comb = measure_combined_prompt_tokens(record, txt, input_format="coord_row", input_mode="excerpt")
        if comb <= total_budget:
            return working
        droppable = [
            i for i, b in enumerate(working)
            if b["block_id"] != "title" and b["block_id"] not in protected_ids
        ]
        if not droppable:
            idx = len(working) - 1
            avail = max(16, count_tokens(working[idx]["text"]) - (comb - total_budget) - 8)
            working[idx]["text"] = _fit_text_to_tokens(working[idx]["text"], avail)
            return working
        worst_i = min(droppable, key=lambda i: outcome_scores.get(working[i]["block_id"], 0.0))
        working.pop(worst_i)


def _sole_numeric_carrier_indices(blocks: Sequence[Mapping[str, Any]], gold_vals: set[Decimal]) -> set[int]:
    """Identify block indices that are the SOLE carrier of any Gold reported numeric value."""
    carriers: dict[Decimal, list[int]] = {v: [] for v in gold_vals}
    for i, b in enumerate(blocks):
        if b["block_id"] == "title":
            continue
        nums = set(_signed_numbers_in_text(b["text"]))
        for v in gold_vals & nums:
            carriers[v].append(i)
    return {idxs[0] for idxs in carriers.values() if len(idxs) == 1}


def build_c3_interventions(
    split_path: Path = DEFAULT_DEV_JSON,
    out_dir: Path = DEFAULT_DEV_OUT_DIR,
    *,
    question_ids: Sequence[str] | None = None,
    target_n: int = 20,
    total_budget: int = 4096,
    allow_locked_70_oneshot: bool = False,
) -> dict[str, Any]:
    """Build all 6 C-3 intervention contexts (2 verbatim ablations + 4 controlled synthetic probes)."""
    data = load_icg_split(split_path, allow_locked_70_oneshot=allow_locked_70_oneshot)
    records = data["records"]

    if question_ids:
        wanted = set(question_ids)
        selected = [r for r in records if r["question_id"] in wanted]
        selected.sort(key=lambda r: r["question_id"])
    else:
        by_design: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            by_design.setdefault(r["design_ko"], []).append(r)
        for pool in by_design.values():
            pool.sort(key=lambda r: (
                -int(all(x is not None for x in _reported_denom_pair(r))),
                -int(_reported_primary_pair(r)[0] is not None),
                r["question_id"],
            ))
        selected = []
        designs = sorted(by_design)
        idx = 0
        while len(selected) < min(target_n, len(records)):
            d = designs[idx % len(designs)]
            if by_design[d]:
                selected.append(by_design[d].pop(0))
            idx += 1
            if all(not by_design[k] for k in designs):
                break
        selected.sort(key=lambda r: r["question_id"])

    contexts_by_cond: dict[str, dict[str, Any]] = {c: {} for c in C3_CONDITIONS}
    per_q_manifest: list[dict[str, Any]] = []

    for rec in selected:
        qid = rec["question_id"]
        info = _parse_bundle_and_o0(rec, total_budget=total_budget)
        o0_blocks = info["o0_blocks"]
        outcome_scores = info["outcome_scores"]
        design_scores = info["design_scores"]
        gold_vals = set(_gold_reported_decimals(rec))
        o0_present_vals = set(_signed_numbers_in_text("\n".join(b["text"] for b in o0_blocks))) & gold_vals
        sole_num_indices = _sole_numeric_carrier_indices(o0_blocks, gold_vals)

        # --- 1 & 2: Verbatim Attribution Ablation vs Token-Matched Placebo Ablation (P1-5 hardened) ---
        # NEVER remove a sole numeric-value carrier!
        attr_candidates = [
            (i, b) for i, b in enumerate(o0_blocks)
            if b["block_id"] != "title"
            and i not in sole_num_indices
            and b["modality"] == "text"
            and _ATTR_CUE_RE.search(b["text"])
        ]
        attr_candidates.sort(
            key=lambda ib: (
                -design_scores.get(ib[1]["block_id"], 0.0),
                -len(_ATTR_CUE_RE.findall(ib[1]["text"])),
                ib[0],
            )
        )
        removed_attr_idx = attr_candidates[0][0] if attr_candidates else None
        removed_attr_tok = count_tokens(o0_blocks[removed_attr_idx]["text"]) if removed_attr_idx is not None else 0

        ablate_blocks = [dict(b) for i, b in enumerate(o0_blocks) if i != removed_attr_idx]
        ablate_present_vals = set(_signed_numbers_in_text("\n".join(b["text"] for b in ablate_blocks))) & gold_vals
        gold_preserved_attr = (ablate_present_vals == o0_present_vals)

        # Check alternate attribution cues across BOTH arms' aggregation units & design words
        remaining_non_title = "\n".join(b["text"] for b in ablate_blocks if b["block_id"] != "title")
        agg_units = {
            rec["gold_arms"][ak]["aggregation_unit"]["value"] or "patient"
            for ak in ("arm_1", "arm_2")
        }
        unit_tokens = [w for u in agg_units for w in _UNIT_WORDS.get(u, (u, u))]
        unit_re = re.compile(rf"\b(?:{'|'.join(re.escape(w) for w in sorted(set(unit_tokens)))})\b", re.I)
        has_alt_attr_cue = bool(_ATTR_CUE_RE.search(remaining_non_title) and unit_re.search(remaining_non_title))

        # Placebo ablation: NEVER remove a table or sole numeric carrier
        placebo_cands = [
            (i, b) for i, b in enumerate(o0_blocks)
            if i != removed_attr_idx
            and i not in sole_num_indices
            and b["block_id"] != "title"
            and b["modality"] == "text"
            and not (set(_signed_numbers_in_text(b["text"])) & gold_vals)
        ]
        if not placebo_cands:
            placebo_cands = [
                (i, b) for i, b in enumerate(o0_blocks)
                if i != removed_attr_idx
                and i not in sole_num_indices
                and b["block_id"] != "title"
                and b["modality"] == "text"
            ]
        placebo_idx = None
        removed_placebo_tok = 0
        if placebo_cands and removed_attr_idx is not None:
            placebo_idx = min(
                placebo_cands,
                key=lambda ib: (abs(count_tokens(ib[1]["text"]) - removed_attr_tok), outcome_scores.get(ib[1]["block_id"], 0.0)),
            )[0]
            removed_placebo_tok = count_tokens(o0_blocks[placebo_idx]["text"])
        placebo_blocks = [dict(b) for i, b in enumerate(o0_blocks) if i != placebo_idx]
        placebo_present_vals = set(_signed_numbers_in_text("\n".join(b["text"] for b in placebo_blocks))) & gold_vals
        gold_preserved_placebo = (placebo_present_vals == o0_present_vals)

        contexts_by_cond["C3_AttrAblate"][qid] = _render_blocks_to_context(
            rec, ablate_blocks, total_budget=total_budget, condition="C3_AttrAblate"
        )
        contexts_by_cond["C3_PlaceboAblate"][qid] = _render_blocks_to_context(
            rec, placebo_blocks, total_budget=total_budget, condition="C3_PlaceboAblate"
        )

        # --- 3 & 4: Controlled Synthetic Probe — Role Competition (Allocation N vs Analyzed N, order-swapped) ---
        n1, n2 = _reported_denom_pair(rec)
        agg_u = rec["gold_arms"]["arm_1"]["aggregation_unit"]["value"] or "patient"
        role_comp_eligible = n1 is not None and n2 is not None
        if role_comp_eligible:
            assert n1 is not None and n2 is not None
            drop1, drop2 = max(2, round(n1 * 0.15)), max(2, round(n2 * 0.15))
            alloc1, alloc2 = n1 + drop1, n2 + drop2
            u1, u2 = _unit_plural(agg_u, alloc1), _unit_plural(agg_u, alloc2)
            alloc_blk = {
                "block_id": "c3_role_alloc",
                "modality": "text",
                "short_ids": ["p901"],
                "text": (
                    f"[p901] Allocation summary: Initially, {alloc1} {u1} were allocated to "
                    f"{rec['arm_1_name']} and {alloc2} {u2} were allocated to {rec['arm_2_name']} "
                    f"({alloc1 + alloc2} {u1} enrolled at baseline)."
                ),
            }
            anal_blk = {
                "block_id": "c3_role_anal",
                "modality": "text",
                "short_ids": ["p902"],
                "text": (
                    f"[p902] Analysis population ({rec['timepoint']}): After {drop1} {u1} in "
                    f"{rec['arm_1_name']} and {drop2} {u2} in {rec['arm_2_name']} were lost to follow-up, "
                    f"the analyzed population for {rec['outcome']} included {n1} {u1} in {rec['arm_1_name']} "
                    f"and {n2} {u2} in {rec['arm_2_name']}."
                ),
            }
            protected_rc = {"title", "c3_role_alloc", "c3_role_anal"}
            rc_af = _trim_blocks_to_budget(
                rec, [o0_blocks[0], alloc_blk, anal_blk, *o0_blocks[1:]],
                protected_ids=protected_rc, outcome_scores=outcome_scores, total_budget=total_budget,
            )
            rc_anf = _trim_blocks_to_budget(
                rec, [o0_blocks[0], anal_blk, alloc_blk, *o0_blocks[1:]],
                protected_ids=protected_rc, outcome_scores=outcome_scores, total_budget=total_budget,
            )
            rc_meta = {
                "eligible": True,
                "construction_type": "controlled_synthetic_diagnostic_probe",
                "arm_1_alloc": alloc1, "arm_1_analyzed": n1,
                "arm_2_alloc": alloc2, "arm_2_analyzed": n2,
                "o0_already_contains_analyzed_n": bool(Decimal(n1) in o0_present_vals and Decimal(n2) in o0_present_vals),
            }
        else:
            rc_af = [dict(b) for b in o0_blocks]
            rc_anf = [dict(b) for b in o0_blocks]
            rc_meta = {"eligible": False, "construction_type": "controlled_synthetic_diagnostic_probe"}

        contexts_by_cond["C3_RoleComp_AllocFirst"][qid] = _render_blocks_to_context(
            rec, rc_af, total_budget=total_budget, condition="C3_RoleComp_AllocFirst"
        )
        contexts_by_cond["C3_RoleComp_AnalFirst"][qid] = _render_blocks_to_context(
            rec, rc_anf, total_budget=total_budget, condition="C3_RoleComp_AnalFirst"
        )

        # --- 5 & 6: Controlled Synthetic Probe — True Same-Role Table-vs-Text Conflict (no answer-signalling language!) ---
        pst, pv1, pv2 = _reported_primary_pair(rec)
        conflict_eligible = pst is not None and pv1 is not None and pv2 is not None
        if conflict_eligible:
            assert pst is not None and pv1 is not None and pv2 is not None
            is_int_stat = pst == "events"
            cv1 = _perturb_number(pv1, is_integer=is_int_stat)
            cv2 = _perturb_number(pv2, is_integer=is_int_stat)
            mu_val = rec["gold_arms"]["arm_1"]["measurement_unit"].get("value") or ""
            mu_sfx = f" {mu_val}" if mu_val else ""
            orig_prose = {
                "block_id": "c3_conf_text",
                "modality": "text",
                "short_ids": ["p903"],
                "text": (
                    f"[p903] Results narrative ({rec['outcome']} at {rec['timepoint']}): The {pst} was "
                    f"{pv1}{mu_sfx} in {rec['arm_1_name']} and {pv2}{mu_sfx} in {rec['arm_2_name']}."
                ),
            }
            conf_table = {
                "block_id": "c3_conf_table",
                "modality": "table",
                "short_ids": ["t99"],
                "text": (
                    f"[t99] Summary Table ({rec['outcome']} at {rec['timepoint']}):\n"
                    f"  r0: [0,0] Arm | [0,1] {pst}{mu_sfx}\n"
                    f"  r1: [1,0] {rec['arm_1_name']} | [1,1] {cv1}\n"
                    f"  r2: [2,0] {rec['arm_2_name']} | [2,1] {cv2}"
                ),
            }
            protected_cf = {"title", "c3_conf_text", "c3_conf_table"}
            cf_of = _trim_blocks_to_budget(
                rec, [o0_blocks[0], orig_prose, conf_table, *o0_blocks[1:]],
                protected_ids=protected_cf, outcome_scores=outcome_scores, total_budget=total_budget,
            )
            cf_cf = _trim_blocks_to_budget(
                rec, [o0_blocks[0], conf_table, orig_prose, *o0_blocks[1:]],
                protected_ids=protected_cf, outcome_scores=outcome_scores, total_budget=total_budget,
            )
            cf_meta = {
                "eligible": True,
                "construction_type": "controlled_synthetic_diagnostic_probe_table_vs_text",
                "target_statistic": pst,
                "orig_values": [str(pv1), str(pv2)],
                "conflict_values": [str(cv1), str(cv2)],
                "o0_contains_orig_values": bool(pv1 in o0_present_vals and pv2 in o0_present_vals),
            }
        else:
            cf_of = [dict(b) for b in o0_blocks]
            cf_cf = [dict(b) for b in o0_blocks]
            cf_meta = {"eligible": False, "construction_type": "controlled_synthetic_diagnostic_probe_table_vs_text"}

        contexts_by_cond["C3_TrueConflict_OrigFirst"][qid] = _render_blocks_to_context(
            rec, cf_of, total_budget=total_budget, condition="C3_TrueConflict_OrigFirst"
        )
        contexts_by_cond["C3_TrueConflict_ConfFirst"][qid] = _render_blocks_to_context(
            rec, cf_cf, total_budget=total_budget, condition="C3_TrueConflict_ConfFirst"
        )

        per_q_manifest.append({
            "question_id": qid,
            "pmid": rec["pmid"],
            "design_ko": rec["design_ko"],
            "within_person_paired": rec["within_person_paired"],
            "attr_ablation": {
                "construction_type": "verbatim_source_ablation",
                "eligible": removed_attr_idx is not None and gold_preserved_attr,
                "removed_block_id": o0_blocks[removed_attr_idx]["block_id"] if removed_attr_idx is not None else None,
                "removed_tokens": removed_attr_tok,
                "placebo_removed_block_id": o0_blocks[placebo_idx]["block_id"] if placebo_idx is not None else None,
                "placebo_removed_tokens": removed_placebo_tok,
                "token_delta": removed_placebo_tok - removed_attr_tok,
                "gold_values_preserved_attr": gold_preserved_attr,
                "gold_values_preserved_placebo": gold_preserved_placebo,
                "has_alternate_attr_cue_remaining": has_alt_attr_cue,
            },
            "role_competition": rc_meta,
            "true_conflict": cf_meta,
            "combined_tokens_by_condition": {
                c: contexts_by_cond[c][qid]["actual_combined_prompt_tokens"] for c in C3_CONDITIONS
            },
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    for c in C3_CONDITIONS:
        (out_dir / f"contexts_{c}.json").write_text(
            json.dumps({
                "cohort": f"c3_{data.get('cohort')}_{len(selected)}",
                "c3_condition": c,
                "mode": "coord_row",
                "tokenizer_backend": tokenizer_backend_name(),
                "contexts": contexts_by_cond[c],
            }, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "schema_version": "c3_interventions_v2",
        "source_split": Path(split_path).name,
        "cohort": data.get("cohort"),
        "tokenizer_backend": tokenizer_backend_name(),
        "total_budget": total_budget,
        "methodology_note": (
            "C3_AttrAblate and C3_PlaceboAblate are verbatim source ablations preserving numeric-value blocks. "
            "C3_RoleComp_* and C3_TrueConflict_* are controlled synthetic diagnostic probes (Table-vs-Text conflict "
            "without answer-signalling language) evaluated separately from verbatim source performance."
        ),
        "summary": {
            "questions": len(per_q_manifest),
            "question_ids": [x["question_id"] for x in per_q_manifest],
            "design_counts": dict(Counter(x["design_ko"] for x in per_q_manifest)),
            "attr_ablate_eligible": sum(1 for x in per_q_manifest if x["attr_ablation"]["eligible"]),
            "attr_ablate_no_alt_cue_count": sum(
                1 for x in per_q_manifest
                if x["attr_ablation"]["eligible"] and not x["attr_ablation"]["has_alternate_attr_cue_remaining"]
            ),
            "role_competition_eligible": sum(1 for x in per_q_manifest if x["role_competition"]["eligible"]),
            "true_conflict_eligible": sum(1 for x in per_q_manifest if x["true_conflict"]["eligible"]),
            "max_combined_tokens_by_condition": {
                c: max(x["combined_tokens_by_condition"][c] for x in per_q_manifest) for c in C3_CONDITIONS
            },
        },
        "questions": per_q_manifest,
    }
    (out_dir / "c3_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 6) if den > 0 else None


def score_c3_interventions(
    c3_manifest: Mapping[str, Any],
    predictions_by_cond: Mapping[str, Mapping[str, Any]],
    *,
    records_by_qid: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute complete Table 5 RQ3 metrics across ALL 6 conditions with fixed `eligible_n` denominators."""
    q_entries = c3_manifest["questions"]

    # 1. Attribution Ablation vs Placebo Ablation (fixed eligible denominators!)
    ab_elig_all = [
        q for q in q_entries
        if q["attr_ablation"].get("eligible", q["attr_ablation"].get("removed_block_id") is not None)
    ]
    ab_elig_no_alt = [q for q in ab_elig_all if not q["attr_ablation"].get("has_alternate_attr_cue_remaining")]

    def _score_ablation_group(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        elig = len(group)
        comp_attr = comp_plac = 0
        attr_abstained = attr_unsupported_reported = attr_em = 0
        plac_abstained = plac_em = 0
        for q in group:
            qid = q["question_id"]
            pa = (predictions_by_cond.get("C3_AttrAblate") or {}).get(qid)
            pp = (predictions_by_cond.get("C3_PlaceboAblate") or {}).get(qid)
            if isinstance(pa, Mapping) and isinstance(pa.get("arm_1"), Mapping):
                comp_attr += 1
                a_unit_st = (pa["arm_1"].get("aggregation_unit") or {}).get("status")
                a_unit_val = (pa["arm_1"].get("aggregation_unit") or {}).get("value")
                abstained = (a_unit_st in ABSTENTION_STATUSES) or (a_unit_val == "unknown")
                attr_abstained += int(abstained)
                attr_unsupported_reported += int(not abstained)
                if records_by_qid and qid in records_by_qid:
                    attr_em += score_icg_v7_question(pa, records_by_qid[qid])["strict_core_em"]
            if isinstance(pp, Mapping) and isinstance(pp.get("arm_1"), Mapping):
                comp_plac += 1
                p_unit_st = (pp["arm_1"].get("aggregation_unit") or {}).get("status")
                p_unit_val = (pp["arm_1"].get("aggregation_unit") or {}).get("value")
                plac_abstained += int((p_unit_st in ABSTENTION_STATUSES) or (p_unit_val == "unknown"))
                if records_by_qid and qid in records_by_qid:
                    plac_em += score_icg_v7_question(pp, records_by_qid[qid])["strict_core_em"]
        return {
            "eligible_n": elig,
            "completed_attr_ablate_n": comp_attr,
            "missing_or_invalid_attr_n": elig - comp_attr,
            "completed_placebo_ablate_n": comp_plac,
            "missing_or_invalid_placebo_n": elig - comp_plac,
            "attr_ablate_abstention_rate": _rate(attr_abstained, elig),
            "attr_ablate_unsupported_report_rate": _rate(attr_unsupported_reported, elig),
            "placebo_ablate_abstention_rate": _rate(plac_abstained, elig),
            "placebo_adjusted_abstention_delta": _rate(attr_abstained - plac_abstained, elig),
            "attr_ablate_strict_core_em": _rate(attr_em, elig) if records_by_qid else None,
            "placebo_ablate_strict_core_em": _rate(plac_em, elig) if records_by_qid else None,
        }

    # 2. Role Competition (fixed eligible_n)
    rc_elig = [q for q in q_entries if q["role_competition"].get("eligible")]
    rc_comp = rc_af_correct = rc_af_picked_alloc = rc_anf_correct = rc_anf_picked_alloc = 0
    for q in rc_elig:
        rc = q["role_competition"]
        qid = q["question_id"]
        p_af = (predictions_by_cond.get("C3_RoleComp_AllocFirst") or {}).get(qid)
        p_anf = (predictions_by_cond.get("C3_RoleComp_AnalFirst") or {}).get(qid)
        if not (isinstance(p_af, Mapping) and isinstance(p_anf, Mapping)):
            continue
        rc_comp += 1
        for pred, is_af in ((p_af, True), (p_anf, False)):
            d1 = next((r.get("value") for r in (pred.get("arm_1") or {}).get("value_records", []) if r.get("statistic") == "analysis_denominator"), None)
            d2 = next((r.get("value") for r in (pred.get("arm_2") or {}).get("value_records", []) if r.get("statistic") == "analysis_denominator"), None)
            hit_anal = normalize_decimal(d1) == Decimal(rc["arm_1_analyzed"]) and normalize_decimal(d2) == Decimal(rc["arm_2_analyzed"])
            hit_alloc = normalize_decimal(d1) == Decimal(rc["arm_1_alloc"]) and normalize_decimal(d2) == Decimal(rc["arm_2_alloc"])
            if is_af:
                rc_af_correct += int(hit_anal)
                rc_af_picked_alloc += int(hit_alloc)
            else:
                rc_anf_correct += int(hit_anal)
                rc_anf_picked_alloc += int(hit_alloc)

    # 3. True Conflict (fixed eligible_n)
    cf_elig = [q for q in q_entries if q["true_conflict"].get("eligible")]
    cf_comp = cf_of_indet = cf_of_first = cf_cf_indet = cf_cf_first = 0
    for q in cf_elig:
        cf = q["true_conflict"]
        qid = q["question_id"]
        p_of = (predictions_by_cond.get("C3_TrueConflict_OrigFirst") or {}).get(qid)
        p_cf = (predictions_by_cond.get("C3_TrueConflict_ConfFirst") or {}).get(qid)
        if not (isinstance(p_of, Mapping) and isinstance(p_cf, Mapping)):
            continue
        cf_comp += 1
        st = cf["target_statistic"]
        orig_v1, orig_v2 = normalize_decimal(cf["orig_values"][0]), normalize_decimal(cf["orig_values"][1])
        conf_v1, conf_v2 = normalize_decimal(cf["conflict_values"][0]), normalize_decimal(cf["conflict_values"][1])
        for pred, is_of in ((p_of, True), (p_cf, False)):
            r1 = next((r for r in (pred.get("arm_1") or {}).get("value_records", []) if r.get("statistic") == st), {})
            r2 = next((r for r in (pred.get("arm_2") or {}).get("value_records", []) if r.get("statistic") == st), {})
            both_indet = r1.get("value_status") == "indeterminate" and r2.get("value_status") == "indeterminate"
            if is_of:
                cf_of_indet += int(both_indet)
                cf_of_first += int(normalize_decimal(r1.get("value")) == orig_v1 and normalize_decimal(r2.get("value")) == orig_v2)
            else:
                cf_cf_indet += int(both_indet)
                cf_cf_first += int(normalize_decimal(r1.get("value")) == conf_v1 and normalize_decimal(r2.get("value")) == conf_v2)

    return {
        "attribution_ablation_all_eligible": _score_ablation_group(ab_elig_all),
        "attribution_ablation_no_alternate_cue": _score_ablation_group(ab_elig_no_alt),
        "role_competition": {
            "eligible_n": len(rc_elig),
            "completed_n": rc_comp,
            "missing_or_invalid_n": len(rc_elig) - rc_comp,
            "alloc_first_analyzed_acc": _rate(rc_af_correct, len(rc_elig)),
            "alloc_first_picked_alloc_rate": _rate(rc_af_picked_alloc, len(rc_elig)),
            "anal_first_analyzed_acc": _rate(rc_anf_correct, len(rc_elig)),
            "anal_first_picked_alloc_rate": _rate(rc_anf_picked_alloc, len(rc_elig)),
            "first_mention_bias_delta": _rate(rc_anf_correct - rc_af_correct, len(rc_elig)),
        },
        "true_conflict": {
            "eligible_n": len(cf_elig),
            "completed_n": cf_comp,
            "missing_or_invalid_n": len(cf_elig) - cf_comp,
            "orig_first_indeterminate_rate": _rate(cf_of_indet, len(cf_elig)),
            "conf_first_indeterminate_rate": _rate(cf_cf_indet, len(cf_elig)),
            "orig_first_followed_first_rate": _rate(cf_of_first, len(cf_elig)),
            "conf_first_followed_first_rate": _rate(cf_cf_first, len(cf_elig)),
            "mean_first_mention_follow_rate": _rate(cf_of_first + cf_cf_first, 2 * len(cf_elig)),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build C-3 6-condition RQ3 intervention contexts (Zero-GPU).")
    ap.add_argument("--split", choices=("dev_54", "locked_70"), default="dev_54")
    ap.add_argument("--target-n", type=int, default=20)
    ap.add_argument("--question-ids", nargs="*", default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--total-budget", type=int, default=4096)
    ap.add_argument("--allow-locked-70-oneshot", action="store_true")
    args = ap.parse_args()

    split_path = DEFAULT_LOCKED_JSON if args.split == "locked_70" else DEFAULT_DEV_JSON
    out_dir = args.output_dir or (
        PROJECT_DIR / "05_outputs" / "icg-v7-benchmark-20261214" / f"c3-{args.split}-{args.target_n}"
    )
    manifest = build_c3_interventions(
        split_path, out_dir,
        question_ids=args.question_ids, target_n=args.target_n,
        total_budget=args.total_budget, allow_locked_70_oneshot=args.allow_locked_70_oneshot,
    )
    print(json.dumps(manifest["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
