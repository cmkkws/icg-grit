"""ICG Benchmark v7 V2 Offline Guards & V3 Conditional Second-Pass Refinement.

Hardened against P0-2, P0-7, P1-1, P1-8 audit findings:
- ZERO Gold access at inference time (`apply_icg_v2_guards` never reads `gold_arms` or `source_flags`).
- NEVER back-calculates SD from 95% CI, SE, or p-values (`assert_no_sd_derivation` enforced).
- NEVER blindly deletes or halves predicted numbers in V2 (respecting B-1 NO-GO finding).
- Binds every V3 pass-2 refinement to an exact SHA-256 fingerprint of `(pass1_pred, triggers)`.
- Compact JSON serialization + preflight budget check helper for V3 prompts (`slot_ctx_size - max_tokens - margin`).
- Per-slot monotonic admission gate: rejects Pass-2 if any previously grounded slot regresses to ungrounded-reported.
"""

from __future__ import annotations

import copy
from decimal import Decimal
import hashlib
import json
import re
from typing import Any, Mapping, Sequence

from icg_v7_adapter import assert_no_sd_derivation
from icg_v7_schema import ABSTENTION_STATUSES, validate_icg_v2_prediction
from icg_v7_scorer import (
    _number_appears_in_text,
    _signed_numbers_in_text,
    evaluate_quote_grounding,
    normalize_decimal,
    normalize_unit_strict,
)
from rag_pipeline import count_tokens

_TOTAL_N_PHRASE_RE = re.compile(
    r"\b(?:total(?:\s+of)?|overall|all)\s+(\d+)\s+(?:patients?|participants?|subjects?|eyes?|teeth|tooth|sites?|quadrants?|implants?|lesions?)\b"
    r"|\b(\d+)\s+(?:patients?|participants?|subjects?|eyes?|teeth|tooth|sites?|quadrants?)\s+(?:in\s+total|were\s+(?:enrolled|randomized|randomised|included|recruited))\b",
    re.I,
)
_WORD_RE = re.compile(r"[a-z0-9]{3,}", re.I)
_STOPWORDS = frozenset({
    "the", "and", "with", "for", "from", "group", "arm", "treatment", "control",
    "therapy", "using", "after", "before", "months", "month", "weeks", "week",
    "days", "day", "patients", "eyes", "teeth", "sites", "plus", "alone", "only",
})


def refinement_parent_hash(pass1_pred: Any, triggers: Sequence[Mapping[str, Any]]) -> str:
    """Deterministic SHA-256 binding a Pass-2 refinement to its exact Pass-1 prediction and trigger list."""
    raw = json.dumps(
        {"pass1_pred": pass1_pred, "triggers": list(triggers)},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _distinctive_arm_tokens(arm_name: str, other_arm_name: str) -> set[str]:
    a = {w.lower() for w in _WORD_RE.findall(arm_name or "")} - _STOPWORDS
    b = {w.lower() for w in _WORD_RE.findall(other_arm_name or "")} - _STOPWORDS
    return a - b


def _normalize_zero(val: Any) -> Any:
    if isinstance(val, float) and val == 0.0:
        return 0.0
    return val


def _find_unique_repair_quote(
    value: Any,
    arm_name: str,
    other_arm_name: str,
    delivered_blocks: Sequence[Mapping[str, Any]],
) -> tuple[str | None, list[str]]:
    """Find an unambiguous verbatim line (<=280 chars) containing `value` to repair a mangled quote."""
    dec = normalize_decimal(value)
    if dec is None or not delivered_blocks:
        return None, []

    own_toks = _distinctive_arm_tokens(arm_name, other_arm_name)
    cand_all: list[tuple[str, list[str]]] = []
    cand_arm: list[tuple[str, list[str]]] = []

    for blk in delivered_blocks:
        sids = list(blk.get("short_ids") or ())
        for raw_line in str(blk.get("text") or "").splitlines():
            line = " ".join(raw_line.split()).strip()
            if not line or len(line) > 280:
                continue
            if not _number_appears_in_text(line, dec):
                continue
            cand_all.append((line, sids))
            if own_toks:
                line_low = line.casefold()
                if any(tok in line_low for tok in own_toks):
                    cand_arm.append((line, sids))

    if len(cand_arm) == 1:
        return cand_arm[0]
    if len(cand_all) == 1:
        return cand_all[0]
    return None, []


def apply_icg_v2_guards(
    prediction: Any,
    record: Mapping[str, Any],
    context_text: str | None,
    delivered_blocks: Sequence[Mapping[str, Any]] | None = None,
    *,
    input_format: str = "coord_row",
) -> tuple[Any, dict[str, Any]]:
    """Deterministic blind V2 offline guards (0 GPU calls, ZERO Gold access, allow_sd_derivation=False)."""
    assert_no_sd_derivation({"allow_sd_derivation": False})
    if not isinstance(prediction, Mapping):
        return prediction, {"applied": False, "reason": "non_mapping_prediction", "repairs": [], "warnings": []}

    ok_before, errs_before = validate_icg_v2_prediction(prediction, record, input_format=input_format)
    if not ok_before:
        return prediction, {"applied": False, "reason": "invalid_pass1_structure", "errors": errs_before, "repairs": [], "warnings": []}

    out = copy.deepcopy(dict(prediction))
    is_plain = input_format in ("plain_md", "plain_md_matched", "plain_md_3track", "plain_md_stage12_backfill")
    repairs: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    blocks = list(delivered_blocks) if delivered_blocks is not None else (
        [{"block_id": "ctx", "modality": "text", "short_ids": [], "text": context_text}]
        if context_text else []
    )
    valid_sids = {str(sid) for blk in blocks for sid in (blk.get("short_ids") or ())}

    for ak, other_ak in (("arm_1", "arm_2"), ("arm_2", "arm_1")):
        arm_obj = out[ak]
        arm_name = arm_obj["arm_name"]
        other_name = out[other_ak]["arm_name"]

        mu = arm_obj["measurement_unit"]
        if mu["status"] == "reported" and isinstance(mu["value"], str):
            trimmed = " ".join(mu["value"].split())[:64]
            if trimmed != mu["value"]:
                mu["value"] = trimmed
                repairs.append({"arm": ak, "field": "measurement_unit", "action": "trim_ws"})

        for vr in arm_obj["value_records"]:
            st = vr["statistic"]
            vstat = vr["value_status"]
            if vstat != "reported":
                if vr["value"] is not None:
                    vr["value"] = None
                    repairs.append({"arm": ak, "statistic": st, "action": "clear_non_reported_value"})
                if vr["evidence_quote"] is not None:
                    vr["evidence_quote"] = None
                    repairs.append({"arm": ak, "statistic": st, "action": "clear_non_reported_quote"})
                if vr["evidence_ref_ids"]:
                    vr["evidence_ref_ids"] = []
                    repairs.append({"arm": ak, "statistic": st, "action": "clear_non_reported_refs"})
                continue

            vr["value"] = _normalize_zero(vr["value"])
            if isinstance(vr["evidence_quote"], str):
                q_clean = " ".join(vr["evidence_quote"].split())[:280]
                vr["evidence_quote"] = q_clean if q_clean else None

            if not is_plain and valid_sids and vr["evidence_ref_ids"]:
                kept = [rid for rid in vr["evidence_ref_ids"] if rid.split(":", 1)[0] in valid_sids]
                if len(kept) != len(vr["evidence_ref_ids"]):
                    dropped = [rid for rid in vr["evidence_ref_ids"] if rid not in kept]
                    vr["evidence_ref_ids"] = kept
                    repairs.append({"arm": ak, "statistic": st, "action": "drop_nonexistent_ref_ids", "dropped": dropped})

            # P1-1: Strictly blind (pass `{}` for gold_source_flags — ZERO Gold dependency!)
            if context_text is not None or delivered_blocks is not None:
                g = evaluate_quote_grounding(
                    vr["evidence_quote"], vr["evidence_ref_ids"], vr["value"], {}, context_text, delivered_blocks
                )
                if not g["quote_grounded"]:
                    rep_q, rep_sids = _find_unique_repair_quote(vr["value"], arm_name, other_name, blocks)
                    if rep_q is not None:
                        vr["evidence_quote"] = rep_q
                        if not is_plain and not vr["evidence_ref_ids"] and rep_sids:
                            vr["evidence_ref_ids"] = rep_sids[:2]
                        repairs.append({"arm": ak, "statistic": st, "action": "verbatim_quote_repaired"})
                    else:
                        warnings.append({"arm": ak, "statistic": st, "warning": "ungrounded_after_v2"})

    ok_after, errs_after = validate_icg_v2_prediction(out, record, input_format=input_format)
    if not ok_after:
        return prediction, {"applied": False, "reason": "v2_broke_schema", "errors": errs_after, "repairs": repairs, "warnings": warnings}
    return out, {"applied": True, "repairs": repairs, "warnings": warnings}


def detect_icg_v3_triggers(
    guarded_pred: Any,
    record: Mapping[str, Any],
    context_text: str | None,
    delivered_blocks: Sequence[Mapping[str, Any]] | None = None,
    *,
    input_format: str = "coord_row",
    pass1_transport_ok: bool = True,
) -> list[dict[str, Any]]:
    """Detect high-precision anomaly triggers warranting a focused V3 conditional second-pass check.

    P0-2: Never triggers refinement on a transport/infrastructure failure (`pass1_transport_ok=False` or `guarded_pred is None`).
    """
    if not pass1_transport_ok or guarded_pred is None:
        return []
    ok, _ = validate_icg_v2_prediction(guarded_pred, record, input_format=input_format)
    if not ok:
        return [{"type": "invalid_pass1_structure", "detail": "Pass-1 JSON returned by model failed schema validation."}]

    triggers: list[dict[str, Any]] = []
    a1, a2 = guarded_pred["arm_1"], guarded_pred["arm_2"]
    ctx = context_text or "\n\n".join(str(b.get("text") or "") for b in (delivered_blocks or ()))
    ctx_nums = set(_signed_numbers_in_text(ctx)) if ctx else set()

    if a1["aggregation_unit"] != a2["aggregation_unit"]:
        triggers.append({
            "type": "arm_aggregation_unit_mismatch",
            "detail": f"arm_1={a1['aggregation_unit']} vs arm_2={a2['aggregation_unit']}",
        })
    mu1 = (a1["measurement_unit"]["status"], normalize_unit_strict(a1["measurement_unit"]["value"]))
    mu2 = (a2["measurement_unit"]["status"], normalize_unit_strict(a2["measurement_unit"]["value"]))
    if mu1 != mu2:
        triggers.append({
            "type": "arm_measurement_unit_mismatch",
            "detail": f"arm_1={a1['measurement_unit']} vs arm_2={a2['measurement_unit']}",
        })

    for ak in ("arm_1", "arm_2"):
        by_st = {vr["statistic"]: vr for vr in guarded_pred[ak]["value_records"]}
        lo, hi = by_st.get("iqr_lower"), by_st.get("iqr_upper")
        if lo and hi and lo["value_status"] == "reported" and hi["value_status"] == "reported":
            d_lo, d_hi = normalize_decimal(lo["value"]), normalize_decimal(hi["value"])
            if d_lo is not None and d_hi is not None and d_lo > d_hi:
                triggers.append({
                    "type": "iqr_bound_inverted",
                    "detail": f"{ak}: iqr_lower={lo['value']} > iqr_upper={hi['value']}",
                })

    ungrounded_slots: list[str] = []
    for ak in ("arm_1", "arm_2"):
        for vr in guarded_pred[ak]["value_records"]:
            if vr["value_status"] != "reported":
                continue
            dec = normalize_decimal(vr["value"])
            if ctx and dec is not None and dec not in ctx_nums:
                if vr["statistic"] == "analysis_denominator":
                    g = evaluate_quote_grounding(
                        vr["evidence_quote"], vr["evidence_ref_ids"], vr["value"], {}, context_text, delivered_blocks
                    )
                    if not g["quote_in_context"]:
                        ungrounded_slots.append(f"{ak}.{vr['statistic']}={vr['value']}")
                else:
                    ungrounded_slots.append(f"{ak}.{vr['statistic']}={vr['value']}")
    if ungrounded_slots:
        triggers.append({
            "type": "reported_value_absent_from_context",
            "detail": f"Reported values not found verbatim in context: {', '.join(ungrounded_slots)}",
        })

    if guarded_pred.get("shared_participant") is True and ctx:
        d1 = next((vr for vr in a1["value_records"] if vr["statistic"] == "analysis_denominator"), None)
        d2 = next((vr for vr in a2["value_records"] if vr["statistic"] == "analysis_denominator"), None)
        if d1 and d2 and d1["value_status"] == "reported" and d2["value_status"] == "reported":
            n1, n2 = normalize_decimal(d1["value"]), normalize_decimal(d2["value"])
            if n1 is not None and n1 == n2 and n1 == int(n1) and int(n1) >= 6 and int(n1) % 2 == 0:
                n_int = int(n1)
                total_matches = {int(m.group(1) or m.group(2)) for m in _TOTAL_N_PHRASE_RE.finditer(ctx)}
                if n_int in total_matches and Decimal(n_int // 2) in ctx_nums:
                    triggers.append({
                        "type": "total_as_per_arm_n_suspect",
                        "detail": (
                            f"Both paired arms report N={n_int}, which appears as a total count in context "
                            f"while half-count {n_int // 2} also appears. Verify per-arm analyzed unit count."
                        ),
                    })

    a1_toks = _distinctive_arm_tokens(a1["arm_name"], a2["arm_name"])
    a2_toks = _distinctive_arm_tokens(a2["arm_name"], a1["arm_name"])
    if a1_toks and a2_toks:
        q1_all = " ".join(vr["evidence_quote"] or "" for vr in a1["value_records"]).casefold()
        q2_all = " ".join(vr["evidence_quote"] or "" for vr in a2["value_records"]).casefold()
        q1_hits_a2 = any(t in q1_all for t in a2_toks) and not any(t in q1_all for t in a1_toks)
        q2_hits_a1 = any(t in q2_all for t in a1_toks) and not any(t in q2_all for t in a2_toks)
        if q1_hits_a2 and q2_hits_a1:
            triggers.append({
                "type": "arm_quote_cross_mention",
                "detail": "arm_1 quotes mention arm_2 labels while arm_2 quotes mention arm_1 labels; verify arm mapping.",
            })

    prim_stats = {"mean", "median", "events", "proportion_percent"}
    prim_recs = [vr for ak in ("arm_1", "arm_2") for vr in guarded_pred[ak]["value_records"] if vr["statistic"] in prim_stats]
    has_table = any(b.get("modality") == "table" for b in (delivered_blocks or ())) or ("[t1]" in ctx)
    if prim_recs and all(vr["value_status"] in ABSTENTION_STATUSES for vr in prim_recs) and has_table:
        triggers.append({
            "type": "all_primary_missing_with_tables",
            "detail": "All primary outcome statistics were marked non-reported although tables are present in context.",
        })

    return triggers


def _compact_prior_for_prompt(pass1_pred: Any) -> str:
    """Serialize Pass-1 JSON compactly (truncating long quotes to 120 chars) to keep V3 prompt well inside budget."""
    if not isinstance(pass1_pred, Mapping):
        return json.dumps(pass1_pred, ensure_ascii=False, separators=(",", ":"))
    slim = copy.deepcopy(dict(pass1_pred))
    for ak in ("arm_1", "arm_2"):
        arm = slim.get(ak)
        if isinstance(arm, dict) and isinstance(arm.get("value_records"), list):
            for vr in arm["value_records"]:
                if isinstance(vr, dict) and isinstance(vr.get("evidence_quote"), str) and len(vr["evidence_quote"]) > 120:
                    vr["evidence_quote"] = vr["evidence_quote"][:117] + "..."
    return json.dumps(slim, ensure_ascii=False, separators=(",", ":"))


def build_icg_v3_refinement_messages(
    record: Mapping[str, Any],
    context_text: str,
    pass1_pred: Any,
    triggers: Sequence[Mapping[str, Any]],
    *,
    input_format: str = "coord_row",
) -> list[dict[str, str]]:
    """Build compact focused V3 second-pass verification messages preserving strict v7 Rule 1 (no SD derivation)."""
    assert_no_sd_derivation({"allow_sd_derivation": False})
    arm_1 = record["arm_1_name"]
    arm_2 = record["arm_2_name"]
    req_stats = list(record["required_statistics"])
    trig_lines = "\n".join(f"- [{t['type']}] {t['detail']}" for t in triggers)

    is_plain = input_format in ("plain_md", "plain_md_matched", "plain_md_3track", "plain_md_stage12_backfill")
    ref_rule = (
        "Keep evidence_ref_ids as []."
        if is_plain
        else "Cite compact evidence_ref_ids present in the context (e.g., p5, t2:r4,c2, n1, f1; or [] if non-reported)."
    )

    system_prompt = (
        "You are performing a focused second-pass verification of a clinical trial extraction.\n"
        f"Map '{arm_1}' to arm_1 and '{arm_2}' to arm_2.\n"
        f"Required statistics per arm: {', '.join(req_stats)}.\n"
        "STRICT VERIFICATION RULES:\n"
        "1. NEVER back-calculate SD/SE/mean/median from 95% CI, SE, or p-values. If an unreported dispersion/effect value was invented in Pass 1, change its value_status to 'not_reported' (value=null, evidence_quote=null).\n"
        "2. Check EVERY flagged anomaly below directly against the verbatim source context. Keep already-correct grounded fields unchanged.\n"
        "3. Verify arm_1 vs arm_2 alignment, aggregation_unit consistency across arms, measurement_unit consistency across arms, and per-arm analyzed N (especially in split-mouth/paired-eye trials vs combined total N).\n"
        f"4. Copy exact verbatim evidence_quote from the context for every 'reported' value. {ref_rule}\n"
        "Return ONLY valid JSON matching the exact schema."
    )

    prior_json = _compact_prior_for_prompt(pass1_pred)
    user_prompt = (
        f"QUESTION:\n{record['question_text']}\n"
        f"OUTCOME: {record['outcome']} | TIMEPOINT: {record['timepoint']}\n"
        f"ARMS: arm_1 = {arm_1} | arm_2 = {arm_2}\n\n"
        f"FLAGGED ANOMALIES TO VERIFY:\n{trig_lines}\n\n"
        f"PASS-1 EXTRACTION TO AUDIT:\n{prior_json}\n\n"
        f"SOURCE CONTEXT ({input_format}):\n{context_text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def estimate_v3_prompt_cl100k_tokens(
    record: Mapping[str, Any],
    context_text: str,
    pass1_pred: Any,
    triggers: Sequence[Mapping[str, Any]],
    *,
    input_format: str = "coord_row",
) -> int:
    msgs = build_icg_v3_refinement_messages(record, context_text, pass1_pred, triggers, input_format=input_format)
    return sum(count_tokens(m["content"]) for m in msgs)


def _slot_grounding_map(
    pred: Mapping[str, Any],
    context_text: str | None,
    delivered_blocks: Sequence[Mapping[str, Any]] | None,
) -> dict[tuple[str, str], dict[str, Any]]:
    ctx = context_text or "\n\n".join(str(b.get("text") or "") for b in (delivered_blocks or ()))
    ctx_nums = set(_signed_numbers_in_text(ctx)) if ctx else set()
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for ak in ("arm_1", "arm_2"):
        for vr in pred[ak]["value_records"]:
            st = vr["statistic"]
            vstat = vr["value_status"]
            if vstat != "reported":
                out[(ak, st)] = {"status": vstat, "grounded": False, "absent": False, "value": None}
                continue
            g = evaluate_quote_grounding(
                vr["evidence_quote"], vr["evidence_ref_ids"], vr["value"], {}, context_text, delivered_blocks
            )
            dec = normalize_decimal(vr["value"])
            if st == "analysis_denominator":
                is_absent = bool(ctx and dec is not None and dec not in ctx_nums and not g["quote_in_context"])
            else:
                is_absent = bool(ctx and dec is not None and dec not in ctx_nums)
            out[(ak, st)] = {
                "status": vstat,
                "grounded": bool(g["quote_grounded"]),
                "absent": is_absent,
                "value": dec,
            }
    return out


def admit_icg_v3_refinement(
    pass1_guarded: Any,
    pass2_raw: Any,
    record: Mapping[str, Any],
    context_text: str | None,
    delivered_blocks: Sequence[Mapping[str, Any]] | None = None,
    triggers: Sequence[Mapping[str, Any]] = (),
    *,
    input_format: str = "coord_row",
) -> tuple[Any, dict[str, Any]]:
    """Per-slot monotonic admission gate (P1-8 hardened): rejects severe new anomalies and unexplained grounding regressions."""
    ok1, _ = validate_icg_v2_prediction(pass1_guarded, record, input_format=input_format)
    ok2, errs2 = validate_icg_v2_prediction(pass2_raw, record, input_format=input_format)
    if not ok2:
        return pass1_guarded, {"admitted": False, "reason": "pass2_invalid_schema", "errors": errs2}

    pass2_guarded, v2_audit = apply_icg_v2_guards(
        pass2_raw, record, context_text, delivered_blocks, input_format=input_format
    )
    if not ok1:
        return pass2_guarded, {"admitted": True, "reason": "recovered_invalid_pass1", "v2_audit": v2_audit}

    new_triggers = detect_icg_v3_triggers(
        pass2_guarded, record, context_text, delivered_blocks, input_format=input_format
    )
    old_types = {t["type"] for t in triggers}
    new_types = {t["type"] for t in new_triggers}
    severe_new = (new_types - old_types) & {
        "iqr_bound_inverted",
        "arm_aggregation_unit_mismatch",
        "arm_measurement_unit_mismatch",
    }
    if severe_new:
        return pass1_guarded, {
            "admitted": False,
            "reason": f"pass2_introduced_severe_anomaly:{sorted(severe_new)}",
        }

    m1 = _slot_grounding_map(pass1_guarded, context_text, delivered_blocks)
    m2 = _slot_grounding_map(pass2_guarded, context_text, delivered_blocks)
    abs1 = sum(1 for v in m1.values() if v["absent"])
    abs2 = sum(1 for v in m2.values() if v["absent"])
    if abs2 > abs1:
        return pass1_guarded, {
            "admitted": False,
            "reason": f"pass2_increased_absent_values:{abs1}->{abs2}",
        }

    # P1-8: Per-slot grounding regression check
    regressed_to_ungrounded: list[str] = []
    regressed_to_missing: list[str] = []
    for key, s1 in m1.items():
        s2 = m2[key]
        if s1["grounded"]:
            if s2["status"] == "reported" and not s2["grounded"]:
                regressed_to_ungrounded.append(f"{key[0]}.{key[1]}")
            elif s2["status"] != "reported" and "arm_quote_cross_mention" not in old_types and "total_as_per_arm_n_suspect" not in old_types:
                regressed_to_missing.append(f"{key[0]}.{key[1]}")

    if regressed_to_ungrounded:
        return pass1_guarded, {
            "admitted": False,
            "reason": f"pass2_ungrounded_previously_grounded_slots:{regressed_to_ungrounded}",
        }
    if regressed_to_missing:
        return pass1_guarded, {
            "admitted": False,
            "reason": f"pass2_dropped_previously_grounded_slots:{regressed_to_missing}",
        }

    g1 = sum(1 for v in m1.values() if v["grounded"])
    g2 = sum(1 for v in m2.values() if v["grounded"])
    return pass2_guarded, {
        "admitted": True,
        "reason": "admitted_pass2",
        "grounded_delta": g2 - g1,
        "absent_delta": abs2 - abs1,
        "remaining_triggers": sorted(new_types),
        "v2_audit": v2_audit,
    }
