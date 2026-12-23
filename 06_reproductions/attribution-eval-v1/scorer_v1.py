"""Scorer and orthogonal error diagnostics for Schema v1 predictions."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Iterable, Mapping, Sequence

from schema_v1 import apply_codebook_postprocessing, validate_prediction

UNIT_ALIASES: dict[str, str] = {
    "%": "%",
    "percent": "%",
    "percentage": "%",
    "mm/mo": "mm/month",
    "mm/month": "mm/month",
    "mm per month": "mm/month",
    "um": "μm",
    "µm": "μm",
    "μm": "μm",
    "micrometer": "μm",
    "micrometers": "μm",
    "micrometre": "μm",
    "logmar": "logMAR",
    "mmhg": "mmHg",
    "mm hg": "mmHg",
    "nrs points": "NRS points",
    "score": "score",
    "points": "points",
}


def normalize_decimal(value: Any) -> Decimal | None:
    """Convert int/float/string numeric representation to exact normalized Decimal."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().replace("−", "-").replace(",", "")
    if not text:
        return None
    try:
        dec = Decimal(text)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    return dec.normalize()


def normalize_measurement_unit(unit: str | None) -> str | None:
    """Canonicalize common clinical measurement unit surface variants."""
    if unit is None:
        return None
    compact = re.sub(r"\s+", " ", unit.strip())
    if not compact:
        return None
    return UNIT_ALIASES.get(compact.casefold(), compact)


def values_match(
    pred_status: str,
    pred_value: Any,
    gold_status: str,
    gold_value: Any,
) -> bool:
    """Compare status and numeric value strictly."""
    if pred_status != gold_status:
        return False
    if gold_status != "reported":
        return pred_value is None
    pred_dec = normalize_decimal(pred_value)
    gold_dec = normalize_decimal(gold_value)
    return pred_dec is not None and gold_dec is not None and pred_dec == gold_dec


def extract_canonical_evidence(
    evidence_items: Sequence[Mapping[str, Any]],
    id_map: Mapping[str, str] | None = None,
    locator_map: Mapping[str, Sequence[str]] | None = None,
) -> set[str]:
    """Translate compact ref_ids or L0 locators into canonical PMID...:path node IDs."""
    resolved: set[str] = set()
    id_map = id_map or {}
    locator_map = locator_map or {}
    for item in evidence_items:
        for ref_id in item.get("ref_ids", []):
            if ref_id in id_map:
                resolved.add(id_map[ref_id])
            elif ":" in ref_id and ref_id.startswith("PMID"):
                resolved.add(ref_id)
            else:
                resolved.add(f"UNRESOLVED:{ref_id}")
        locator = item.get("locator")
        if isinstance(locator, str) and locator.strip():
            key = locator.strip()
            if key in locator_map:
                resolved.update(locator_map[key])
            elif key in id_map:
                resolved.add(id_map[key])
    return resolved


@dataclass
class GoldQuestionSpec:
    """Frozen gold benchmark record and diagnostic metadata for one question."""

    question_id: str
    pmid: str
    arm_1_name: str
    arm_2_name: str
    required_statistics: tuple[str, ...]
    gold_arms: Mapping[str, Mapping[str, Any]]
    randomized_n: Mapping[str, int] = field(default_factory=dict)
    required_evidence_groups: Mapping[str, Sequence[Sequence[str]]] = field(default_factory=dict)
    required_value_evidence: Mapping[str, Mapping[str, Sequence[str]]] = field(default_factory=dict)


def _records_by_stat(arm_obj: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(rec["statistic"]): rec for rec in arm_obj.get("value_records", [])}


def _arm_values_equal(
    pred_arm: Mapping[str, Any],
    gold_arm: Mapping[str, Any],
    required_statistics: Sequence[str],
) -> bool:
    pred_recs = _records_by_stat(pred_arm)
    gold_recs = _records_by_stat(gold_arm)
    return all(
        stat in pred_recs
        and values_match(
            pred_recs[stat]["value_status"],
            pred_recs[stat]["value"],
            gold_recs[stat]["value_status"],
            gold_recs[stat]["value"],
        )
        for stat in required_statistics
    )


def score_prediction(
    prediction: Any,
    spec: GoldQuestionSpec,
    *,
    input_format: str = "L4-Compact",
    id_map: Mapping[str, str] | None = None,
    locator_map: Mapping[str, Sequence[str]] | None = None,
    packed_node_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Score one prediction with strict EM, dual not_reported/indeterminate tracking, and diagnostics."""
    valid_structure, structure_errors = validate_prediction(
        prediction,
        spec.arm_1_name,
        spec.arm_2_name,
        spec.required_statistics,
        input_format=input_format,
    )
    if not valid_structure:
        return {
            "question_id": spec.question_id,
            "valid_structure": False,
            "strict_em": 0,
            "numeric_accuracy": 0.0,
            "attribution_swap": False,
            "value_match_attribution_mismatch": False,
            "evidence_sufficient": False,
            "statistic_evidence_slots": sum(len(slots) for slots in spec.required_value_evidence.values()),
            "statistic_evidence_supported": 0,
            "gold_not_reported_slots": 0,
            "rag_indeterminate_on_gold_not_reported": 0,
            "error_codes": structure_errors,
        }

    pred = apply_codebook_postprocessing(prediction)
    packed_set = set(packed_node_ids) if packed_node_ids is not None else None
    error_codes: list[str] = []

    gold_arm_1 = spec.gold_arms["arm_1"]
    gold_arm_2 = spec.gold_arms["arm_2"]
    pred_arm_1 = pred["arm_1"]
    pred_arm_2 = pred["arm_2"]

    swapped = _arm_values_equal(pred_arm_1, gold_arm_2, spec.required_statistics) and _arm_values_equal(
        pred_arm_2, gold_arm_1, spec.required_statistics
    ) and not (
        _arm_values_equal(pred_arm_1, gold_arm_1, spec.required_statistics)
        and _arm_values_equal(pred_arm_2, gold_arm_2, spec.required_statistics)
    )
    if swapped:
        error_codes.append("ARM_SWAP")

    total_numeric_slots = 0
    matched_numeric_direct = 0
    matched_numeric_unordered = 0
    agg_unit_ok = True
    meas_unit_ok = True
    all_values_ok = True
    gold_nr_slots = 0
    rag_indet_on_gold_nr = 0
    evidence_sufficient = True
    evidence_slots = 0
    supported_slots = 0

    for stat in spec.required_statistics:
        p1 = _records_by_stat(pred_arm_1)[stat]
        p2 = _records_by_stat(pred_arm_2)[stat]
        g1 = _records_by_stat(gold_arm_1)[stat]
        g2 = _records_by_stat(gold_arm_2)[stat]
        total_numeric_slots += 2
        direct = sum(
            values_match(p["value_status"], p["value"], g["value_status"], g["value"])
            for p, g in ((p1, g1), (p2, g2))
        )
        if direct < 2 and (
            values_match(p1["value_status"], p1["value"], g2["value_status"], g2["value"])
            and values_match(p2["value_status"], p2["value"], g1["value_status"], g1["value"])
        ):
            matched_numeric_unordered += 2
        else:
            matched_numeric_unordered += direct

    for arm_key in ("arm_1", "arm_2"):
        p_arm = pred[arm_key]
        g_arm = spec.gold_arms[arm_key]
        p_recs = _records_by_stat(p_arm)
        g_recs = _records_by_stat(g_arm)

        p_agg = p_arm["aggregation_unit"]
        g_agg = g_arm["aggregation_unit"]
        if p_agg["status"] != g_agg["status"] or p_agg["value"] != g_agg["value"]:
            agg_unit_ok = False
            error_codes.append("AGGREGATION_UNIT_MISMATCH")

        p_mu = p_arm["measurement_unit"]
        g_mu = g_arm["measurement_unit"]
        if p_mu["status"] != g_mu["status"] or normalize_measurement_unit(
            p_mu["value"]
        ) != normalize_measurement_unit(g_mu["value"]):
            meas_unit_ok = False
            error_codes.append("MEASUREMENT_UNIT_MISMATCH")

        for stat in spec.required_statistics:
            p_rec = p_recs[stat]
            g_rec = g_recs[stat]
            exact = values_match(
                p_rec["value_status"], p_rec["value"], g_rec["value_status"], g_rec["value"]
            )
            gold_not_reported = g_rec["value_status"] == "not_reported"
            gold_nr_slots += int(gold_not_reported)
            if exact:
                matched_numeric_direct += 1
            else:
                all_values_ok = False
                if gold_not_reported:
                    if p_rec["value_status"] == "indeterminate":
                        rag_indet_on_gold_nr += 1
                        error_codes.append("EXCERPT_ABSENCE_UNCERTAINTY")

                if stat == "analysis_denominator":
                    rand_n = spec.randomized_n.get(arm_key)
                    p_dec = normalize_decimal(p_rec["value"])
                    if rand_n is not None and p_dec is not None and p_dec == Decimal(rand_n):
                        error_codes.append("RANDOMIZED_DENOMINATOR_CONFUSION")

                if (
                    packed_set is not None
                    and g_rec["value_status"] == "reported"
                    and g_rec.get("source_ids")
                    and not set(g_rec["source_ids"]).issubset(packed_set)
                ):
                    error_codes.append("RETRIEVAL_MISSING_EVIDENCE")

        req_groups = spec.required_evidence_groups.get(arm_key, ())
        for stat, alternatives in spec.required_value_evidence.get(arm_key, {}).items():
            cited = extract_canonical_evidence(p_recs[stat]["evidence"], id_map, locator_map)
            if packed_set is not None:
                cited.intersection_update(packed_set)
            evidence_slots += 1
            if not (set(alternatives) & cited):
                evidence_sufficient = False
                error_codes.append(f"MISSING_STATISTIC_EVIDENCE:{arm_key}.{stat}")
            else:
                supported_slots += 1
        if req_groups:
            arm_cited = set()
            for rec in p_recs.values():
                arm_cited.update(extract_canonical_evidence(rec["evidence"], id_map, locator_map))
            for idx, group in enumerate(req_groups):
                if not (set(group) & arm_cited):
                    evidence_sufficient = False
                    if idx == 0:
                        error_codes.append("MISSING_VALUE_SOURCE_CELL")
                    else:
                        error_codes.append("MISSING_ESSENTIAL_FOOTNOTE_OR_HEADER")

    strict_em = int(all_values_ok and agg_unit_ok and meas_unit_ok)
    value_match_attr_mismatch = bool(
        matched_numeric_unordered == total_numeric_slots and strict_em == 0
    )

    return {
        "question_id": spec.question_id,
        "valid_structure": True,
        "strict_em": strict_em,
        "numeric_accuracy": matched_numeric_unordered / total_numeric_slots if total_numeric_slots else 1.0,
        "direct_slot_value_accuracy": matched_numeric_direct / total_numeric_slots if total_numeric_slots else 1.0,
        "attribution_swap": swapped,
        "aggregation_unit_ok": agg_unit_ok,
        "measurement_unit_ok": meas_unit_ok,
        "value_match_attribution_mismatch": value_match_attr_mismatch,
        "evidence_sufficient": evidence_sufficient,
        "statistic_evidence_slots": evidence_slots,
        "statistic_evidence_supported": supported_slots,
        "gold_not_reported_slots": gold_nr_slots,
        "rag_indeterminate_on_gold_not_reported": rag_indet_on_gold_nr,
        "error_codes": list(dict.fromkeys(error_codes)),
    }


def aggregate_scores(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute cohort metrics including dual not_reported -> indeterminate diagnostic rate."""
    n = len(results)
    if n == 0:
        return {"questions": 0}
    gold_nr = sum(r["gold_not_reported_slots"] for r in results)
    rag_indet = sum(r["rag_indeterminate_on_gold_not_reported"] for r in results)
    evidence_slots = sum(r.get("statistic_evidence_slots", 0) for r in results)
    supported_slots = sum(r.get("statistic_evidence_supported", 0) for r in results)
    return {
        "questions": n,
        "strict_em_rate": sum(r["strict_em"] for r in results) / n,
        "mean_numeric_accuracy": sum(r["numeric_accuracy"] for r in results) / n,
        "evidence_sufficient_rate": sum(int(r["evidence_sufficient"]) for r in results) / n,
        "statistic_evidence_accuracy": supported_slots / evidence_slots if evidence_slots else None,
        "value_match_attribution_mismatch_rate": sum(
            int(r["value_match_attribution_mismatch"]) for r in results
        ) / n,
        "gold_not_reported_slots": gold_nr,
        "rag_indeterminate_on_gold_not_reported": rag_indet,
        "rag_indeterminate_on_gold_not_reported_rate": (rag_indet / gold_nr) if gold_nr else None,
    }
