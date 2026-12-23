"""Output JSON Schema v1 builder, prompt composer, and structural validator."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

AGGREGATION_UNIT_VALUES = (
    "patient",
    "eye",
    "tooth",
    "site",
    "quadrant",
    "other",
)
ANSWER_STATUSES = ("reported", "not_reported", "indeterminate")
ALL_CODEBOOK_STATUSES = ("reported", "not_reported", "indeterminate", "not_applicable")
DEFAULT_CORE_STATISTICS = ("mean", "standard_deviation", "analysis_denominator")
SUPPLEMENTAL_IQR_STATISTICS = ("median", "iqr_lower", "iqr_upper", "analysis_denominator")
BINARY_STATISTICS = ("events", "analysis_denominator")
NO_MEASURE_UNIT_STATISTICS = frozenset({"analysis_denominator", "events"})

EVIDENCE_REF_ID_PATTERN = r"^(?:p\d+|n\d+|t\d+(?::(?:r\d+,c\d+|fn\d+))?)$"


def build_evidence_item_schema(input_format: str) -> dict[str, Any]:
    """Return the per-record evidence citation schema without free-text quotes."""
    if input_format == "L0":
        return {
            "type": "object",
            "properties": {
                "locator": {"type": "string", "minLength": 1, "maxLength": 100},
                "ref_ids": {"type": "array", "maxItems": 0, "items": {"type": "string"}},
            },
            "required": ["locator", "ref_ids"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {
            "locator": {"type": ["string", "null"], "maxLength": 100},
            "ref_ids": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {"type": "string", "pattern": EVIDENCE_REF_ID_PATTERN},
            },
        },
        "required": ["locator", "ref_ids"],
        "additionalProperties": False,
    }


def _slot_schema(value_schema: dict[str, Any], allow_not_applicable: bool = False) -> dict[str, Any]:
    statuses = list(ALL_CODEBOOK_STATUSES if allow_not_applicable else ANSWER_STATUSES)
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": statuses},
            "value": value_schema,
        },
        "required": ["status", "value"],
        "additionalProperties": False,
    }


def build_arm_schema(
    arm_name: str,
    required_statistics: Sequence[str],
    input_format: str = "L4-Compact",
    include_diagnostic_fields: bool = False,
) -> dict[str, Any]:
    """Build JSON Schema for one fixed arm object containing value_records."""
    stats_enum = list(dict.fromkeys(required_statistics))
    record_props: dict[str, Any] = {
        "statistic": {"type": "string", "enum": stats_enum},
        "value_status": {"type": "string", "enum": list(ANSWER_STATUSES)},
        "value": {"type": ["number", "null"]},
        "evidence": {
            "type": "array",
            "minItems": 0,
            "maxItems": 4,
            "items": build_evidence_item_schema(input_format),
        },
    }
    record_required = ["statistic", "value_status", "value", "evidence"]

    props: dict[str, Any] = {
        "arm_name": {"type": "string", "enum": [arm_name]},
        "measurement_unit": _slot_schema({"type": ["string", "null"], "maxLength": 40}),
        "aggregation_unit": _slot_schema(
            {"type": ["string", "null"], "enum": [*AGGREGATION_UNIT_VALUES, None]}
        ),
        "value_records": {
            "type": "array",
            "minItems": len(stats_enum),
            "maxItems": len(stats_enum),
            "items": {
                "type": "object",
                "properties": record_props,
                "required": record_required,
                "additionalProperties": False,
            },
        },
    }
    required = ["arm_name", "measurement_unit", "aggregation_unit", "value_records"]

    if include_diagnostic_fields:
        props["observed_randomized_n"] = {"type": ["integer", "null"]}
        props["check"] = {"type": "string", "maxLength": 160}
        required.extend(["observed_randomized_n", "check"])

    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def build_response_schema(
    arm_1_name: str,
    arm_2_name: str,
    required_statistics: Sequence[str] = DEFAULT_CORE_STATISTICS,
    input_format: str = "L4-Compact",
    include_diagnostic_fields: bool = False,
) -> dict[str, Any]:
    """Build Output JSON Schema v1 with fixed arm_1/arm_2 keys and shared value_records."""
    return {
        "type": "object",
        "properties": {
            "arm_1": build_arm_schema(
                arm_1_name, required_statistics, input_format, include_diagnostic_fields
            ),
            "arm_2": build_arm_schema(
                arm_2_name, required_statistics, input_format, include_diagnostic_fields
            ),
        },
        "required": ["arm_1", "arm_2"],
        "additionalProperties": False,
    }


def build_messages(
    question_text: str,
    arm_1_name: str,
    arm_2_name: str,
    required_statistics: Sequence[str],
    context_text: str,
    input_mode: str = "excerpt",
    input_format: str = "L4-Compact",
) -> list[dict[str, str]]:
    """Compose system and user messages explicitly disclosing full-text vs retrieved excerpts."""
    if input_mode not in ("full_text", "excerpt"):
        raise ValueError(f"Unsupported input_mode: {input_mode}")

    scope_line = (
        "CONTEXT COVERAGE: FULL REPORT (title, abstract, body, and tables/floats excluding references)."
        if input_mode == "full_text"
        else "CONTEXT COVERAGE: RETRIEVED EXCERPTS ONLY (selected passages/tables from the paper; other sections may be omitted)."
    )
    evidence_rule = (
        "In evidence[], populate ref_ids using compact IDs present in the context (e.g., p12, t2:r4,c2, n1); leave locator null."
        if input_format != "L0"
        else "In evidence[], leave ref_ids empty and set locator to a concise table/row/column or section reference (e.g., 'Table 2, row 3M, FLACS col')."
    )
    not_reported_rule = (
        "Use 'not_reported' when the full report truly omits a value, and 'indeterminate' when reported data are ambiguous or conflicting."
        if input_mode == "full_text"
        else "Use 'indeterminate' when the excerpts suggest the target metric/denominator may exist elsewhere or cannot be confirmed from the excerpts alone; use 'not_reported' only when the shown table/passage explicitly confirms absence."
    )

    system_prompt = (
        "You extract clinical trial summary statistics and attribution metadata strictly from the supplied context.\n"
        f"{scope_line}\n"
        f"Map '{arm_1_name}' to arm_1 and '{arm_2_name}' to arm_2.\n"
        f"For each arm, return exactly one record per statistic in value_records for: {', '.join(required_statistics)}.\n"
        "Distinguish the outcome-specific analyzed sample size (analysis_denominator) from randomized enrollment counts.\n"
        "Do NOT generate free-text verbatim quotes in evidence[]. "
        f"{evidence_rule}\n"
        f"{not_reported_rule}\n"
        "Return valid JSON only matching the requested schema."
    )
    user_prompt = f"QUESTION:\n{question_text}\n\n{scope_line}\n\nSOURCE CONTEXT ({input_format}):\n{context_text}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def apply_codebook_postprocessing(prediction: Mapping[str, Any]) -> dict[str, Any]:
    """Attach codebook-defined not_applicable measurement_unit status to denominator/event records."""
    normalized = json_clone(prediction)
    for arm_key in ("arm_1", "arm_2"):
        arm_obj = normalized.get(arm_key)
        if not isinstance(arm_obj, dict):
            continue
        for record in arm_obj.get("value_records", []):
            if isinstance(record, dict) and record.get("statistic") in NO_MEASURE_UNIT_STATISTICS:
                record["measurement_unit_status"] = "not_applicable"
                record["measurement_unit"] = None
    return normalized


def json_clone(obj: Any) -> Any:
    """Cheap structural deep copy for JSON-compatible primitives."""
    if isinstance(obj, dict):
        return {k: json_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_clone(v) for v in obj]
    return obj


def validate_prediction(
    prediction: Any,
    arm_1_name: str,
    arm_2_name: str,
    required_statistics: Sequence[str],
    input_format: str = "L4-Compact",
) -> tuple[bool, list[str]]:
    """Validate Schema v1 structure and exact 1:1 required_statistics presence per arm."""
    errors: list[str] = []
    if not isinstance(prediction, Mapping):
        return False, ["INVALID_JSON_ROOT"]

    expected_arms = {"arm_1": arm_1_name, "arm_2": arm_2_name}
    expected_counts = Counter(required_statistics)

    for arm_key, expected_name in expected_arms.items():
        arm_obj = prediction.get(arm_key)
        if not isinstance(arm_obj, Mapping):
            errors.append(f"MISSING_OR_INVALID_{arm_key.upper()}")
            continue

        if arm_obj.get("arm_name") != expected_name:
            errors.append(f"ARM_NAME_MISMATCH:{arm_key}")

        for unit_field in ("measurement_unit", "aggregation_unit"):
            slot = arm_obj.get(unit_field)
            if not isinstance(slot, Mapping) or slot.get("status") not in ANSWER_STATUSES:
                errors.append(f"INVALID_SLOT:{arm_key}.{unit_field}")
            elif slot.get("status") == "reported" and not slot.get("value"):
                errors.append(f"REPORTED_WITHOUT_VALUE:{arm_key}.{unit_field}")
            elif slot.get("status") != "reported" and slot.get("value") is not None:
                errors.append(f"NON_REPORTED_WITH_VALUE:{arm_key}.{unit_field}")

        agg_slot = arm_obj.get("aggregation_unit")
        if (
            isinstance(agg_slot, Mapping)
            and agg_slot.get("status") == "reported"
            and agg_slot.get("value") not in AGGREGATION_UNIT_VALUES
        ):
            errors.append(f"INVALID_AGGREGATION_UNIT:{arm_key}")

        records = arm_obj.get("value_records")
        if not isinstance(records, list):
            errors.append(f"INVALID_VALUE_RECORDS:{arm_key}")
            continue

        seen_counts: Counter[str] = Counter()
        for idx, rec in enumerate(records):
            if not isinstance(rec, Mapping):
                errors.append(f"INVALID_RECORD_ITEM:{arm_key}[{idx}]")
                continue
            stat = rec.get("statistic")
            seen_counts[str(stat)] += 1
            status = rec.get("value_status")
            val = rec.get("value")
            if status not in ANSWER_STATUSES:
                errors.append(f"INVALID_VALUE_STATUS:{arm_key}.{stat}")
            elif status == "reported" and (isinstance(val, bool) or not isinstance(val, (int, float))):
                errors.append(f"REPORTED_NON_NUMERIC:{arm_key}.{stat}")
            elif status != "reported" and val is not None:
                errors.append(f"NON_REPORTED_WITH_VALUE:{arm_key}.{stat}")

            evidence = rec.get("evidence")
            if not isinstance(evidence, list):
                errors.append(f"INVALID_EVIDENCE_ARRAY:{arm_key}.{stat}")
            elif input_format == "L0":
                for ev in evidence:
                    if isinstance(ev, Mapping) and ev.get("ref_ids"):
                        errors.append(f"UNEXPECTED_REF_IDS_IN_L0:{arm_key}.{stat}")

        for stat, expected_n in expected_counts.items():
            actual_n = seen_counts.get(stat, 0)
            if actual_n < expected_n:
                errors.append(f"MISSING_STATISTIC:{arm_key}.{stat}")
            elif actual_n > expected_n:
                errors.append(f"DUPLICATE_STATISTIC:{arm_key}.{stat}")
        for stat in seen_counts:
            if stat not in expected_counts:
                errors.append(f"UNREQUESTED_STATISTIC:{arm_key}.{stat}")

    return len(errors) == 0, errors
