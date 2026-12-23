"""ICG Benchmark v7 (Schema v2) JSON schema builder, prompt composer, and strict validator.

Opt-in module in `evidence-linker-v1/` (never modifies frozen `attribution-eval-v1/`).
Aligned directly with `ICG_Benchmark_v7_Final.xlsx`:
- 10 canonical statistics (9 observed in v7 + reserved `allocation_denominator`)
- 4 first-class value statuses (`reported`, `not_reported`, `indeterminate`, `not_applicable`)
- 7 aggregation units (`patient`, `eye`, `tooth`, `site`, `quadrant`, `other`, `unknown`)
- Design-level `shared_participant` proxy (`bool | null`)
- Strict v7 Rule 1 enforcement (`allow_sd_derivation=False`: no CI/SE/p-value back-calculation)
- Concise verbatim `evidence_quote` + optional compact `evidence_ref_ids` (`p/n/t/f` IDs)
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Mapping, Sequence

STATISTIC_TYPES = (
    "mean",
    "standard_deviation",
    "standard_error",
    "analysis_denominator",
    "allocation_denominator",
    "median",
    "iqr_lower",
    "iqr_upper",
    "events",
    "proportion_percent",
)
VALUE_STATUSES = ("reported", "not_reported", "indeterminate", "not_applicable")
ABSTENTION_STATUSES = frozenset({"not_reported", "indeterminate", "not_applicable"})
AGGREGATION_UNITS = ("patient", "eye", "tooth", "site", "quadrant", "other", "unknown")
UNIT_STATUSES = ("reported", "not_reported", "indeterminate", "not_applicable")
NO_MEASURE_UNIT_STATS = frozenset({"analysis_denominator", "allocation_denominator", "events"})

EVIDENCE_REF_ID_PATTERN = r"^(?:p\d+|n\d+|f\d+|t\d+(?::(?:r\d+,c\d+|fn\d+))?)$"
EVIDENCE_REF_ID_RE = re.compile(EVIDENCE_REF_ID_PATTERN)


def _unit_slot_schema(value_schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": list(UNIT_STATUSES)},
            "value": value_schema,
        },
        "required": ["status", "value"],
        "additionalProperties": False,
    }


def build_arm_schema_v2(
    arm_name: str,
    required_statistics: Sequence[str],
    *,
    input_format: str = "coord_row",
) -> dict[str, Any]:
    stats_enum = list(dict.fromkeys(required_statistics))
    for st in stats_enum:
        if st not in STATISTIC_TYPES:
            raise ValueError(f"Unsupported ICG v2 statistic: {st!r}")

    is_plain = input_format in ("plain_md", "plain_md_matched", "plain_md_3track", "plain_md_stage12_backfill")
    ref_ids_schema: dict[str, Any] = (
        {"type": "array", "maxItems": 0, "items": {"type": "string"}}
        if is_plain
        else {
            "type": "array",
            "minItems": 0,
            "maxItems": 6,
            "items": {"type": "string", "pattern": EVIDENCE_REF_ID_PATTERN},
        }
    )

    rec_props: dict[str, Any] = {
        "statistic": {"type": "string", "enum": stats_enum},
        "value_status": {"type": "string", "enum": list(VALUE_STATUSES)},
        "value": {"type": ["number", "null"]},
        "evidence_quote": {"type": ["string", "null"], "maxLength": 280},
        "evidence_ref_ids": ref_ids_schema,
    }

    return {
        "type": "object",
        "properties": {
            "arm_name": {"type": "string", "enum": [arm_name]},
            "aggregation_unit": _unit_slot_schema(
                {"type": ["string", "null"], "enum": [*AGGREGATION_UNITS, None]}
            ),
            "measurement_unit": _unit_slot_schema(
                {"type": ["string", "null"], "maxLength": 64}
            ),
            "value_records": {
                "type": "array",
                "minItems": len(stats_enum),
                "maxItems": len(stats_enum),
                "items": {
                    "type": "object",
                    "properties": rec_props,
                    "required": ["statistic", "value_status", "value", "evidence_quote", "evidence_ref_ids"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["arm_name", "aggregation_unit", "measurement_unit", "value_records"],
        "additionalProperties": False,
    }


def build_icg_v2_schema(
    arm_1_name: str,
    arm_2_name: str,
    required_statistics: Sequence[str],
    *,
    input_format: str = "coord_row",
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "shared_participant": {"type": ["boolean", "null"]},
            "arm_1": build_arm_schema_v2(arm_1_name, required_statistics, input_format=input_format),
            "arm_2": build_arm_schema_v2(arm_2_name, required_statistics, input_format=input_format),
        },
        "required": ["shared_participant", "arm_1", "arm_2"],
        "additionalProperties": False,
    }


def build_icg_v2_messages(
    record: Mapping[str, Any],
    context_text: str,
    *,
    input_format: str = "coord_row",
    input_mode: str = "excerpt",
) -> list[dict[str, str]]:
    """Build system+user prompts aligned with v7 adjudication rules without leaking answers/units."""
    if input_mode not in ("excerpt", "full_text"):
        raise ValueError(f"Unsupported input_mode: {input_mode}")

    arm_1 = record["arm_1_name"]
    arm_2 = record["arm_2_name"]
    req_stats = list(record["required_statistics"])

    scope_line = (
        "CONTEXT COVERAGE: FULL REPORT (title, abstract, body, tables, footnotes, and figure captions)."
        if input_mode == "full_text"
        else "CONTEXT COVERAGE: RETRIEVED EXCERPTS ONLY (selected passages/tables/captions; some sections may be omitted)."
    )
    is_plain = input_format in ("plain_md", "plain_md_matched", "plain_md_3track", "plain_md_stage12_backfill")
    ref_rule = (
        "Leave evidence_ref_ids as [] and provide a short exact verbatim evidence_quote copied from the context."
        if is_plain
        else "Provide a short exact verbatim evidence_quote copied from the context and cite any supporting compact evidence_ref_ids present in the context (e.g., p5, t2:r4,c2, n1, f1; up to 6 IDs, or [] when value_status != 'reported')."
    )

    system_prompt = (
        "You extract clinical trial outcome statistics and attribution metadata strictly from the supplied context.\n"
        f"{scope_line}\n"
        f"Map '{arm_1}' to arm_1 and '{arm_2}' to arm_2.\n"
        f"For each arm, return exactly one record per requested statistic in value_records: {', '.join(req_stats)}.\n"
        "ADJUDICATION RULES (STRICT):\n"
        "1. NEVER back-calculate or guess unreported effect/dispersion numbers: do NOT compute SD from 95% CI, SE, or p-values; do NOT read values off plot axes; if only an IQR width is given without lower/upper quartiles, mark iqr_lower/iqr_upper as 'not_reported'. (The ONLY permitted arithmetic exception is Practical Analysis N in Rule 4 below.)\n"
        "2. VALUE STATUS (4-way): use 'reported' only with a finite number; use 'not_reported' when absent; 'indeterminate' when conflicting or per-arm attrition is ambiguous; 'not_applicable' when the statistic does not apply (e.g., SD for a binary proportion). Non-reported statuses MUST have value=null.\n"
        "3. AGGREGATION UNIT & DESIGN: ALWAYS identify the target unit of observation for the outcome (patient, eye, tooth, site, quadrant, other, unknown) even when numeric values are 'not_reported'. In split-mouth or paired-eye trials where each participant receives both treatments, report the per-arm analyzed unit count matching that unit, NOT the combined total across both arms. Set shared_participant=true for within-person paired trials (split-mouth / contralateral / paired-eye) and false for parallel-group trials (null only if undetermined).\n"
        "4. PRACTICAL ANALYSIS N (sole arithmetic exception): prefer explicitly stated analyzed N for the outcome/timepoint. If initial arm N and explicit per-arm dropouts/exclusions are stated, subtract them to get analyzed N and quote the supporting passage containing those operands; if assigned N is stated with no mention of dropouts/exclusions, use that count.\n"
        "5. MEASUREMENT UNIT: report the canonical unit of the continuous outcome (e.g., mm, %, logMAR, mmHg, D, ISQ, s, min, °, VAS score). Use status='not_reported' (value=null) if the paper omits the unit; use status='not_applicable' (value=null) for events-only questions.\n"
        f"6. EVIDENCE GROUNDING: {ref_rule} Set evidence_quote=null when value_status != 'reported'.\n"
        "Return valid JSON only matching the requested schema."
    )

    user_prompt = (
        f"QUESTION:\n{record['question_text']}\n\n"
        f"OUTCOME: {record['outcome']}\n"
        f"TIMEPOINT: {record['timepoint']}\n"
        f"ARMS: arm_1 = {arm_1} | arm_2 = {arm_2}\n"
        f"REQUESTED STATISTICS PER ARM: {', '.join(req_stats)}\n\n"
        f"SOURCE CONTEXT ({input_format}):\n{context_text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


U1_RULE = (
    "Match aggregation_unit to one observation in the arm's analysis N for this outcome and timepoint. "
    "Use patient for patient-level analyses, including patient averages, patient-level adjusted "
    "inference and parallel groups with one eye per patient. For separately counted observations, "
    "use eye for an eye, tooth for a natural tooth, quadrant for a dental quadrant, "
    "site for an implant, extraction socket, periodontal pocket, eyelid or other anatomical site, "
    "and other for a restoration, trainee or another known entity outside these classes. "
    "Use unknown if unclear. Never infer the counted entity from the treatment name alone."
)


def apply_unit_policy(
    messages: Sequence[Mapping[str, str]], policy: str = "baseline"
) -> list[dict[str, str]]:
    """Return a copy with optional ICG aggregation definitions in the system prompt."""
    result = [dict(message) for message in messages]
    if policy == "baseline":
        return result
    if policy != "u1":
        raise ValueError(f"Unsupported unit policy: {policy!r}")
    if not result or result[0]["role"] != "system":
        raise ValueError("U1 requires a leading system message")
    result[0]["content"] += "\n" + U1_RULE
    return result


def validate_icg_v2_prediction(
    prediction: Any,
    record: Mapping[str, Any],
    *,
    input_format: str = "coord_row",
) -> tuple[bool, list[str]]:
    """Strict JSON-Schema-parity + semantic validator for an ICG v2 prediction."""
    errors: list[str] = []
    if not isinstance(prediction, Mapping):
        return False, ["INVALID_JSON_ROOT"]

    is_plain = input_format in ("plain_md", "plain_md_matched", "plain_md_3track", "plain_md_stage12_backfill")

    # Root required keys + additionalProperties=False
    req_root = {"shared_participant", "arm_1", "arm_2"}
    for k in sorted(req_root - set(prediction.keys())):
        errors.append(f"MISSING_ROOT_KEY:{k}")
    for k in sorted(set(prediction.keys()) - req_root):
        errors.append(f"EXTRA_ROOT_KEY:{k}")

    if "shared_participant" in prediction:
        sp = prediction["shared_participant"]
        if sp is not None and not isinstance(sp, bool):
            errors.append("INVALID_SHARED_PARTICIPANT")

    expected_arms = {"arm_1": record["arm_1_name"], "arm_2": record["arm_2_name"]}
    expected_counts = Counter(record["required_statistics"])
    req_arm_keys = {"arm_name", "aggregation_unit", "measurement_unit", "value_records"}
    req_unit_keys = {"status", "value"}
    req_rec_keys = {"statistic", "value_status", "value", "evidence_quote", "evidence_ref_ids"}

    for arm_key, expected_name in expected_arms.items():
        if arm_key not in prediction:
            continue
        arm_obj = prediction[arm_key]
        if not isinstance(arm_obj, Mapping):
            errors.append(f"INVALID_{arm_key.upper()}")
            continue
        for k in sorted(req_arm_keys - set(arm_obj.keys())):
            errors.append(f"MISSING_ARM_KEY:{arm_key}.{k}")
        for k in sorted(set(arm_obj.keys()) - req_arm_keys):
            errors.append(f"EXTRA_ARM_KEY:{arm_key}.{k}")

        if "arm_name" in arm_obj and arm_obj["arm_name"] != expected_name:
            errors.append(f"ARM_NAME_MISMATCH:{arm_key}")

        for ufield in ("aggregation_unit", "measurement_unit"):
            if ufield not in arm_obj:
                continue
            slot = arm_obj[ufield]
            if not isinstance(slot, Mapping):
                errors.append(f"INVALID_SLOT:{arm_key}.{ufield}")
                continue
            for k in sorted(req_unit_keys - set(slot.keys())):
                errors.append(f"MISSING_SLOT_KEY:{arm_key}.{ufield}.{k}")
            for k in sorted(set(slot.keys()) - req_unit_keys):
                errors.append(f"EXTRA_SLOT_KEY:{arm_key}.{ufield}.{k}")
            st = slot.get("status")
            val = slot.get("value")
            if st not in UNIT_STATUSES:
                errors.append(f"INVALID_SLOT_STATUS:{arm_key}.{ufield}")
            elif st == "reported":
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"REPORTED_WITHOUT_VALUE:{arm_key}.{ufield}")
                elif ufield == "measurement_unit" and len(val) > 64:
                    errors.append(f"MEASUREMENT_UNIT_TOO_LONG:{arm_key}")
                elif ufield == "aggregation_unit" and val not in AGGREGATION_UNITS:
                    errors.append(f"INVALID_AGGREGATION_UNIT:{arm_key}")
            else:
                if val is not None:
                    errors.append(f"NON_REPORTED_WITH_VALUE:{arm_key}.{ufield}")

        if "value_records" not in arm_obj:
            continue
        recs = arm_obj["value_records"]
        if not isinstance(recs, list):
            errors.append(f"INVALID_VALUE_RECORDS:{arm_key}")
            continue
        if len(recs) != len(record["required_statistics"]):
            errors.append(f"VALUE_RECORDS_LEN_MISMATCH:{arm_key}:{len(recs)}!={len(record['required_statistics'])}")

        seen: Counter[str] = Counter()
        for idx, rec in enumerate(recs):
            if not isinstance(rec, Mapping):
                errors.append(f"INVALID_RECORD:{arm_key}[{idx}]")
                continue
            for k in sorted(req_rec_keys - set(rec.keys())):
                errors.append(f"MISSING_RECORD_KEY:{arm_key}[{idx}].{k}")
            for k in sorted(set(rec.keys()) - req_rec_keys):
                errors.append(f"EXTRA_RECORD_KEY:{arm_key}[{idx}].{k}")

            stat = rec.get("statistic")
            if not isinstance(stat, str) or stat not in STATISTIC_TYPES:
                errors.append(f"INVALID_STATISTIC:{arm_key}[{idx}]")
            else:
                seen[stat] += 1

            vstat = rec.get("value_status")
            has_val = "value" in rec
            val = rec.get("value")
            if vstat not in VALUE_STATUSES:
                errors.append(f"INVALID_VALUE_STATUS:{arm_key}.{stat}")
            elif has_val:
                if vstat == "reported":
                    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                        errors.append(f"REPORTED_NON_FINITE_OR_NON_NUMERIC:{arm_key}.{stat}")
                elif val is not None:
                    errors.append(f"NON_REPORTED_WITH_VALUE:{arm_key}.{stat}")

            if "evidence_quote" in rec:
                eq = rec["evidence_quote"]
                if eq is not None:
                    if not isinstance(eq, str):
                        errors.append(f"INVALID_EVIDENCE_QUOTE:{arm_key}.{stat}")
                    elif len(eq) > 280:
                        errors.append(f"EVIDENCE_QUOTE_TOO_LONG:{arm_key}.{stat}")

            if "evidence_ref_ids" in rec:
                rids = rec["evidence_ref_ids"]
                if not isinstance(rids, list) or not all(isinstance(x, str) for x in rids):
                    errors.append(f"INVALID_EVIDENCE_REF_IDS:{arm_key}.{stat}")
                elif is_plain and rids:
                    errors.append(f"UNEXPECTED_REF_IDS_IN_PLAIN_MD:{arm_key}.{stat}")
                elif not is_plain:
                    if len(rids) > 6:
                        errors.append(f"TOO_MANY_REF_IDS:{arm_key}.{stat}")
                    for rid in rids:
                        if not EVIDENCE_REF_ID_RE.match(rid):
                            errors.append(f"MALFORMED_REF_ID:{arm_key}.{stat}:{rid}")

        for stat, req_n in expected_counts.items():
            got_n = seen.get(stat, 0)
            if got_n < req_n:
                errors.append(f"MISSING_STATISTIC:{arm_key}.{stat}")
            elif got_n > req_n:
                errors.append(f"DUPLICATE_STATISTIC:{arm_key}.{stat}")
        for stat in seen:
            if stat not in expected_counts:
                errors.append(f"UNREQUESTED_STATISTIC:{arm_key}.{stat}")

    return len(errors) == 0, errors
