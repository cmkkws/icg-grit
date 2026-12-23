"""Prompt for printed trial results and resolve eligible clinical arithmetic."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from decimal import Decimal
from fractions import Fraction
import re
from typing import Any

import grounded_guards as guards
from dataclasses import replace
from quote_repair import FAILURES, unique_printed_pair
from refinement_evidence import denominator_mismatch, final_evidence, scope_mismatch, SCALED, RAW
from grounded_guards import GuardOptions

from sd_arithmetic import (
    ARMS, DISPERSION_KINDS, _arm_quote_rejection, _quote_numbers,
    _verbatim_quote_rejection, convert_arm_sd, is_finite_number, normalize_table_markup_for_quote,
    separate_numeric_footnotes,
)

BINARY = "binary_outcomes"
CONTINUOUS = "continuous_outcomes"
TASKS = (BINARY, CONTINUOUS)
CI_METHODS = ("cochrane_t", "z_196")
GROUNDED_MAX_QUOTE_LENGTH = 512
_BINARY_RESPONDER_RATE = re.compile(
    r"(?:\b(?:percentage|proportion|rate)\s+|%\s+)of\s+(?:the\s+)?"
    r"(?:patients|participants|subjects)\b[^\n;]*\b(?:achieved|responded|response)\b"
    r"|\bresponder\s+criteria\b",
    re.IGNORECASE,
)
_MEAN_WORD = re.compile(r"\bmean\b", re.IGNORECASE)
_SPACE_SEPARATED_THOUSANDS = re.compile(r"\b\d{1,3}(?: \d{3})+\b")
_ALLOCATION_VERB = r"(?:divided|allocated|randomi[sz]ed|split|assigned)"
_ONES_AND_TEENS = dict(enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split(), 1,
))
_TENS = dict(zip(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10), strict=True,
))
_SCALES = dict(zip(
    "thousand million billion trillion quadrillion quintillion".split(),
    (1000 ** power for power in range(1, 7)), strict=True,
))
_NUMBER_WORD_VALUES = {word: value for value, word in _ONES_AND_TEENS.items()} | _TENS
_ONES_PATTERN = "|".join(_ONES_AND_TEENS[value] for value in range(1, 10))
_UNDER_HUNDRED = rf"(?:{'|'.join(_TENS)})(?:[ -](?:{_ONES_PATTERN}))?|{'|'.join(_ONES_AND_TEENS.values())}"
_UNDER_THOUSAND = rf"(?:(?:{_ONES_PATTERN}) hundred(?: (?:and )?(?:{_UNDER_HUNDRED}))?|{_UNDER_HUNDRED})"
_SCALED_CARDINAL = rf"{_UNDER_THOUSAND} (?:{'|'.join(_SCALES)})"
_ENGLISH_CARDINAL = re.compile(
    rf"\b(?:{_SCALED_CARDINAL}(?: (?:and )?{_SCALED_CARDINAL})*"
    rf"(?: (?:and )?{_UNDER_THOUSAND})?|{_UNDER_THOUSAND})\b",
    re.IGNORECASE,
)
_EQUAL_SPLIT = re.compile(
    rf"\b(?:equally\s+{_ALLOCATION_VERB}|two\s+equal(?:ly)?(?:[ -]sized)?\s+groups?"
    rf"|(?:of|with)\s+(?:\d+|{_UNDER_THOUSAND})\s+each)\b",
    re.IGNORECASE,
)
_GROUP_SPLIT = re.compile(
    rf"\b{_ALLOCATION_VERB}\s+into\s+(two|three|four|five|six|[2-6])\s+(?:[a-z]+\s+){{0,2}}groups?\b",
    re.IGNORECASE,
)


def _check_task(task: str) -> None:
    if task not in TASKS:
        raise ValueError(f"Unsupported grounded extraction task: {task}")


def build_grounded_schema(task: str) -> dict[str, Any]:
    _check_task(task)

    def nullable(kind: str) -> dict[str, list[str]]:
        return {"type": [kind, "null"]}

    properties = {
        "arm_label_in_text": nullable("string"),
        "outcome_timepoint_basis": nullable("string"),
        "evidence_quote": nullable("string"),
        "group_size": nullable("integer"),
        "constituent_group_sizes": {"type": "array", "items": {"type": "integer"}},
    }
    if task == BINARY:
        properties.update(
            events=nullable("integer"), event_percent=nullable("number"),
            percent_denominator=nullable("integer"),
        )
    else:
        properties.update(
            mean=nullable("number"),
            dispersion_kind={"type": "string", "enum": list(DISPERSION_KINDS)},
            **{field: nullable("number") for field in ("sd_value", "se_value", "ci_low", "ci_high")},
        )
    return {
        "type": "object",
        "properties": {
            arm: {
                "type": "object", "properties": properties,
                "required": list(properties), "additionalProperties": False,
            }
            for arm in ARMS
        },
        "required": list(ARMS),
        "additionalProperties": False,
    }


def build_grounded_messages(case: Mapping[str, Any], context_text: str) -> list[dict[str, str]]:
    task = case["task"]
    _check_task(task)
    task_instruction = {
        BINARY: (
            "Copy printed events directly. If only an event percentage with a known denominator is printed, "
            "set events to null and copy event_percent (on the 0–100 scale) and percent_denominator. "
            "Include that percentage in the evidence quote. Do not calculate events."
        ),
        CONTINUOUS: (
            "Copy the printed arm mean. Read headings and footnotes to classify dispersion as sd, se, ci_95, "
            "iqr, range, or none. Copy sd_value for SD, se_value for SE, or ci_low and ci_high for an "
            "explicit 95% CI of the arm mean. Include the dispersion values in the evidence quote. "
            "Do not substitute a median or a between-arm contrast for an arm mean. "
            "Do not convert SE, CI, IQR, or range. Python handles eligible SE and CI conversions."
        ),
    }[task]
    prompt = (
        f"Article:\n{context_text}\n\n"
        f"Intervention: {case['intervention']}\nComparator: {case['comparator']}\nOutcome: {case['outcome']}\n\n"
        "Extract results for the requested clinical trial arms. First find the exact arm labels in the text, "
        "tables, or methods. Resolve coded groups (such as Group A/B/C) against named treatments and controls. "
        "Confirm which label is intervention and which is comparator even if the results present them in reverse order. "
        "Use the requested outcome and analysis population. Choose the post-intervention or final follow-up "
        "timepoint unless the outcome specifies change from baseline or another timepoint. Do not use another outcome's values.\n"
        "Before filling numeric fields, record arm_label_in_text, outcome_timepoint_basis, and evidence_quote for each arm. "
        "Copy a contiguous verbatim excerpt from the single table row or sentence containing that arm's values, "
        f"at most {GROUNDED_MAX_QUOTE_LENGTH} characters. "
        "Never insert ... or join a column header with a separate row. Use null if no excerpt is available.\n"
        "Copy the explicitly reported per-arm n for the relevant arm and analysis into group_size. "
        "Look in Methods, the Abstract, and tables even if the outcome value is narrative or unavailable. "
        "Set group_size to null only when the per-arm n is absent. Never substitute an unsplit study total. "
        "Use constituent_group_sizes only when the requested Intervention "
        "or Comparator explicitly combines at least two named trial groups or subgroups and only their subgroup n "
        "values are printed. In that case copy the subgroup sizes and set group_size to null. "
        "Otherwise return an empty constituent_group_sizes array.\n"
        f"{task_instruction}\n"
        "Use null for missing or unused scalars. Include both arms and all required fields. Return only schema-valid JSON."
    )
    return [
        {"role": "system", "content": "You extract arm-level results for meta-analysis of randomized clinical trials."},
        {"role": "user", "content": prompt},
    ]


def _integer_at_least(value: Any, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def _context_numbers(context: str) -> set[Decimal]:
    with_grouped_digits = _SPACE_SEPARATED_THOUSANDS.sub(lambda match: match[0].replace(" ", ""), context)
    return set(_quote_numbers(with_grouped_digits))


def _word_numbers(context: str) -> set[int]:
    numbers: set[int] = set()
    for match in _ENGLISH_CARDINAL.finditer(context):
        total = chunk = 0
        for word in match[0].lower().replace("-", " ").split():
            if word == "hundred":
                chunk *= 100
            elif word in _SCALES:
                total += chunk * _SCALES[word]
                chunk = 0
            else:
                chunk += _NUMBER_WORD_VALUES.get(word, 0)
        numbers.add(total + chunk)
    return numbers


def _is_grounded_group_size(
    size: int, context_numbers: set[Decimal], word_numbers: set[int], evidence_context: str,
) -> bool:
    numbers = context_numbers | word_numbers
    if size in numbers or (2 * size in numbers and _EQUAL_SPLIT.search(evidence_context)):
        return True
    for match in _GROUP_SPLIT.finditer(evidence_context):
        count = match[1].lower()
        groups = int(count) if count.isdigit() else _NUMBER_WORD_VALUES[count]
        if groups * size in numbers:
            return True
    return False


def _strict_split_origin(size, numbers, words, context):
    if size in numbers | words:
        return "explicit"
    for clause in re.split(r"[\n;]|(?<=[.!?])\s+", context):
        ratios = [[int(part) for part in match[0].split(":")] for match in guards.RATIO.finditer(clause)]
        if (not guards.ALLOCATION.search(clause) or guards.INEQUALITY.search(clause)
                or any(len(set(ratio)) != 1 for ratio in ratios)
                or not (guards.EQUAL.search(clause) or ratios)):
            continue
        local_numbers = _context_numbers(clause) | _word_numbers(clause)
        groups = {
            int(m[1]) if m[1].isdigit() else _NUMBER_WORD_VALUES[m[1].lower()]
            for m in _GROUP_SPLIT.finditer(clause)
        }
        ratio_group_counts = {len(ratio) for ratio in ratios}
        if groups and ratio_group_counts and groups != ratio_group_counts:
            continue
        groups.update(ratio_group_counts)
        if not groups and re.search(r"\btwo\s+equal", clause, re.I):
            groups.add(2)
        if any(group * size in local_numbers for group in groups):
            return "inferred_equal_split"
    return None



def _group_size_origin(size, numbers, words, context, options, blocks, audit, *, scope_key="group_size_scope"):
    legacy = "explicit" if _is_grounded_group_size(size, numbers, words, context) else None
    if options.scoped_group_size:
        counts = [values for block in blocks if block.kind in ("table", "figure") and (values := block.counts)]
        audit[scope_key] = "local_block" if counts else "global_fallback"
        if counts:
            if all(size in values for values in counts):
                return "explicit" if options.hard_evidence_guards else legacy
            guards.warn(audit, "cross_block_group_size")
            if options.hard_evidence_guards:
                return None
    if options.strict_group_split:
        strict = _strict_split_origin(size, numbers, words, context)
        if legacy and strict is None:
            guards.warn(audit, "unverified_equal_split")
        if options.hard_evidence_guards:
            return strict
        if legacy and strict:
            return strict
    return legacy


def _group_size(
    arm: Mapping[str, Any], audit: dict[str, Any], numbers: set[Decimal], word_numbers: set[int], context: str,
    options: GuardOptions, blocks,
) -> int | None:
    printed = arm.get("group_size")
    if _integer_at_least(printed, 1):
        origin = _group_size_origin(printed, numbers, word_numbers, context, options, blocks, audit)
        if origin is None:
            audit["rejections"].append("ungrounded_group_size")
            return None
        audit["group_size_origin"] = origin
        return printed
    if printed is not None:
        audit["rejections"].append("invalid_group_size")
        return None
    sizes = arm.get("constituent_group_sizes", [])
    if isinstance(sizes, list) and len(sizes) >= 2 and all(_integer_at_least(size, 1) for size in sizes):
        if options.scoped_group_size or options.strict_group_split:
            origins = [_group_size_origin(size, numbers, word_numbers, context, options, blocks, audit)
                       for size in sizes]
            if None in origins:
                guards.warn(audit, "ungrounded_constituent_group_size")
                if options.hard_evidence_guards:
                    audit["rejections"].append("ungrounded_constituent_group_size")
                    return None
        audit["group_size_origin"] = "constituent_sum"
        return sum(sizes)
    if sizes != []:
        audit["rejections"].append("invalid_constituent_group_sizes")
    return None


def _has_inherited_table_stub(quote: str, context: str) -> bool:
    if "|" not in quote:
        return False
    cells = [cell.strip() for cell in normalize_table_markup_for_quote(quote).split("|")]
    if len(cells) < 3 or not all(cells) or any("\n" in cell for cell in cells):
        return False
    context = normalize_table_markup_for_quote("\n".join(line.lstrip() for line in context.splitlines()))
    for split in range(1, len(cells) - 1):
        stub = re.escape(" | ".join(cells[:split]))
        suffix = re.escape(" | ".join(cells[split:]))
        for match in re.finditer(rf"(?:^|\|) *{suffix} *(?=\||$)", context, re.MULTILINE):
            start = match.start()
            row_start = context.rfind("\n", 0, start) + 1
            table_start = context.rfind("[t", 0, start) + 1
            window_start = max(table_start, start - 500, 0)
            if re.compile(rf"(?:^|\|) *{stub} *(?=\||$)", re.MULTILINE).search(context, window_start, row_start):
                return True
    return False


def _grounded_quote_rejection(quote: Any, context: str) -> str | None:
    rejection = _verbatim_quote_rejection(quote, context, max_quote_length=GROUNDED_MAX_QUOTE_LENGTH)
    if rejection == "non_verbatim_evidence_quote" and _has_inherited_table_stub(quote, context):
        return None
    return rejection


def _is_grounded_event_percent(percent: int | float, numbers: Collection[Decimal | int]) -> bool:
    value = Decimal(str(percent))
    return value in numbers or (0 < value <= 100 and value / Decimal("100") in numbers)


def _resolve_events(arm: Mapping[str, Any], n: int | None, context: str, audit: dict[str, Any], *,
                    options: GuardOptions, blocks, numbers, word_numbers) -> int | None:
    events = arm.get("events")
    if events is not None:
        if _integer_at_least(events, 0) and (n is None or events <= n):
            audit["events_source"] = "printed_events"
            return events
        audit["rejections"].append("invalid_events")
        return None

    pct = arm.get("event_percent")
    if pct is None:
        return None
    denominator = arm.get("percent_denominator")
    if denominator is None:
        denominator = n
    quote = arm.get("evidence_quote")
    if not is_finite_number(pct) or not 0 <= pct <= 100:
        audit["rejections"].append("invalid_event_percent")
    elif not _integer_at_least(denominator, 1):
        audit["rejections"].append("invalid_or_missing_percent_denominator")
    elif rejection := _grounded_quote_rejection(quote, context):
        audit["rejections"].append(rejection)
    elif not _is_grounded_event_percent(pct, _quote_numbers(normalize_table_markup_for_quote(quote))):
        audit["rejections"].append("rejected_ungrounded_value")
    else:
        if options.strict_event_percent:
            if not _group_size_origin(
                denominator, numbers, word_numbers, normalize_table_markup_for_quote(context), options, blocks, audit,
                scope_key="percent_denominator_scope",
            ):
                guards.warn(audit, "ungrounded_percent_denominator")
                if options.hard_evidence_guards:
                    audit["rejections"].append("ungrounded_percent_denominator")
                    return None
            if _person_time_rate(quote, blocks, pct):
                guards.warn(audit, "person_time_rate_suspect")
                if options.hard_evidence_guards:
                    audit["rejections"].append("person_time_rate_not_percent")
                    return None
        # Exact arithmetic keeps decimal ties and large integer denominators stable.
        computed = round(Fraction(str(pct)) * denominator / 100)
        if n is not None and not 0 <= computed <= n:
            audit["rejections"].append("events_exceed_group_size")
            return None
        if ((options.strict_event_percent or options.audit_conflicts)
                and not guards.rounded_percent_matches(pct, denominator, computed, quote)):
            reason = "percent_denominator_rounding_mismatch"
            guards.warn(audit, reason)
            if options.strict_event_percent and options.hard_evidence_guards:
                audit["rejections"].append(reason)
                return None
        audit["events_source"] = "computed_from_percent"
        return computed
    return None


def _person_time_rate(quote, blocks, pct):
    pct_value = Decimal(str(pct))
    reported_percents = {Decimal(m[1].replace(",", ".")) for m in guards.PERCENT_NUMBER.finditer(quote)}
    if pct_value in reported_percents:
        return False
    if guards.PERSON_TIME.search(quote):
        return True
    for block in blocks:
        headers = guards.column_headers(block, pct, quote, _grounded_quote_rejection)
        if headers and any(guards.PERSON_TIME.search(header) and not guards.PERCENT.search(header) for header in headers):
            return True
        metadata = [line for line in block.text.splitlines()
                    if not re.match(r"^\s*r\d+:", line) or not headers and "(th" in line]
        if block.kind in ("figure", "table") and any(
            guards.PERSON_TIME.search(line) and not guards.PERCENT.search(line) for line in metadata
        ):
            return True
    return False


def _printed_value_rejection(value, quote, context):
    if rejection := _verbatim_quote_rejection(quote, context, max_quote_length=GROUNDED_MAX_QUOTE_LENGTH):
        return rejection
    normalized = normalize_table_markup_for_quote(quote)
    without_note_numbers = re.sub(r"(?<=\s)\^\d+(?:,\d+)*(?=\s|\||$)", "", normalized)
    if Decimal(str(value)) not in _quote_numbers(without_note_numbers):
        return "rejected_ungrounded_value"
    return None


def _resolve_sd(arm: Mapping[str, Any], n: int | None, context: str, ci_method: str, audit: dict[str, Any], *, strict_evidence=False) -> Any:
    kind = arm.get("dispersion_kind")
    if kind == "sd":
        value = arm.get("sd_value")
        quote = arm.get("evidence_quote")
        if not is_finite_number(value) or value < 0:
            rejection = "invalid_sd"
        elif strict_evidence:
            rejection = _printed_value_rejection(value, quote, context) or _arm_quote_rejection(arm)
        elif Decimal(str(value)) not in _quote_numbers(normalize_table_markup_for_quote(context)):
            rejection = "rejected_ungrounded_value"
        elif isinstance(quote, str) and quote.strip():
            rejection = _arm_quote_rejection(arm)
        elif quote is None or isinstance(quote, str):
            rejection = None
        else:
            rejection = "invalid_evidence_quote"
        conversion = {
            "sd": None if rejection else value, "source": "not_convertible" if rejection else "printed_sd",
            "status": rejection or "ok", "used_n": None, "n_origin": None, "crit": None,
        }
    else:
        dispersion = {**arm, "group_size": n}
        conversion_options = dict(
            use_t_for_small_n=ci_method == "cochrane_t",
            allowed_kinds=("se", "ci_95"), reject_between_group_and_ungrounded=True,
            max_quote_length=GROUNDED_MAX_QUOTE_LENGTH,
        )
        conversion = convert_arm_sd({}, dispersion, evidence_context=context, **conversion_options)
        if conversion["status"] == "non_verbatim_evidence_quote" and _has_inherited_table_stub(arm["evidence_quote"], context):
            conversion = convert_arm_sd({}, dispersion, **conversion_options)
    audit["sd_conversion"] = conversion
    if conversion["status"] not in ("ok", "not_convertible"):
        audit["rejections"].append(conversion["status"])
    return conversion["sd"]


def _resolve_mean(arm: Mapping[str, Any], audit: dict[str, Any], *, context: str, strict_evidence=False) -> int | float | None:
    mean = arm.get("mean")
    if mean is None:
        return None

    kind = arm.get("dispersion_kind")
    quote = arm.get("evidence_quote")
    quote = quote if isinstance(quote, str) else ""
    if not is_finite_number(mean):
        audit["rejections"].append("invalid_mean")
    elif kind == "none" and _BINARY_RESPONDER_RATE.search(quote):
        audit["rejections"].append("binary_responder_rate_as_mean")
    elif kind == "iqr" and not _MEAN_WORD.search(quote):
        audit["rejections"].append("iqr_median_not_mean")
    elif strict_evidence and (rejection := _printed_value_rejection(mean, quote, context)):
        audit["rejections"].append(rejection)
    else:
        return mean
    return None


def resolve_grounded_prediction(
    task: str, raw_parsed: Mapping[str, Any], *, evidence_context: str, ci_method: str = "cochrane_t",
    strict_evidence: bool = False, guard_options: GuardOptions = GuardOptions(),
    case: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    _check_task(task)
    if ci_method not in CI_METHODS:
        raise ValueError(f"Unsupported CI method: {ci_method}")
    options = guard_options
    if options.separate_table_footnotes:
        evidence_context = separate_numeric_footnotes(evidence_context)
    context = normalize_table_markup_for_quote(evidence_context)
    numbers = _context_numbers(context)
    word_numbers = _word_numbers(context)
    blocks = guards.evidence_blocks(evidence_context) if (
        options.scoped_group_size or options.strict_event_percent or options.audit_conflicts
    ) else []
    result, audits = {}, {}
    for label in ARMS:
        arm = raw_parsed.get(label)
        audit = {"group_size_origin": None, "events_source": None, "sd_conversion": None, "rejections": []}
        audits[label] = audit
        if not isinstance(arm, Mapping):
            arm = {}
            audit["rejections"].append("missing_or_invalid_arm")
        quote = arm.get("evidence_quote")
        if options.separate_table_footnotes and isinstance(quote, str):
            quote = separate_numeric_footnotes(quote)
            arm = {**arm, "evidence_quote": quote}
        local = guards.matching_blocks(quote, blocks, _grounded_quote_rejection)
        n = _group_size(arm, audit, numbers, word_numbers, context, options, local)
        baseline_mismatch = (task == CONTINUOUS and case and isinstance(quote, str)
                             and guards.baseline_only(case.get("outcome", ""), quote))
        if baseline_mismatch and options.audit_conflicts:
            guards.warn(audit, "baseline_quote_for_post_outcome")
        if task == BINARY:
            events = _resolve_events(arm, n, evidence_context, audit, options=options, blocks=local,
                                     numbers=numbers, word_numbers=word_numbers)
            result[label] = {"events": events, "group_size": n}
        elif strict_evidence and baseline_mismatch:
            audit["rejections"].append("baseline_quote_for_post_outcome")
            result[label] = {"mean": None, "standard_deviation": None, "group_size": n}
        else:
            standard_deviation = _resolve_sd(arm, n, evidence_context, ci_method, audit, strict_evidence=strict_evidence)
            result[label] = {
                "mean": _resolve_mean(arm, audit, context=evidence_context, strict_evidence=strict_evidence),
                "standard_deviation": standard_deviation,
                "group_size": n,
            }
        if options.audit_conflicts:
            labels = {text.strip() for text in (arm.get("arm_label_in_text"), (case or {}).get(label))
                      if isinstance(text, str) and text.strip()}
            conflicts = guards.conflict_candidates(blocks, sorted(labels))
            if conflicts:
                audit["conflict_candidates"] = conflicts
                guards.warn(audit, "DENOMINATOR_SOURCE_CONFLICT")
            if ((arm.get("dispersion_kind") == "se" and guards.MODEL.search(quote or ""))
                    or any(block.kind == "table" and any(
                        guards.MODEL.search(line) and not re.match(r"^\s*r\d+:", line)
                        for line in block.text.splitlines()
                    ) for block in local)):
                guards.warn(audit, "MODEL_BASED_SE")
        if options.scoped_group_size or options.strict_group_split or options.strict_event_percent or options.audit_conflicts:
            primary = result[label]["events" if task == BINARY else "mean"]
            ambiguous = (audit["rejections"] or len(local) > 1 or audit.get("warnings")
                         or (primary is not None and blocks and not local))
            fields = tuple(result[label].values())
            audit["epistemic_state"] = ("CONFLICTING" if audit.get("conflict_candidates") else "AMBIGUOUS" if ambiguous
                                        else "SUPPORTED" if all(v is not None for v in fields) else "MISSING")
    if (options.audit_denominator_columns or options.refine_denominator_columns) and task == CONTINUOUS:
        for label in ARMS:
            candidate = denominator_mismatch(raw_parsed.get(label) or {}, evidence_context)
            if candidate:
                audits[label]["denominator_column"] = candidate
                guards.warn(audits[label], "group_size_header_mismatch")
    if options.repair_evidence_quote and case and task == CONTINUOUS:
        repair_options = replace(options, repair_evidence_quote=False)
        for label in ARMS:
            original_audit = audits[label]
            failed = FAILURES.intersection(original_audit["rejections"])
            if not failed or result[label]["standard_deviation"] is not None:
                continue
            raw = raw_parsed.get(label, {})
            repair = unique_printed_pair(case, raw, label, evidence_context)
            if repair is None:
                continue
            locator, quote = repair
            proposed = dict(raw_parsed)
            proposed[label] = {**raw, "evidence_quote": quote}
            replay = resolve_grounded_prediction(
                task, proposed, evidence_context=evidence_context, ci_method=ci_method,
                strict_evidence=strict_evidence, guard_options=repair_options, case=case,
            )
            before, after = result[label], replay[label]
            if (after["standard_deviation"] != raw.get("sd_value")
                    or any(value is not None and value != after[key] for key,value in before.items())
                    or set(replay["audit"][label]["rejections"]) - set(original_audit["rejections"])):
                continue
            result[label] = after
            audits[label] = {**replay["audit"][label], "quote_repair": {
                "locator": locator, "previous_quote": raw.get("evidence_quote"),
                "restored_quote": quote, "previous_rejections": sorted(failed),
            }}

    return {**result, "audit": audits}


def resolve_reretrieved_prediction(
    task: str, raw: Mapping[str, Any], *, evidence_context: str, ci_method: str, strict_evidence: bool = False,
    guard_options: GuardOptions = GuardOptions(), case: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Require quoted support for explicit outcomes before replacing a null extraction."""
    resolved = resolve_grounded_prediction(task, raw, evidence_context=evidence_context, ci_method=ci_method,
                                             strict_evidence=strict_evidence, guard_options=guard_options, case=case)
    field = "events" if task == BINARY else "mean"
    for arm in ARMS:
        value = raw[arm][field]
        if value is None:
            continue
        quote = raw[arm]["evidence_quote"]
        if guard_options.separate_table_footnotes and isinstance(quote, str):
            quote = separate_numeric_footnotes(quote)
        context = separate_numeric_footnotes(evidence_context) if guard_options.separate_table_footnotes else evidence_context
        rejection = _grounded_quote_rejection(quote, context)
        if rejection is None:
            normalized = normalize_table_markup_for_quote(quote)
            if Decimal(str(value)) not in _context_numbers(normalized) | _word_numbers(normalized):
                rejection = "rejected_ungrounded_value"
        if rejection:
            resolved["audit"][arm]["rejections"].append(rejection)
    accepted = (
        any(resolved[arm][field] is not None for arm in ARMS)
        and not any(resolved["audit"][arm]["rejections"] for arm in ARMS)
    )
    return resolved, accepted


def _valid_field(value: Any, rule: dict[str, Any]) -> bool:
    kinds = rule["type"]
    if kinds == "object":
        properties = rule["properties"]
        return isinstance(value, dict) and value.keys() == properties.keys() and all(
            _valid_field(value[field], definition) for field, definition in properties.items()
        )
    if "enum" in rule:
        return isinstance(value, str) and value in rule["enum"]
    if kinds == "array":
        return isinstance(value, list) and all(type(item) is int for item in value)
    if value is None:
        return "null" in kinds
    if "boolean" in kinds:
        return type(value) is bool
    if "integer" in kinds:
        return type(value) is int
    if "number" in kinds:
        return is_finite_number(value)
    return isinstance(value, str)


def valid_grounded_json(parsed: Any, schema: dict[str, Any]) -> bool:
    """Validate the closed response shape and JSON scalar types without coercion."""
    if not isinstance(parsed, dict) or parsed.keys() != schema["properties"].keys():
        return False
    for arm, definition in schema["properties"].items():
        values = parsed[arm]
        properties = definition["properties"]
        if not isinstance(values, dict) or values.keys() != properties.keys():
            return False
        if not all(_valid_field(values[field], rule) for field, rule in properties.items()):
            return False
    return True


def detect_refinement_triggers(case, parsed, resolved, evidence_context, *, monotonic_refinement=False,
                               guard_options=GuardOptions()):
    """Return independent, arm-specific refinement requests without consulting labels."""
    triggers = []
    for arm in ARMS:
        target = case.get(arm, "") or ""
        raw, result = parsed.get(arm, {}), resolved.get(arm, {})
        groups = re.findall(r"\bgroup\s*(?:\d+|[IVX]+)\b", target, re.I)
        alternative = len(target.strip()) < 60 and re.search(
            r"\b[a-z0-9-]{3,}\s+or\s+(?!placebo|control|standard|usual|no\b)[a-z0-9-]{3,}\b", target, re.I,
        )
        if (raw.get("group_size") is not None and not raw.get("constituent_group_sizes")
                and (len(groups) >= 2 or alternative)):
            triggers.append({"type": "multi_arm_size", "arm": arm})
        if case["task"] == CONTINUOUS and guard_options.refine_denominator_columns:
            candidate = resolved.get("audit", {}).get(arm, {}).get("denominator_column")
            if candidate:
                triggers.append({"type":"denominator_column", "arm":arm, **candidate})
        if case["task"] == CONTINUOUS and guard_options.refine_outcome_scope:
            reason = scope_mismatch(case.get("outcome", ""), raw, evidence_context)
            if reason:
                triggers.append({"type":"outcome_scope", "arm":arm, "reason":reason})
        quote = raw.get("evidence_quote")
        row = re.search(r"^([^|\n]{2,40})\s*\|\s*", quote or "")
        if ((result.get("events") is not None or result.get("mean") is not None) and row
                and re.search(r"\b[A-Za-z0-9-]{2,}\s+or\s+[A-Za-z0-9-]{2,}\b", row.group(1), re.I)
                and not re.search(r"\bor\b", case.get("outcome", ""), re.I)):
            triggers.append({"type": "composite_outcome_row", "arm": arm})
    prepost = r"\b(?:pre[- ]?(?:intervention|treatment|operative|test)|baseline|before\s+(?:treatment|intervention|program|training|surgery)|waitlist)\b"
    comparator_cue = re.search(prepost, case.get("comparator", "") or "", re.I)
    context_cue = re.search(prepost, evidence_context, re.I)
    repeated = re.search(r"\b(?:single[- ]arm|pre[- /]?post|repeated[- ]measures)\b", evidence_context, re.I) or (
        re.search(prepost + r"[^\n]*\|", evidence_context, re.I)
        and re.search(r"\b(?:post[- ]?(?:intervention|treatment|operative|test)|after\s+(?:treatment|intervention|program|training|surgery))\b[^\n]*\|", evidence_context, re.I)
    )
    parallel_control = re.search(r"(?:^|\|)\s*(?:parallel\s+)?(?:control|placebo|comparator)(?:\s+(?:group|arm))?\s*(?:\||$)", evidence_context, re.I | re.M)
    if (resolved.get("intervention", {}).get("mean") is not None
            and resolved.get("comparator", {}).get("group_size") is None
            and resolved.get("comparator", {}).get("mean") is None
            and context_cue and (comparator_cue or (repeated and not parallel_control))):
        triggers.append({"type": "prepost_comparator", "arm": "comparator"})
    quotes = " ".join((parsed.get(arm, {}).get("evidence_quote") or "") for arm in ARMS)
    if (case["task"] == CONTINUOUS
            and any(resolved.get(arm, {}).get("standard_deviation") is None for arm in ARMS)
            and re.search(r"\b\d+/\d+\s*\(\s*\d+(?:\.\d+)?%?\s*\)", quotes)):
        triggers.append({"type": "continuous_fraction_column", "arm": "intervention"})
    if case["task"] == CONTINUOUS:
        if (re.search(r"\b(?:change\s+from\s+(?:BL|baseline)|mean\s+change)\b", quotes, re.I)
                and not re.search(r"\b(?:change|difference|delta|from\s+baseline)\b", case.get("outcome", ""), re.I)
                and re.search(r"\bmean\s+score\b", evidence_context, re.I)):
            triggers.append({"type": "change_vs_final_score", "arm": "intervention"})
        context = normalize_table_markup_for_quote(evidence_context)
        quote = normalize_table_markup_for_quote(parsed.get("intervention", {}).get("evidence_quote") or "")
        start = context.find(quote) if quote else -1
        headers = list(re.finditer(r"\[t(\d+)\]", context, re.I))
        preceding = [header for header in headers if header.end() <= start]
        section_headers = list(re.finditer(r"(?m)^[ \t]*\[(t\d+|[^\]\n]*\|[^\]\n]*)\]", context, re.I))
        section = next((h for h in reversed(section_headers) if h.end() <= start), None)
        references = (guards.table_targets(guards.evidence_blocks(evidence_context), case.get("outcome", ""))
                      if monotonic_refinement else re.findall(r"\(Table\s+(\d+)\)", context, re.I))
        cites = list(dict.fromkeys(references))
        if start >= 0 and preceding and section and section.group(1).lower() == "t" + preceding[-1].group(1):
            current = preceding[-1].group(1)
            if current not in cites and any(h.group(1) in cites for h in headers):
                triggers.append({"type": "ambiguous_table_xref", "arm": "intervention", "current_table": current, "cited_tables": cites})
    if (case["task"] == BINARY
            and all(resolved.get(arm, {}).get("events") is None for arm in ARMS)
            and not any(t["type"] == "composite_outcome_row" for t in triggers)):
        context = normalize_table_markup_for_quote(evidence_context)
        for arm in ARMS:
            quote = normalize_table_markup_for_quote(parsed.get(arm, {}).get("evidence_quote") or "")
            start = context.find(quote) if quote else -1
            if start >= 0:
                left = max(0, start - 800, context.rfind("\n\n", 0, start) + 2)
                end = min(len(context), start + 800)
                boundary = re.search(r"\n\s*\[", context[start:end])
                if boundary:
                    end = start + boundary.start()
                passage = context[left:end]
                count = rf"(?:\d+|{_ENGLISH_CARDINAL.pattern})"
                if re.search(rf"\b{count}\s+(?:patients|subjects|participants|in\s+the)\b", passage, re.I):
                    triggers.append({"type": "binary_null_recheck", "arm": arm})
                    break
    return triggers


def build_refinement_schema(trigger):
    kind = trigger["type"]
    nullable = lambda t: {"type": [t, "null"]}
    if kind == "multi_arm_size":
        props = {"constituent_group_sizes": {"type": "array", "items": {"type": "integer"}}, "evidence_quote": nullable("string")}
    elif kind == "denominator_column":
        props = {"group_size":nullable("integer"), "evidence_quote":nullable("string")}
    elif kind == "composite_outcome_row":
        props = {"composite_only": {"type": ["boolean"]}}
    elif kind == "prepost_comparator":
        props = {k: nullable("string") for k in ("arm_label_in_text", "outcome_timepoint_basis", "evidence_quote")}
        props.update(group_size=nullable("integer"), mean=nullable("number"),
                     dispersion_kind={"type": "string", "enum": list(DISPERSION_KINDS)},
                     **{k: nullable("number") for k in ("sd_value", "se_value", "ci_low", "ci_high")})
    elif kind in ("continuous_fraction_column", "change_vs_final_score", "ambiguous_table_xref", "binary_null_recheck", "outcome_scope"):
        task = BINARY if kind == "binary_null_recheck" else CONTINUOUS
        schema = build_grounded_schema(task)
        if task == BINARY:
            for arm in ARMS:
                props = schema["properties"][arm]["properties"]
                props.pop("constituent_group_sizes", None)
                schema["properties"][arm]["required"] = list(props)
        return {"type": "object", "properties": {"refinement": schema}, "required": ["refinement"], "additionalProperties": False}
    else:
        raise ValueError(f"Unknown refinement: {kind}")
    return {"type": "object", "properties": {"refinement": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}}, "required": ["refinement"], "additionalProperties": False}


def build_refinement_messages(case, parsed, evidence_context, trigger):
    arm, kind = trigger["arm"], trigger["type"]
    instruction = {
        "multi_arm_size": "For the combined target arm, extract ONLY constituent_group_sizes, at least two separately reported positive integer group sizes, and a contiguous verbatim evidence_quote supporting them. Return an empty list if unavailable.",
        "composite_outcome_row": "Decide whether the quoted row reports only a broader composite A or B outcome, and single-component data for the requested outcome is absent in the article. Set composite_only true only if both conditions hold.",
        "prepost_comparator": "When no separate control arm row exists in a single-arm pre/post or waitlist study, extract the Preintervention or Baseline row as comparator. If the table is a single-arm repeated-measures table, inherit group_size from the intervention. Copy its arm label, timepoint, contiguous verbatim evidence quote, group size, mean, and reported dispersion. Use null for unavailable values and dispersion_kind none when absent. Do not calculate.",
        "continuous_fraction_column": "For this continuous outcome, do NOT extract the binary n/N (%) column as the mean. Instead extract the continuous mean (SD) / mean% (SD) column and its sample size n (often in an adjacent column before the fraction column) for both intervention and comparator.",
        "change_vs_final_score": "Both a final endpoint `Mean score (SD)` row and a `Mean change from BL` row exist in this table. Because the requested outcome does NOT explicitly ask for 'change from baseline', extract the final endpoint `Mean score (SD)` row for both `intervention` and `comparator`.",
        "ambiguous_table_xref": f"Prose in the article explicitly cites Table {', '.join(trigger.get('cited_tables', []))} for {case['outcome']}, whereas your previous quote came from Table {trigger.get('current_table')}. Re-check Table {', '.join(trigger.get('cited_tables', []))} and extract the primary outcome values for both `intervention` and `comparator` from the cited table if it matches {case['outcome']}.",
        "denominator_column": f"Read analysis n for the target arm in {trigger.get('table')} row {trigger.get('row')}, column {trigger.get('column')}. Copy the exact cell text. Preserve the other fields.",
        "outcome_scope": f"Reassess both arms for the requested endpoint and measurement scale. Previous evidence mismatch: {trigger.get('reason')}. Cite the exact final or original scale values as asked.",
        "binary_null_recheck": f"Re-read the paragraph around the existing quote carefully. If explicit per-arm event counts for {case['outcome']} (such as withdrawals/discontinuations due to adverse events) are stated in the following sentence(s), extract the full verbatim sentence(s) as evidence_quote and the exact events counts for both intervention and comparator.",
    }[kind]
    return [{"role": "system", "content": "You extract grounded clinical trial results."},
            {"role": "user", "content": f"Article:\n{evidence_context}\n\nIntervention: {case['intervention']}\nComparator: {case['comparator']}\nOutcome: {case['outcome']}\nTarget arm: {arm} ({case[arm]})\nExisting quote: {parsed[arm].get('evidence_quote')}\n\n{instruction} Return only schema-valid JSON."}]


_FINAL_BASIS = re.compile(r"\b(?:post[- ]?(?:intervention|treatment|test|surgery)|final|follow[- ]?up)\b", re.I)
_CHANGE_BASIS = re.compile(r"\b(?:change|delta|from\s+(?:baseline|bl))\b|[Δ∆]", re.I)
_CHANGE_REQUEST = re.compile(r"\b(?:increase|decrease|improvement|reduction|difference)\s+(?:in|of|from|between)\b", re.I)
_CHANGE_ROW = re.compile(r"^(?:mean\s+change\b|change\s+from\s+(?:baseline|bl)\b|[Δ∆](?=\s|$))", re.I)


def _refinement_proposal(parsed, trigger, response, evidence_context, *, outcome=None):
    """Build the legacy, field-grounded proposal."""

    from copy import deepcopy
    result = deepcopy(parsed)
    schema = build_refinement_schema(trigger)
    if not valid_grounded_json(response, schema):
        return result
    values, arm, kind = response["refinement"], trigger["arm"], trigger["type"]
    if kind == "multi_arm_size":
        sizes = values["constituent_group_sizes"]
        context = normalize_table_markup_for_quote(evidence_context)
        numbers, word_numbers = _context_numbers(context), _word_numbers(context)
        explicit_sizes = {int(m.group(1).replace(",", "")) for m in re.finditer(r"\bn\s*=\s*([\d,]+)\b", context, re.I)}
        equal_split = len(set(sizes)) == 1 and any(
            sizes[0] * (int(m[1]) if m[1].isdigit() else _NUMBER_WORD_VALUES[m[1].lower()]) in numbers | word_numbers
            for m in _GROUP_SPLIT.finditer(context)
        )
        if (len(sizes) >= 2 and all(_integer_at_least(n, 1) for n in sizes)
                and (all(n in explicit_sizes for n in sizes) or equal_split)
                and all(_is_grounded_group_size(n, numbers, word_numbers, context) for n in sizes)):
            result[arm]["group_size"] = None
            result[arm]["constituent_group_sizes"] = sizes
    elif kind == "denominator_column":
        n = values["group_size"]
        audit = denominator_mismatch(parsed[arm], evidence_context)
        quote = values["evidence_quote"]
        if audit and type(n) is int and n == audit["expected_n"] and isinstance(quote, str):
            prior_stub = normalize_table_markup_for_quote(parsed[arm].get("evidence_quote") or "").split("|", 1)[0].strip().casefold()
            quote_stub = normalize_table_markup_for_quote(quote).split("|", 1)[0].strip().casefold()
            row_grounded = (
                _grounded_quote_rejection(quote, evidence_context) is None
                and Decimal(str(n)) in _context_numbers(quote)
                and (not prior_stub or quote_stub == prior_stub)
            )
            if quote.strip() == str(n) or row_grounded:
                result[arm]["group_size"] = n
    elif kind == "composite_outcome_row" and values["composite_only"] is True:
        for field in ("mean", "sd_value", "se_value", "ci_low", "ci_high", "events", "event_percent", "percent_denominator"):
            if field in result[arm]:
                result[arm][field] = None
        if "dispersion_kind" in result[arm]:
            result[arm]["dispersion_kind"] = "none"
    elif kind == "prepost_comparator":
        quote = values["evidence_quote"]
        if isinstance(quote, str) and " ... " in quote:
            joined = quote.replace(" ... ", " | ")
            if _has_inherited_table_stub(joined, evidence_context):
                values = {**values, "evidence_quote": joined}
                quote = joined
        numbers = _context_numbers(evidence_context) | _word_numbers(evidence_context)
        if (isinstance(quote, str)
                and _grounded_quote_rejection(quote, evidence_context) is None
                and all(v is None or Decimal(str(v)) in numbers for k, v in values.items() if k in ("group_size", "mean", "sd_value", "se_value", "ci_low", "ci_high"))):
            result[arm].update(values)
    elif kind in ("continuous_fraction_column", "change_vs_final_score", "ambiguous_table_xref", "binary_null_recheck", "outcome_scope"):
        protect_final = (kind == "ambiguous_table_xref" and outcome is not None
                         and not (_CHANGE_BASIS.search(outcome) or _CHANGE_REQUEST.search(outcome)))
        for label in ARMS:
            candidate = values[label]
            quote = candidate["evidence_quote"]
            if protect_final:
                previous = parsed[label]
                if _final_to_change(previous, candidate, evidence_context):
                    return result
            rejection = (_grounded_quote_rejection(quote, evidence_context) if kind != "binary_null_recheck"
                         else _verbatim_quote_rejection(quote, evidence_context, max_quote_length=GROUNDED_MAX_QUOTE_LENGTH))
            if rejection is not None:
                return result
            numbers = _context_numbers(quote) | _word_numbers(quote)
            fields = ("mean", "sd_value", "se_value", "ci_low", "ci_high") if kind != "binary_null_recheck" else ("events", "event_percent", "percent_denominator")
            if any(candidate[field] is not None and Decimal(str(candidate[field])) not in numbers
                   for field in fields if field != "event_percent"):
                return result
            percent = candidate.get("event_percent")
            if percent is not None and not _is_grounded_event_percent(percent, numbers):
                return result
            context = normalize_table_markup_for_quote(evidence_context)
            context_numbers, word_numbers = _context_numbers(context), _word_numbers(context)
            sizes = [candidate["group_size"]] + candidate.get("constituent_group_sizes", [])
            if any(size is not None and not _is_grounded_group_size(size, context_numbers, word_numbers, context) for size in sizes):
                return result
        for label in ARMS:
            candidate = values[label].copy()
            if candidate["group_size"] is None and not candidate.get("constituent_group_sizes"):
                candidate.pop("group_size")
                candidate.pop("constituent_group_sizes", None)
            result[label].update(candidate)
    return result


def _final_to_change(previous, candidate, context, *, inspect_quote=False):
    basis = previous.get("outcome_timepoint_basis") or ""
    revised = candidate.get("outcome_timepoint_basis") or ""
    row_label = normalize_table_markup_for_quote(candidate.get("evidence_quote") or "").split("|", 1)[0].strip()
    mean = previous.get("mean")
    candidate_change = _CHANGE_BASIS.search(revised) or _CHANGE_ROW.search(row_label)
    if inspect_quote:
        previous_label = normalize_table_markup_for_quote(previous.get("evidence_quote") or "").split("|", 1)[0].strip()
        basis = f"{basis} {previous_label}"
        quote = candidate.get("evidence_quote") or ""
        candidate_change = candidate_change or _CHANGE_BASIS.search(row_label)
        if not candidate_change and is_finite_number(candidate.get("mean")):
            blocks = guards.matching_blocks(quote, guards.evidence_blocks(context), _grounded_quote_rejection)
            headers = [text for block in blocks for text in guards.column_headers(
                block, candidate["mean"], quote, _grounded_quote_rejection,
            )]
            candidate_change = headers and all(_CHANGE_BASIS.search(header) for header in headers)
    return (is_finite_number(mean) and _FINAL_BASIS.search(basis) and not _CHANGE_BASIS.search(basis)
            and candidate_change and not _printed_value_rejection(mean, previous.get("evidence_quote"), context))


def apply_refinement(parsed, trigger, response, evidence_context, *, outcome=None, case=None,
                     resolved=None, ci_method="cochrane_t", strict_evidence=False,
                     guard_options=GuardOptions(), decisions=None, refinement_warnings=None):
    """Resolve a proposed patch under the same policy used for final scoring."""
    if not (guard_options.monotonic_refinement or guard_options.strict_table_source or trigger["type"] in ("denominator_column", "outcome_scope")):
        return _refinement_proposal(parsed, trigger, response, evidence_context, outcome=outcome)
    if case is None:
        raise ValueError("monotonic refinement requires the case")

    def decide(proposal, reason):
        if decisions is not None:
            decisions.append({"trigger_type": trigger["type"], "admitted": reason == "admitted", "reason": reason})
        return proposal

    if not valid_grounded_json(response, build_refinement_schema(trigger)):
        return decide(parsed, "rejected_invalid_proposal")
    values = response["refinement"]
    if guard_options.separate_table_footnotes:
        from copy import deepcopy
        parsed_evidence, response_evidence = deepcopy(parsed), deepcopy(response)
        evidence_context = separate_numeric_footnotes(evidence_context)
        updates = response_evidence["refinement"]
        for arm in [*parsed_evidence.values(), updates, *(updates[k] for k in ARMS if k in updates)]:
            if isinstance(arm.get("evidence_quote"), str):
                arm["evidence_quote"] = separate_numeric_footnotes(arm["evidence_quote"])
        proposal = _refinement_proposal(parsed_evidence, trigger, response_evidence, evidence_context)
        earlier, candidate_values = parsed_evidence, updates
    else:
        proposal = _refinement_proposal(parsed, trigger, response, evidence_context)
        earlier, candidate_values = parsed, values

    def resolve(payload):
        return resolve_grounded_prediction(case["task"], payload, evidence_context=evidence_context,
                                           ci_method=ci_method, strict_evidence=strict_evidence,
                                           guard_options=guard_options, case=case)

    before = resolved if resolved is not None else resolve(earlier)
    if outcome is not None and not (_CHANGE_BASIS.search(outcome) or _CHANGE_REQUEST.search(outcome)):
        for arm in ARMS:
            candidate = candidate_values.get(arm)
            if trigger["type"] == "prepost_comparator" and arm == trigger["arm"]:
                candidate = candidate_values
            if (candidate is not None and before[arm].get("mean") is not None
                    and _final_to_change(earlier[arm], candidate, evidence_context, inspect_quote=True)):
                return decide(parsed, "rejected_final_to_change_overwrite")

    if trigger["type"] == "ambiguous_table_xref":
        ids = {f"t{key}" for key in trigger["cited_tables"]}
        blocks = guards.evidence_blocks(evidence_context)
        for arm in ARMS:
            quote = candidate_values[arm].get("evidence_quote")
            matches = guards.matching_blocks(quote, blocks, _grounded_quote_rejection)
            if not matches or any(block.label.split("#", 1)[0] not in ids for block in matches):
                if guard_options.strict_table_source:
                    return decide(parsed, "rejected_untargeted_table_source")
                if refinement_warnings is not None:
                    guards.warn(refinement_warnings.setdefault(arm, {}), "untargeted_table_source")
    if trigger["type"] == "outcome_scope":
        for arm in ARMS:
            quote = candidate_values[arm].get("evidence_quote") or ""
            if trigger["reason"] == "final_vs_interim" and not final_evidence(quote, evidence_context):
                return decide(parsed, "rejected_unverified_final_visit")
            if trigger["reason"] == "raw_vs_standardized" and (
                    SCALED.search(quote) or not RAW.search(quote)):
                return decide(parsed, "rejected_unverified_original_scale")
    if proposal == earlier:
        return decide(parsed, "rejected_no_valid_patch")
    after = resolve(proposal)
    for arm in ARMS:
        lost = any(before[arm].get(field) is not None and after[arm].get(field) is None
                   for field in ("mean", "standard_deviation", "events"))
        new_rejections = set(after["audit"][arm]["rejections"]) - set(before["audit"][arm]["rejections"])
        if (guard_options.monotonic_refinement or trigger["type"] in ("denominator_column","outcome_scope")) and (lost or new_rejections):
            return decide(parsed, "rejected_degradation")
    return decide(proposal, "admitted")
