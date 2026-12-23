"""Extract printed arm dispersion and convert eligible summaries to SD."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import math
import re
from typing import Any

ARMS = ("intervention", "comparator")
DISPERSION_KINDS = ("sd", "se", "ci_95", "iqr", "range", "none")
RAW_SD_FIELDS = {"sd": ("sd_value",), "se": ("se_value",), "ci_95": ("ci_low", "ci_high")}
MAX_QUOTE_LENGTH = 240
Z_975 = 1.959963984540054

_NUMBER = (
    r"(?:[+–-][^\S\r\n]*)?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)
_END_NUMBER = r"(?!\w|\.[0-9])"
# Consume compact or space-delimited ranges and plus-minus operators as separators.
# A dash attached only to the number on its right can still be a unary sign.
_NUMBER_SEPARATOR = r"(?:\s*(?:\+/?-|±)\s*|[-–]\s*|\s+[-–](?:\s+|(?=[+–-]))|\s*—\s*)"
_NUMERIC_TOKENS = re.compile(
    rf"(?<![\w.+–-])({_NUMBER}){_END_NUMBER}(?:{_NUMBER_SEPARATOR}({_NUMBER}){_END_NUMBER})?"
)
_P_VALUE = re.compile(
    rf"\bp(?:[- ]?values?)?\b\s*(?:[<>=≤≥:]+\s*)?{_NUMBER}{_END_NUMBER}", re.IGNORECASE,
)
_BETWEEN_GROUP = re.compile(
    r"\b(?:mean differences?|between[- –—](?:groups?|arms?)[- –—](?:mean[- ])?(?:differences?|contrasts?)|"
    r"differences? (?:(?:in|of) (?:the )?(?:means?|changes?)|"
    r"between (?:the )?(?:groups?|arms?|(?:intervention|treatment) and (?:control|comparator|placebo)))|"
    r"(?:intervention|treatment)[ \t]*[-/–—][ \t]*(?:control|comparator|placebo)|"
    r"treatment effects?)\b|\b(?-i:MD|SMD)\b\s*(?=[\[(:=+–\-0-9.])", re.IGNORECASE,
)
_NON_ARM = re.compile(
    r"\bmedians?\b\s*(?=[:=+–\-0-9.]|[\[(]\s*(?:iqr|interquartile|range|min|95\s*%\s*CI|Q1\b)|"
    r"(?:,\s*|and\s+)(?:iqr|interquartile|range|min))|"
    r"\bIQR\b|"
    r"\b(?:relative (?:risks?|effects?)(?: ratios?)?|"
    r"(?:odds|risk|hazard|rate|effect) ratios?|ratios? of means?)\b|"
    r"\b(?-i:OR|RR|HR|IRR)\s*(?=[(:=+\-0-9])", re.IGNORECASE,
)
_ARM_SUMMARY = re.compile(
    r"\b(?:mean(?:\s*\(\s*(?:SD|SE|95\s*%\s*CI)\s*\))?\s*[:=]?\s*(?=[+–\-.0-9])|"
    r"(?:intervention|comparator|control|placebo|arm\s+\w+)\s*:\s*)",
    re.IGNORECASE,
)


@lru_cache(maxsize=128)
def _student_t_975(df: int) -> float:
    # With t = sqrt(df) * tan(theta), the density is proportional to
    # cos(theta)**(df - 1). Normalize the integral over the positive half.
    def integral(theta: float) -> float:
        power = df - 1
        sine, cosine = math.sin(theta), math.cos(theta)
        result = sine if power % 2 else theta
        for k in range(2 + power % 2, power + 1, 2):
            result = (sine * cosine ** (k - 1) + (k - 1) * result) / k
        return result

    low, high = 0.0, math.pi / 2
    target = 0.95 * integral(high)
    for _ in range(56):
        mid = (low + high) / 2
        if integral(mid) < target:
            low = mid
        else:
            high = mid
    return math.sqrt(df) * math.tan((low + high) / 2)


def t_crit_975(
    df: int, *, use_t_for_small_n: bool = True, small_n_threshold: int = 60,
) -> float:
    """Return the two-sided 95% critical value with an exclusive df cutoff."""
    if use_t_for_small_n and 1 <= df < small_n_threshold:
        return _student_t_975(df)
    return Z_975


def is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _sample_size(value: Any, *, legacy_float: bool = False) -> int | None:
    if type(value) is not int and not (
        legacy_float and type(value) is float and value.is_integer()
    ):
        return None
    if value < 2 or not is_finite_number(value):
        return None
    return int(value)


def compute_sd_from_dispersion(
    arm_disp: Mapping[str, Any], *, fallback_group_size: Any = None,
    round_digits: int = 2, use_t_for_small_n: bool = True,
    allowed_kinds: Collection[str] | None = None,
) -> dict[str, Any]:
    """Return the candidate SD and its arithmetic and sample-size provenance."""
    result = {
        "sd": None, "source": "not_convertible", "status": "not_convertible",
        "used_n": None, "n_origin": None, "crit": None,
    }
    kind = arm_disp.get("dispersion_kind")
    if not isinstance(kind, str) or kind not in RAW_SD_FIELDS:
        return result
    if allowed_kinds is not None and kind not in allowed_kinds:
        return {**result, "status": f"disallowed_kind_{kind}"}
    if kind == "sd":
        sd = arm_disp.get("sd_value")
        if is_finite_number(sd) and sd >= 0:
            return {**result, "sd": sd, "source": "printed_sd", "status": "ok"}
        return {**result, "status": "invalid_sd"}
    n_value = arm_disp.get("group_size")
    from_baseline = n_value is None
    n = _sample_size(fallback_group_size if from_baseline else n_value, legacy_float=from_baseline)
    if n is None:
        return {**result, "status": "invalid_or_missing_n"}
    result.update(used_n=n, n_origin="baseline" if from_baseline else "dispersion")

    if kind == "se":
        se = arm_disp.get("se_value")
        if not is_finite_number(se) or se <= 0:
            return {**result, "status": "invalid_se"}
        sd = se * math.sqrt(n)
        source = "computed_se_to_sd"
    else:
        mean, low, high = (arm_disp.get(field) for field in ("mean", "ci_low", "ci_high"))
        if not is_finite_number(low) or not is_finite_number(high) or low >= high:
            return {**result, "status": "invalid_ci"}
        if mean is not None:
            if not is_finite_number(mean):
                return {**result, "status": "invalid_ci"}
            if not low - 1e-6 <= mean <= high + 1e-6:
                return {**result, "status": "rejected_mean_outside_ci"}
        crit = t_crit_975(n - 1, use_t_for_small_n=use_t_for_small_n)
        result["crit"] = crit
        sd = ((high / 2 - low / 2) / crit) * math.sqrt(n)
        source = "computed_ci95_to_sd"

    if not is_finite_number(sd):
        return {**result, "status": "nonfinite_result"}
    return {**result, "sd": round(sd, round_digits), "source": source, "status": "ok"}


def _quote_numbers(quote: str) -> set[Decimal]:
    numbers = set()
    for match in _NUMERIC_TOKENS.finditer(quote):
        for token in filter(None, match.groups()):
            try:
                numbers.add(Decimal(re.sub(r"[,\s]", "", token).replace("–", "-")))
            except InvalidOperation:
                # An out-of-range exponent cannot ground a finite input value.
                continue
    return numbers


def _arm_quote_rejection(arm_disp: Mapping[str, Any]) -> str | None:
    quote = arm_disp.get("evidence_quote")
    if not isinstance(quote, str):
        return "rejected_ungrounded_value"
    quote = normalize_table_markup_for_quote(quote)
    raw = {Decimal(str(arm_disp[field])) for field in RAW_SD_FIELDS[arm_disp["dispersion_kind"]]}
    without_p = _P_VALUE.sub(" ", quote)
    numbers = _quote_numbers(without_p)

    difference = _BETWEEN_GROUP.search(without_p)
    non_arm = _NON_ARM.search(without_p)
    if difference or non_arm:
        # A quote can span a caption and a separate arm summary. Require the
        # arm label or explicit mean and the dispersion in the same clause.
        clean_summary = False
        for clause in re.split(r"[\n;|]", without_p):
            labels = [match.start() for pattern in (_BETWEEN_GROUP, _NON_ARM) if (match := pattern.search(clause))]
            local = clause[:min(labels)] if labels else clause
            if (label := _ARM_SUMMARY.search(local)) and raw <= _quote_numbers(local[label.end():]):
                clean_summary = True
                break
        if not clean_summary:
            return "rejected_between_group_diff" if difference else "rejected_non_arm_metric"
    if raw <= numbers:
        return None
    if without_p != quote and raw <= _quote_numbers(quote):
        return "rejected_non_arm_metric"
    return "rejected_ungrounded_value"


_TABLE_QUOTE_MARKUP = re.compile(r"^r\d+:[ \t]*|\[\d+,\d+\](?:\([^\r\n)]*\))?[ \t]*", re.MULTILINE)
_QUOTE_TOKEN_PREFIX = ".+-–−"
_QUOTE_PUNCTUATION = str.maketrans("\u201c\u201d\u2018\u2019", "\"\"''")
_QUOTED_LABEL = re.compile(r'"[^"\r\n]+"')


_SUPERSCRIPT_LABEL = r"[\u1d43\u1d47\u1d9c\u1d48\u1d49\u1da0\u1d4d\u02b0\u2071\u02b2\u1d4f\u02e1\u1d50\u207f\u1d52\u1d56\u02b3\u02e2\u1d57\u1d58\u1d5b\u02b7\u02e3\u02b8\u1dbb\u02d2\u2020\u2021]"
_UNICODE_FOOTNOTE = re.compile(rf"(?<=\d){_SUPERSCRIPT_LABEL}(?:(?:,|\u02d2)?{_SUPERSCRIPT_LABEL})*")
_ATTACHED_CARET_FOOTNOTE = re.compile(r"(?<=\d)\^(?=[a-z\u2020\u2021](?:[,\s|);]|$))", re.MULTILINE)
_ASCII_FOOTNOTE = re.compile(r"(?<=\d)([abc](?:,[abc])*)(?=$|[\s|);])", re.MULTILINE)
_DISPERSION_FOOTNOTE = re.compile(r"(\u00b1\s*[+-]?\d+(?:\.\d+)?)([abc](?:,[abc])*)(?=$|[\s|);])", re.MULTILINE)


def separate_numeric_footnotes(text: str, *, known_labels=()) -> str:
    """Separate explicit superscripts and conservative attached letter markers."""
    text = _UNICODE_FOOTNOTE.sub(lambda m: " ^" + m[0], text)
    text = _ATTACHED_CARET_FOOTNOTE.sub(" ^", text)
    text = _DISPERSION_FOOTNOTE.sub(r"\1 ^\2", text)
    labels = set(known_labels)
    if labels:
        text = _ASCII_FOOTNOTE.sub(
            lambda m: " ^" + m[0] if set(m[1].split(",")) <= labels else m[0], text,
        )
    return text


def normalize_table_markup_for_quote(text: str) -> str:
    """Remove serializer markers and normalize quotation marks within each row."""
    text = _TABLE_QUOTE_MARKUP.sub("", text.replace("\r\n", "\n")).translate(_QUOTE_PUNCTUATION)
    text = re.sub(r"[ \t]+", " ", text.replace("−", "-"))
    return re.sub(r"^ | (?=\r?$)", "", text, flags=re.MULTILINE)


def _normalize_quote_spacing(text: str) -> str:
    text = re.sub(r"(?<=[(\[])\s+|\s+(?=[)\]])", "", text)
    return re.sub(r"((?:\bto\b|[(\[:;,])\s*)-\s+(?=\d)", r"\1-", text)


def _has_bounded_quote(needle: str, haystack: str, *, raw_markup: bool = False) -> bool:
    spans = [match.span() for match in _TABLE_QUOTE_MARKUP.finditer(haystack)] if raw_markup else ()
    offset = 0
    while (start := haystack.find(needle, offset)) != -1:
        offset = start + 1
        end = start + len(needle)
        if start > 0:
            prev_ch, first_ch = haystack[start - 1], needle[0]
            if (first_ch.isalnum() or first_ch in _QUOTE_TOKEN_PREFIX) and (
                prev_ch.isalnum() or prev_ch in _QUOTE_TOKEN_PREFIX
            ):
                continue
        if end < len(haystack):
            last_ch, next_ch = needle[-1], haystack[end]
            if (last_ch.isalnum() or last_ch == ".") and (
                next_ch.isalnum() or (next_ch == "." and haystack[end + 1:end + 2].isdigit())
            ):
                continue
        # A raw excerpt may include entire serializer markers, but cannot cut through one.
        if any(lo < start < hi or lo < end < hi for lo, hi in spans):
            continue
        return True
    return False


def _validate_max_quote_length(max_quote_length: Any) -> int:
    if type(max_quote_length) is not int or max_quote_length <= 0:
        raise ValueError("max_quote_length must be a positive integer")
    return max_quote_length


def _verbatim_quote_rejection(
    quote: object, context: str, *, max_quote_length: int = MAX_QUOTE_LENGTH,
) -> str | None:
    _validate_max_quote_length(max_quote_length)
    if quote is None:
        return "missing_evidence_quote"
    if not isinstance(quote, str):
        return "invalid_evidence_quote"
    if not quote.strip():
        return "empty_evidence_quote"
    if len(quote) > max_quote_length:
        return "oversize_evidence_quote"
    normalized_quote = normalize_table_markup_for_quote(quote)
    if not normalized_quote.strip():
        return "non_verbatim_evidence_quote"
    normalized_context = normalize_table_markup_for_quote(context)
    fold_quoted_labels = "\u201c" in quote or "\u201c" in context
    for allow_xml_spacing in (False, True):
        if allow_xml_spacing:
            normalized_quote = _normalize_quote_spacing(normalized_quote)
            normalized_context = _normalize_quote_spacing(normalized_context)
        if _has_bounded_quote(normalized_quote, normalized_context):
            return None
        if not allow_xml_spacing and _has_bounded_quote(
            quote.translate(_QUOTE_PUNCTUATION), context.translate(_QUOTE_PUNCTUATION), raw_markup=True,
        ):
            return None
        if fold_quoted_labels and _QUOTED_LABEL.search(normalized_quote) and _has_bounded_quote(
            _QUOTED_LABEL.sub(lambda match: match[0].casefold(), normalized_quote),
            _QUOTED_LABEL.sub(lambda match: match[0].casefold(), normalized_context),
        ):
            return None
    return "non_verbatim_evidence_quote"


def convert_arm_sd(
    baseline: Mapping[str, Any], dispersion: Mapping[str, Any], *,
    use_t_for_small_n: bool = True, allowed_kinds: Collection[str] | None = None,
    require_mean_match: bool = False, mean_match_tol: float = 0.05,
    reject_between_group_and_ungrounded: bool = False, evidence_context: str | None = None,
    max_quote_length: int = MAX_QUOTE_LENGTH,
) -> dict[str, Any]:
    """Convert an arm, with optional quote and baseline agreement checks.

    When both means are finite, agreement requires an absolute difference
    no greater than min(mean_match_tol, |baseline mean| * 0.01 + 0.0001).
    """
    _validate_max_quote_length(max_quote_length)
    conversion = compute_sd_from_dispersion(
        dispersion, fallback_group_size=baseline.get("group_size"),
        use_t_for_small_n=use_t_for_small_n, allowed_kinds=allowed_kinds,
    )
    if conversion["sd"] is None:
        return conversion
    rejection = None
    if evidence_context is not None:
        rejection = _verbatim_quote_rejection(
            dispersion.get("evidence_quote"), evidence_context, max_quote_length=max_quote_length,
        )
    if rejection is None and require_mean_match:
        baseline_mean, extracted_mean = baseline.get("mean"), dispersion.get("mean")
        if is_finite_number(baseline_mean) and is_finite_number(extracted_mean):
            baseline_value = Decimal(str(baseline_mean))
            tolerance = min(
                Decimal(str(mean_match_tol)), abs(baseline_value) * Decimal("0.01") + Decimal("0.0001"),
            )
            if abs(Decimal(str(extracted_mean)) - baseline_value) > tolerance:
                rejection = "rejected_mean_mismatch"
    if rejection is None and reject_between_group_and_ungrounded:
        rejection = _arm_quote_rejection(dispersion)
    if rejection is not None:
        return {**conversion, "sd": None, "source": "not_convertible", "status": rejection}
    return conversion


def build_dispersion_schema() -> dict[str, Any]:
    arms = {}
    for arm in ARMS:
        properties = {
            "mean": {"type": ["number", "null"]},
            "group_size": {"type": ["integer", "null"]},
            "dispersion_kind": {"type": "string", "enum": list(DISPERSION_KINDS)},
            **{field: {"type": ["number", "null"]} for field in ("sd_value", "se_value", "ci_low", "ci_high")},
            "evidence_quote": {"type": ["string", "null"]},
        }
        arms[arm] = {
            "type": "object", "properties": properties,
            "required": [field for field in properties if field != "evidence_quote"],
            "additionalProperties": False,
        }
    return {"type": "object", "properties": arms, "required": list(ARMS), "additionalProperties": False}


def build_dispersion_messages(
    case: Mapping[str, Any], context_text: str, *, baseline_means: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    baseline_hints = ", ".join(
        f"{arm}: {baseline_means[arm]}"
        for arm in ARMS if baseline_means is not None and is_finite_number(baseline_means.get(arm))
    )
    baseline_instruction = (
        f"Baseline means ({baseline_hints}). Use each available mean to find the exact same arm row, "
        "outcome, and timepoint. If that summary cannot be located, use none for its dispersion. "
        "Apply the following timepoint rule to arms without a baseline mean.\n"
        if baseline_hints else ""
    )
    user_prompt = (
        f"Article:\n{context_text}\n\n"
        "Based on the given trial article, extract the printed arm-level mean, group size, "
        "and dispersion in JSON format for the following Intervention, Comparator, and Outcome:\n"
        f"Intervention: {case['intervention']}\n"
        f"Comparator: {case['comparator']}\n"
        f"Outcome: {case['outcome']}\n\n"
        f"{baseline_instruction}"
        "If there are numerical data for pre and post-intervention, choose the post-intervention data. "
        "If there are multiple timeframes for the outcome, choose the one closest to the outcome timepoint of interest or the very last one.\n"
        "Use raw printed values only. Do not calculate, convert, or impute values. "
        "Use the same arm, outcome, units, analysis population, and timepoint for the mean, dispersion, and group size. "
        "Use an n only if it applies to that outcome summary, rather than a study total or a different population or timepoint.\n"
        "Check column and row headers and table footnotes for the statistic, such as Mean (SE), "
        "Mean +/- SD, or Mean (95% CI). Use sd, se, ci_95, iqr, range, or none for dispersion_kind. "
        "For sd use sd_value, for se use se_value, and for ci_95 use ci_low and ci_high. "
        "Use ci_95 only for an explicitly 95% confidence interval for the same raw arm mean. "
        "Never extract a between-group difference or a median (IQR) as an arm SE or CI. "
        "Exclude treatment contrasts, transformed or model-based summaries, intervals with unknown confidence levels, "
        "and ambiguous dispersion. Set dispersion_kind to none when no eligible dispersion is identified.\n"
        "Set unavailable and unused fields to null. For each sd, se, or ci_95, copy a contiguous "
        f"verbatim excerpt of at most {MAX_QUOTE_LENGTH} characters supporting that arm's dispersion "
        "into evidence_quote. Use null when no such excerpt is available. "
        "Include both arms and all required fields. Return valid JSON only matching the requested schema."
    )
    return [
        {"role": "system", "content": "You are a helpful assistant for conducting meta-analyses of randomized controlled trials."},
        {"role": "user", "content": user_prompt},
    ]


def merge_baseline_and_dispersion_pred(
    base_pred: Mapping[str, Any], disp_pred: Mapping[str, Any], *,
    overwrite_non_null_sd: bool = False, use_t_for_small_n: bool = True,
    fill_missing_group_size: bool = False,
    allowed_kinds: Collection[str] | None = None, require_mean_match: bool = False,
    mean_match_tol: float = 0.05, reject_between_group_and_ungrounded: bool = False,
) -> dict[str, Any]:
    """Copy the baseline and try conversion for missing or invalid SD values.

    Finite int and float SDs are preserved by default. Booleans are eligible for conversion.
    """
    merged = deepcopy(dict(base_pred))
    for arm in ARMS:
        dispersion = disp_pred.get(arm)
        arm_baseline = merged.get(arm)
        if not isinstance(dispersion, Mapping) or (arm_baseline is not None and not isinstance(arm_baseline, Mapping)):
            continue
        updated = dict(arm_baseline or {})
        baseline_n = updated.get("group_size")
        if overwrite_non_null_sd or not is_finite_number(updated.get("standard_deviation")):
            conversion = convert_arm_sd(
                updated, dispersion, use_t_for_small_n=use_t_for_small_n, allowed_kinds=allowed_kinds,
                require_mean_match=require_mean_match, mean_match_tol=mean_match_tol,
                reject_between_group_and_ungrounded=reject_between_group_and_ungrounded,
            )
            if conversion["sd"] is not None:
                updated["standard_deviation"] = conversion["sd"]
        if fill_missing_group_size and baseline_n is None:
            n = _sample_size(dispersion.get("group_size"))
            if n is not None:
                updated["group_size"] = n
        if updated:
            merged[arm] = updated
    return merged
