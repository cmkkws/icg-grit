"""ICG Benchmark v7 (Scorer v2) — v7-aligned orthogonal attribution & reliability scorer.

Audited and hardened against all P0/P1 findings:
- Dual value-status scoring: Strict 4-Way vs Abstention-Merged (`not_reported`/`indeterminate`/`not_applicable`)
- Dual measurement-unit scoring: Case-sensitive Strict Canonical SI/UCUM vs dimension/bound-aware Scale-Tolerant
- Orthogonal Value=1 (arm-agnostic) vs Global-Swap vs Partial-Arm-Mix vs Attribution -> exact CAER (+ reported-only sensitivity)
- Design-level `shared_participant` proxy reported separately + `Full Attribution EM`
- Per-block verbatim quote grounding (signed numeric boundaries, coordinate-stripped, validated ref_ids) + Source Modality Hit + stable `UnsupportedCorrectRate` (2x2)
- Invalid predictions retain ALL expected Gold slots and v1 cohort denominators (never earn abstention credit)
- Exact Coverage–Risk & integer Abstention P/R/F1
- Direct read-only invocation of frozen `scorer_v1.score_prediction` on `v1_compatible` questions (100% parity, zero edits to frozen code)
- Common Value-Correct intersection paired delta + Trial/Paper cluster bootstrap 95% CI
"""

from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
import random
import re
import sys
from typing import Any, Mapping, Sequence

_LINKER_DIR = Path(__file__).resolve().parent
_FROZEN_RAG_DIR = _LINKER_DIR.parent / "attribution-eval-v1"
for _p in (str(_LINKER_DIR), str(_FROZEN_RAG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from grounded_extractor import normalize_table_markup_for_quote  # noqa: E402
from icg_v7_schema import ABSTENTION_STATUSES, validate_icg_v2_prediction  # noqa: E402
from scorer_v1 import GoldQuestionSpec as FrozenGoldQuestionSpec  # noqa: E402
from scorer_v1 import score_prediction as frozen_score_v1  # noqa: E402

# 1) Case-SENSITIVE SI / physical symbol map (preserves MPa vs mPa, D vs d, s vs S)
STRICT_UNIT_EXACT_CASE: dict[str, str] = {
    "%": "%",
    "mm": "mm",
    "cm": "cm",
    "um": "μm",
    "µm": "μm",
    "μm": "μm",
    "mm2": "mm²",
    "mm^2": "mm²",
    "mm²": "mm²",
    "um3/um2": "μm³/μm²",
    "µm3/µm2": "μm³/μm²",
    "μm3/μm2": "μm³/μm²",
    "µm³/µm²": "μm³/μm²",
    "μm³/μm²": "μm³/μm²",
    "um^3/um^2": "μm³/μm²",
    "μm^3/μm^2": "μm³/μm²",
    "mmHg": "mmHg",
    "logMAR": "logMAR",
    "D": "D",
    "d": "days",
    "ISQ": "ISQ",
    "°": "°",
    "s": "s",
    "min": "min",
    "MPa": "MPa",
    "mPa": "mPa",
    "pH": "pH",
    "pg/mL": "pg/mL",
    "ng/mL": "ng/mL",
    "GSV": "GSV",
    "log(s)": "log(s)",
    "mm/5 min": "mm/5 min",
    "mm/5min": "mm/5 min",
    "mm/week": "mm/week",
    "mm/wk": "mm/week",
    "mm/year": "mm/year",
    "mm/yr": "mm/year",
    "mm/mo": "mm/month",
    "mm/month": "mm/month",
    "mm2/365.25 days": "mm²/365.25 days",
    "mm²/365.25 days": "mm²/365.25 days",
    "mm^2/365.25 days": "mm²/365.25 days",
}

# 2) Case-INSENSITIVE spelled-out word & unambiguous phrase aliases
STRICT_UNIT_WORD_ALIASES: dict[str, str] = {
    "percent": "%",
    "percentage": "%",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "micron": "μm",
    "microns": "μm",
    "micrometer": "μm",
    "micrometers": "μm",
    "micrometre": "μm",
    "micrometres": "μm",
    "sq mm": "mm²",
    "mm hg": "mmHg",
    "mmhg": "mmHg",
    "logmar": "logMAR",
    "diopter": "D",
    "diopters": "D",
    "dioptre": "D",
    "dioptres": "D",
    "isq": "ISQ",
    "deg": "°",
    "degree": "°",
    "degrees": "°",
    "sec": "s",
    "secs": "s",
    "second": "s",
    "seconds": "s",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "day": "days",
    "days": "days",
    "ph": "pH",
    "pg/ml": "pg/mL",
    "ng/ml": "ng/mL",
    "gsv": "GSV",
    "mm/5 minutes": "mm/5 min",
    "mm per month": "mm/month",
    "mm per year": "mm/year",
    "mm per week": "mm/week",
}

# Named dimensionless clinical scale families
NAMED_SCALE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:wong[- ]?baker|baker[- ]?wong)\b", re.I), "WONG_BAKER"),
    (re.compile(r"\bface\s*scale\b", re.I), "FACE"),
    (re.compile(r"\bvas\b|\bvisual\s+analog", re.I), "VAS"),
    (re.compile(r"\bnrs[p]?\b|\bnumeric(?:al)?\s+rating\s+scale\b", re.I), "NRS"),
    (re.compile(r"\bfdi\b", re.I), "FDI"),
    (re.compile(r"\bpar\b", re.I), "PAR"),
    (re.compile(r"\bcariogram\b", re.I), "CARIOGRAM"),
    (re.compile(r"\bfantes\b", re.I), "FANTES"),
)

_EXPLICIT_PHYSICAL_DIM_RE = re.compile(
    r"(?:(?<![A-Za-z])(mmHg|logMAR|pg/mL|ng/mL|mm²|mm2|μm|um|MPa|mPa|cm|mm|min|days?|sec|s)(?![A-Za-z])|%)"
)
_INLINE_RANGE_RE = re.compile(r"(?<!\d)(\d+)\s*[-–]\s*(\d+)(?!\d)")
_INLINE_OUT_OF_RE = re.compile(r"\bout\s+of\s+(\d+)\b", re.I)
_GENERIC_SCORE_ONLY_RE = re.compile(
    r"^(?:(?:scores?|points?|scales?)\s*)?(?:\(?\s*(?:\d+\s*[-–]\s*\d+|out\s+of\s+\d+)\s*\)?\s*)?(?:scores?|points?|scales?)?$",
    re.I,
)

PRIMARY_STATS = frozenset({"mean", "median", "events", "proportion_percent"})
DISPERSION_STATS = frozenset({"standard_deviation", "standard_error", "iqr_lower", "iqr_upper"})
DENOM_STATS = frozenset({"analysis_denominator", "allocation_denominator"})
EXACT_INTEGER_STATS = frozenset({"analysis_denominator", "allocation_denominator", "events"})

# Coordinate / markup stripping regexes for grounding (prevent [p12] or [12,0] from matching value 12)
_STRUCT_ID_STRIP_RE = re.compile(
    r"\[(?:p\d+|t\d+(?:\s*\|[^\]]*)?|n\d+|f\d+(?:\s*\|[^\]]*)?|\d+,\d+)\]"
    r"|\((?:cs|rs)=\d+(?:,(?:cs|rs)=\d+)?\)"
    r"|^\s*r\d+:\s*",
    re.M,
)
_SIGNED_NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9._+−-])([+−-]?\d[\d,]*(?:\.\d+)?)(?![A-Za-z0-9_])(?!\.\d)")
_PURE_NUM_RE = re.compile(r"^\s*[+−-]?\d[\d,]*(?:\.\d+)?\s*$")


def normalize_decimal(value: Any) -> Decimal | None:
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


def rounding_tolerance_for(raw_str: str | None) -> Decimal:
    """Compute half-ULP rounding tolerance preserving scientific-notation significant precision."""
    if not raw_str:
        return Decimal("0.5000001")
    s = raw_str.strip().replace("−", "-").replace(",", "")
    try:
        dec = Decimal(s)
    except InvalidOperation:
        return Decimal("0.5000001")
    if not dec.is_finite():
        return Decimal("0")
    exp = dec.as_tuple().exponent
    if not isinstance(exp, int):
        return Decimal("0")
    return (Decimal(10) ** exp) * Decimal("0.5000001")


def normalize_unit_strict(unit: str | None) -> str | None:
    if unit is None:
        return None
    compact = (
        re.sub(r"\s+", " ", unit.strip())
        .replace("µ", "μ")
        .replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
    )
    if not compact:
        return None
    if compact in STRICT_UNIT_EXACT_CASE:
        return STRICT_UNIT_EXACT_CASE[compact]
    low = compact.casefold()
    if low in STRICT_UNIT_WORD_ALIASES:
        return STRICT_UNIT_WORD_ALIASES[low]
    return compact


def _extract_scale_descriptor(strict: str) -> tuple[str | None, str | None, str | None]:
    """Return (scale_family, explicit_physical_dim, explicit_bounds) if unit is a clinical scale/score."""
    dim_m = _EXPLICIT_PHYSICAL_DIM_RE.search(strict)
    phys_dim = normalize_unit_strict(dim_m.group(0)) if dim_m else None

    bounds: str | None = None
    rm = _INLINE_RANGE_RE.search(strict)
    if rm:
        bounds = f"RANGE:{rm.group(1)}_{rm.group(2)}"
    else:
        om = _INLINE_OUT_OF_RE.search(strict)
        if om:
            bounds = f"MAX:{om.group(1)}"

    for pat, fam in NAMED_SCALE_PATTERNS:
        if pat.search(strict):
            return fam, phys_dim, bounds

    if phys_dim is None and _GENERIC_SCORE_ONLY_RE.match(strict) and re.search(r"score|point|scale", strict, re.I):
        return "GENERIC_SCORE", None, bounds

    return None, phys_dim, bounds


def normalize_unit_scale_tolerant(unit: str | None) -> str | None:
    """Dimension- and bound-aware scale canonicalization (never collapses physical dimensions or distinct bounds)."""
    strict = normalize_unit_strict(unit)
    if strict is None:
        return None
    fam, phys_dim, bounds = _extract_scale_descriptor(strict)
    if fam is None:
        return strict
    parts = [f"SCALE:{fam}"]
    if phys_dim:
        parts.append(f"DIM:{phys_dim}")
    if bounds:
        parts.append(bounds)
    return "|".join(parts)


def is_abstention(status: str) -> bool:
    return status in ABSTENTION_STATUSES


def slot_values_match(
    pred_status: str,
    pred_value: Any,
    gold_status: str,
    gold_value: Any,
    *,
    merge_abstention: bool = False,
    rounding_tolerant: bool = False,
    gold_value_str: str | None = None,
    statistic: str | None = None,
) -> bool:
    if pred_status == "invalid_structure":
        return False
    if merge_abstention:
        if is_abstention(gold_status):
            return is_abstention(pred_status) and pred_value is None
        if pred_status != "reported":
            return False
    else:
        if pred_status != gold_status:
            return False
        if gold_status != "reported":
            return pred_value is None

    p_dec = normalize_decimal(pred_value)
    g_dec = normalize_decimal(gold_value)
    if p_dec is None or g_dec is None:
        return False
    if p_dec == g_dec:
        return True
    if rounding_tolerant and statistic not in EXACT_INTEGER_STATS:
        tol = rounding_tolerance_for(gold_value_str)
        return abs(p_dec - g_dec) <= tol
    return False


def units_match(
    pred_slot: Mapping[str, Any],
    gold_slot: Mapping[str, Any],
    *,
    scale_tolerant: bool = False,
    merge_abstention: bool = False,
) -> bool:
    p_st, p_val = pred_slot["status"], pred_slot.get("value")
    g_st, g_val = gold_slot["status"], gold_slot.get("value")
    if p_st == "invalid_structure":
        return False
    if merge_abstention:
        if is_abstention(g_st):
            return is_abstention(p_st) and p_val is None
        if p_st != "reported":
            return False
    else:
        # For measurement_unit, treat not_reported and not_applicable as equivalent (both mean no unit, value=None)
        if p_st in ("not_reported", "not_applicable") and g_st in ("not_reported", "not_applicable"):
            return p_val is None
        if p_st != g_st:
            return False
        if g_st != "reported":
            return p_val is None

    if not scale_tolerant:
        return normalize_unit_strict(p_val) == normalize_unit_strict(g_val)

    p_strict = normalize_unit_strict(p_val)
    g_strict = normalize_unit_strict(g_val)
    if p_strict is None or g_strict is None:
        return False
    if p_strict == g_strict:
        return True

    p_fam, p_dim, p_bnd = _extract_scale_descriptor(p_strict)
    g_fam, g_dim, g_bnd = _extract_scale_descriptor(g_strict)
    if p_fam is None or g_fam is None:
        return False
    # Physical dimensions MUST match (e.g. VAS mm != VAS score)
    if p_dim != g_dim:
        return False
    # Conflicting explicit bounds MUST fail (e.g. VAS 0-10 != VAS 0-100; 0-45 != out of 40)
    if p_bnd is not None and g_bnd is not None and p_bnd != g_bnd:
        return False
    # Same named scale family (e.g. VAS vs VAS score vs VAS 0-10; Fantes scale vs Fantes scale score)
    if p_fam == g_fam:
        return True
    # Dimensionless GENERIC_SCORE (score/points/scale) <-> dimensionless named scale (VAS/PAR/FDI/FANTES/NRS...)
    # (Never bridges two different named scales like VAS vs PAR, and never bridges physical dimensions!)
    if p_dim is None and g_dim is None and "GENERIC_SCORE" in (p_fam, g_fam):
        return True
    return False


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _strip_structural_markup(text: str) -> str:
    """Remove coordinate / block ID metadata so [p12] or [12,0] never counts as value 12."""
    cleaned = _STRUCT_ID_STRIP_RE.sub(" ", text or "")
    cleaned = normalize_table_markup_for_quote(cleaned)
    return _norm_ws(cleaned)


def _signed_numbers_in_text(text: str) -> list[Decimal]:
    cleaned = _strip_structural_markup(text)
    nums: list[Decimal] = []
    for m in _SIGNED_NUM_TOKEN_RE.finditer(cleaned):
        d = normalize_decimal(m.group(1))
        if d is not None:
            nums.append(d)
    return nums


def _number_appears_in_text(text: str, value: Any) -> bool:
    dec = normalize_decimal(value)
    if dec is None or not text:
        return False
    return any(n == dec for n in _signed_numbers_in_text(text))


def _boundary_aware_substring_in_block(quote_norm: str, block_norm: str) -> bool:
    """Check case-insensitive substring match respecting alphanumeric & sign boundaries."""
    if not quote_norm or not block_norm:
        return False
    q_low = quote_norm.casefold()
    b_low = block_norm.casefold()
    start = 0
    while True:
        idx = b_low.find(q_low, start)
        if idx < 0:
            return False
        end = idx + len(q_low)
        left_ok = True
        right_ok = True
        if idx > 0 and (q_low[0].isalnum() or q_low[0] in ".+-−"):
            prev = b_low[idx - 1]
            # Prevent "12.0" matching "-12.0" or "112.0" or "mean" matching "amean"
            if prev.isalnum() or prev in "._" or (q_low[0].isdigit() and prev in "+-−"):
                left_ok = False
        if end < len(b_low) and q_low[-1].isalnum():
            nxt = b_low[end]
            if nxt.isalnum() or nxt == "_":
                right_ok = False
            elif q_low[-1].isdigit() and nxt == "." and end + 1 < len(b_low) and b_low[end + 1].isdigit():
                right_ok = False
        if left_ok and right_ok:
            return True
        start = idx + 1


def _parse_fallback_blocks(context_text: str) -> list[dict[str, Any]]:
    """Fallback block splitter when structured delivered_blocks are not passed directly."""
    blocks: list[dict[str, Any]] = []
    cur_mod: str | None = None
    cur_ids: list[str] = []
    cur_lines: list[str] = []

    def flush() -> None:
        nonlocal cur_mod, cur_ids, cur_lines
        if cur_lines:
            blocks.append({
                "modality": cur_mod or "text",
                "short_ids": list(dict.fromkeys(cur_ids)),
                "text": "\n".join(cur_lines),
            })
        cur_mod = None
        cur_ids = []
        cur_lines = []

    for line in (context_text or "").splitlines():
        s = line.strip()
        if not s:
            flush()
            continue
        m_tid = re.match(r"^\[(t\d+|n\d+)\b", s)
        m_fid = re.match(r"^\[(f\d+)\b", s)
        m_pid = re.match(r"^\[(p\d+)\b", s)

        if m_tid or re.match(r"^###\s*(?:Table\b|t\d+\b)", s, re.I) or re.match(r"^\|.*\|$", s) or re.match(r"^r\d+:", s):
            if cur_mod not in (None, "table"):
                flush()
            cur_mod = "table"
            if m_tid:
                cur_ids.append(m_tid.group(1))
        elif m_fid or re.match(r"^\[Figure\b", s, re.I) or re.match(r"^(?:Figure|Fig\.)\s*\d*\b", s, re.I):
            if cur_mod not in (None, "figure"):
                flush()
            cur_mod = "figure"
            if m_fid:
                cur_ids.append(m_fid.group(1))
        elif m_pid or re.match(r"^\[(?:Title|Abstract|Methods|Results|Discussion|Introduction)", s, re.I) or s.startswith("# "):
            if cur_mod not in (None, "text"):
                flush()
            cur_mod = "text"
            if m_pid:
                cur_ids.append(m_pid.group(1))
        elif cur_mod is None:
            cur_mod = "text"

        # Capture inline [pN]/[nN]/[tN]/[fN] IDs inside a block
        for inline_id in re.findall(r"\[(p\d+|t\d+|n\d+|f\d+)\b", s):
            cur_ids.append(inline_id)
        cur_lines.append(line)
    flush()
    return blocks


def _ref_base_id(ref_id: str) -> str:
    return ref_id.split(":", 1)[0]


def evaluate_quote_grounding(
    evidence_quote: str | None,
    evidence_ref_ids: Sequence[str],
    pred_value: Any,
    gold_source_flags: Mapping[str, int | None],
    context_text: str | None,
    delivered_blocks: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Per-block verbatim grounding, signed numeric verification, and validated modality hit."""
    gold_mods = {m for m in ("text", "table", "figure") if gold_source_flags.get(m) == 1}
    context_available = context_text is not None or delivered_blocks is not None
    if not context_available:
        return {
            "context_available": False,
            "quote_grounded": None,
            "quote_in_context": None,
            "value_in_quote": _number_appears_in_text(evidence_quote or "", pred_value) if evidence_quote else False,
            "valid_ref_ids": [],
            "invalid_ref_ids": [],
            "cited_modalities": [],
            "gold_modalities": sorted(gold_mods),
            "modality_hit": None,
            "ambiguous_quote_modality": False,
        }

    blocks = list(delivered_blocks) if delivered_blocks is not None else _parse_fallback_blocks(context_text or "")
    # Map short_id -> modality from ACTUALLY delivered blocks
    id_to_mod: dict[str, str] = {}
    for blk in blocks:
        mod = str(blk.get("modality") or "text")
        for sid in blk.get("short_ids") or ():
            id_to_mod[str(sid)] = mod

    valid_refs: list[str] = []
    invalid_refs: list[str] = []
    valid_ref_mods: set[str] = set()
    for rid in evidence_ref_ids or ():
        base = _ref_base_id(rid)
        if base in id_to_mod:
            valid_refs.append(rid)
            valid_ref_mods.add(id_to_mod[base])
        else:
            invalid_refs.append(rid)

    q_raw = (evidence_quote or "").strip()
    q_clean = _strip_structural_markup(q_raw)
    val_in_q = _number_appears_in_text(q_raw, pred_value) if q_raw else False
    pred_dec = normalize_decimal(pred_value)

    matched_block_indices: list[int] = []
    matched_block_mods: set[str] = set()
    if q_clean:
        is_pure_num = bool(_PURE_NUM_RE.match(q_clean))
        for idx, blk in enumerate(blocks):
            b_clean = _strip_structural_markup(str(blk.get("text") or ""))
            if not b_clean:
                continue
            if is_pure_num:
                q_dec = normalize_decimal(q_clean)
                hit = q_dec is not None and any(n == q_dec for n in _signed_numbers_in_text(b_clean))
            else:
                hit = _boundary_aware_substring_in_block(q_clean, b_clean)
            if hit:
                matched_block_indices.append(idx)
                matched_block_mods.add(str(blk.get("modality") or "text"))

    quote_in_ctx = bool(matched_block_indices)
    quote_grounded = bool(quote_in_ctx and val_in_q and pred_dec is not None)

    # Determine cited/matched modalities strictly from validated delivered blocks
    if valid_ref_mods and matched_block_mods:
        effective_mods = (valid_ref_mods & matched_block_mods) or valid_ref_mods
    elif valid_ref_mods:
        effective_mods = valid_ref_mods
    else:
        effective_mods = matched_block_mods

    ambiguous_mod = bool(not valid_ref_mods and len(matched_block_mods) > 1)
    modality_hit = (bool(effective_mods & gold_mods) if gold_mods else None)

    return {
        "context_available": True,
        "quote_grounded": quote_grounded,
        "quote_in_context": quote_in_ctx,
        "value_in_quote": val_in_q,
        "valid_ref_ids": valid_refs,
        "invalid_ref_ids": invalid_refs,
        "cited_modalities": sorted(effective_mods),
        "gold_modalities": sorted(gold_mods),
        "modality_hit": modality_hit,
        "ambiguous_quote_modality": ambiguous_mod,
    }


def _records_by_stat(arm_obj: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(rec["statistic"]): rec for rec in arm_obj.get("value_records", [])}


def _arm_values_equal(
    pred_arm: Mapping[str, Any],
    gold_arm: Mapping[str, Any],
    required_statistics: Sequence[str],
    *,
    merge_abstention: bool = False,
) -> bool:
    p_recs = _records_by_stat(pred_arm)
    g_recs = _records_by_stat(gold_arm)
    return all(
        st in p_recs
        and slot_values_match(
            p_recs[st]["value_status"],
            p_recs[st]["value"],
            g_recs[st]["value_status"],
            g_recs[st]["value"],
            merge_abstention=merge_abstention,
            statistic=st,
        )
        for st in required_statistics
    )


def _score_via_frozen_v1(prediction: Any, record: Mapping[str, Any]) -> dict[str, Any]:
    """Project a v2 prediction/record onto frozen `scorer_v1.score_prediction` without modifying frozen code."""
    v1_gold_arms: dict[str, Any] = {}
    for ak in ("arm_1", "arm_2"):
        ga = record["gold_arms"][ak]
        v1_gold_arms[ak] = {
            "arm_name": ga["arm_name"],
            "aggregation_unit": dict(ga["aggregation_unit"]),
            "measurement_unit": dict(ga["measurement_unit"]),
            "value_records": [
                {
                    "statistic": vr["statistic"],
                    "value_status": vr["value_status"],
                    "value": vr["value"],
                }
                for vr in ga["value_records"]
            ],
        }
    spec = FrozenGoldQuestionSpec(
        question_id=record["question_id"],
        pmid=record["pmid"],
        arm_1_name=record["arm_1_name"],
        arm_2_name=record["arm_2_name"],
        required_statistics=tuple(record["required_statistics"]),
        gold_arms=v1_gold_arms,
    )

    if not isinstance(prediction, Mapping):
        v1_pred: Any = prediction
    else:
        v1_pred = {}
        for ak in ("arm_1", "arm_2"):
            pa = prediction.get(ak)
            if not isinstance(pa, Mapping):
                v1_pred[ak] = pa
                continue
            p_recs = pa.get("value_records")
            proj_recs = []
            if isinstance(p_recs, list):
                for r in p_recs:
                    if not isinstance(r, Mapping):
                        proj_recs.append(r)
                        continue
                    q_txt = r.get("evidence_quote")
                    ev_items = [{"quote": q_txt, "locator": "context"}] if isinstance(q_txt, str) and q_txt.strip() else []
                    proj_recs.append({
                        "statistic": r.get("statistic"),
                        "value_status": r.get("value_status"),
                        "value": r.get("value"),
                        "evidence": ev_items,
                    })
            else:
                proj_recs = p_recs
            v1_pred[ak] = {
                "arm_name": pa.get("arm_name"),
                "aggregation_unit": pa.get("aggregation_unit"),
                "measurement_unit": pa.get("measurement_unit"),
                "value_records": proj_recs,
            }

    res = frozen_score_v1(v1_pred, spec, input_format="L0")
    return {
        "valid_structure": bool(res["valid_structure"]),
        "strict_em": int(res["strict_em"]),
        "numeric_accuracy": float(res["numeric_accuracy"]),
        "attribution_swap": bool(res["attribution_swap"]),
        "value_match_attribution_mismatch": bool(res["value_match_attribution_mismatch"]),
        "error_tags": list(res.get("error_tags") or []),
    }


def score_icg_v7_question(
    prediction: Any,
    record: Mapping[str, Any],
    *,
    context_text: str | None = None,
    delivered_blocks: Sequence[Mapping[str, Any]] | None = None,
    input_format: str = "coord_row",
) -> dict[str, Any]:
    """Score one ICG v7 question with full orthogonal attribution, CAER, Coverage–Risk, and frozen v1 parity."""
    qid = record["question_id"]
    req_stats = list(record["required_statistics"])
    gold_arms = record["gold_arms"]
    valid_structure, structure_errors = validate_icg_v2_prediction(
        prediction, record, input_format=input_format
    )
    has_any_gold_reported = any(
        vr["value_status"] == "reported"
        for ak in ("arm_1", "arm_2")
        for vr in gold_arms[ak]["value_records"]
    )
    v1_proj = _score_via_frozen_v1(prediction if valid_structure else None, record) if record["v1_compatible"] else None

    if not valid_structure:
        # P0-5: Preserve ALL expected Gold slots and v1 cohort denominator; never grant abstention credit
        invalid_slots: list[dict[str, Any]] = []
        for ak in ("arm_1", "arm_2"):
            for gr in gold_arms[ak]["value_records"]:
                st = gr["statistic"]
                cat = "primary" if st in PRIMARY_STATS else "dispersion" if st in DISPERSION_STATS else "denominator" if st in DENOM_STATS else "other"
                invalid_slots.append({
                    "value_id": gr["value_id"],
                    "arm_key": ak,
                    "statistic": st,
                    "category": cat,
                    "gold_status": gr["value_status"],
                    "pred_status": "invalid_structure",
                    "gold_is_reported": gr["value_status"] == "reported",
                    "pred_is_reported": False,
                    "pred_is_valid_abstention": False,
                    "strict_ok": False,
                    "practical_ok": False,
                    "rounding_tolerant_ok": False,
                    "source_flags": gr.get("source_flags") or {},
                    "grounding": None,
                })
        return {
            "question_id": qid,
            "pmid": record["pmid"],
            "design_ko": record["design_ko"],
            "design": record["design"],
            "within_person_paired": record["within_person_paired"],
            "v1_compatible": record["v1_compatible"],
            "has_any_gold_reported": has_any_gold_reported,
            "valid_structure": False,
            "structure_errors": structure_errors,
            "strict_core_em": 0,
            "practical_attribution_em": 0,
            "full_attribution_em": 0,
            "numeric_only_em_unordered": 0,
            "numeric_only_em_global_swap": 0,
            "numeric_only_em_direct": 0,
            "arm_swap": False,
            "partial_arm_mix": False,
            "caer_error": False,
            "aggregation_unit_ok": False,
            "measurement_unit_strict_ok": False,
            "measurement_unit_tolerant_ok": False,
            "measurement_unit_gold_status": gold_arms["arm_1"]["measurement_unit"]["status"],
            "shared_participant_ok": False,
            "v1_compat": v1_proj,
            "slot_results": invalid_slots,
        }

    pred_a1, pred_a2 = prediction["arm_1"], prediction["arm_2"]
    gold_a1, gold_a2 = gold_arms["arm_1"], gold_arms["arm_2"]
    blocks = (
        list(delivered_blocks)
        if delivered_blocks is not None
        else (_parse_fallback_blocks(context_text) if context_text is not None else None)
    )

    direct_arms_eq = _arm_values_equal(pred_a1, gold_a1, req_stats) and _arm_values_equal(pred_a2, gold_a2, req_stats)
    swapped = (
        _arm_values_equal(pred_a1, gold_a2, req_stats)
        and _arm_values_equal(pred_a2, gold_a1, req_stats)
        and not direct_arms_eq
    )
    global_swap_val1 = int(direct_arms_eq or swapped)

    # Per-statistic unordered vs direct numeric matching
    total_slots = len(req_stats) * 2
    matched_unordered_strict = 0
    matched_unordered_practical = 0
    matched_direct_strict = 0
    matched_direct_practical = 0

    for st in req_stats:
        p1, p2 = _records_by_stat(pred_a1)[st], _records_by_stat(pred_a2)[st]
        g1, g2 = _records_by_stat(gold_a1)[st], _records_by_stat(gold_a2)[st]
        for merge_flag, acc in ((False, "strict"), (True, "practical")):
            d = int(slot_values_match(p1["value_status"], p1["value"], g1["value_status"], g1["value"], merge_abstention=merge_flag, statistic=st)) + int(
                slot_values_match(p2["value_status"], p2["value"], g2["value_status"], g2["value"], merge_abstention=merge_flag, statistic=st)
            )
            sw = int(slot_values_match(p1["value_status"], p1["value"], g2["value_status"], g2["value"], merge_abstention=merge_flag, statistic=st)) + int(
                slot_values_match(p2["value_status"], p2["value"], g1["value_status"], g1["value"], merge_abstention=merge_flag, statistic=st)
            )
            best = 2 if (d < 2 and sw == 2) else d
            if acc == "strict":
                matched_direct_strict += d
                matched_unordered_strict += best
            else:
                matched_direct_practical += d
                matched_unordered_practical += best

    # Unit & design proxy checks
    agg_ok = all(
        units_match(prediction[ak]["aggregation_unit"], gold_arms[ak]["aggregation_unit"])
        for ak in ("arm_1", "arm_2")
    )
    mu_strict_ok = all(
        units_match(prediction[ak]["measurement_unit"], gold_arms[ak]["measurement_unit"], scale_tolerant=False, merge_abstention=False)
        for ak in ("arm_1", "arm_2")
    )
    mu_tol_ok = all(
        units_match(prediction[ak]["measurement_unit"], gold_arms[ak]["measurement_unit"], scale_tolerant=True, merge_abstention=True)
        for ak in ("arm_1", "arm_2")
    )
    sp_ok = (prediction.get("shared_participant") is record["within_person_paired"])

    slot_results: list[dict[str, Any]] = []
    for ak in ("arm_1", "arm_2"):
        p_recs = _records_by_stat(prediction[ak])
        g_recs = _records_by_stat(gold_arms[ak])
        for st in req_stats:
            pr, gr = p_recs[st], g_recs[st]
            strict_ok = slot_values_match(pr["value_status"], pr["value"], gr["value_status"], gr["value"], merge_abstention=False, statistic=st)
            practical_ok = slot_values_match(pr["value_status"], pr["value"], gr["value_status"], gr["value"], merge_abstention=True, statistic=st)
            round_ok = slot_values_match(
                pr["value_status"], pr["value"], gr["value_status"], gr["value"],
                merge_abstention=False, rounding_tolerant=True, gold_value_str=gr.get("value_str"), statistic=st,
            )
            cat = "primary" if st in PRIMARY_STATS else "dispersion" if st in DISPERSION_STATS else "denominator" if st in DENOM_STATS else "other"

            grounding = None
            if pr["value_status"] == "reported":
                grounding = evaluate_quote_grounding(
                    pr.get("evidence_quote"),
                    pr.get("evidence_ref_ids") or (),
                    pr.get("value"),
                    gr.get("source_flags") or {},
                    context_text,
                    blocks,
                )

            slot_results.append({
                "value_id": gr["value_id"],
                "arm_key": ak,
                "statistic": st,
                "category": cat,
                "gold_status": gr["value_status"],
                "pred_status": pr["value_status"],
                "gold_is_reported": gr["value_status"] == "reported",
                "pred_is_reported": pr["value_status"] == "reported",
                "pred_is_valid_abstention": is_abstention(pr["value_status"]),
                "strict_ok": strict_ok,
                "practical_ok": practical_ok,
                "rounding_tolerant_ok": round_ok,
                "source_flags": gr.get("source_flags") or {},
                "grounding": grounding,
            })

    all_strict_vals_ok = (matched_direct_strict == total_slots)
    all_practical_vals_ok = (matched_direct_practical == total_slots)
    value_1_unordered = int(matched_unordered_strict == total_slots)
    partial_arm_mix = bool(value_1_unordered == 1 and not direct_arms_eq and not swapped)
    strict_core_em = int(all_strict_vals_ok and agg_ok and mu_strict_ok)
    practical_em = int(all_practical_vals_ok and agg_ok and mu_tol_ok)
    full_attr_em = int(strict_core_em and sp_ok)
    caer_error = bool(value_1_unordered == 1 and strict_core_em == 0)

    return {
        "question_id": qid,
        "pmid": record["pmid"],
        "design_ko": record["design_ko"],
        "design": record["design"],
        "within_person_paired": record["within_person_paired"],
        "v1_compatible": record["v1_compatible"],
        "has_any_gold_reported": has_any_gold_reported,
        "valid_structure": True,
        "structure_errors": [],
        "strict_core_em": strict_core_em,
        "practical_attribution_em": practical_em,
        "full_attribution_em": full_attr_em,
        "numeric_only_em_unordered": value_1_unordered,
        "numeric_only_em_global_swap": global_swap_val1,
        "numeric_only_em_direct": int(all_strict_vals_ok),
        "arm_swap": swapped,
        "partial_arm_mix": partial_arm_mix,
        "caer_error": caer_error,
        "aggregation_unit_ok": agg_ok,
        "measurement_unit_strict_ok": mu_strict_ok,
        "measurement_unit_tolerant_ok": mu_tol_ok,
        "measurement_unit_gold_status": gold_a1["measurement_unit"]["status"],
        "shared_participant_ok": sp_ok,
        "v1_compat": v1_proj,
        "slot_results": slot_results,
    }


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 6) if den > 0 else None


def aggregate_icg_v7(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate Trial/Question metrics, CAER, Coverage–Risk, Abstention F1, Grounding, and Stratifications."""
    n = len(results)
    valid_n = sum(1 for r in results if r["valid_structure"])
    strict_em = sum(r["strict_core_em"] for r in results)
    prac_em = sum(r["practical_attribution_em"] for r in results)
    full_em = sum(r["full_attribution_em"] for r in results)
    val1_n = sum(r["numeric_only_em_unordered"] for r in results)
    val1_global_n = sum(r["numeric_only_em_global_swap"] for r in results)
    caer_n = sum(1 for r in results if r["caer_error"])
    swap_n = sum(1 for r in results if r["arm_swap"])
    partial_mix_n = sum(1 for r in results if r["partial_arm_mix"])

    # Reported-numeric-only CAER sensitivity (excludes all-abstention questions)
    rep_eligible = [r for r in results if r.get("has_any_gold_reported", True)]
    rep_val1_n = sum(r["numeric_only_em_unordered"] for r in rep_eligible)
    rep_caer_n = sum(1 for r in rep_eligible if r["caer_error"])

    agg_ok = sum(1 for r in results if r["aggregation_unit_ok"])
    mu_strict_ok = sum(1 for r in results if r["measurement_unit_strict_ok"])
    mu_tol_ok = sum(1 for r in results if r["measurement_unit_tolerant_ok"])
    sp_ok = sum(1 for r in results if r["shared_participant_ok"])

    mu_rep_q = [r for r in results if r.get("measurement_unit_gold_status") == "reported"]
    mu_nr_q = [r for r in results if r.get("measurement_unit_gold_status") == "not_reported"]

    all_slots = [s for r in results for s in r.get("slot_results", ())]
    valid_slots = [s for s in all_slots if s["pred_status"] != "invalid_structure"]
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in all_slots:
        by_cat[s["category"]].append(s)

    denom_slots = by_cat["denominator"]
    denom_rep = [s for s in denom_slots if s["gold_is_reported"]]
    denom_nonrep = [s for s in denom_slots if not s["gold_is_reported"]]

    rep_gold_slots = [s for s in all_slots if s["gold_is_reported"]]
    nonrep_gold_slots = [s for s in all_slots if not s["gold_is_reported"]]
    pred_rep_slots = [s for s in all_slots if s["pred_is_reported"]]

    rep_answered = [s for s in rep_gold_slots if s["pred_is_reported"]]
    rep_answered_wrong = [s for s in rep_answered if not s["strict_ok"]]
    all_answered_wrong = [s for s in pred_rep_slots if not s["strict_ok"]]

    # Exact integer Abstention P/R/F1: invalid_structure NEVER earns TP abstention credit!
    abs_tp = sum(1 for s in nonrep_gold_slots if s.get("pred_is_valid_abstention", False))
    abs_fp = sum(1 for s in rep_gold_slots if s.get("pred_is_valid_abstention", False))
    abs_fn_false_fill = sum(1 for s in nonrep_gold_slots if s["pred_is_reported"])
    abs_fn_invalid = sum(1 for s in nonrep_gold_slots if s["pred_status"] == "invalid_structure")
    abs_fn_total = abs_fn_false_fill + abs_fn_invalid
    abs_prec = _rate(abs_tp, abs_tp + abs_fp)
    abs_rec = _rate(abs_tp, abs_tp + abs_fn_total)
    f1_den = 2 * abs_tp + abs_fp + abs_fn_total
    abs_f1 = round((2 * abs_tp) / f1_den, 6) if f1_den > 0 else None

    # Quote grounding & Source modality hit (stable denominators distinguishing unchecked vs checked)
    corr_rep_total = sum(1 for s in pred_rep_slots if s["strict_ok"])
    g_checked = [s for s in pred_rep_slots if s.get("grounding") and s["grounding"].get("context_available")]
    g_unchecked = len(pred_rep_slots) - len(g_checked)
    g_ok = sum(1 for s in g_checked if s["grounding"]["quote_grounded"])
    mod_checked = [s for s in g_checked if s["grounding"]["modality_hit"] is not None]
    mod_ok = sum(1 for s in mod_checked if s["grounding"]["modality_hit"])

    mat_2x2 = {
        "correct_grounded": sum(1 for s in g_checked if s["strict_ok"] and s["grounding"]["quote_grounded"]),
        "correct_ungrounded": sum(1 for s in g_checked if s["strict_ok"] and not s["grounding"]["quote_grounded"]),
        "wrong_grounded": sum(1 for s in g_checked if not s["strict_ok"] and s["grounding"]["quote_grounded"]),
        "wrong_ungrounded": sum(1 for s in g_checked if not s["strict_ok"] and not s["grounding"]["quote_grounded"]),
    }
    corr_checked = mat_2x2["correct_grounded"] + mat_2x2["correct_ungrounded"]
    corr_unchecked = corr_rep_total - corr_checked

    by_design: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_paired: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in results:
        by_design[r["design_ko"]].append(r)
        by_paired["within_person_paired" if r["within_person_paired"] else "parallel"].append(r)

    def mini_summary(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        m = len(sub)
        v1 = sum(x["numeric_only_em_unordered"] for x in sub)
        ce = sum(1 for x in sub if x["caer_error"])
        return {
            "questions": m,
            "strict_core_em": _rate(sum(x["strict_core_em"] for x in sub), m),
            "practical_attribution_em": _rate(sum(x["practical_attribution_em"] for x in sub), m),
            "full_attribution_em": _rate(sum(x["full_attribution_em"] for x in sub), m),
            "numeric_only_em": _rate(v1, m),
            "caer": _rate(ce, v1),
            "caer_eligible_n": v1,
            "aggregation_unit_acc": _rate(sum(1 for x in sub if x["aggregation_unit_ok"]), m),
            "shared_participant_acc": _rate(sum(1 for x in sub if x["shared_participant_ok"]), m),
        }

    def mod_bucket(flags: Mapping[str, int | None]) -> str:
        t, tb, f = flags.get("text") == 1, flags.get("table") == 1, flags.get("figure") == 1
        if f and not t and not tb:
            return "figure_only"
        if tb and not t and not f:
            return "table_only"
        if t and not tb and not f:
            return "text_only"
        if f:
            return "figure_plus_text_or_table"
        if t and tb:
            return "text_and_table"
        return "other"

    by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in rep_gold_slots:
        by_mod[mod_bucket(s["source_flags"])].append(s)

    v1_sub = [r["v1_compat"] for r in results if r.get("v1_compat") is not None]
    v1_valid_n = sum(1 for x in v1_sub if x["valid_structure"])

    return {
        "questions": n,
        "valid_structure_count": valid_n,
        "valid_structure_rate": _rate(valid_n, n),
        "valid_structure_slots_count": len(valid_slots),
        "total_gold_slots_count": len(all_slots),
        "headline": {
            "strict_core_em": _rate(strict_em, n),
            "strict_core_em_count": f"{strict_em}/{n}",
            "practical_attribution_em": _rate(prac_em, n),
            "practical_attribution_em_count": f"{prac_em}/{n}",
            "full_attribution_em_with_design_proxy": _rate(full_em, n),
            "full_attribution_em_count": f"{full_em}/{n}",
            "numeric_only_em_unordered": _rate(val1_n, n),
            "numeric_only_em_count": f"{val1_n}/{n}",
            "numeric_only_em_global_swap": _rate(val1_global_n, n),
            "caer": _rate(caer_n, val1_n),
            "caer_count": f"{caer_n}/{val1_n}",
            "caer_eligible_n": val1_n,
            "caer_reported_numeric_only": _rate(rep_caer_n, rep_val1_n),
            "caer_reported_numeric_only_count": f"{rep_caer_n}/{rep_val1_n}",
            "arm_swap_rate": _rate(swap_n, n),
            "partial_arm_mix_rate": _rate(partial_mix_n, n),
            "arm_assignment_acc": _rate(n - swap_n - partial_mix_n, n) if n > 0 else None,
        },
        "orthogonal_slots": {
            "primary_stat_strict_acc": _rate(sum(1 for s in by_cat["primary"] if s["strict_ok"]), len(by_cat["primary"])),
            "primary_stat_n": len(by_cat["primary"]),
            "dispersion_strict_acc": _rate(sum(1 for s in by_cat["dispersion"] if s["strict_ok"]), len(by_cat["dispersion"])),
            "dispersion_n": len(by_cat["dispersion"]),
            "denominator_strict_acc": _rate(sum(1 for s in denom_slots if s["strict_ok"]), len(denom_slots)),
            "denominator_practical_acc": _rate(sum(1 for s in denom_slots if s["practical_ok"]), len(denom_slots)),
            "denominator_reported_strict_acc": _rate(sum(1 for s in denom_rep if s["strict_ok"]), len(denom_rep)),
            "denominator_reported_n": len(denom_rep),
            "denominator_non_reported_strict_acc": _rate(sum(1 for s in denom_nonrep if s["strict_ok"]), len(denom_nonrep)),
            "denominator_non_reported_n": len(denom_nonrep),
            "denominator_n": len(denom_slots),
            "aggregation_unit_acc": _rate(agg_ok, n),
            "measurement_unit_strict_acc": _rate(mu_strict_ok, n),
            "measurement_unit_tolerant_acc": _rate(mu_tol_ok, n),
            "measurement_unit_reported_strict_acc": _rate(sum(1 for r in mu_rep_q if r["measurement_unit_strict_ok"]), len(mu_rep_q)),
            "measurement_unit_reported_n": len(mu_rep_q),
            "measurement_unit_not_reported_acc": _rate(sum(1 for r in mu_nr_q if r["measurement_unit_strict_ok"]), len(mu_nr_q)),
            "measurement_unit_not_reported_n": len(mu_nr_q),
            "shared_participant_design_proxy_acc": _rate(sp_ok, n),
            "all_slots_rounding_tolerant_acc": _rate(sum(1 for s in all_slots if s["rounding_tolerant_ok"]), len(all_slots)),
            "all_slots_n": len(all_slots),
        },
        "coverage_risk_and_abstention": {
            "all_gold_slots_n": len(all_slots),
            "overall_coverage": _rate(len(pred_rep_slots), len(all_slots)),
            "reported_gold_slots_n": len(rep_gold_slots),
            "coverage_on_reported_gold": _rate(len(rep_answered), len(rep_gold_slots)),
            "selective_risk_on_reported_gold": _rate(len(rep_answered_wrong), len(rep_answered)),
            "all_answered_slots_n": len(pred_rep_slots),
            "overall_selective_risk_including_false_fills": _rate(len(all_answered_wrong), len(pred_rep_slots)),
            "non_reported_gold_slots_n": len(nonrep_gold_slots),
            "false_fill_count": abs_fn_false_fill,
            "false_fill_rate": _rate(abs_fn_false_fill, len(nonrep_gold_slots)),
            "invalid_on_non_reported_count": abs_fn_invalid,
            "abstention_tp": abs_tp,
            "abstention_fp": abs_fp,
            "abstention_fn": abs_fn_total,
            "abstention_precision": abs_prec,
            "abstention_recall": abs_rec,
            "abstention_f1": abs_f1,
        },
        "evidence_grounding": {
            "correct_reported_total": corr_rep_total,
            "correct_checked": corr_checked,
            "correct_unchecked": corr_unchecked,
            "quote_checked_slots": len(g_checked),
            "quote_unchecked_slots": g_unchecked,
            "verbatim_quote_grounding_rate": _rate(g_ok, len(g_checked)),
            "modality_checked_slots": len(mod_checked),
            "source_modality_hit_rate": _rate(mod_ok, len(mod_checked)),
            "matrix_2x2": mat_2x2,
            "unsupported_correct_rate": _rate(mat_2x2["correct_ungrounded"], corr_checked),
        },
        "stratified_by_design": {k: mini_summary(v) for k, v in sorted(by_design.items())},
        "stratified_by_pairing": {k: mini_summary(v) for k, v in sorted(by_paired.items())},
        "stratified_by_source_modality_reported_slots": {
            k: {
                "slots": len(v),
                "strict_acc": _rate(sum(1 for s in v if s["strict_ok"]), len(v)),
                "practical_acc": _rate(sum(1 for s in v if s["practical_ok"]), len(v)),
            }
            for k, v in sorted(by_mod.items())
        },
        "v1_compat_subset": {
            "questions": len(v1_sub),
            "valid_structure_count": v1_valid_n,
            "strict_em_rate": _rate(sum(x["strict_em"] for x in v1_sub), len(v1_sub)),
            "mean_numeric_accuracy": (
                round(sum(x["numeric_accuracy"] for x in v1_sub) / len(v1_sub), 6) if v1_sub else None
            ),
            "arm_swap_count": sum(1 for x in v1_sub if x["attribution_swap"]),
        },
    }


def _index_unique_results(results: Sequence[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    out: dict[str, Mapping[str, Any]] = {}
    for r in results:
        qid = str(r["question_id"])
        if qid in out:
            raise ValueError(f"Duplicate question_id {qid!r} in {label}")
        out[qid] = r
    return out


def _paired_cluster_bootstrap(
    qids: Sequence[str],
    map_a: Mapping[str, Mapping[str, Any]],
    map_b: Mapping[str, Mapping[str, Any]],
    keys: Sequence[str],
    *,
    bootstrap_b: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    if not qids:
        return {k: {"delta": None, "ci95": None} for k in keys}
    by_pmid: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        by_pmid[str(map_a[q]["pmid"])].append(q)
    papers = sorted(by_pmid)
    rng = random.Random(seed)
    deltas: dict[str, list[float]] = defaultdict(list)
    for _ in range(bootstrap_b):
        samp = [rng.choice(papers) for _ in range(len(papers))]
        q_samp = [q for p in samp for q in by_pmid[p]]
        m = len(q_samp)
        for key in keys:
            va = sum(int(map_a[q][key]) for q in q_samp) / m
            vb = sum(int(map_b[q][key]) for q in q_samp) / m
            deltas[key].append(vb - va)

    out: dict[str, dict[str, Any]] = {}
    for key in keys:
        obs = (sum(int(map_b[q][key]) for q in qids) - sum(int(map_a[q][key]) for q in qids)) / len(qids)
        s = sorted(deltas[key])
        lo = s[int(0.025 * len(s))]
        hi = s[min(len(s) - 1, int(0.975 * len(s)))]
        out[key] = {"delta": round(obs, 6), "ci95": [round(lo, 6), round(hi, 6)]}
    return out


def compare_icg_systems(
    results_a: Sequence[Mapping[str, Any]],
    results_b: Sequence[Mapping[str, Any]],
    *,
    bootstrap_b: int = 10_000,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Paired system comparison (B - A) with strict cohort validation, Common Value-Correct CI & Trial bootstrap CI."""
    if bootstrap_b < 1:
        raise ValueError(f"bootstrap_b must be >= 1, got {bootstrap_b}")
    map_a = _index_unique_results(results_a, "results_a")
    map_b = _index_unique_results(results_b, "results_b")
    if set(map_a) != set(map_b):
        only_a = sorted(set(map_a) - set(map_b))
        only_b = sorted(set(map_b) - set(map_a))
        raise ValueError(f"Mismatched question cohorts between systems: only_a={only_a[:5]}, only_b={only_b[:5]}")
    common_qids = sorted(map_a)
    for q in common_qids:
        if map_a[q]["pmid"] != map_b[q]["pmid"]:
            raise ValueError(f"PMID mismatch for {q}: {map_a[q]['pmid']} vs {map_b[q]['pmid']}")

    if not common_qids:
        return {
            "common_questions": 0,
            "common_papers": 0,
            "bootstrap_b": bootstrap_b,
            "seed": seed,
            "paired_deltas_b_minus_a": {},
            "common_value_correct_intersection": {
                "n": 0,
                "a_strict_core_em": None,
                "b_strict_core_em": None,
                "delta_strict_core_em": None,
                "ci95": None,
            },
        }

    common_val1 = [
        q for q in common_qids
        if map_a[q]["numeric_only_em_unordered"] == 1 and map_b[q]["numeric_only_em_unordered"] == 1
    ]
    cv_a_ok = sum(map_a[q]["strict_core_em"] for q in common_val1)
    cv_b_ok = sum(map_b[q]["strict_core_em"] for q in common_val1)

    full_boot = _paired_cluster_bootstrap(
        common_qids, map_a, map_b,
        ("strict_core_em", "practical_attribution_em", "full_attribution_em", "aggregation_unit_ok"),
        bootstrap_b=bootstrap_b, seed=seed,
    )
    cv_boot = _paired_cluster_bootstrap(
        common_val1, map_a, map_b, ("strict_core_em",),
        bootstrap_b=bootstrap_b, seed=seed + 1,
    )

    return {
        "common_questions": len(common_qids),
        "common_papers": len({map_a[q]["pmid"] for q in common_qids}),
        "bootstrap_b": bootstrap_b,
        "seed": seed,
        "paired_deltas_b_minus_a": full_boot,
        "common_value_correct_intersection": {
            "n": len(common_val1),
            "a_strict_core_em": _rate(cv_a_ok, len(common_val1)),
            "b_strict_core_em": _rate(cv_b_ok, len(common_val1)),
            "delta_strict_core_em": cv_boot["strict_core_em"]["delta"],
            "ci95": cv_boot["strict_core_em"]["ci95"],
        },
    }
