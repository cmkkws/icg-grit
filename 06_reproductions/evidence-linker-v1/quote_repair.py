"""Recover a printed mean/SD citation using only delivered table coordinates."""

from decimal import Decimal
import re

from sd_arithmetic import is_finite_number

TABLE = re.compile(r"^\s*\[(t\d+)\]")
ROW = re.compile(r"^\s*r(\d+):")
CELL = re.compile(r"\[(\d+),(\d+)\](?:\([^)]*\))?\s*(.*?)(?=\s*\|\s*\[\d+,\d+\]|$)")
COLUMN = re.compile(r"^\s*col (\d+) rows\((\d+)-(\d+)\) <- (.*)$")
ROW_HDR = re.compile(r"^\s*row (\d+) cols\((\d+)-(\d+)\) <- (.*)$")
COORD = re.compile(r"\[(\d+),(\d+)\]")
NUM = r"[+\-−]?(?:\d+(?:[.,]\d+)?|\.\d+)"
PAIR = re.compile(rf"^\s*({NUM})\s*±\s*({NUM})\s*(?:[*†‡]+|\^[\w,*†‡]+)?\s*$")
PAREN_PAIR = re.compile(rf"^\s*({NUM})\s*\(\s*({NUM})\s*\)\s*(?:[*†‡]+|\^[\w,*†‡]+)?\s*$")
VISIT = re.compile(r"\b(\d+)[ -]*(days?|weeks?|months?|years?|hours?|minutes?)\b", re.I)
NAMED_VISIT = re.compile(r"\b(?:(pre|post)[ -]?(?:test|intervention|treatment)|(baseline))\b", re.I)
CHANGE = re.compile(r"\b(?:change from baseline|difference from baseline|delta|reduction from baseline)\b|[Δ∆]", re.I)
OTHER_SCALE = re.compile(r"\bz[- ]?scores?\b|\bstandardized\b|\badjusted\b", re.I)
SD_HEADER = re.compile(r"mean\s*(?:±|\+/-|and)\s*(?:SD\b|standard deviation)|\bmean\s*\(\s*SD\s*\)|\bmeans?\s*\(\s*SD\s*\)|\bstandard deviations?\b", re.I)
FAILURES = {"rejected_ungrounded_value", "non_verbatim_evidence_quote"}


def tables(context):
    table = None
    for text in context.splitlines():
        if match := TABLE.match(text):
            if table:
                yield table
            table = (match[1], text, {}, {})
        elif table and (match := COLUMN.match(text)):
            column, start, end, headers = match.groups()
            key = (int(column), int(start), int(end))
            table[2][key] = [tuple(map(int, pair)) for pair in COORD.findall(headers)]
        elif table and ROW.match(text):
            for item in CELL.finditer(text):
                row, col, value = item.groups()
                table[3][int(row),int(col)] = value.strip()
        elif text.lstrip().startswith("[p"):
            if table:
                yield table
            table = None
    if table:
        yield table


def _row_headers(context):
    """Map (table_id, row, col) to explicit row-header coordinate lists."""
    headers_by_table = {}
    table_id = None
    for text in context.splitlines():
        if match := TABLE.match(text):
            table_id = match[1]
            headers_by_table[table_id] = {}
        elif table_id and (match := ROW_HDR.match(text)):
            row, c_start, c_end, headers = match.groups()
            coords = [tuple(map(int, pair)) for pair in COORD.findall(headers)]
            for col in range(int(c_start), int(c_end) + 1):
                headers_by_table[table_id][int(row), col] = coords
        elif text.lstrip().startswith("[p"):
            table_id = None
    return headers_by_table


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def visits(text):
    suffix = {(int(n), unit.casefold().rstrip("s")) for n, unit in VISIT.findall(text)}
    prefix = re.findall(r"\b(days?|weeks?|months?|years?|hours?|minutes?)\s+(\d+)\b", text, re.I)
    named = {("named", (pre_post or base).casefold()) for pre_post, base in NAMED_VISIT.findall(text)}
    return suffix | {(int(n), unit.casefold().rstrip("s")) for unit, n in prefix} | named


def _arm_matches(case, arm, label, header_tokens):
    stop = {"group", "arm", "treatment"}
    arm_terms = tokens(case.get(label) or "") - stop
    if not arm_terms:
        return False
    if arm_terms <= header_tokens:
        return True
    other_label = "comparator" if label == "intervention" else "intervention"
    other_terms = tokens(case.get(other_label) or "") - stop
    cited = tokens(arm.get("arm_label_in_text") or "") - stop
    return bool(cited and cited <= header_tokens and (cited & arm_terms) and not (other_terms and other_terms <= header_tokens))


def unique_printed_pair(case, arm, label, context):
    """Return the single cell that independently corroborates the existing numbers."""
    if arm.get("dispersion_kind") != "sd":
        return None
    if not all(is_finite_number(arm.get(key)) for key in ("mean", "sd_value")):
        return None
    outcome = case.get("outcome") or ""
    metric = re.sub(r"^\s*(?:reduction|levels?)\s+(?:of|in)\s+", "", outcome, flags=re.I)
    metric_terms = tokens(metric)
    core_terms = tokens(re.sub(r"\s+scores?$", "", metric, flags=re.I))
    basis = arm.get("outcome_timepoint_basis") or ""
    requested = visits(outcome) or visits(basis)
    if not requested or len(requested) != 1 or not metric_terms:
        return None
    expected = tuple(Decimal(str(arm[key])) for key in ("mean", "sd_value"))
    scale = OTHER_SCALE.search(outcome)
    change = CHANGE.search(outcome)
    pretest_requested = bool(re.search(r"\b(?:baseline|pre[ -]?test|pre[ -]?intervention)\b", outcome + " " + basis, re.I))
    all_row_headers = _row_headers(context)
    found = []
    for table_id, caption, mapping, cells in tables(context):
        row_headers = all_row_headers.get(table_id, {})
        for (col, start, end), coordinates in mapping.items():
            parts = [cells.get(key, "") for key in coordinates]
            header = " ".join(parts)
            header_tokens = tokens(header)
            if not _arm_matches(case, arm, label, header_tokens):
                continue
            if not SD_HEADER.search(caption + " " + header):
                continue
            for row in range(start, end + 1):
                stub_coords = row_headers.get((row, col))
                stub = " ".join(cells.get(key, "") for key in stub_coords) if stub_coords else cells.get((row, 0), "")
                stub_tokens = tokens(stub)
                if not (metric_terms <= stub_tokens or (core_terms and core_terms <= stub_tokens)):
                    continue
                scope = stub + " " + header
                if visits(scope) != requested:
                    continue
                if not pretest_requested and re.search(r"\b(?:baseline|pre[ -]?test)\b", scope, re.I):
                    continue
                if bool(CHANGE.search(scope)) != bool(change) or bool(OTHER_SCALE.search(scope)) != bool(scale):
                    continue
                value = cells.get((row,col), "")
                pair = PAIR.fullmatch(value) or PAREN_PAIR.fullmatch(value)
                if pair and tuple(Decimal(n.replace("−","-").replace(",", ".")) for n in pair.groups()) == expected:
                    found.append((f"{table_id}:r{row}c{col}", value))
    distinct = list(dict.fromkeys(found))
    return distinct[0] if len(distinct) == 1 else None
