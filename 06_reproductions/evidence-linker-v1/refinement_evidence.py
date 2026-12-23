"""Conservative evidence diagnostics used by opt-in second-pass triggers."""
from decimal import Decimal
import re

from quote_repair import tables, visits, tokens
from sd_arithmetic import _quote_numbers, normalize_table_markup_for_quote

N = re.compile(r"^(?:n|analy[sz]ed n|sample size|no\. of (?:patients|participants))$", re.I)
VISIT_HEADER = re.compile(r"^(?:visit|time(?:point)?|days?|weeks?|months?)$", re.I)
FINAL = re.compile(r"\b(?:final|end of (?:treatment|study)|last follow[- ]?up)\b", re.I)
INTERIM = re.compile(r"^\s*(?:second|interim|mid[- ]?treatment)\b", re.I)
SCALED = re.compile(r"\b(?:z[- ]?scores?|standardi[sz]ed (?:scores?|values?))\b", re.I)
RAW = re.compile(r"\b(?:raw|unstandardi[sz]ed|original)\s+(?:scores?|values?)\b", re.I)
EFFECT = re.compile(r"\b(?:OR|RR|HR|odds ratio|risk ratio|hazard ratio|treatment effect)\b", re.I)
PVAL = re.compile(r"\bp[- ]?value\b", re.I)


def table_rows(context):
    for table_id, _, mapping, cells in tables(context):
        for row in sorted({r for _, start, end in mapping for r in range(start, end+1)}):
            row_cells = {c:v for (r,c),v in cells.items() if r == row}
            headers = {col:tuple(cells.get(coord,"") for coord in coords)
                       for (col,start,end),coords in mapping.items() if start <= row <= end}
            yield table_id,row,row_cells,headers


def denominator_mismatch(raw, context):
    """Find a unique outcome/count pairing within a multi-arm header group."""
    name = tokens(raw.get("arm_label_in_text") or "") - {"group","arm"}
    quote = normalize_table_markup_for_quote(raw.get("evidence_quote") or "")
    requested = visits(raw.get("outcome_timepoint_basis") or "")
    mean = raw.get("mean")
    size = raw.get("group_size")
    if not name or not quote or mean is None or size is None:
        return None
    stub = quote.split("|",1)[0].strip().casefold()
    pairs = []
    for table,row,cells,headers in table_rows(context):
        if not any(value.casefold().strip() == stub for value in cells.values()):
            continue
        # A separately labeled Week column is visit metadata, never analysis n.
        for col,parts in headers.items():
            if not any(VISIT_HEADER.fullmatch(p.strip()) for p in parts):
                continue
            text = cells.get(col,"")
            if text.isdecimal() and requested and not any(
                    (int(text), p.strip().casefold().rstrip("s")) in requested for p in parts):
                break
        else:
            arm_columns = {col:parts for col,parts in headers.items() if name <= tokens(" ".join(parts))}
            count_cells = [(col,int(cells[col])) for col,parts in arm_columns.items()
                           if any(N.fullmatch(p.strip()) for p in parts) and cells.get(col,"").isdecimal()]
            if len(count_cells) != 1:
                continue
            if not any(Decimal(str(mean)) in _quote_numbers(cells.get(col,"")) for col,parts in arm_columns.items()
                       if any(re.fullmatch(r"(?:mean|average)",p.strip(),re.I) for p in parts)):
                continue
            n_col,expected = count_cells[0]
            pairs.append((table,row,n_col,expected))
    if len(pairs) == 1 and pairs[0][3] != size:
        table,row,col,n = pairs[0]
        return {"table":table,"row":row,"column":col,"expected_n":n}


def final_evidence(quote, context):
    return bool(FINAL.search(quote) or (re.search(r"\bthird\b", quote, re.I)
        and re.search(r"\b(?:first to the third|3 tests|three evaluations)\b", context, re.I)))


def scope_mismatch(outcome, raw, context):
    quote = normalize_table_markup_for_quote(raw.get("evidence_quote") or "")
    normalized = normalize_table_markup_for_quote(context)
    if not quote or quote not in normalized:
        return None
    if FINAL.search(outcome) and INTERIM.match(quote) and final_evidence(normalized, normalized):
        return "final_vs_interim"
    if SCALED.search(quote) and not SCALED.search(outcome):
        return "raw_vs_standardized" if RAW.search(outcome) or RAW.search(normalized) else None
    return None


def effect_only(parsed, context):
    stubs = {normalize_table_markup_for_quote(arm.get("evidence_quote") or "").split("|",1)[0].strip(" *†").casefold()
             for arm in parsed.values() if isinstance(arm,dict)}
    for _,_,cells,headers in table_rows(context):
        if cells.get(0,"").strip(" *†").casefold() not in stubs:
            continue
        labeled = [" ".join(headers.get(col,())) for col,value in cells.items() if col and value.strip()]
        if any(EFFECT.search(h) for h in labeled) and all(EFFECT.search(h) or PVAL.search(h) for h in labeled):
            return True
    return False
