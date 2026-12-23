"""Opt-in, deterministic attribution rules for delivered trial evidence."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import re

from sd_arithmetic import _quote_numbers, normalize_table_markup_for_quote

@dataclass(frozen=True)
class GuardOptions:
    scoped_group_size: bool = False
    strict_group_split: bool = False
    strict_event_percent: bool = False
    audit_conflicts: bool = False
    monotonic_refinement: bool = False
    separate_table_footnotes: bool = False
    hard_evidence_guards: bool = False
    strict_table_source: bool = False
    repair_evidence_quote: bool = False
    audit_denominator_columns: bool = False
    refine_denominator_columns: bool = False
    refine_outcome_scope: bool = False
    effect_only_reretrieve: bool = False


DEFAULT_GUARDS = GuardOptions(
    scoped_group_size=True, strict_group_split=True, strict_event_percent=True,
    audit_conflicts=True, monotonic_refinement=True, separate_table_footnotes=True,
)


TABLE = re.compile(r"^\s*\[t(\d+)\]", re.I)
FIGURE = re.compile(r"^\s*(?:\[[^\]\n]+\]\s*)?Fig(?:ure)?\.?\s+(\d+[a-z]?)\b", re.I)
COUNT = r"\d{1,3}(?:[, ]\d{3})+|\d+"
N = re.compile(rf"\bn\s*(?:[:=]\s*|\s+)({COUNT})(?![\d.,]\d|\w)", re.I)
N_HEADER = re.compile(rf"^\s*n\s*\|\s*(?:\(?\s*(?:{COUNT})\s*\)?\s*\|\s*)*\(?\s*(?:{COUNT})\s*\)?\s*$", re.I)
BASELINE = re.compile(r"\b(?:pre[- ]?(?:test|intervention|treatment|operative|surgery)|baseline)\b", re.I)
POST = re.compile(r"\b(?:post(?:[- ]?(?:test|intervention|treatment|operative|surgery))?|after|follow[- ]?up|final|endpoint|(?:week|month|day|year)\s+\d+|\d+\s*(?:weeks|months|days|years))\b", re.I)
PERSON_TIME = re.compile(r"\bper\s*(?:\d[\d,.]*\s*)?(?:patient|person|subject)[- ]?years?\b|/\s*(?:\d+\s*)?PY\b|\bincidence\s+rate\b", re.I)
MODEL = re.compile(r"\b(?:mixed[- ](?:effects?[- ]+)?model|ANCOVA|LS\s+means?|least[- ]squares|adjusted)\b", re.I)
PERCENT = re.compile(r"%|\bpercent(?:age)?\b", re.I)
PERCENT_NUMBER = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?|\.\d+)(?=\s*(?:%|percent\b))", re.I)
EQUAL = re.compile(r"\b(?:equal(?:ly|[- ]sized)?|same size)\b|\b\d+\s+(?:patients|participants|subjects)\s+(?:in\s+)?each\b", re.I)
RATIO = re.compile(r"\b\d+(?:\s*:\s*\d+)+\b")
INEQUALITY = re.compile(r"\b(?:un(?:equal(?:ly)?|balanced)|not\s+equal(?:ly|[- ]sized)?)\b", re.I)
ALLOCATION = re.compile(r"\b(?:randomi[sz]\w*|allocat\w*|assign\w*|divid\w*|split)\b", re.I)
STOPWORDS = set("after before between change compared from group groups intervention outcome patient patients post score scores study test that their this total upon using versus were when with without".split())
PROSE_COUNT = re.compile(rf"(?<![\w.,])({COUNT})\s+(?:patients|participants|subjects|individuals|eyes|teeth|sites)\b", re.I)


@dataclass(frozen=True)
class EvidenceBlock:
    kind: str
    label: str
    text: str

    @property
    def counts(self) -> set[int]:
        values = {number(m[1]) for m in N.finditer(self.text)}
        for line in normalize_table_markup_for_quote(self.text).splitlines():
            if N_HEADER.fullmatch(line):
                values.update(number(m[0]) for m in re.finditer(COUNT, line))
        return values


def number(value: str) -> int:
    return int(value.replace(",", "").replace(" ", ""))


def evidence_blocks(context: str) -> list[EvidenceBlock]:
    """Keep table payloads together and assign stable positions to prose/captions."""
    blocks = []
    for i, text in enumerate(re.split(r"\n[ \t]*\n", context.replace("\r\n", "\n")), 1):
        if not text.strip():
            continue
        table, figure = TABLE.match(text), FIGURE.match(text)
        if table:
            kind, label = "table", f"t{table[1]}"
        elif figure:
            kind, label = "figure", f"Fig. {figure[1]}"
        else:
            heading = re.match(r"^\s*\[([^\]\n]+)\]", text)
            kind, label = "prose", heading[1] if heading else "Prose"
        blocks.append(EvidenceBlock(kind, f"{label}#{i}", text))
    return blocks


def matching_blocks(quote, blocks, quote_rejection):
    if not isinstance(quote, str) or not quote.strip():
        return []
    return [block for block in blocks if quote_rejection(quote, block.text) is None]


def table_targets(blocks, outcome):
    words = set(re.findall(r"[a-z0-9]+", outcome.lower())) - STOPWORDS
    words = {w for w in words if len(w) >= 3}
    if not words:
        words = {w for w in re.findall(r"[a-z0-9]+", outcome.lower()) if len(w) >= 3}
    for block in blocks:
        if block.kind != "prose":
            continue
        text = re.sub(r"^\s*\[[^\]]+\]\s*", "", block.text)
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z([])", text)
        for i, sentence in enumerate(sentences):
            window = " ".join(sentences[max(i - 1, 0):i + 2]).lower()
            if words & set(re.findall(r"[a-z0-9]+", window)):
                yield from re.findall(r"\bTable\s+(\d+)\b", sentence, re.I)


def baseline_only(outcome: str, quote: str) -> bool:
    if BASELINE.search(outcome):
        return False
    row = normalize_table_markup_for_quote(quote)
    return bool(BASELINE.search(row) and not POST.search(row))


def rounded_percent_matches(pct, denominator, events, quote) -> bool:
    """Round the rational back-projection with ties away from zero."""
    value = Decimal(str(pct))
    reported_values = [Decimal(m[1].replace(",", ".")) for m in PERCENT_NUMBER.finditer(quote)]
    precisions = [-reported.as_tuple().exponent for reported in reported_values if reported == value]
    precision = max(0, max(precisions, default=-value.as_tuple().exponent))
    scale = 10 ** precision
    projected = Fraction(events * 100 * scale, denominator)
    return int(projected + Fraction(1, 2)) == value * scale


_COORD_CELL = re.compile(r"\[(\d+),(\d+)\](?:\(([^)]*)\))? (.*?)(?= \| \[\d+,\d+\]|$)")


def column_headers(block, value, quote, quote_rejection):
    """Headers physically covering the quoted numeric cell in its Coord-Row grid."""
    if block.kind != "table" or value is None:
        return []
    target = Decimal(str(value))
    matches = []
    for grid in re.split(r"(?m)^\s*grid: [^\n]*\n", block.text)[1:]:
        headers = []
        for line in grid.splitlines():
            cells = list(_COORD_CELL.finditer(line))
            if not cells:
                continue
            if any("th" in (cell[3] or "").split() for cell in cells):
                for cell in cells:
                    if "th" not in (cell[3] or "").split():
                        continue
                    column = int(cell[2])
                    span = re.search(r"\bcs=(\d+)\b", cell[3] or "")
                    headers.append((column, column + (int(span[1]) if span else 1), cell[4]))
                continue
            if quote_rejection(quote, line) is not None:
                continue
            for cell in cells:
                if target in _quote_numbers(cell[4]):
                    matches.append(" | ".join(text for start, end, text in headers if start <= int(cell[2]) < end))
    return matches


def label_counts(block: EvidenceBlock, label: str) -> set[int]:
    """Require label and count in the same small clause or header cell."""
    label_pattern = re.compile(r"(?<!\w)" + r"[\s-]+".join(map(re.escape, re.split(r"[\s-]+", label.strip()))) + r"(?!\w)", re.I)
    text = normalize_table_markup_for_quote(block.text)
    if block.kind == "table":
        lines = block.text.splitlines()
        grid = any(line.lstrip().startswith("grid:") for line in lines)
        lines = [line for line in lines if not grid or "(th" in line or re.match(r"^\s*r0:", line)]
        text = normalize_table_markup_for_quote("\n".join(lines))
    values = set()
    for clause in re.split(r"[|\n]|(?<=[.!?])\s+", text):
        if block.kind == "prose":
            for parenthetical in re.finditer(r"\(([^()]*)\)", clause):
                left = clause[:parenthetical.start()].rstrip()
                if any(match.end() == len(left) for match in label_pattern.finditer(left)):
                    values.update(number(m[1]) for m in N.finditer(parenthetical[1]))
        if ";" in clause:
            values.update(_clause_label_counts(clause.split(";"), block.kind, label_pattern))
            continue
        values.update(_clause_label_counts([clause], block.kind, label_pattern))
    return values


def _clause_label_counts(clauses, kind, label_pattern):
    values = set()
    for clause in clauses:
        names = list(label_pattern.finditer(clause))
        counts = [*N.finditer(clause), *PROSE_COUNT.finditer(clause)]
        if kind == "table":
            counts.extend(re.finditer(rf"(?<=\()\s*({COUNT})(?=\s*\))", clause))
        for count in counts:
            for name in names:
                gap = clause[min(name.end(), count.end()):max(name.start(), count.start())]
                if not re.fullmatch(r"[\s,():=\-\u2013]*(?:(?:group|arm|had|included|comprised|consisted of|in the|in|were allocated to|were assigned to)[\s,():=\-\u2013]*)?", gap, re.I):
                    continue
                values.add(number(count[1]))
    return values


def conflict_candidates(blocks, labels):
    candidates = []
    for block in blocks:
        if block.kind == "figure" or (block.kind == "prose" and not block.label.startswith("Abstract")
                                     and re.search(r"\b(?:Methods?|Discussion|References)\b", block.label, re.I)):
            continue
        candidates.extend({"value": n, "source_block": block.label}
                          for n in sorted(set().union(*(label_counts(block, label) for label in labels))))
    sources = [item for item in candidates if re.fullmatch(r"t\d+#\d+", item["source_block"], re.I)]
    prose = [item for item in candidates if item not in sources]
    return candidates if any(a["value"] != b["value"] for a in sources for b in prose) else []


def warn(audit, reason):
    warnings = audit.setdefault("warnings", [])
    if reason not in warnings:
        warnings.append(reason)

