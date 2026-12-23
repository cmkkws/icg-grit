"""Hierarchical Coord-Row indexing and query-aware selection without an LLM call.

ST-Raptor supplies the row/column path model. TabSQLify motivates selecting
relevant rows and columns before extraction. Here BM25 selects precomputed,
structurally closed projections of the original grid.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
import re
import sys
from typing import Any, Callable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attribution-eval-v1"))

from canonical_normalizer import (
    ANALYSIS_POP_PATTERNS, CanonicalCell, CanonicalTable, _ARM_HEADER_RE, complementary_arm_markers,
)
from eval_retrieval import OkapiBM25, tokenize_lexical
from evidence_linker import co_pack_with_evidence_links, link_document_cells
from rag_pipeline import (
    Chunk, PaperBundle, _compress_runs, count_tokens, delivered_cells,
    pack_context, rrf_fuse, serialize_table_coord_row,
)
from yun_link_helpers import _compact_yun_link_markup

TOTAL_BUDGET = 4096
PROMPT_OVERHEAD = 550
MAX_CONTEXT_TOKENS = TOTAL_BUDGET - PROMPT_OVERHEAD
CONDITIONS = ("cond1_table_level", "cond2_subtable_level", "cond3_subtable_linked")

_TOP = {"thead", "inferred_thead"}
_N_LABEL_TEXT = r"n|sample size|(?:grand )?total(?: n)?|number (?:analyzed|analysed)"
_N_LABEL = re.compile(_N_LABEL_TEXT, re.I)
_N_ROW_LABEL = re.compile(_N_LABEL_TEXT + r"|overall(?: n)?", re.I)
_COUNT_VALUE = re.compile(r"(?:[Nn]\s*=\s*)?(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?: \d{3})+|\d+)")
_FOOTNOTE_SUFFIX = re.compile(r"\s*(?:\^([a-zA-Z0-9*†‡§#]+)|([a-zA-Z]|[*†‡§#]+))$")
_STAT_LABEL = re.compile(r"\b(mean|sd\.?|s\.d\.?|(?:std\.?|standard)\s+deviation)(?!\w)", re.I)
_ARM_LABEL = re.compile(
    r"\b(control|comparator|placebo|test|experimental|intervention|treatment|active|"
    r"interventional|(?:arm|group)\s+[a-z0-9]+)\b", re.I,
)
_CONTROL = {"control", "comparator", "placebo"}
_PERIOD = re.compile(
    r"^(?:baseline\b|(?:day|week|month|year|visit|time(?:point)?)\s*\d|"
    r"\d+\s*[- ]?\s*(?:hours?|days?|weeks?|months?|years?)\b)", re.I,
)
_SECONDARY_STAT = re.compile(
    r"^(?:(?:(?:un)?adjusted\s+)?p(?:[\s\-\u2010-\u2015]*values?\b|(?=\s*(?:$|[\^*†‡])))|"
    r"χ\s*\^?2|η\s*\^?2|(?:chi|eta)[ -]?squared|"
    r"[tFz][ -](?:test|value|statistic)\b|(?:the )?(?:\d+\s*%\s*)?"
    r"(?:confidence interval|c\.?i\.?(?!\w))|"
    r"(?:(?:un)?adjusted\s+)?(?:treatment effect|odds ratio|risk ratio|hazard ratio|"
    r"(?:mean|median|risk|between.group|standard deviation) difference|difference\b))", re.I,
)
_IDENTIFIER_LABEL = re.compile(r"(?:\bid|\bnumber|#)\s*$", re.I)
Scores = tuple[dict[str, float], dict[str, float]]
Scorer = Callable[[Sequence[Chunk], Sequence[Chunk], Mapping[str, str]], Scores]


@dataclass(frozen=True)
class Subtable:
    """IDs refer to original source nodes. Column and row indices are zero-based."""

    grid_id: str
    table_short_id: str
    subtable_id: str
    row_indices: tuple[int, ...]
    col_indices: tuple[int, ...]
    value_cell_ids: tuple[str, ...]
    required_context_ids: tuple[str, ...]
    evidence_link_ids: tuple[str, ...]  # Locally bound footnote source IDs.
    covered_slots: tuple[str, ...]  # Explicit value roles present in this slice.
    missing_roles: tuple[str, ...]  # Table-level roles absent from the slice.
    search_text: str
    rendered_text: str
    rendered_tokens: int
    cell_coords: frozenset[tuple[int, int]] = frozenset()
    note_short_ids: frozenset[str] = frozenset()
    ocr_blank_kinds: tuple[tuple[str, str | None], ...] = ()
    value_coords: frozenset[tuple[int, int]] = frozenset()
    row_cluster: tuple[int, ...] = ()
    deferred_statistics: bool = False


@dataclass(kw_only=True)
class SubtableChunk(Chunk):
    subtable: Subtable
    grid_index: int

    @property
    def table_short_id(self) -> str:
        return self.short_ids[0]

    @property
    def row_indices(self) -> tuple[int, ...]:
        return self.subtable.row_indices

    @property
    def value_cell_ids(self) -> tuple[str, ...]:
        return self.subtable.value_cell_ids


def _run_indices(runs: Sequence[str]) -> set[int]:
    indices = set()
    for run in runs:
        first, _, last = run.partition("-")
        indices.update(range(int(first), int(last or first) + 1))
    return indices


def _grid_projection(grid: Mapping[str, Any], coords: set[tuple[int, int]] | frozenset,
                     keep_external_refs: bool = True) -> dict[str, Any]:
    rows_by_col: dict[int, set[int]] = defaultdict(set)
    cols_by_row: dict[int, set[int]] = defaultdict(set)
    for r, c in coords:
        rows_by_col[c].add(r)
        cols_by_row[r].add(c)

    def surviving(refs: Sequence[Any]) -> list[Any]:
        return [ref for ref in refs if (
            tuple(ref) in coords if isinstance(ref, (tuple, list)) else keep_external_refs
        )]

    out = {
        "rows": grid["rows"], "cols": grid["cols"],
        "cells": [cell for cell in grid["cells"] if (cell["r"], cell["c"]) in coords],
    }
    for key, anchor, runs, axis in (
        ("col_headers", "c", "rows", rows_by_col),
        ("row_headers", "r", "cols", cols_by_row),
    ):
        kept = []
        for binding in grid.get(key, ()):
            indices = _run_indices(binding[runs]) & axis.get(binding[anchor], set())
            refs = surviving(binding["hdr"])
            if indices and refs:
                kept.append({anchor: binding[anchor], runs: _compress_runs(indices), "hdr": refs})
        if kept:
            out[key] = kept
    overrides = []
    for binding in grid.get("explicit_headers", ()):
        if tuple(binding["rc"]) in coords and (refs := surviving(binding["explicit"])):
            overrides.append({"rc": binding["rc"], "explicit": refs})
    if overrides:
        out["explicit_headers"] = overrides
    return out


def _raw_header_edges(grid: Mapping[str, Any]) -> dict[tuple[int, int], set[tuple[int, int]]]:
    edges: dict[tuple[int, int], set[tuple[int, int]]] = defaultdict(set)
    for field, runs in (("col_headers", "rows"), ("row_headers", "cols")):
        for binding in grid.get(field, ()):
            refs = {tuple(ref) for ref in binding["hdr"] if isinstance(ref, (list, tuple))}
            for i in _run_indices(binding[runs]):
                rc = (i, binding["c"]) if runs == "rows" else (binding["r"], i)
                edges[rc].update(refs)
    for binding in grid.get("explicit_headers", ()):
        edges[tuple(binding["rc"])].update(
            tuple(ref) for ref in binding["explicit"] if isinstance(ref, (list, tuple))
        )
    return edges


def _label_role(text: str, pattern: re.Pattern[str]) -> tuple[str, str] | None:
    match = pattern.search(text)
    if match is None:
        return None
    scope = " ".join((text[:match.start()] + " " + text[match.end():]).strip(" ():-").split())
    return match[0].casefold(), scope.casefold()


def _paired_rows(left: Sequence[CanonicalCell], right: Sequence[CanonicalCell]) -> bool:
    """Require complementary labels in the same stub column and comparable value columns."""
    shared_values = (
        {c.col for c in left if c.is_numeric_data or c.is_ocr_blank}
        & {c.col for c in right if c.is_numeric_data or c.is_ocr_blank}
    )
    if not shared_values:
        return False
    last_value = max(shared_values)
    left_stubs = {c.col: c.norm_text for c in left if c.col < last_value}
    right_stubs = {c.col: c.norm_text for c in right if c.col < last_value}
    for col in sorted(left_stubs.keys() & right_stubs.keys()):
        # A differing upstream stub identifies a different outcome/period.
        if any(right_stubs[c] and left_stubs[c] != right_stubs[c] for c in left_stubs.keys() & right_stubs.keys() if c < col):
            continue
        if any(_ARM_HEADER_RE.search(header) for cell in (*left, *right) if cell.col == col for header in cell.top_header_path):
            if complementary_arm_markers(left_stubs[col], right_stubs[col], allow_short=True):
                return True
        for pattern in (_STAT_LABEL, _ARM_LABEL):
            a = _label_role(left_stubs[col], pattern)
            b = _label_role(right_stubs[col], pattern)
            if not a or not b or a[1] != b[1]:
                continue
            if pattern is _STAT_LABEL and ((a[0] == "mean") != (b[0] == "mean")):
                return True
            if pattern is _ARM_LABEL and (
                ((a[0] in _CONTROL) != (b[0] in _CONTROL))
                or (a[0] != b[0] and a[0].split()[0] == b[0].split()[0] and " " in a[0])
            ):
                return True
    return False


def _bound_footnote_suffix(cell: CanonicalCell, notes: Mapping[str, Mapping[str, Any]]) -> int | None:
    match = _FOOTNOTE_SUFFIX.search(cell.norm_text)
    if match is not None:
        marker = match[1] or match[2]
        if any(notes[nid]["marker"] == marker for nid in cell.footnote_ids if nid in notes):
            return match.start()
    return None


def _count_only(cells: Sequence[CanonicalCell], notes: Mapping[str, Mapping[str, Any]]) -> bool:
    """Require at least one count and reject every numeric-looking non-count."""
    found_count = False
    for cell in cells:
        # The canonical parser can miss comparisons, slash rates, and malformed inline N.
        if not (cell.is_numeric_data or cell.scope.value_role == "analysis_n" or re.search(r"\d", cell.norm_text)):
            continue
        value = cell.norm_text
        if not _COUNT_VALUE.fullmatch(value):
            suffix = _bound_footnote_suffix(cell, notes)
            if suffix is None or not _COUNT_VALUE.fullmatch(value[:suffix].rstrip()):
                return False
        found_count = True
    return found_count


class _Grid:
    def __init__(self, table: CanonicalTable, wrap: Mapping[str, Any]) -> None:
        self.table = table
        self.wrap = wrap
        self.compact = wrap["tables"][table.grid_index if len(wrap["tables"]) > 1 else 0]
        self.cells = {(c.row, c.col): c for c in table.cells}
        self.compact_cells = {(c["r"], c["c"]): c for c in self.compact["cells"]}
        self.by_id = {c.node_id: (c.row, c.col) for c in table.cells}
        self.by_row: dict[int, list[CanonicalCell]] = defaultdict(list)
        for c in table.cells:
            self.by_row[c.row].append(c)
        self.top_rows = set(table.inferred_header_rows) | {c.row for c in table.cells if c.row_group in _TOP}
        self.sections = {c.row for c in table.cells if c.row_group == "subheader"}
        # An unmarked second header tier can sit below an explicit merged header.
        for row in range(max(self.top_rows, default=-1) + 1, table.row_count):
            nonempty = [c for c in self.by_row[row] if c.raw_text]
            if not self.top_rows or len(nonempty) < 2 or any(c.col == 0 or c.is_numeric_data for c in nonempty):
                break
            self.top_rows.add(row)

        def arm_header_shape(row: int) -> tuple[tuple[int, int], ...]:
            return tuple(sorted((c.col, c.colspan) for c in self.by_row[row]
                                if c.colspan > 1 and _ARM_LABEL.search(c.norm_text)))

        self.arm_header_shapes = {r: arm_header_shape(r) for r in self.by_row}
        arm_shapes = {shape for r in self.top_rows if len(shape := self.arm_header_shapes.get(r, ())) >= 2}
        self.sections.update(
            r for r in self.by_row.keys() - self.top_rows if self.arm_header_shapes[r] in arm_shapes
        )
        self.notes = {n["node_id"]: n for n in table.notes}
        self.denominator_rows = {
            row for row, cells in self.by_row.items()
            if row not in self.top_rows
            and any(c.col == 0 and self.is_denominator_label(c, _N_ROW_LABEL) for c in cells)
            and _count_only([c for c in cells if c.col > 0], self.notes)
        }
        self.fixed_rows = self.top_rows | self.denominator_rows
        self.body_rows = sorted(set(self.by_row) - self.fixed_rows - self.sections)
        self.body_row_set = set(self.body_rows)
        self.stubs = {0} | {
            col for c in table.cells if c.row in self.body_row_set
            for nid in c.left_header_ids if nid in self.by_id
            for row, col in [self.by_id[nid]] if row not in self.sections
        }
        self.column_paths = {
            col: tuple(c for row in sorted(self.top_rows) for c in self.by_row[row]
                       if c.raw_text and c.col <= col < c.col + c.colspan)
            for col in range(table.col_count)
        }
        self.edges = _raw_header_edges(self.compact)
        for c in table.cells:
            self.edges[(c.row, c.col)].update(
                self.by_id[nid] for nid in (*c.left_header_ids, *c.top_header_ids) if nid in self.by_id
                and not (c.row in self.denominator_rows and self.by_id[nid][0] in self.sections)
            )
        self.wide_notes = {
            n["node_id"] for n in table.notes
            if not n["marker"] or any(p.search(n["text"]) for _, p in ANALYSIS_POP_PATTERNS)
        }
        self.active_sections: dict[int, int] = {}
        section = -1
        for r in range(self.table.row_count):
            if r in self.sections:
                section = r
            self.active_sections[r] = section
        # A body identifier row supplies column context for its own section.
        self.identifier_rows: dict[int, set[int]] = defaultdict(set)
        if len(arm_shapes) == 1:
            arm_shape, = arm_shapes
            arm_cols = {col for start, span in arm_shape for col in range(start, start + span)}
            if all(len(self.column_paths.get(col, ())) == 1 for col in arm_cols):
                for row in self.body_rows:
                    if any(c.col not in arm_cols and _IDENTIFIER_LABEL.search(c.norm_text)
                           for c in self.by_row[row]):
                        self.identifier_rows[self.active_sections[row]].add(row)
        self.identifier_row_set = set().union(*self.identifier_rows.values())
        self.body_rows = [row for row in self.body_rows if row not in self.identifier_row_set]
        self.body_row_set.difference_update(self.identifier_row_set)
        self.active_identifiers = {
            row: frozenset(self.identifier_rows.get(self.active_sections[row])
                           or self.identifier_rows.get(-1, ())) for row in self.body_rows
        }
        denominators = {
            col for col, path in self.column_paths.items() if len(path) == 1
            and path[0].colspan == 1 and self.is_denominator_label(path[0], _N_LABEL)
            and _count_only([c for r in self.body_rows if (c := self.cells.get((r, col)))], self.notes)
        }
        self.stub_cols = self.stubs | (denominators if len(denominators) == 1 else set())
        self.numeric_body_cols = {
            row: {c.col for c in self.by_row[row] if c.is_numeric_data}
            for row in self.body_rows
        }
        self.roles = {c.scope.value_role for c in table.cells
                      if c.is_numeric_data and c.row not in self.identifier_row_set}
        span_edges = {
            r for c in self.table.cells
            for r in range(c.row, min(c.row + c.rowspan, self.table.row_count) - 1)
        }
        pair_edges = {
            r for r in self.body_rows if r + 1 in self.body_row_set
            and self.active_sections[r] == self.active_sections[r + 1]
            and _paired_rows(self.by_row[r], self.by_row[r + 1])
        }
        edges = span_edges | pair_edges
        self.atomic_rows: dict[int, frozenset[int]] = {}
        for first in sorted(edges):
            if first - 1 in edges:
                continue
            last = first
            while last in edges:
                last += 1
            group = frozenset(range(first, last + 1))
            self.atomic_rows.update(dict.fromkeys(group, group))

    def is_denominator_label(self, cell: CanonicalCell, pattern: re.Pattern[str]) -> bool:
        if pattern.fullmatch(cell.norm_text.strip(" .:()")):
            return True
        suffix = _bound_footnote_suffix(cell, self.notes)
        if suffix is None:
            return False
        # The source can flatten a bare marker after uppercase N (e.g. Na).
        base = cell.norm_text[:suffix].rstrip()
        return base == "N" or (base == "n" and cell.norm_text[suffix:].lstrip().startswith("^"))

    def clusters(self) -> list[tuple[tuple[int, ...], frozenset[int]]]:
        """Group atomic row clusters by their active body section."""
        groups: list[tuple[tuple[int, ...], frozenset[int]]] = []
        remaining = set(self.by_row) - self.top_rows
        for start in sorted(remaining):
            if start not in remaining:
                continue
            rows = tuple(sorted(self.atomic_rows.get(start, {start})))
            remaining.difference_update(rows)
            if set(rows) <= self.fixed_rows:
                continue
            sections = frozenset(self.active_sections[r] for r in rows if self.active_sections[r] >= 0)
            # Standalone section labels and identifiers travel with their body rows.
            if len(rows) == 1:
                if start in self.sections and any(self.active_sections[r] == start for r in self.body_rows):
                    continue
                if start in self.identifier_row_set and any(start in ids for ids in self.active_identifiers.values()):
                    continue
            groups.append((rows, sections))
        return groups

    def comparison_columns(
        self, cols: set[int], *, sections: frozenset[int] | None = None,
    ) -> tuple[list[set[int]], set[int]]:
        """Derive indivisible comparisons and explicitly labelled secondary statistics."""
        branches: dict[str, tuple[CanonicalCell, set[int]]] = {}
        unnamed = set()
        secondary = set()
        for col in sorted(cols - self.stub_cols):
            path = self.column_paths[col]
            if not path:
                unnamed.add(col)
            elif _SECONDARY_STAT.search(path[0].norm_text):
                secondary.add(col)
            else:
                branches.setdefault(path[0].node_id, (path[0], set()))[1].add(col)
        if not branches:
            return [cols], set()
        if len(branches) >= 2 and all(
            len(branch) >= 2 and _PERIOD.search(header.norm_text)
            for header, branch in branches.values()
        ):
            return [self.stub_cols | unnamed | branch for _, branch in branches.values()], secondary

        arms = [branch for header, branch in branches.values() if _ARM_LABEL.search(header.norm_text)]
        if len(arms) >= 2 and len(arms) == len(branches) and not any(
            c.is_numeric_data for row in self.body_rows for c in self.by_row[row] if c.col in unnamed
        ):
            corresponding = self.corresponding_columns(arms, sections=sections)
            if corresponding:
                return [self.stub_cols | unnamed | group for group in corresponding], secondary
        if self.identifier_rows:
            return [cols], set()
        return [cols - secondary], secondary

    def corresponding_columns(
        self, arms: list[set[int]], *, sections: frozenset[int] | None = None,
    ) -> list[set[int]]:
        """Align matching subheaders or column identifiers printed in the body."""
        arm_columns = set().union(*arms)
        identifiers = {}
        use_body_ids = all(len(self.column_paths[col]) == 1 for col in arm_columns)
        if use_body_ids:
            shape = tuple(sorted((min(arm), len(arm)) for arm in arms))
            if any(layout and layout != shape for row, layout in self.arm_header_shapes.items()
                   if row in self.top_rows or (row in self.sections and (sections is None or row in sections))):
                return []
            first_rows = {}
            for row in self.body_rows:
                section = self.active_sections[row]
                if sections is None or section in sections:
                    first_rows.setdefault(section, row)
            for first_row in first_rows.values():
                rows = self.active_identifiers[first_row]
                if len(rows) != 1:
                    return []
                row, = rows
                local_ids = {c.col: c.norm_text.casefold() for c in self.by_row[row]
                             if c.col in arm_columns and c.norm_text and c.colspan == c.rowspan == 1}
                if row >= first_row or local_ids.keys() != arm_columns or (identifiers and local_ids != identifiers):
                    return []
                identifiers = local_ids
        metrics: list[dict[tuple[str, ...], set[int]]] = []
        for arm in arms:
            groups: dict[tuple[str, ...], set[int]] = defaultdict(set)
            for col in sorted(arm):
                path = self.column_paths[col][1:]
                key = tuple(c.norm_text.casefold() for c in path)
                if not key and col not in identifiers:
                    return []
                if not key:
                    key = (identifiers[col],)
                if use_body_ids and key in groups:
                    return []
                groups[key].add(col)
            metrics.append(groups)
        keys = metrics[0].keys()
        if any(groups.keys() != keys for groups in metrics):
            return []
        # A nested denominator may apply to more than one metric. Keep the full
        # arm block when header paths do not determine its local scope.
        if any(self.is_denominator_label(cell, _N_LABEL)
               for col in arm_columns for cell in self.column_paths[col][1:]):
            return []
        return [set().union(*(groups[key] for groups in metrics)) for key in keys]

    def single_numeric_rows(self, value_coords: frozenset[tuple[int, int]]) -> set[int]:
        """Find body rows projected from multiple numeric values down to one."""
        retained = Counter(
            row for row, col in value_coords if col in self.numeric_body_cols.get(row, ())
        )
        return {row for row, count in retained.items() if count == 1 and len(self.numeric_body_cols[row]) > 1}

    def make(
        self, rows: set[int], cols: set[int], *, intact: bool = False,
        row_cluster: tuple[int, ...] = (),
    ) -> Subtable:
        def row_coords(row_ids):
            return {
                (c.row, c.col) for r in row_ids for c in self.by_row.get(r, ())
                if any(col in cols for col in range(c.col, c.col + c.colspan))
            }

        closure_rows = rows | {r for row in rows for r in self.atomic_rows.get(row, ())}
        closure_rows.update(
            identifier for row in closure_rows & self.body_row_set
            for identifier in self.active_identifiers[row]
        )
        coords = row_coords(closure_rows)
        value_coords = frozenset(
            (r, c) for r, c in coords if r in self.body_row_set
            and (c not in self.stubs or self.cells[r, c].is_numeric_data or self.cells[r, c].is_ocr_blank)
        )
        pending = list(coords)
        while pending:
            rc = pending.pop()
            for hdr in self.edges[rc] - coords:
                if hdr in self.compact_cells:
                    atomic = self.atomic_rows.get(hdr[0], frozenset())
                    added = ({hdr} | row_coords(atomic - closure_rows)) - coords
                    closure_rows.update(atomic)
                    coords.update(added)
                    pending.extend(added)
        selected = [self.cells[rc] for rc in sorted(coords)]
        # Keep structural rows in row_indices even when they contain only spanning slots.
        closure_rows.update(r for r, _ in coords)
        refs = self.wide_notes | {nid for c in selected for nid in c.footnote_ids}
        notes = frozenset(n["short_id"] for n in self.table.notes if intact or n["node_id"] in refs)
        notes_out = [n for n in self.wrap.get("notes", ()) if intact or n["id"] in notes]
        compact = {**self.wrap, "tables": [self.compact if intact else _grid_projection(self.compact, coords)],
                   "notes": notes_out}
        rendered = serialize_table_coord_row(compact, row_subset=None if intact else closure_rows)
        values = [self.cells[rc] for rc in sorted(value_coords)]
        value_ids = {c.node_id for c in values}
        required = [c.node_id for c in selected if c.node_id not in value_ids]
        required.extend(nid for nid in self.notes if intact or nid in refs)
        roles = {c.scope.value_role for c in selected
                 if c.is_numeric_data and c.row not in self.identifier_row_set}
        headers = [c.raw_text for c in selected if c.row in self.top_rows]
        col_paths = [p for c in values for p in c.top_header_path]
        sections = [c.raw_text for c in selected if c.row in self.sections]
        row_text = [" | ".join(c.raw_text for c in selected if c.row == r and c.raw_text)
                    for r in sorted(closure_rows - self.top_rows - self.sections)]
        row_paths = [p for c in values for p in c.left_header_path]
        search = "\n".join(filter(None, (
            self.table.section_path, self.table.label, self.table.caption,
            " | ".join(dict.fromkeys(filter(None, sections))),
            " | ".join(dict.fromkeys(filter(None, (*headers, *col_paths)))),
            " | ".join(dict.fromkeys(row_paths)),
            *row_text, *(n["text"] for n in notes_out),
        )))
        return Subtable(
            self.table.grid_id, self.table.short_table_id, "", tuple(sorted(closure_rows)),
            tuple(sorted(cols | {c for _, c in coords})), tuple(c.node_id for c in values),
            tuple(dict.fromkeys(required)), tuple(nid for nid in self.notes if nid in refs),
            tuple(sorted(roles)), tuple(sorted(self.roles - roles)), search, rendered,
            count_tokens(rendered), frozenset(coords), notes,
            tuple((c.node_id, self.compact_cells[(c.row, c.col)].get("blank_kind", c.ocr_flags.get("blank_kind")))
                  for c in selected if c.is_ocr_blank),
            value_coords, row_cluster,
        )


def decompose_table_to_subtables(
    canon_table: CanonicalTable, tw_compact: Mapping[str, Any], *,
    small_table_max_tokens: int = 1000, subtable_target_tokens: int = 550,
) -> list[Subtable]:
    """Pack atomic row clusters first, then slice whole column comparisons.

    The slice target is soft for indivisible closures. The packer enforces the
    hard context budget on the final serialization.
    """
    if small_table_max_tokens < 0 or subtable_target_tokens <= 0:
        raise ValueError("Table thresholds must be nonnegative and the slice target must be positive")
    grid = _Grid(canon_table, tw_compact)
    cols = set(range(canon_table.col_count))
    intact = grid.make(set(range(canon_table.row_count)), cols, intact=True)
    parts: list[Subtable] = []

    clusters = grid.clusters()
    if intact.rendered_tokens <= small_table_max_tokens or not clusters:
        parts.append(intact)
    else:
        pending_rows: set[int] = set()
        pending_sections: frozenset[int] = frozenset()
        pending: Subtable | None = None
        comparisons_by_section = {}
        for cluster, sections in clusters:
            rows = grid.fixed_rows | set(cluster) | sections
            single = grid.make(rows, cols, row_cluster=cluster)
            if pending is not None:
                if sections == pending_sections and single.rendered_tokens <= subtable_target_tokens:
                    merged = grid.make(pending_rows | rows, cols)
                    if merged.rendered_tokens <= subtable_target_tokens:
                        pending, pending_rows = merged, pending_rows | rows
                        continue
                parts.append(pending)
            pending = None
            if single.rendered_tokens > subtable_target_tokens:
                active_sections = frozenset(grid.active_sections[row] for row in cluster)
                if active_sections not in comparisons_by_section:
                    comparisons_by_section[active_sections] = grid.comparison_columns(cols, sections=active_sections)
                comparisons, statistics = comparisons_by_section[active_sections]
                if len(comparisons) > 1 or statistics:
                    projections = [grid.make(rows, group, row_cluster=cluster) for group in comparisons]
                    if any(grid.single_numeric_rows(part.value_coords) for part in projections):
                        # Keep the entire atomic cluster when blanks or a column split
                        # leave any projected body row with a lone numeric value.
                        parts.append(single)
                    else:
                        parts.extend({part.cell_coords: part for part in projections}.values())
                        if statistics:
                            parts.append(replace(single, deferred_statistics=True))
                else:
                    parts.append(single)
            else:
                pending, pending_rows, pending_sections = single, rows, sections
        if pending is not None:
            parts.append(pending)
    prefix = f"{canon_table.short_table_id}:g{canon_table.grid_index}"
    return [replace(part, subtable_id=f"{prefix}:sub{i}") for i, part in enumerate(parts, 1)]


def build_dual_subtable_chunks(
    bundle: PaperBundle, canon_doc: Mapping[str, Any], *,
    small_table_max_tokens: int = 1000, subtable_target_tokens: int = 550,
) -> PaperBundle:
    """Keep the table index and add searchable views of decomposed grids."""
    tables: dict[str, list[CanonicalTable]] = defaultdict(list)
    for table in canon_doc["tables"]:
        tables[table.short_table_id].append(table)
    chunks = list(bundle.chunks)
    for chunk in bundle.chunks:
        if chunk.kind != "table" or not chunk.table_compact:
            continue
        for table in tables[chunk.short_ids[0]]:
            parts = decompose_table_to_subtables(
                table, chunk.table_compact, small_table_max_tokens=small_table_max_tokens,
                subtable_target_tokens=subtable_target_tokens,
            )
            if len(parts) == 1 and parts[0].rendered_text == chunk.payload_text:
                continue  # A compact table already has a lossless, searchable entry.
            for part in parts:
                chunks.append(SubtableChunk(
                    part.subtable_id, "subtable", chunk.section_role, chunk.section_path,
                    chunk.order_index, part.search_text, part.rendered_text, part.rendered_tokens,
                    tuple(dict.fromkeys((table.table_wrap_id, *part.required_context_ids, *part.value_cell_ids))),
                    chunk.short_ids, subtable=part, grid_index=table.grid_index,
                ))
    return replace(bundle, chunks=chunks)


def _candidate_bm25(base: OkapiBM25, candidates: Sequence[Chunk]) -> OkapiBM25:
    """Reuse the base IDF and average length with candidate term frequencies."""
    if list(candidates) == base.chunks:
        return base
    index = copy(base)
    base_stats = {ch.chunk_id: (tf, length) for ch, tf, length in
                  zip(base.chunks, base.doc_tf, base.doc_len)}
    index.chunks = list(candidates)
    index.doc_tokens = []
    index.doc_tf = []
    index.doc_len = []
    for ch in candidates:
        if ch.chunk_id in base_stats:
            tf, length = base_stats[ch.chunk_id]
        else:
            tokens = tokenize_lexical(ch.search_text)
            tf, length = Counter(tokens), len(tokens)
        index.doc_tf.append(tf)
        index.doc_len.append(length)
    return index


def _bm25_scores(index: OkapiBM25, queries: Mapping[str, str]) -> Scores:
    outcome = index.score(queries["q_outcome"])
    design = index.score(queries["q_design"])
    rank_outcome = sorted((cid for cid, score in outcome.items() if score > 0), key=outcome.__getitem__, reverse=True)
    rank_design = sorted((cid for cid, score in design.items() if score > 0), key=design.__getitem__, reverse=True)
    fused = rrf_fuse([(0.7, rank_outcome), (0.3, rank_design)])
    return {cid: fused.get(cid, 0.0) for cid in outcome}, design


def _ranking_inputs(
    base: Sequence[Chunk], candidates: Sequence[Chunk], queries: Mapping[str, str],
    scorer_fn: Scorer | None,
) -> tuple[Scores, Scores]:
    same_view = list(candidates) == list(base)
    if scorer_fn is None:
        index = OkapiBM25(base)
        base_scores = _bm25_scores(index, queries)
        joint_scores = _bm25_scores(_candidate_bm25(index, candidates), queries) if not same_view else base_scores
    else:
        base_scores = scorer_fn(base, base, queries)
        joint_scores = scorer_fn(base, candidates, queries) if not same_view else base_scores
    return base_scores, joint_scores


def _active_candidates(chunks: Sequence[Chunk]) -> list[Chunk]:
    decomposed = {ch.table_short_id for ch in chunks if isinstance(ch, SubtableChunk)}
    return [ch for ch in chunks if ch.kind != "table" or ch.short_ids[0] not in decomposed]


@dataclass(frozen=True)
class _Block:
    order: int
    text: str
    node_ids: tuple[str, ...] = ()


def _block(chunk: Chunk) -> _Block:
    return _Block(chunk.order_index, chunk.payload_text, chunk.node_ids)


def _context(blocks: Mapping[str, _Block]) -> str:
    return "\n\n".join(b.text for b in sorted(blocks.values(), key=lambda b: b.order))


def _merged_table(parent: Chunk, chunks: Sequence[SubtableChunk]) -> _Block:
    if len(chunks) == 1:
        return _block(chunks[0])
    coords_by_grid: dict[int, set[tuple[int, int]]] = defaultdict(set)
    notes = set()
    for chunk in chunks:
        coords_by_grid[chunk.grid_index].update(chunk.subtable.cell_coords)
        notes.update(chunk.subtable.note_short_ids)
    compact = parent.table_compact
    merged = {
        **compact,
        "tables": [_grid_projection(compact["tables"][i], coords) for i, coords in sorted(coords_by_grid.items())],
        "notes": [n for n in compact["notes"] if n["id"] in notes],
    }
    return _Block(
        parent.order_index, serialize_table_coord_row(merged),
        tuple(dict.fromkeys(nid for chunk in chunks for nid in chunk.node_ids)),
    )


def _pack_subtables(
    bundle: PaperBundle, candidates: Sequence[Chunk], base_scores: Scores, joint_scores: Scores,
    budget: int, methods_min_chunks: int,
) -> tuple[dict[str, _Block], list[str], dict[str, list[SubtableChunk]], list[str]]:
    base_chunks = [ch for ch in bundle.chunks if ch.kind != "subtable"]
    subtable_chunks = [ch for ch in bundle.chunks if isinstance(ch, SubtableChunk)]
    outcome, design = base_scores
    joint_outcome, _ = joint_scores
    parents = {ch.short_ids[0]: ch for ch in base_chunks if ch.kind == "table"}
    children: dict[str, list[SubtableChunk]] = defaultdict(list)
    for ch in subtable_chunks:
        children[ch.table_short_id].append(ch)
    ordered_base = sorted(base_chunks, key=lambda ch: (-outcome.get(ch.chunk_id, 0.0), ch.order_index))
    base_rank = {ch.chunk_id: rank for rank, ch in enumerate(ordered_base)}
    priorities = {cid: (rank, 0, rank, 0.0) for cid, rank in base_rank.items()}
    # A matching cluster substitutes for its parent at the parent's base rank.
    # Subsequent clusters yield a rank per cluster, regardless of slice count.
    for tid, slices in children.items():
        clusters: dict[tuple[int, tuple[int, ...]], list[SubtableChunk]] = defaultdict(list)
        for ch in slices:
            key = ch.grid_index, ch.subtable.row_cluster or ch.row_indices
            clusters[key].append(ch)
        cluster_order = sorted(
            clusters.values(),
            key=lambda peers: -max(joint_outcome.get(ch.chunk_id, 0.0) for ch in peers),
        )
        parent_rank = base_rank[parents[tid].chunk_id]
        for offset, peers in enumerate(cluster_order):
            for ch in peers:
                local_score = joint_outcome.get(ch.chunk_id, 0.0)
                deferred = ch.subtable.deferred_statistics
                priorities[ch.chunk_id] = (parent_rank + offset + deferred, 1 + deferred, parent_rank, -local_score)
    ranked = sorted(candidates, key=lambda ch: (*priorities[ch.chunk_id], ch.order_index))
    blocks = {"title": _Block(-1, f"[Title | PMID{bundle.pmid}] {bundle.title_text}")}
    picked: list[str] = []
    selected_slices: dict[str, list[SubtableChunk]] = defaultdict(list)

    def try_add(ch: Chunk) -> bool:
        if ch.chunk_id in picked:
            return True
        if isinstance(ch, SubtableChunk):
            tid = ch.table_short_id
            peers = [*selected_slices[tid], ch]
            key, block = tid, _merged_table(parents[tid], peers)
            if key in blocks and block.text == blocks[key].text:
                return False
        else:
            key = ch.short_ids[0] if ch.kind == "table" else ch.chunk_id
            block = _block(ch)
        if count_tokens(_context({**blocks, key: block})) > budget:
            return False
        blocks[key] = block
        if isinstance(ch, SubtableChunk):
            selected_slices[tid].append(ch)
        picked.append(ch.chunk_id)
        return True

    methods = sorted(
        (ch for ch in ranked if ch.kind == "prose" and ch.section_role == "Methods"),
        key=lambda ch: (-design.get(ch.chunk_id, 0.0), ch.order_index),
    )
    for ch in methods:
        if len(picked) >= methods_min_chunks:
            break
        try_add(ch)

    for ch in ranked:
        if try_add(ch) and ch.kind in {"table", "subtable"}:
            tid = ch.short_ids[0]
            citing = next((p for p in ranked if p.kind == "prose" and tid in p.xref_targets), None)
            if citing is not None:
                try_add(citing)
    return blocks, picked, selected_slices, [ch.chunk_id for ch in ranked]


def _linked_blocks(
    blocks: dict[str, _Block], slices: Mapping[str, Sequence[SubtableChunk]],
    bundle: PaperBundle, canon_doc: Mapping[str, Any], total_budget: int, prompt_overhead: int,
) -> tuple[dict[str, _Block], list[str]]:
    budget = total_budget - prompt_overhead
    table_keys = {ch.short_ids[0] for ch in bundle.chunks if ch.kind == "table"} & blocks.keys()
    methods_keys = {ch.chunk_id for ch in bundle.chunks if ch.kind == "prose" and ch.section_role == "Methods"}
    pinned = {key: block for key, block in blocks.items()
              if key in table_keys or key in methods_keys or key == "title"}
    pinned_ids = {nid for block in pinned.values() for nid in block.node_ids}
    selected_ids = {nid for parts in slices.values() for ch in parts for nid in ch.value_cell_ids}
    target_rcs = set()
    for table in canon_doc["tables"]:
        tid = table.short_table_id
        if tid not in table_keys:
            continue
        for cell in table.cells:
            if tid not in slices or cell.node_id in pinned_ids:
                pinned_ids.add(cell.node_id)
            if (tid not in slices or cell.node_id in selected_ids) and (
                cell.is_numeric_data and cell.scope.value_role not in {"p_value", "ci", "analysis_n"}
            ):
                selected_ids.add(cell.node_id)
                target_rcs.add((tid, cell.row, cell.col))
    if not target_rcs:
        return blocks, []

    linked = link_document_cells(canon_doc, target_rcs=target_rcs)["links"]
    # Restrict again by source ID because otherwise multi-grid coordinate collisions
    # can expose an unselected cell. Unresolved candidates cannot add evidence.
    active = [
        rec for rec in linked if rec["value_source_id"] in selected_ids
        and rec["verdict"] == "confirmed" and rec["evidence_source_ids"]
    ]
    if not active:
        return blocks, []
    rank_by_value = {}
    for rank, part in enumerate(ch for chunks in slices.values() for ch in chunks):
        for nid in part.value_cell_ids:
            rank_by_value.setdefault(nid, rank)
    active.sort(key=lambda rec: rank_by_value.get(rec["value_source_id"], len(rank_by_value)))

    # Offer only actual evidence paragraphs with their original IDs. Use whole,
    # contiguous paragraphs for new evidence, including text split by the chunker.
    needed = {nid for rec in active for nid in rec["evidence_source_ids"]}
    evidence: dict[str, tuple[str, _Block]] = {
        p["node_id"]: (p["short_id"], _Block(
            next((ch.order_index for ch in bundle.chunks if ch.kind == "prose" and p["node_id"] in ch.node_ids),
                 len(bundle.chunks)),
            f"[{p['section_path']} | {p['short_id']}]\n[{p['short_id']}] {p['text']}",
            (p["node_id"],),
        )) for p in canon_doc["paragraphs"] if p["node_id"] in needed
    }
    cell_short_ids = {}
    for table in canon_doc["tables"]:
        for note in table.notes:
            if note["node_id"] in needed:
                evidence.setdefault(note["node_id"], (note["short_id"], _Block(
                    len(bundle.chunks), f"[{note['short_id']}] {note['text']}", (note["node_id"],),
                )))
        for cell in table.cells:
            if cell.node_id in needed:
                cell_short_ids[cell.node_id] = cell.short_id
            if cell.node_id in needed - pinned_ids:
                path = " | ".join(dict.fromkeys(filter(None, (
                    table.label, table.caption, *cell.left_header_path, *cell.top_header_path, cell.raw_text,
                ))))
                evidence.setdefault(cell.node_id, (cell.short_id, _Block(
                    len(bundle.chunks), f"[Linked Table Evidence]\n[{cell.short_id}] {path}", (cell.node_id,),
                )))

    selected_prose = {key: block for key, block in blocks.items() if key not in pinned}
    already_present = pinned_ids | {nid for block in selected_prose.values() for nid in block.node_ids}
    kept = {key: block for key, block in selected_prose.items() if needed.intersection(block.node_ids)}
    maybe = co_pack_with_evidence_links(
        base_packed_context=_context(pinned), base_packed_node_ids=sorted(already_present),
        all_chunks_by_nid={
            nid: {"payload_text": block.text, "node_ids": (nid,), "short_id": sid}
            for nid, (sid, block) in evidence.items()
        },
        linked_records=[{**rec, "candidate_locations": []} for rec in active],
        total_budget=total_budget, prompt_overhead=prompt_overhead, annotate_links=False,
    )
    final = {**pinned, **kept}
    added_ids = []
    for entry in maybe["added_evidence"]:
        nid = entry["node_id"]
        candidate = {**final, f"evidence:{nid}": evidence[nid][1]}
        if count_tokens(_context(candidate)) <= budget:
            final = candidate
            added_ids.append(nid)
    if added_ids:
        for key, block in selected_prose.items():
            candidate = {**final, key: block}
            if count_tokens(_context(candidate)) <= budget:
                final = candidate
    else:
        final = blocks

    delivered = pinned_ids | {nid for block in final.values() for nid in block.node_ids}
    supported = [rec for rec in active if delivered.issuperset(rec["evidence_source_ids"])]
    markup = ["[Evidence Links]"]
    for line in _link_markup(supported, cell_short_ids):
        candidate = {
            **final, "evidence_links": _Block(len(bundle.chunks) + 1, "\n".join([*markup, line])),
        }
        if count_tokens(_context(candidate)) <= budget:
            final = candidate
            markup.append(line)
    return final, added_ids


def _link_markup(records: Sequence[dict[str, Any]], cell_short_ids: Mapping[str, str]) -> list[str]:
    """Expose only confirmed links with their supporting source already in the context."""
    cross_document = []
    local: dict[tuple[str, str, str, str], str] = {}
    for rec in records:
        role = rec["role"]
        if role == "analysis_denominator" and rec.get("reason") == "scoped_cross_document_denominator_matched_and_verified":
            cross_document.append(rec)
            continue
        sources = ",".join(
            cell_short_ids.get(nid, sid)
            for nid, sid in zip(rec["evidence_source_ids"], rec["evidence_short_ids"])
        )
        if sources:
            role_label = "denominator n" if role == "analysis_denominator" else "aggregation unit"
            tid = rec["value_short_id"].split(":")[0]
            local.setdefault((tid, role_label, rec["resolved_value"], sources), rec["value_short_id"])
    lines = _compact_yun_link_markup(cross_document).splitlines()[1:]
    for (_, role, value, sources), example in list(local.items())[:4]:
        lines.append(f"  {example} {role}={value} <- [{sources}]")
    return lines


def _packed(
    bundle: PaperBundle, blocks: Mapping[str, _Block], selected: Sequence[str], ranked: Sequence[str],
    total_budget: int, prompt_overhead: int,
) -> dict[str, Any]:
    context = _context(blocks)
    cells = delivered_cells(context)
    ids = {nid for block in blocks.values() for nid in block.node_ids}
    return {
        "pmid": bundle.pmid,
        "total_budget": total_budget,
        "max_context_tokens": total_budget - prompt_overhead,
        "actual_context_tokens": count_tokens(context),
        "packed_cells": sorted(cells),
        "packed_node_ids": sorted(ids | {bundle.cell_rc_to_nid[rc] for rc in cells if rc in bundle.cell_rc_to_nid}),
        "selected_chunk_ids": list(selected),
        "ranked_chunk_ids": list(ranked),
        "context_text": context,
    }


def pack_3way_context(
    bundle: PaperBundle, canon_doc: Mapping[str, Any], queries: Mapping[str, str], *,
    total_budget: int = TOTAL_BUDGET, prompt_overhead: int = PROMPT_OVERHEAD,
    methods_min_chunks: int = 1, scorer_fn: Scorer | None = None,
) -> dict[str, dict[str, Any]]:
    """Pack all three conditions from one dual-indexed bundle and the same query.

    The scorer receives the base corpus, candidates and queries. The default
    uses shared-corpus BM25. The baseline uses the legacy table packer and its
    on-budget row fallback. Conditions 2 and 3 share the selected table cells.
    """
    budget = total_budget - prompt_overhead
    if not 256 <= budget <= MAX_CONTEXT_TOKENS or methods_min_chunks < 0:
        raise ValueError("Context capacity must be 256–3546 tokens and Methods quota nonnegative")
    base = replace(bundle, chunks=[ch for ch in bundle.chunks if ch.kind != "subtable"])
    candidates = _active_candidates(bundle.chunks)
    base_scores, joint_scores = _ranking_inputs(base.chunks, candidates, queries, scorer_fn)
    scores, design = base_scores
    cond1 = pack_context(
        base, scores, design, total_budget=total_budget, prompt_overhead=prompt_overhead,
        methods_min_chunks=methods_min_chunks, query_terms=tokenize_lexical(queries["q_outcome"]),
    )
    baseline_cells = (base.cell_rc_to_nid[rc] for rc in cond1["packed_cells"] if rc in base.cell_rc_to_nid)
    cond1["packed_node_ids"] = sorted(set(cond1["packed_node_ids"]).union(baseline_cells))
    cond1["table_outcome_scores"] = {
        ch.short_ids[0]: scores.get(ch.chunk_id, 0.0) for ch in base.chunks if ch.kind == "table"
    }
    blocks, selected, slices, ranked = _pack_subtables(
        bundle, candidates, base_scores, joint_scores, budget, methods_min_chunks,
    )
    cond2 = _packed(bundle, blocks, selected, ranked, total_budget, prompt_overhead)
    linked, added_ids = _linked_blocks(
        blocks, slices, bundle, canon_doc, total_budget, prompt_overhead,
    )
    cond3 = _packed(
        bundle, linked, [cid for cid in selected if cid not in blocks or cid in linked], ranked,
        total_budget, prompt_overhead,
    )
    cond3["added_evidence_node_ids"] = added_ids
    if cond3["packed_cells"] != cond2["packed_cells"]:
        raise AssertionError("Co-packing changed selected table coordinates")
    results = dict(zip(CONDITIONS, (cond1, cond2, cond3)))
    for condition, result in results.items():
        tokens = count_tokens(result["context_text"])
        if tokens > budget:
            raise AssertionError(f"{condition} rendered {tokens} tokens against a budget of {budget}")
    return results
