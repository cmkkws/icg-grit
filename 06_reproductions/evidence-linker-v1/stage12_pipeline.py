"""Stage 1 and 2 table rendering, retrieval indexing, and context packing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

from canonical_normalizer import blank_arm_stubs, canonicalize_document

_FROZEN_RAG_DIR = str(Path(__file__).resolve().parents[1] / "attribution-eval-v1")
if _FROZEN_RAG_DIR not in sys.path:
    sys.path.insert(0, _FROZEN_RAG_DIR)

from rag_pipeline import (
    Chunk, PaperBundle, _compress_runs, chunk_paper, clean_ws, count_tokens,
    delivered_cells, prune_table_compact, serialize_table_coord_row,
)

_SIGN = re.compile(r"[−–](?=\s*(?:\d|\.\d))")
_NUMBER = r"[<>≤≥~≈=]?\s*[+−–-]?\s*(?:\d+(?:[.,]\d+)*|\.\d+)(?:[eE][+-]?\d+)?\s*%?"
_SEPARATOR = r"(?:[,/;:±−–—-]|\bto\b)"
_NUMERIC_SERIES = rf"{_NUMBER}(?:\s*{_SEPARATOR}\s*{_NUMBER})*"
_FOOTNOTE = r"(?:\^[A-Za-z0-9]+|[*†‡§#]+)"
NUMBER_ONLY_RE_V2 = re.compile(
    rf"^\s*(?:{_NUMERIC_SERIES}(?:\s*(?:\({_NUMERIC_SERIES}\s*\)|\[{_NUMERIC_SERIES}\s*\]))*"
    rf"|\({_NUMERIC_SERIES}\s*\)|\[{_NUMERIC_SERIES}\s*\])(?:[a-z])?(?:\s*{_FOOTNOTE})*\s*$"
    rf"|^\s*{_FOOTNOTE}\s*$"
)
_ABSTRACT_DESIGN_CUE = re.compile(r"\b(?:(?:randomly|divided|assigned|patients?|groups?)\b|n\s*=)", re.I)


def _rows(grid: Mapping[str, Any]) -> dict[int, list[Mapping[str, Any]]]:
    rows: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for cell in grid.get("cells") or ():
        rows[cell["r"]].append(cell)
    return dict(sorted(rows.items()))


def _header_rows(rows: Mapping[int, Sequence[Mapping[str, Any]]]) -> set[int]:
    explicit = {r for r, cells in rows.items() if any(c.get("row_group") in {"thead", "inferred_thead"} for c in cells)}
    if explicit:
        return explicit
    inferred: set[int] = set()
    for r, cells in rows.items():
        if not all(c.get("kind") == "th" and c.get("row_group") != "subheader" for c in cells):
            break
        inferred.add(r)
    return inferred


def serialize_table_coord_row_v2(
    tw_compact: Mapping[str, Any],
    row_subset: set[int] | None = None,
    *,
    prune_non_target: bool = False,
    query_text: str = "",
    is_ocr_table: bool = False,
) -> str:
    """Normalize numeric signs and omit plain trailing blanks on subheaders."""
    is_ocr_table = is_ocr_table or bool(tw_compact.get("is_ocr_table"))
    if prune_non_target:
        tw_compact, _ = prune_table_compact(tw_compact, query_text=query_text, is_ocr_table=is_ocr_table)
    tables = []
    for grid in tw_compact.get("tables") or ():
        rows = _rows(grid)
        headers = _header_rows(rows)
        spanned_rows = {
            r for cells in rows.values() for c in cells if c.get("rs", 1) > 1
            for r in range(c["r"], c["r"] + c["rs"])
        }
        cells_out = []
        for r, cells in rows.items():
            if row_subset is not None and r not in row_subset:
                continue
            nonempty = [c for c in cells if clean_ws(c.get("text"))]
            stub_col = None
            if not is_ocr_table and r not in headers and r not in spanned_rows and len(nonempty) == 1:
                stub, = nonempty
                if stub["c"] <= 1 and not NUMBER_ONLY_RE_V2.fullmatch(clean_ws(stub.get("text"))):
                    stub_col = stub["c"]
            for c in cells:
                text = c.get("text") or ""
                if stub_col is not None and c["c"] > stub_col and not clean_ws(text) and c.get("cs", 1) == 1:
                    continue
                cells_out.append({**c, "text": _SIGN.sub("-", text)})
        tables.append({**grid, "cells": cells_out})
    rendered = serialize_table_coord_row({**tw_compact, "tables": tables}, row_subset=row_subset)
    if rendered and tw_compact.get("ocr_provenance"):
        heading, separator, body = rendered.partition("\n")
        return f"{heading} [OCR transcription]{separator}{body}"
    return rendered


def _fit_prefix(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if count_tokens(text) <= limit:
        return text
    words = list(re.finditer(r"\S+", text))
    low, high = 0, len(words)
    while low < high:
        mid = (low + high + 1) // 2
        if count_tokens(text[:words[mid - 1].end()]) <= limit:
            low = mid
        else:
            high = mid - 1
    return text[:words[low - 1].end()] if low else ""


def build_table_search_index_v2(tw_compact: Mapping[str, Any], section_path: str, max_tokens: int = 400) -> str:
    metadata = f"[{section_path} | {tw_compact.get('id', '')}]"
    label_caption = f"{tw_compact.get('label', '')}: {tw_compact.get('caption', '')}".strip(": ")
    if label_caption:
        metadata += "\n" + label_caption
    headers, labels = {}, {}
    for grid in tw_compact.get("tables") or ():
        rows = _rows(grid)
        header_rows = _header_rows(rows)
        for r, cells in rows.items():
            col0 = next((c for c in cells if c["c"] == 0), {})
            for c in sorted(cells, key=lambda c: c["c"]):
                txt = clean_ws(c.get("text"))
                if not txt:
                    continue
                if r in header_rows:
                    headers[txt] = None
                elif not NUMBER_ONLY_RE_V2.fullmatch(txt) and (
                    c["c"] == 0
                    or (c["c"] == 1 and not clean_ws(col0.get("text")))
                    or c.get("cs", 1) >= 2
                    or sum(ch.isalpha() for ch in txt) >= 2
                ):
                    labels[txt] = None
    if headers:
        metadata += "\nHeaders: " + " | ".join(headers)
    notes = "\n".join(f"Note {n.get('id', '')}: {n.get('text', '')}" for n in tw_compact.get("notes") or ())

    def render(rows: Sequence[str]) -> str:
        row_line = "Rows: " + " | ".join(rows) if rows else ""
        return "\n".join(part for part in (metadata, row_line, notes) if part)

    full = render(list(labels))
    if count_tokens(full) <= max_tokens:
        return full
    # Leave room for at least the first label when long captions or notes dominate.
    sample = next((s for s in labels if count_tokens(f"Rows: {s}") <= max_tokens), "")
    reserved = count_tokens(f"Rows: {sample}") + 2 if sample else 0
    metadata = _fit_prefix(metadata, max_tokens - reserved)
    notes = _fit_prefix(notes, min(120, max_tokens - count_tokens(metadata) - reserved - 1))
    if re.fullmatch(r"Note(?: \S+:?)?", notes.rsplit("\n", 1)[-1]):
        notes = notes.rpartition("\n")[0]
    kept = []
    for label in labels:
        if count_tokens(render([*kept, label])) <= max_tokens:
            kept.append(label)
    return _fit_prefix(render(kept), max_tokens)


def chunk_paper_v2(
    doc: Mapping[str, Any],
    body_roles: Mapping[str, str] | None = None,
    sub_roles: Mapping[str, str] | None = None,
    *,
    merge_target: int = 200,
    max_chunk_tokens: int = 450,
    sentence_overlap: int = 1,
    table_index_max_tokens: int = 400,
    include_graphic_table_stubs: bool = True,
    include_figures: bool = False,
) -> PaperBundle:
    """Reuse prose chunking, source order, and IDs from the frozen chunker."""
    wrappers: dict[str, Mapping[str, Any]] = {}
    figures_by_id = {}

    def prepare(blocks: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        prepared = []
        for block in blocks:
            if include_figures and block.get("kind") == "fig":
                figures_by_id[str(block.get("node_id") or "")] = block
                continue
            if block.get("kind") == "table-wrap":
                nid = block.get("node_id") or f"stage12:table:{len(wrappers)}"
                block = {**block, "node_id": nid}
                wrappers[nid] = block
                caption = block.get("caption")
                caption = caption.get("text") if isinstance(caption, dict) else caption
                if include_graphic_table_stubs and not block.get("tables") and block.get("status") == "graphic_table" and (
                    clean_ws(caption) or clean_ws(block.get("label"))
                    or any(clean_ws(n.get("text")) for n in block.get("notes") or ())
                ):
                    # Let the legacy traversal allocate and order this wrapper like a table.
                    block = {**block, "tables": [{}]}
            elif block.get("blocks"):
                block = {**block, "blocks": prepare(block["blocks"])}
            prepared.append(block)
        return prepared

    regions = [{**r, "blocks": prepare(r.get("blocks") or ())} for r in doc.get("regions") or ()]
    bundle = chunk_paper(
        {**doc, "regions": regions}, body_roles=body_roles, sub_roles=sub_roles,
        merge_target=merge_target, max_chunk_tokens=max_chunk_tokens, sentence_overlap=sentence_overlap,
        table_index_max_tokens=table_index_max_tokens,
    )
    for chunk in bundle.chunks:
        compact = chunk.table_compact
        if compact is None:
            continue
        wrapper = wrappers[chunk.node_ids[0]]
        if not wrapper.get("tables"):
            title = f"{compact['label']}: {compact['caption']}".strip(": ")
            prefix = f"[{compact['id']} | graphic_table] {title}".rstrip()
            note_lines = "\n".join(f"[{n['id']}] {n['text']}" for n in compact["notes"])
            image_notice = "Table body is image-only."
            prefix = _fit_prefix(prefix, 45 if note_lines else 70)
            suffix = _fit_prefix(note_lines, 80 - count_tokens(prefix + "\n" + image_notice) - 2)
            chunk.kind = "table_stub"
            chunk.payload_text = "\n".join(part for part in (prefix, image_notice, suffix) if part)
            chunk.search_text = _fit_prefix(chunk.payload_text, table_index_max_tokens)
            chunk.table_compact = None
        else:
            for grid, source in zip(compact["tables"], wrapper["tables"], strict=True):
                groups = {(c["row"], c["column"]): c.get("row_group") for c in source.get("cells") or ()}
                for cell in grid["cells"]:
                    group = groups.get((cell["r"], cell["c"]))
                    if group:
                        cell["row_group"] = group
            compact["is_ocr_table"] = bool(
                wrapper.get("ocr") or wrapper.get("status") == "ocr_parsed"
                or any(t.get("status") == "ocr_parsed" for t in wrapper["tables"])
            )
            if wrapper.get("report_ocr_provenance"):
                compact["ocr_provenance"] = wrapper["ocr"]
                compact["ocr_cell_sources"] = {
                    (cell["row"], cell["column"]): {
                        "node_id": cell["node_id"], "is_ocr_blank": not clean_ws(cell.get("text")),
                    }
                    for grid in wrapper["tables"] for cell in grid["cells"]
                }
            chunk.payload_text = serialize_table_coord_row_v2(compact)
            chunk.search_text = build_table_search_index_v2(compact, chunk.section_path, table_index_max_tokens)
        chunk.token_count = count_tokens(chunk.payload_text)
    if include_figures:
        figures = canonicalize_document(doc, body_roles=body_roles, include_figures=True)["figures"]
        for idx, fig in enumerate(figures, 1):
            nid, sid = fig["node_id"], f"f{idx}"
            bundle.nid_to_short[nid] = sid
            bundle.short_to_nid[sid] = nid
            label, caption = fig["label"], fig["caption"]
            source = fig.get("ocr") or {}
            lines = source.get("lines") or []
            if not (label or caption or lines):
                continue
            heading = f"[{sid} | {label or 'Figure'}]"
            if caption:
                heading += f" {caption}"
            payload = _fit_prefix(heading, max_chunk_tokens)
            delivered = []
            for line in lines:
                text = clean_ws(line.get("text"))
                if not text:
                    continue
                candidate = payload + ("\n[Figure OCR transcription]" if not delivered else "") + "\n" + text
                if count_tokens(candidate) > max_chunk_tokens:
                    break
                payload = candidate
                delivered.append({**line, "text": text})
            search = _fit_prefix(f"[{fig['section_path']} | {sid}]\n{label}: {caption}\n" + "\n".join(clean_ws(line.get("text")) for line in lines), table_index_max_tokens)
            chunk = Chunk(chunk_id=f"c_fig_{idx}", kind="figure", section_role=fig["section_role"],
                          section_path=fig["section_path"], order_index=len(bundle.chunks), search_text=search,
                          payload_text=payload, token_count=count_tokens(payload), node_ids=(nid,), short_ids=(sid,))
            if delivered and figures_by_id[nid].get("report_figure_ocr_provenance"):
                chunk.figure_ocr_provenance = {"source": source, "lines": delivered}
            bundle.chunks.append(chunk)
    return bundle


def _row_clusters(rows: Mapping[int, Sequence[Mapping[str, Any]]], headers: set[int]) -> list[set[int]]:
    parents = {r: r for r in rows}

    def root(r: int) -> int:
        while parents[r] != r:
            parents[r] = parents[parents[r]]
            r = parents[r]
        return r

    row_text = {r: {c["c"]: clean_ws(c.get("text")) for c in cells} for r, cells in rows.items()}
    for r, cells in rows.items():
        end = max((r + c.get("rs", 1) for c in cells), default=r + 1)
        for covered in range(r + 1, end):
            if covered in parents:
                parents[root(covered)] = root(r)
        if r + 1 in rows and r not in headers and r + 1 not in headers and blank_arm_stubs(row_text[r], row_text[r + 1]):
            parents[root(r + 1)] = root(r)
    clusters: dict[int, set[int]] = defaultdict(set)
    for r in rows:
        if r not in headers:
            clusters[root(r)].add(r)
    return list(clusters.values())


def _project_rows(grid: Mapping[str, Any], keep: set[int]) -> dict[str, Any]:
    col_headers = []
    for header in grid.get("col_headers") or ():
        spans = [tuple(map(int, run.split("-", 1))) for run in header["rows"]]
        retained = _compress_runs([r for r in keep if any(span[0] <= r <= span[-1] for span in spans)])
        if retained:
            col_headers.append({**header, "rows": retained})
    return {
        **grid,
        "cells": [c for c in grid.get("cells") or () if c["r"] in keep],
        "col_headers": col_headers,
        "row_headers": [h for h in grid.get("row_headers") or () if h["r"] in keep],
        "explicit_headers": [h for h in grid.get("explicit_headers") or () if h["rc"][0] in keep],
    }


def split_table_row_blocks_v2(
    tw_compact: Mapping[str, Any],
    max_tokens: int,
    query_terms: Sequence[str] = (),
    query_text: str = "",
) -> list[str]:
    """Pack consecutive atomic row clusters, then sort fitting blocks by query overlap."""
    full = serialize_table_coord_row_v2(tw_compact)
    if count_tokens(full) <= max_tokens:
        return [full]
    blocks: list[str] = []
    for grid in tw_compact.get("tables") or ():
        rows = _rows(grid)
        headers = _header_rows(rows)

        def project(data: set[int]) -> dict[str, Any]:
            return {**tw_compact, "tables": [_project_rows(grid, headers | data)]}

        grid_text = serialize_table_coord_row_v2(project(set(rows)))
        if count_tokens(grid_text) <= max_tokens:
            blocks.append(grid_text)
            continue
        pending: set[int] = set()
        pending_text = ""
        for cluster in _row_clusters(rows, headers):
            rendered = serialize_table_coord_row_v2(project(pending | cluster))
            if count_tokens(rendered) <= max_tokens:
                pending.update(cluster)
                pending_text = rendered
                continue
            if pending:
                blocks.append(pending_text)
                pending, pending_text = set(), ""
                rendered = serialize_table_coord_row_v2(project(cluster))
                if count_tokens(rendered) <= max_tokens:
                    pending, pending_text = set(cluster), rendered
                    continue
            projected = project(cluster)
            pruned, _ = prune_table_compact(
                projected, query_text=query_text, is_ocr_table=bool(tw_compact.get("is_ocr_table")),
            )
            pruned["notes"] = projected.get("notes", ())
            pruned_rows = _rows(pruned["tables"][0])
            if (headers | cluster) <= pruned_rows.keys():
                rendered = serialize_table_coord_row_v2(pruned)
                if count_tokens(rendered) <= max_tokens:
                    blocks.append(rendered)
                    continue
            for r in sorted(cluster):
                rendered = serialize_table_coord_row_v2(project({r}))
                if count_tokens(rendered) > max_tokens and r in pruned_rows and headers <= pruned_rows.keys():
                    rendered = serialize_table_coord_row_v2(pruned, row_subset=headers | {r})
                if count_tokens(rendered) <= max_tokens:
                    blocks.append(rendered)
        if pending:
            blocks.append(pending_text)
    terms = {term.casefold() for term in query_terms if len(term) >= 2}

    def overlap(block: str) -> int:
        text = block.casefold()
        words = set(re.findall(r"\w+", text))
        return sum(term in words if term.isalnum() else term in text for term in terms)

    return sorted(blocks, key=overlap, reverse=True)


_ABBREVIATION = r"[A-Z][A-Z0-9_-]{1,11}(?:[a-z]{1,4})?"
_DEFINITION = re.compile(
    rf"\b(?P<front>{_ABBREVIATION})\s*(?:,|:|=)\s*(?P<gloss>[^;\n.]+)"
    rf"|(?P<phrase>[A-Za-z][A-Za-z -]{{3,100}})\s*\((?P<back>{_ABBREVIATION})\)"
)


def outcome_abbreviations(outcome: str, source: str) -> set[str]:
    """Return source-defined aliases for one outcome, excluding adjacent definitions."""
    words = re.findall(r"[a-z0-9]+", outcome.casefold())
    stop = {"a", "an", "the", "of", "in", "and"}
    content = [word for word in words if word not in stop]
    if len(content) < 2:
        return set()
    joined = " ".join(content)
    # Permit compound initials when the source glossary uses different wording.
    initial_sets = {""}
    for word in content:
        initials = {word[0]}
        for prefix in ("counter", "multi", "intra", "inter"):
            if word.startswith(prefix) and len(word) > len(prefix) + 2:
                initials.add(word[0] + word[len(prefix)])
        initial_sets = {head + tail for head in initial_sets for tail in initials}
    matches = set()
    for match in _DEFINITION.finditer(source):
        short = match["front"] or match["back"]
        phrase = match["gloss"] or match["phrase"]
        phrase = re.split(rf"\b{_ABBREVIATION}\s*[,;:=]", phrase, maxsplit=1)[0]
        definition = [word for word in re.findall(r"[a-z0-9]+", phrase.casefold()) if word not in stop]
        exact = re.search(rf"\b{re.escape(joined)}\b", " ".join(definition))
        compatible_initials = (short.casefold() in initial_sets
                               and content[0] in definition and content[-1] in definition)
        if exact or compatible_initials:
            matches.add(short.casefold())
    return matches


def prune_table_rows(tw: Mapping[str, Any], budget: int, query_terms: Sequence[str], *, trace=None, outcome_aliases=(), preserve_group=False) -> str:
    """Select complete row clusters while retaining each grid's headers and notes."""
    terms = {t.casefold() for t in query_terms if len(t) > 1}
    best = ""
    best_score = -1
    for grid in tw.get("tables") or ():
        rows = _rows(grid)
        headers = _header_rows(rows)
        clusters = _row_clusters(rows, headers)
        subheaders = {r for r, cells in rows.items() if r not in headers and (
            any(c.get("row_group") == "subheader" for c in cells) or
            (len([c for c in cells if clean_ws(c.get("text"))]) == 1 and
             all(not NUMBER_ONLY_RE_V2.fullmatch(clean_ws(c.get("text"))) for c in cells if clean_ws(c.get("text"))))
        )}

        def score(cluster: set[int]) -> int:
            words = set(re.findall(r"\w+", " ".join(clean_ws(c.get("text")) for r in cluster for c in rows[r]).casefold()))
            if not outcome_aliases:
                return len(terms & words)
            labels = []
            for row in cluster:
                first = next((cell for cell in rows[row] if cell["c"] == 0), None)
                if first and clean_ws(first.get("text")):
                    labels.append(clean_ws(first["text"]))
                prior = any(cell["c"] == 0 and cell["r"] < row < cell["r"] + cell.get("rowspan", 1)
                            for cell in grid.get("cells", ()))
                if prior or not first or not clean_ws(first.get("text")) or first.get("rowspan", 1) > 1:
                    next_stub = next((cell for cell in rows[row] if cell["c"] == 1), None)
                    if next_stub and (next_stub.get("kind") == "th" or prior or first):
                        labels.append(clean_ws(next_stub.get("text")))
            row_labels = " ".join(labels)
            alias_words = set(re.findall(r"\w+", row_labels.casefold()))
            return len(terms & words) + (len(terms) + 1 if alias_words.intersection(outcome_aliases) else 0)

        def render(keep: set[int]) -> str:
            return serialize_table_coord_row_v2({**tw, "tables": [_project_rows(grid, headers | keep)]})

        keep: set[int] = set()
        data_clusters = [cluster for cluster in clusters if not cluster <= subheaders]
        for cluster in sorted(data_clusters, key=lambda group: (-score(group), min(group))):
            preceding = set()
            r = min(cluster) - 1
            if preserve_group:
                # A group heading applies to later rows until the next heading.
                r = max((h for h in subheaders if h <= r), default=r)
            while r in subheaders:
                preceding.add(r)
                r -= 1
            for group in clusters:
                if group & preceding:
                    preceding |= group
            candidate = keep | cluster | preceding
            candidate_tokens = count_tokens(render(candidate))
            accepted = candidate_tokens <= budget
            if trace is not None:
                trace.append({"rows": sorted(cluster), "preceding_headers": sorted(preceding),
                              "score": score(cluster), "candidate_tokens": candidate_tokens,
                              "budget": budget, "decision": "kept" if accepted else "over_budget"})
            if accepted:
                keep = candidate
        if keep:
            text = render(keep)
            relevance = sum(score(cluster) for cluster in data_clusters if cluster <= keep)
            if relevance > best_score:
                best, best_score = text, relevance
    return best


def delivered_table_ids(context: str) -> list[str]:
    return sorted(set(re.findall(r"(?m)^\[(t\d+)\](?=\s|$)", context)))


def selected_payload_manifest(context: str, items: Sequence[tuple[Chunk, str]]) -> dict[str, Any]:
    manifest = {}
    offset = 0
    for chunk, payload in items:
        start = context.index(payload, offset)
        offset = start + len(payload)
        item = {"node_ids": list(chunk.node_ids), "start": start, "end": offset,
                "sha256": sha256(payload.encode("utf-8")).hexdigest()}
        table = chunk.table_compact or {}
        if getattr(chunk, "figure_ocr_provenance", None):
            item["figure_ocr"] = chunk.figure_ocr_provenance
        if table.get("ocr_provenance"):
            sources = table["ocr_cell_sources"]
            item["image_ocr"] = {
                "source": table["ocr_provenance"],
                "cells": [
                    {"table_id": table_id, "row": row, "column": column, **sources[row, column]}
                    for table_id, row, column in sorted(delivered_cells(payload)) if (row, column) in sources
                ],
            }
        manifest[chunk.chunk_id] = item
    return manifest


def pack_context_v2(
    bundle: PaperBundle,
    outcome_scores: Mapping[str, float],
    design_scores: Mapping[str, float] | None = None,
    *,
    total_budget: int = 4096,
    prompt_overhead: int = 550,
    methods_min_chunks: int = 1,
    query_terms: Sequence[str] = (),
    prune_oversized_tables: bool = False,
    row_prune_trace=None,
    row_outcome_aliases=(),
    preserve_group=False,
) -> dict[str, Any]:
    """Pack protected design prose and ranked evidence under an exact token cap."""
    design_scores = outcome_scores if design_scores is None else design_scores
    limit = max(0, total_budget - prompt_overhead)
    title = _fit_prefix(f"[Title | PMID{bundle.pmid}] {bundle.title_text}", limit)
    selected: dict[str, tuple[Chunk, str]] = {}
    ranked = sorted(bundle.chunks, key=lambda c: (-outcome_scores.get(c.chunk_id, 0.0), c.order_index))
    context = title

    def render(items: Sequence[tuple[Chunk, str]]) -> str:
        parts = [title, *(txt for _, txt in sorted(items, key=lambda item: item[0].order_index))]
        return "\n\n".join(part for part in parts if part)

    def commit(chunk: Chunk, text: str) -> bool:
        nonlocal context
        candidate = render([*selected.values(), (chunk, text)])
        if not text or count_tokens(candidate) > limit:
            return False
        selected[chunk.chunk_id] = (chunk, text)
        context = candidate
        return True

    def add(chunk: Chunk, *, allow_table_split: bool = False) -> bool:
        if chunk.chunk_id in selected or commit(chunk, chunk.payload_text):
            return True
        if allow_table_split and chunk.kind == "table" and chunk.table_compact is not None:
            if prune_oversized_tables:
                remaining = limit - count_tokens(context) - 4
                trace = [] if row_prune_trace is not None else None
                payload = prune_table_rows(chunk.table_compact, remaining, query_terms, trace=trace,
                                           outcome_aliases=row_outcome_aliases, preserve_group=preserve_group)
                accepted = commit(chunk, payload)
                if row_prune_trace is not None:
                    row_prune_trace.append({"chunk_id": chunk.chunk_id, "table_ids": list(chunk.short_ids),
                                            "accepted": accepted, "decisions": trace})
                return accepted
            remaining = limit - count_tokens(context)
            if remaining <= 0:
                return False
            return any(
                commit(chunk, block) for block in split_table_row_blocks_v2(
                    chunk.table_compact, remaining, query_terms, " ".join(query_terms),
                )
            )
        return False

    methods = [c for c in bundle.chunks if c.section_role == "Methods" and c.kind != "figure"]
    fallback = not methods and methods_min_chunks > 0
    if fallback:
        methods = [c for c in bundle.chunks if c.section_role == "Abstract" and c.kind == "prose"]
    methods.sort(key=lambda c: (
        -design_scores.get(c.chunk_id, 0.0),
        -int(fallback and bool(_ABSTRACT_DESIGN_CUE.search(c.payload_text))),
        c.order_index,
    ))
    protected = 0
    for chunk in methods:
        if protected >= methods_min_chunks:
            break
        protected += add(chunk)
    if fallback and methods and not protected:
        remaining = limit - count_tokens(context) - 2
        protected += commit(methods[0], _fit_prefix(methods[0].payload_text, remaining))
    for chunk in ranked:
        if add(chunk, allow_table_split=True) and chunk.kind in {"table", "table_stub"} and chunk.short_ids:
            tid = chunk.short_ids[0]
            citing = next(
                (c for c in ranked if c.kind == "prose" and tid in c.xref_targets and c.chunk_id not in selected),
                None,
            )
            if citing:
                add(citing)
    return {
        "pmid": bundle.pmid,
        "total_budget": total_budget,
        "max_context_tokens": limit,
        "actual_context_tokens": count_tokens(context),
        "chunks_selected": len(selected),
        "methods_protected": protected,
        "packed_node_ids": sorted({nid for c, _ in selected.values() for nid in c.node_ids}),
        "packed_cells": sorted(delivered_cells(context)),
        "ranked_chunk_ids": [c.chunk_id for c in ranked],
        "selected_chunk_ids": list(selected),
        "included_table_ids": delivered_table_ids(context),
        "selected_payloads": selected_payload_manifest(
            context, sorted(selected.values(), key=lambda item: item[0].order_index),
        ),
        "context_text": context,
    }


def build_reretrieve_context(
    bundle: PaperBundle,
    query: Sequence[str],
    first_selected_ids: Sequence[str],
    ranked_ids: Sequence[str],
    max_tokens: int = 3546,
) -> dict[str, Any]:
    """Reserve design prose and pack unseen evidence in the saved ranking order."""
    seen = set(first_selected_ids)
    scores = {cid: len(ranked_ids) - rank for rank, cid in enumerate(ranked_ids) if cid not in seen}
    chunks = []
    for chunk in bundle.chunks:
        if chunk.kind == "prose" and chunk.section_role in {"Abstract", "Methods"}:
            scores[chunk.chunk_id] = len(ranked_ids) + 1 + scores.get(chunk.chunk_id, 0)
        if chunk.chunk_id in scores:
            chunks.append(chunk)
    return pack_context_v2(
        replace(bundle, chunks=chunks), scores, total_budget=max_tokens, prompt_overhead=0,
        query_terms=query, prune_oversized_tables=True,
    )
