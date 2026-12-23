"""Add saved TeleOCR tables to a separate copy of the parsed JATS corpus."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from parse_jats import Article, DEFAULT_OUTPUT, MAX_GRID_SLOTS, normalize_numeric_text, walk_blocks, write_json


REPRODUCTION = Path(__file__).resolve().parents[1] / "image-table-ocr-26"
MARKER = re.compile(r"<(fcel|ecel|lcel|ucel|xcel|nl|ched|rhed|srow)>")
NOTE_CUE = re.compile(
    r"^(?:[*†‡§]|(?:[A-Z][\w%-]*\s*[:=–—-]\s+)|Comparisons were\b)", re.IGNORECASE
)
TEX_NUMERIC = re.compile(r"(?:\$|\\\()([-\d.,\s+]+)\\pm([-\d.,\s+]+)(?:\$|\\\))")
XLINK = "{http://www.w3.org/1999/xlink}href"


def decode_otsl(raw):
    parts = MARKER.split(raw.strip())
    if parts[0].strip():
        raise ValueError("Unexpected text before OTSL table")
    grid, anchors, row = [], {}, []
    for token, text in zip(parts[1::2], parts[2::2]):
        value = text.strip()
        if token == "nl":
            if not row or value:
                raise ValueError("Invalid OTSL row boundary")
            grid.append(row)
            row = []
            continue
        r, c = len(grid), len(row)
        if token in {"fcel", "ecel", "ched", "rhed", "srow"}:
            if token == "ecel" and value:
                raise ValueError("Empty OTSL cell contains text")
            anchor = (r, c)
            anchors[anchor] = (token, value)
        else:
            if value:
                raise ValueError("Merged OTSL slot contains text")
            left = row[-1] if row else None
            above = grid[-1][c] if grid and c < len(grid[-1]) else None
            anchor = left if token == "lcel" else above
            if anchor is None or (token == "xcel" and anchor != left):
                raise ValueError(f"Unresolved merged OTSL slot at {r},{c}")
        row.append(anchor)
    if row:
        grid.append(row)
    if not grid:
        raise ValueError("Empty OTSL table")
    width = max(map(len, grid))
    if len(grid) * width > MAX_GRID_SLOTS:
        raise ValueError("OTSL grid exceeds capacity")
    slots = {anchor: [] for anchor in anchors}
    for r, row in enumerate(grid):
        for c, anchor in enumerate(row):
            slots[anchor].append((r, c))
    for (r, c), occupied in slots.items():
        bottom = max(y for y, _ in occupied) + 1
        right = max(x for _, x in occupied) + 1
        if len(occupied) != (bottom - r) * (right - c):
            raise ValueError(f"Nonrectangular merged OTSL cell at {r},{c}")
    return grid, anchors, slots


def image_location(node_id, source, text=None):
    record = {
        "node_id": node_id, "xml_id": None, "xml_path": None, "xml_tag": None,
        "source": source,
    }
    if text is not None:
        numeric_pair = TEX_NUMERIC.fullmatch(text)
        if numeric_pair:
            text = f"{numeric_pair[1].strip()}±{numeric_pair[2].strip()}"
        record.update(text=text, normalized_text=normalize_numeric_text(text), inline=[])
    return record


def restore_table(wrapper, case, raw, prediction_sha256, findings):
    grid, anchors, slots = decode_otsl(raw)
    width = max(map(len, grid))
    ragged = [r for r, row in enumerate(grid) if len(row) != width]
    prefix = f"{wrapper['node_id']}:ocr:teleocr"
    graphic = next(
        (item for item in wrapper["graphics"] if item["attributes"].get(XLINK) == case["graphic"]), None
    )
    if graphic is None:
        raise ValueError(f"Image does not match JATS graphic in {wrapper['node_id']}")
    source = {
        "type": "image_ocr", "engine": "TeleOCR", "image": case["file"], "image_url": case["source"],
        "image_sha256": case["sha256"], "prediction_sha256": prediction_sha256,
        "graphic_node_id": graphic["node_id"], "graphic_xml_path": graphic["xml_path"],
        "table_node_id": wrapper["node_id"], "table_xml_path": wrapper["xml_path"],
        "review_status": "unverified", "findings": findings,
    }
    records, notes = [], list(wrapper["notes"])
    existing_notes = {normalize_numeric_text(note.get("text") or "").casefold() for note in notes}
    foot_rows = set()
    while len(grid) - len(foot_rows) > 1:
        r = len(grid) - len(foot_rows) - 1
        anchor = (r, 0)
        if len(grid[r]) != width or any(slot != anchor for slot in grid[r]):
            break
        if width < 2 or not NOTE_CUE.match(anchors[anchor][1]):
            break
        foot_rows.add(r)

    explicit_headings = any(token == "ched" for token, _ in anchors.values())
    header_rows = 1
    if not explicit_headings and len(grid) > 1:
        # A merged corner and a horizontal group label signal a second header row.
        if grid[1][0] == grid[0][0] and len(set(grid[0])) < len(grid[0]):
            header_rows = 2
    for (r, c), (token, value) in anchors.items():
        cell_source = {**source, "row": r, "column": c}
        if r in foot_rows:
            normalized = normalize_numeric_text(value).casefold()
            if normalized not in existing_notes:
                notes.append({
                    **image_location(f"{prefix}:note:{r}", cell_source, value),
                    "kind": "ocr_note_candidate", "label": "",
                })
                existing_notes.add(normalized)
            continue
        occupied = slots[r, c]
        column_header = token == "ched" or (not explicit_headings and r < header_rows)
        row_header = token == "rhed"
        attributes = {"scope": "row"} if row_header else {}
        records.append({
            **image_location(f"{prefix}:r{r},c{c}", cell_source, value),
            "kind": "th" if column_header or row_header else "td",
            "row": r, "column": c,
            "rowspan": max(y for y, _ in occupied) - r + 1,
            "colspan": max(x for _, x in occupied) - c + 1,
            "row_group": "thead" if column_header else "tbody",
            "row_group_index": 0 if column_header else 1, "attributes": attributes,
        })
    Article.headers(records)
    row_count = len(grid) - len(foot_rows)
    return {
        **wrapper, "status": "ocr_parsed", "ocr": source, "notes": notes,
        "tables": [{
            **image_location(prefix, source),
            "status": "ocr_parsed", "row_count": row_count, "column_count": width,
            "cells": records, "ragged_rows": ragged,
            "grid": [
                [f"{prefix}:r{r},c{c}" for r, c in row] + [None] * (width - len(row))
                for row in grid[:row_count]
            ],
        }],
    }


def enrich_corpus(papers_dir, manifest, predictions, output, findings):
    if output.resolve().is_relative_to(papers_dir.resolve()) or papers_dir.resolve().is_relative_to(output.resolve()):
        raise ValueError("Use a separate output directory for OCR-enriched papers")
    cases = {(case["pmid"], case["table_id"]): case for case in manifest}
    if len(cases) != len(manifest):
        raise ValueError("Duplicate image table in the manifest")
    documents, records, matched = {}, [], set()
    for path in sorted(papers_dir.glob("PMID*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        documents[path.name] = document
        for region in document["regions"]:
            for block in walk_blocks(region):
                key = (document["pmid"], block.get("xml_id"))
                if block["kind"] != "table-wrap" or key not in cases:
                    continue
                if key in matched or block["status"] != "graphic_table" or block["tables"]:
                    raise ValueError(f"Expected one image-only table for {key}")
                case = cases[key]
                name = Path(case["file"]).stem
                prediction = (predictions / f"{name}.json").read_bytes()
                raw = json.loads(prediction).get("raw")
                if not isinstance(raw, str):
                    raise ValueError(f"Missing saved TeleOCR output for {key}")
                restored = restore_table(
                    block, case, raw, hashlib.sha256(prediction).hexdigest(), findings.get(name, [])
                )
                block.update(restored)
                table = block["tables"][0]
                records.append({
                    "pmid": key[0], "table_id": key[1], "node_id": block["node_id"],
                    "rows": table["row_count"], "columns": table["column_count"],
                    "cells": len(table["cells"]), "ragged_rows": table["ragged_rows"], **block["ocr"],
                })
                matched.add(key)
    if matched != cases.keys():
        raise ValueError(f"Unmatched image tables: {sorted(cases.keys() - matched)}")
    destination = output / "papers"
    extra = {path.name for path in destination.glob("PMID*.json")} - documents.keys()
    if extra:
        raise ValueError(f"Output contains papers outside this run: {sorted(extra)}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        write_json(destination / name, document)
    report = {"papers": len(documents), "ocr_tables": len(records), "tables": records}
    write_json(output / "conversion_manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=Path, default=DEFAULT_OUTPUT / "papers")
    parser.add_argument("--images", type=Path, default=REPRODUCTION / "images.json")
    parser.add_argument("--predictions", type=Path, default=REPRODUCTION / "predictions" / "TeleOCR")
    parser.add_argument("--findings", type=Path, default=REPRODUCTION / "teleocr-review-findings.json")
    parser.add_argument("--output", type=Path, default=REPRODUCTION / "jats-enriched")
    args = parser.parse_args()
    report = enrich_corpus(
        args.papers, json.loads(args.images.read_text(encoding="utf-8")),
        args.predictions, args.output, json.loads(args.findings.read_text(encoding="utf-8")),
    )
    print(f"Restored {report['ocr_tables']} OCR tables in a corpus of {report['papers']} papers")


if __name__ == "__main__":
    main()
