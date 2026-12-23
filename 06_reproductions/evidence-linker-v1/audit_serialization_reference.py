"""Audit current table representations against the archived 93-paper reference."""

import json
import statistics
from pathlib import Path

import tiktoken

from stage12_pipeline import chunk_paper_v2
from rag_pipeline import serialize_table_coord_row

ROOT = Path(__file__).resolve().parents[2]
PAPERS = next((ROOT / "05_outputs").glob("02*")) / "papers"
REFERENCE = Path(__file__).resolve().parent.parent / "attribution-eval-v1/results/table_format_compression_93.json"


def legacy_compact(value):
    if isinstance(value, dict):
        return {k: legacy_compact(v) for k, v in value.items() if k not in ("is_ocr_table", "row_group")}
    if isinstance(value, list):
        return [legacy_compact(v) for v in value]
    return value


def stats(values):
    return {"n": len(values), "median": statistics.median(values), "mean": round(statistics.mean(values), 1),
            "max": max(values), "over_8k": sum(n > 8192 for n in values)}


def audit():
    encoder = tiktoken.get_encoding("cl100k_base")
    files = sorted(PAPERS.glob("PMID*.json"))
    if len(files) != 93:
        raise ValueError(f"Expected 93 papers, found {len(files)}")
    chunks = []
    raw_json = []
    for file in files:
        document = json.loads(file.read_text(encoding="utf-8"))
        raw_json.append(len(encoder.encode(json.dumps(document, ensure_ascii=False, separators=(",", ":")))))
        bundle = chunk_paper_v2(document, body_roles={})
        chunks.extend(c for c in bundle.chunks if c.kind in ("table", "table_stub"))
    cells = sum(len(grid["cells"]) for c in chunks if c.table_compact for grid in c.table_compact["tables"])
    compact, coord = [], []
    for chunk in chunks:
        if chunk.table_compact:
            text = json.dumps(legacy_compact(chunk.table_compact), ensure_ascii=False, separators=(",", ":"))
            coordinate = serialize_table_coord_row(chunk.table_compact)
        else:
            text = coordinate = chunk.payload_text
        compact.append(len(encoder.encode(text)))
        coord.append(len(encoder.encode(coordinate)))
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    return {"papers": len(files), "tables": len(chunks), "cells": cells,
            "graphic_stubs": sum(c.kind == "table_stub" for c in chunks),
            "tokenizer": "cl100k_base", "tiktoken_version": tiktoken.__version__,
            "notes": "Graphic-only tables use current caption stubs. This is an audit, not an exact recreation of the archived serializer.",
            "current": {"compact": stats(compact), "coord": stats(coord), "raw_parsed_json_diagnostic": stats(raw_json)},
            "raw_json_note": "Raw parser JSON has not been established as historical L4. The historical L4 document mean is 25564 tokens.",
            "reference": {"compact": reference["tables_317"]["current_dict_json"],
                          "coord": reference["tables_317"]["coord_text"]}}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
