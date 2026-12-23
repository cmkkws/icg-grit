"""Read-only adapters for the fixed development cohorts and six table encodings."""
import os
import sys
import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import exp_config as cfg

HERE = Path(__file__).resolve().parent
E = HERE.parent
REPRO = E.parent
ROOT = REPRO.parent
OUT = ROOT / "05_outputs" / "exp_plan_v8"
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
for path in (E, REPRO/"attribution-eval-v1", REPRO/"attribution-eval-v1"/"yun-reproduction",
             REPRO/"model-comparison-v1", REPRO/"yun-2024"/"upstream"/"evaluation"):
    sys.path.append(str(path))

import icg_v7_adapter as icg
import eval_yun656_subtable_3way as yun
from rag_pipeline import _table_wrap_to_compact, serialize_table_coord_row
from audit_serialization_reference import legacy_compact


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def load_dev():
    icg.assert_no_sd_derivation({"allow_sd_derivation": False})
    split = icg.load_icg_split(icg.DEFAULT_DEV_JSON, allow_locked_70_oneshot=False)
    if split["cohort"] != "dev_54" or any(r["cohort"] != "dev_54" for r in split["records"]):
        raise ValueError("Only ICG Dev-54 is permitted")
    records = {r["question_id"]: r for r in split["records"]}
    cases = {s: c for s, c in yun.load_cases().items() if c["in_yun66_dev"]}
    if len(cases) != 66 or len(records) != 54 or len(split["records"]) != 54:
        raise ValueError("Unexpected development cohort")
    # Reuse the archived build_plan.yun_messages output, replacing only the article span.
    with yun.YUN_JSONL.open(encoding="utf-8-sig") as fp:
        for item in map(json.loads, fp):
            sid = f"{yun.TASKS.get(item['task'])}_{item['id']}"
            if sid in cases:
                case = cases[sid]
                md = markdown(case["pmcid"])
                messages = item["requests"][0]["payload"]["messages"]
                if not messages[1]["content"].startswith("Article: " + md) or item["is_chunked"]:
                    raise ValueError(f"Unexpected original prompt {sid}")
                case["original"] = (messages[0], messages[1]["content"][len("Article: ")+len(md):])
    if not all("original" in c for c in cases.values()):
        raise ValueError("Missing frozen Yun prompts")
    return {"yun": cases, "icg": records}


@lru_cache(None)
def markdown(pmc):
    return (yun.YUN_XML_DIR.parent/"no_attributes_markdown_files"/f"PMC{pmc}.md").read_text(encoding="utf-8")


def walk(nodes):
    for node in nodes:
        yield node
        yield from walk(node.get("blocks", ()))


@dataclass
class Paper:
    doc: dict
    roles: dict
    blocks: list
    xml_sha256: str
    bundle: object = None


def load_paper(bench, case):
    pmc = case["pmcid"].removeprefix("PMC")
    path = (yun.YUN_XML_DIR/f"PMC{pmc}.xml" if bench == "yun" else ROOT/case["xml_relpath"])
    raw = path.read_bytes()
    if bench == "icg" and sha(raw) != case["xml_sha256"]:
        raise ValueError(f"XML checksum mismatch {path}")
    doc, roles = icg.parse_yun_xml_preserving_tables(raw.decode("utf-8"), pmc,
                                                     separate_table_footnotes=True, preserve_figures=True)
    original = [b for reg in doc["regions"] for b in reg["blocks"]]
    if bench == "yun":
        blocks = yun_blocks(markdown(pmc), [b for b in walk(original) if b["kind"] == "table-wrap"])
    else:
        blocks = []
        def include(nodes, active=False):
            for node in nodes:
                take = active or roles.get(node["node_id"]) in ("Abstract", "Results")
                if node["kind"] == "sec":
                    if take and node.get("title"):
                        blocks.append({"kind": "heading", "text": "# " + node["title"]})
                    include(node["blocks"], take)
                elif take or node["kind"] == "table-wrap":
                    blocks.append(node)
        include(original)
        if "Results" not in roles.values():
            raise ValueError(f"Results scope missing {pmc}")
    for reg in doc["regions"]:
        reg["blocks"] = icg._split_multi_grid_wraps(reg["blocks"])
    return Paper(doc, roles, blocks, sha(raw))


def yun_blocks(md, wrappers):
    spans = [m.span() for m in re.finditer(r"::::table-wrap\b.*?::::(?!:)", md, re.S)]
    # A bare, unlabeled grid can occur immediately before a delimited wrapper.
    if len(wrappers) == len(spans)+1 and spans and not wrappers[0].get("label"):
        cells = wrappers[0]["tables"][0]["cells"]
        head = " ".join(c["text"] for c in cells if c["row"] == 0)
        start = md.rfind(head, 0, spans[0][0])
        if start >= 0 and re.match(r"\s+-{3,}", md[start+len(head):]):
            spans.insert(0, (start, spans[0][0]-1))
    if len(spans) != len(wrappers):
        raise ValueError("Markdown vs XML table count mismatch")
    out, pos = [], 0
    for (start, stop), wrap in zip(spans, wrappers):
        out.append({"kind": "p", "text": md[pos:start]})
        out.append({**wrap, "markdown": md[start:stop]})
        pos = stop
    out.append({"kind": "p", "text": md[pos:]})
    return out


def without_ids(value):
    if isinstance(value, dict):
        return {k: without_ids(v) for k, v in value.items() if k != "node_id"}
    if isinstance(value, list):
        return [without_ids(v) for v in value]
    return value


def structured(wrap, level):
    # Keep the complete grid and inverse headers. Coordinates survive node-ID ablation.
    def project(node, keys):
        return {k: node[k] for k in keys.split() if k in node}

    result = project(wrap, "node_id label caption status")
    result["notes"] = [project(n, "node_id label text") for n in wrap.get("notes", [])]
    result["tables"] = []
    for table in wrap.get("tables", []):
        grid = project(table, "node_id rows cols")
        cells = table["cells"]
        rc = {c["node_id"]: [c["row"], c["column"]] for c in cells}
        grid["cells"] = []
        for cell in cells:
            c = project(cell, "node_id row column kind row_group rowspan colspan text")
            c["headers"] = {k: [rc.get(v, v) for v in vs] for k, vs in cell.get("headers", {}).items()}
            grid["cells"].append(c)
        result["tables"].append(grid)
    if level == "L2-L3":
        result = {k: result[k] for k in ("label", "caption", "notes") if k in result}
        result["grids"] = []
        for table in wrap.get("tables", []):
            rows = {}
            for c in table["cells"]:
                rows.setdefault(c["row"], []).append([c["column"], c["kind"], c["text"],
                                                       c.get("rowspan", 1), c.get("colspan", 1)])
            result["grids"].append({"columns": ["col","kind","text","rowspan","colspan"], "rows": rows})
    return compact(result if level == "L4" else without_ids(result))


@dataclass
class Piece:
    key: str
    kind: str
    text: str
    refs: dict  # visible identifier -> ICG scorer identifier


def table_piece(key, w, tid, names, fmt):
    data = legacy_compact(_table_wrap_to_compact(w, tid, names, {}))
    refs = {}
    if fmt == "L0":
        text = w.get("markdown") or icg._render_compact_table_plain_md({**data, "id": ""}, "")
        if not text:
            text = "\n".join([data["label"], data["caption"], *(n["text"] for n in data["notes"])])
    elif fmt in ("L2-L3", "L4", "LOO-4"):
        text = structured(w, fmt)
    elif fmt == "L4-Compact":
        text = compact(data)
    elif fmt == "Coord-Row":
        text = serialize_table_coord_row(data)
    else:
        raise ValueError(fmt)
    if fmt in ("L4", "L4-Compact", "Coord-Row"):
        def assign(node, short):
            visible = node.get("node_id") if fmt == "L4" else short
            if visible and short:
                refs[visible] = short
        assign(w, tid)
        for n in w.get("notes", []):
            if n.get("text"):
                assign(n, names.get(n.get("node_id")))
        for grid in w.get("tables", []):
            for c in grid["cells"]:
                assign(c, f"{tid}:r{c['row']},c{c['column']}")
    return Piece(key, "table", text, refs)


def prose(key, text, fmt, nid, pid, kind="text"):
    if not text.strip() or fmt in ("L0", "LOO-4", "L2-L3"):
        return Piece(key, kind, text, {})
    label = nid if fmt == "L4" else pid
    return Piece(key, kind, f"[{label}] {text}", {label: pid})


def without_tables(pieces):
    return [piece for piece in pieces if piece.kind != "table"]


def full_pieces(paper, fmt):
    pieces = []
    nt = np = nn = 0
    for i, block in enumerate(paper.blocks):
        key = str(i)
        kind = block["kind"]
        if kind == "table-wrap":
            grids = [block] if fmt == "L0" else icg._split_multi_grid_wraps([block])
            group = []
            for j, grid in enumerate(grids):
                nt += 1
                names = {}
                for n in grid.get("notes", []):
                    nn += 1
                    names[n["node_id"]] = f"n{nn}"
                group.append(table_piece(f"{key}.{j}", grid, f"t{nt}", names, fmt))
            # Token averages are per source table-wrap, even for a multi-grid table.
            text = "\n".join(part.text for part in group)
            if len(group) > 1 and fmt in ("L4", "LOO-4", "L4-Compact"):
                text = "[" + ",".join(part.text for part in group) + "]"
            pieces.append(Piece(key, "table", text,
                                {k:v for part in group for k,v in part.refs.items()}))
        elif kind == "heading":
            pieces.append(Piece(key, "text", block["text"], {}))
        else:
            text = block.get("text") or block.get("caption") or ""
            if isinstance(text, dict):
                text = text.get("text", "")
            if text:
                np += 1
                pieces.append(prose(key, text, fmt, block.get("node_id", f"article/p{np}"),
                                    f"p{np}", "figure" if kind == "fig" else "text"))
    return pieces
