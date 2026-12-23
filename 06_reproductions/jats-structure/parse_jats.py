"""Export the ICG development corpus as traceable JATS structure."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_COHORT = PROJECT / "management/reviewer-assignment-60/retained-candidates-463.jsonl"
DEFAULT_SOURCE = PROJECT / "literature/rct-collection-500/open-fulltext-500"
DEFAULT_OUTPUT = PROJECT / "05_outputs/02_논문파싱_및_구조화"
DEFAULT_PILOT = PROJECT / "05_outputs/03_근거검색_및_문맥구성/question-pilot-v2"


def pilot_directory(parsed):
    if Path(parsed).resolve() == DEFAULT_OUTPUT.resolve():
        return DEFAULT_PILOT
    return Path(parsed) / "question-pilot-v2"


SECTION_TAGS = {"sec", "abstract", "trans-abstract"}
INLINE_TAGS = {"sup", "sub", "xref", "italic", "bold", "ext-link", "inline-formula"}
MAX_GRID_SLOTS = 1_000_000


def local(tag):
    return tag.rsplit("}", 1)[-1]


def children(node, *names):
    return [child for child in node if local(child.tag) in names]


def first(node, *names):
    return next((child for child in node if local(child.tag) in names), None)


def xml_id(node):
    return node.get("id") or node.get("{http://www.w3.org/XML/1998/namespace}id")


def plain(node):
    return "".join(node.itertext()) if node is not None else ""


def normalize_numeric_text(text):
    return " ".join(unicodedata.normalize("NFC", text).replace("−", "-").split())


def atomic_write(path, text):
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(text)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, fields, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, "\ufeff" + buffer.getvalue())


def spans_overlap(start, size, other_start, other_size):
    return start < other_start + other_size and other_start < start + size


class Article:
    def __init__(self, root, pmid):
        self.root = root
        self.pmid = pmid
        self.paths = {}
        self.ids = defaultdict(list)
        self.sections = []
        self.warnings = []
        self.index(root, ())

    def index(self, node, path):
        self.paths[node] = path
        identifier = xml_id(node)
        if identifier:
            self.ids[identifier].append(node)
        for position, child in enumerate(node):
            self.index(child, (*path, position))

    def locator(self, node):
        path = self.paths[node]
        return {
            "node_id": f"PMID{self.pmid}:" + "/".join(map(str, path)),
            "xml_id": xml_id(node),
            "xml_path": list(path),
            "xml_tag": node.tag,
        }

    def reference(self, node):
        targets = []
        for rid in node.get("rid", "").split():
            matches = self.ids[rid]
            if len(matches) != 1:
                self.warn(node, "unresolved_xref" if not matches else "ambiguous_xref", rid)
            targets.append({"rid": rid, "nodes": [self.locator(match) for match in matches]})
        return targets

    def warn(self, node, code, detail=""):
        self.warnings.append({"code": code, "detail": detail, **self.locator(node)})

    def text(self, node):
        inline = []
        for element in node.iter():
            tag = local(element.tag)
            if tag in INLINE_TAGS:
                mark = {**self.locator(element), "text": plain(element), "attributes": dict(element.attrib)}
                if tag == "xref":
                    mark["targets"] = self.reference(element)
                inline.append(mark)
        text = plain(node)
        return {"text": text, "normalized_text": normalize_numeric_text(text), "inline": inline}

    def block(self, node, region, parent=None, depth=0):
        tag = local(node.tag)
        location = self.locator(node)
        result = {**location, "kind": tag, "attributes": dict(node.attrib)}
        if tag in SECTION_TAGS:
            title = plain(first(node, "title")).strip()
            section = {
                "pmid": self.pmid, "region": region, "depth": depth,
                "is_body_top_level": tag == "sec" and region == "body" and len(self.paths[node]) == 2,
                "order": len(self.sections), "title": title,
                "label": plain(first(node, "label")).strip(),
                "sec_type": node.get("sec-type", ""),
                "parent_id": parent["node_id"] if parent else "",
                "parent_title": parent["title"] if parent else "",
                **location,
            }
            # A structured abstract container has its own identity but is not a section title.
            if tag == "sec":
                self.sections.append(section)
            result.update(section)
            parent = section
            depth += tag == "sec"
        if tag == "table-wrap":
            result.update(self.table_wrap(node))
        elif tag in {"p", "title", "label", "td", "th", "xref"}:
            result.update(self.text(node))
            if tag == "p":
                result["blocks"] = [
                    self.block(child, region, parent, depth) for child in node
                    if any(local(descendant.tag) == "table-wrap" for descendant in child.iter())
                ]
        else:
            result["blocks"] = [self.block(child, region, parent, depth) for child in node]
            if node.text:
                result["leading_text"] = node.text
            if node.tail and node.tail.strip():
                result["tail_text"] = node.tail
        return result

    def table_wrap(self, node):
        # A table wrapper can contain alternate representations of the same table.
        representations = list(node)
        for alternative in children(node, "alternatives", "block-alternatives"):
            representations.extend(alternative)
        tables = [self.grid(table) for table in representations if local(table.tag) == "table"]
        notes = []
        for child in node:
            if local(child.tag) == "table-wrap-foot":
                for note in child:
                    if local(note.tag) == "fn-group":
                        notes.extend(self.note(member) for member in note)
                    else:
                        notes.append(self.note(note))
                if child.text and child.text.strip():
                    notes.append({**self.locator(child), "kind": "leading_text", "text": child.text})
                for member in child:
                    if member.tail and member.tail.strip():
                        notes.append({**self.locator(member), "kind": "tail_text", "text": member.tail})
            elif local(child.tag) == "fn":
                notes.append(self.note(child))
        graphics = [
            {**self.locator(child), "attributes": dict(child.attrib)}
            for child in representations if local(child.tag) in {"graphic", "media"}
        ]
        if not tables:
            self.warn(node, "graphic_table" if graphics else "no_supported_cell_table")
        status = (
            "parsed" if any(table["status"] == "parsed" for table in tables)
            else "warning" if any(table["status"] == "warning" for table in tables)
            else "graphic_table" if graphics and not tables
            else "unsupported"
        )
        caption = first(node, "caption")
        return {
            "label": plain(first(node, "label")).strip(),
            "caption": {**self.locator(caption), **self.text(caption)} if caption is not None else None,
            "status": status, "tables": tables, "notes": notes, "graphics": graphics,
        }

    def note(self, node):
        return {
            **self.locator(node), "kind": local(node.tag),
            "label": plain(first(node, "label")).strip(), **self.text(node),
        }

    def grid(self, table):
        groups = []
        for child in table:
            tag = local(child.tag)
            if tag == "tr":
                if not groups or groups[-1][0] != "implicit":
                    groups.append(("implicit", []))
                groups[-1][1].append(child)
            elif tag in {"thead", "tbody", "tfoot"}:
                groups.append((tag, children(child, "tr")))

        slots = {}
        records = []
        row_index = 0
        issue_count = len(self.warnings)
        if not any(group_rows for _, group_rows in groups):
            self.warn(table, "no_supported_rows")
        for group_index, (group, group_rows) in enumerate(groups):
            group_end = row_index + len(group_rows)
            for row in group_rows:
                column = 0
                for cell in children(row, "td", "th"):
                    while (row_index, column) in slots:
                        column += 1
                    rowspan = self.span(cell, "rowspan", group_end - row_index)
                    colspan = self.span(cell, "colspan")
                    if row_index + rowspan > group_end:
                        self.warn(cell, "rowspan_exceeds_row_group")
                        rowspan = group_end - row_index
                    if len(slots) + rowspan * colspan > MAX_GRID_SLOTS:
                        self.warn(table, "grid_capacity_exceeded")
                        return {**self.locator(table), "status": "unsupported", "cells": [], "grid": []}
                    record = {
                        **self.locator(cell), **self.text(cell),
                        "kind": local(cell.tag), "row": row_index, "column": column,
                        "rowspan": rowspan, "colspan": colspan, "row_group": group,
                        "row_group_index": group_index, "attributes": dict(cell.attrib),
                    }
                    records.append(record)
                    overlap = False
                    for y in range(row_index, row_index + rowspan):
                        for x in range(column, column + colspan):
                            if (y, x) in slots:
                                overlap = True
                            else:
                                slots[y, x] = record["node_id"]
                    if overlap:
                        self.warn(cell, "overlapping_cell_span")
                    column += colspan
                row_index += 1
        width = max((column for _, column in slots), default=-1) + 1
        if row_index * width > MAX_GRID_SLOTS:
            self.warn(table, "grid_capacity_exceeded")
            return {**self.locator(table), "status": "unsupported", "cells": records, "grid": []}
        self.headers(records)
        return {
            **self.locator(table), "status": "unsupported" if not records else
            "warning" if len(self.warnings) > issue_count else "parsed",
            "row_count": row_index, "column_count": width, "cells": records,
            "grid": [[slots.get((row, column)) for column in range(width)] for row in range(row_index)],
        }

    def span(self, cell, attr, remaining_rows=1):
        raw = cell.get(attr, "1")
        try:
            value = int(raw)
            if attr == "rowspan" and value == 0:
                return remaining_rows
            if value > 0:
                return value
        except ValueError:
            pass
        self.warn(cell, "invalid_span", f"{attr}={raw}")
        return 1

    @staticmethod
    def headers(records):
        by_id = defaultdict(list)
        for record in records:
            if record["xml_id"]:
                by_id[record["xml_id"]].append(record)
        headings = [cell for cell in records if cell["kind"] == "th" or cell["row_group"] == "thead"]
        first_row = [cell for cell in records if cell["row"] == 0] if not headings else []
        for cell in records:
            explicit = []
            unresolved = []
            for identifier in cell["attributes"].get("headers", "").split():
                matches = by_id[identifier]
                if len(matches) == 1:
                    explicit.append(matches[0]["node_id"])
                else:
                    unresolved.append(identifier)
            columns = []
            rows = []
            for header in headings:
                scope = header["attributes"].get("scope", "")
                columns_overlap = spans_overlap(header["column"], header["colspan"], cell["column"], cell["colspan"])
                rows_overlap = spans_overlap(header["row"], header["rowspan"], cell["row"], cell["rowspan"])
                if (scope in {"col", "colgroup"} or (not scope and header["row_group"] == "thead")):
                    if columns_overlap and header["row"] < cell["row"]:
                        columns.append(header["node_id"])
                if (scope in {"row", "rowgroup"} or (not scope and header["row_group"] != "thead")):
                    same_group = cell["row_group_index"] == header["row_group_index"]
                    if same_group and (rows_overlap or scope == "rowgroup") and header["column"] < cell["column"]:
                        rows.append(header["node_id"])
            cell["headers"] = {
                "explicit": explicit, "unresolved_ids": unresolved,
                "column_candidates": columns, "row_candidates": rows,
                "unmarked_first_row_candidates": [
                    header["node_id"] for header in first_row
                    if cell["row"] > 0
                    and spans_overlap(header["column"], header["colspan"], cell["column"], cell["colspan"])
                ],
            }


def parse_article(path, row):
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    if local(root.tag) != "article":
        raise ValueError(f"Expected a JATS article, got {root.tag}")
    front = first(root, "front")
    body = first(root, "body")
    meta = first(front, "article-meta") if front is not None else None
    if body is None or meta is None:
        raise ValueError("Missing JATS body or article metadata")
    article_ids = {node.get("pub-id-type"): plain(node).strip() for node in children(meta, "article-id")}
    if article_ids.get("pmid") and article_ids["pmid"] != row["pmid"]:
        raise ValueError("JATS PMID does not match the development cohort")
    article = Article(root, row["pmid"])
    title_group = first(meta, "title-group")
    title = first(title_group, "article-title") if title_group is not None else None
    regions = [
        *(article.block(node, "abstract") for node in children(meta, "abstract", "trans-abstract")),
        *(article.block(node, local(node.tag)) for node in children(root, "body", "back", "floats-group")),
    ]
    return {
        "schema_version": 1, "pmid": row["pmid"], "article_ids": article_ids,
        "source": {"path": row["path"], "sha256": hashlib.sha256(raw).hexdigest()},
        "title": {**article.locator(title), **article.text(title)} if title is not None else None,
        "regions": regions, "sections": article.sections, "warnings": article.warnings,
    }


def walk_blocks(block):
    yield block
    for child in block.get("blocks", []):
        yield from walk_blocks(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pmid", action="append", help="Limit a pilot run to these development PMIDs.")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.cohort.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    development = {row["pmid"]: row for row in rows if row["split"] == "development"}
    if len(development) != sum(row["split"] == "development" for row in rows):
        parser.error("Duplicate development PMID")
    selected = set(args.pmid or development)
    if not selected or selected - development.keys() or any(not pmid.isdigit() for pmid in selected):
        parser.error("Select valid PMIDs from the development cohort")

    papers = args.output / "papers"
    papers.mkdir(parents=True, exist_ok=True)
    source = args.source.resolve()
    records = []
    sections = []
    for pmid in sorted(selected):
        row = development[pmid]
        path = (source / row["path"]).resolve()
        try:
            if not path.is_relative_to(source):
                raise ValueError("Source path escapes source directory")
            data = parse_article(path, row)
        except (OSError, ET.ParseError, ValueError) as error:
            records.append({"pmid": pmid, "status": "failed", "source": row["path"], "error": str(error)})
            continue
        write_json(papers / f"PMID{pmid}.json", data)
        sections.extend(data["sections"])
        wraps = [block for region in data["regions"] for block in walk_blocks(region)
                 if block["kind"] == "table-wrap"]
        records.append({
            "pmid": pmid, "status": "parsed", "file": f"papers/PMID{pmid}.json",
            "source": data["source"], "sections": len(data["sections"]),
            "table_wrappers": len(wraps),
            "wrapper_status": dict(Counter(wrap["status"] for wrap in wraps)),
            "table_status": dict(Counter(table["status"] for wrap in wraps for table in wrap["tables"])),
            "warnings": dict(Counter(warning["code"] for warning in data["warnings"])),
        })

    fields = ["pmid", "region", "depth", "is_body_top_level", "order", "title", "label", "sec_type",
              "parent_id", "parent_title", "node_id", "xml_id", "xml_path", "xml_tag"]
    write_csv(
        args.output / "section_titles_93.csv",
        fields,
        ({**section, "xml_path": json.dumps(section["xml_path"])} for section in sections),
    )
    write_json(args.output / "manifest.json", {
        "schema_version": 1, "cohort": args.cohort.name, "split": "development",
        "cohort_sha256": hashlib.sha256(args.cohort.read_bytes()).hexdigest(),
        "requested": len(selected), "papers": records,
        "status_counts": dict(Counter(record["status"] for record in records)),
    })
    print(f"Parsed {sum(record['status'] == 'parsed' for record in records)}/{len(selected)} articles")
    return int(any(record["status"] == "failed" for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
