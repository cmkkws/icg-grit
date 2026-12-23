"""Lossless evidence rendering between retrieval and generation.

Offsets are half-open Unicode character offsets in the packed source and the
model input. There is no corpus access or question-specific lookup here.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

ENCODINGS = ("original", "extended", "headers", "lean", "paths")
ROW = re.compile(r"^  r(\d+): ")
CELL = re.compile(r"^\[(\d+),(\d+)\](?=[ (])")
TABLE = re.compile(r"^\[(t\d+)\]")
COMPLEX = re.compile(r"^  (?:row |cell )|\b[rc]s=\d+|^  col .*<- .*, \[", re.M)
PARAGRAPH = re.compile(r"^\[(p\d+)\] (.*)")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
SYNTHETIC_TITLE = re.compile(r"\[Title \| PMID(\d+)\] PMC\1 \(Abstract \+ Results\)")


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


@dataclass(frozen=True)
class Rendering:
    text: str
    provenance: dict


def restore_evidence(visible: str, provenance: dict) -> str:
    if digest(visible) != provenance["rendered_sha256"]:
        raise ValueError("changed model evidence")
    pos, parts = 0, []
    for start, end, raw in provenance["edits"]:
        if not pos <= start <= end <= len(visible):
            raise ValueError("invalid edit offset")
        parts.extend((visible[pos:start], raw))
        pos = end
    parts.append(visible[pos:])
    source = "".join(parts)
    if digest(source) != provenance["raw_sha256"]:
        raise ValueError("changed packed source")
    return source


def _row_parts(line):
    m = ROW.match(line)
    if not m:
        return None
    cursor, parts = 0, []
    at = m.end()
    for part in line[at:].split(" | "):
        marker = CELL.match(part)
        if not marker or marker[1] != m[1]:
            return None
        col = int(marker[2])
        tail = part[marker.end():]
        value = tail.removeprefix(" ")
        span = re.match(r"^\([^)]*\bcs=(\d+)\)", tail)
        if (col < cursor or re.match(r"^(?:c\d+:|\[\d+,\d+\])", value)
                or (tail.startswith(" ") and re.match(r"^\([^)]*\b[rc]s=", value))):
            return None
        parts.append((at + len(part) - len(value), at + len(part), int(m[1]), col,
                      "" if col == cursor else f"c{col}:"))
        cursor = col + (int(span[1]) if span else 1)
        at += len(part) + 3
    return parts


def _ranges(spec):
    values = set()
    for term in spec.split(","):
        first, _, last = term.partition("-")
        a, b = int(first), int(last or first)
        if a > b or b > 100000:
            raise ValueError("invalid table range")
        values.update(range(a, b+1))
    return values


def redundant_maps(lines, rows):
    """Recreate the header graph on the rows actually delivered, not omitted rows."""
    if sum(line.startswith("grid:") for line in lines) != 1:
        return set()
    cells = {(r,c): lines[i][a:b] for i,parts in rows.items() for a,b,r,c,_ in parts}
    header_rows = {r for (r,c),s in cells.items() if s.startswith("(th")}
    included = {r for r,c in cells}
    paths, mapped, default, explicit = {}, {}, {}, set()
    col_lines, row_lines = set(), set()
    for (r,c),s in cells.items():
        if s.startswith("(th"):
            span = re.match(r"^\(th[^)]*\bcs=(\d+)", s)
            width = int(span[1]) if span else 1
            if not 1 <= width <= 1000:
                return set()
            for col in range(c,c+width):
                paths.setdefault(col,[]).append((r,c))
    for i,line in enumerate(lines):
        m = re.fullmatch(r"  col (\d+) rows\(([\d,-]+)\) <- (\[\d+,\d+\](?:, \[\d+,\d+\])*)",line)
        if m:
            col = int(m[1])
            if col in mapped:
                return set()
            path = [tuple(map(int,rc)) for rc in re.findall(r"\[(\d+),(\d+)\]",m[3])]
            mapped[col] = (_ranges(m[2]) & included, path)
            col_lines.add(i)
        elif m := re.fullmatch(r"  row_hdr default: rows\(([\d,-]+)\) cols\(([\d,-]+)\) <- \[r,0\]",line):
            for r in _ranges(m[1]):
                if r in default:
                    return set()
                default[r] = _ranges(m[2])
            row_lines.add(i)
        elif m := re.match(r"  row (\d+) cols",line):
            explicit.add(int(m[1]))
        elif line.startswith(("  col ","  row_hdr ","  cell ")):
            return set()
    inferred = {c:({r for r in included-header_rows if (r,c) in cells},path)
                for c,path in paths.items()}
    stubs = {r:{c for rr,c in cells if r == rr and c>0}
             for r in included-header_rows-explicit
             if re.sub(r"^\([^)]*\)\s*", "", cells.get((r,0),"")).strip()}
    remove = set()
    if inferred == mapped:
        remove.update(col_lines)
    if default == {r:cs for r,cs in stubs.items() if cs}:
        remove.update(row_lines)
    return remove


def render_evidence(text: str, pmcid, encoding: str = "original") -> Rendering:
    if encoding not in ENCODINGS or not text.strip():
        raise ValueError("unknown encoding or empty evidence")
    raw_hash = digest(text)
    edits, links, blocks, fallbacks = [], [], [], []
    manifest = dict(encoding=encoding, pmcid=str(pmcid), raw_sha256=raw_hash,
                    rendered_sha256=raw_hash, edits=edits, links=links,
                    blocks=blocks, fallback_tables=fallbacks, version=1)
    if encoding == "original":
        return Rendering(text, manifest)
    output, seen = [], {}
    lean = encoding in ("lean", "paths")
    source_pos = visible_pos = 0

    def emit(start, end, prefix="", tag=None):
        nonlocal source_pos, visible_pos
        if not source_pos <= start <= end <= len(text):
            raise ValueError("out-of-order source")
        if text[source_pos:start] != prefix:
            edits.append([visible_pos, visible_pos + len(prefix), text[source_pos:start]])
        output.extend((prefix, text[start:end]))
        visible_pos += len(prefix)
        if tag is not None:
            links.append([tag, start, end, visible_pos, visible_pos + end - start])
        visible_pos += end - start
        source_pos = end

    raw_at = 0
    for index, block in enumerate(text.split("\n\n")):
        head, _, body = block.partition("\n")
        end = raw_at + len(block)
        gap = "\n\n" if output else ""
        start = visible_pos + len(gap)
        title = SYNTHETIC_TITLE.fullmatch(block)
        table = TABLE.match(head)
        if title and title[1] == str(pmcid).removeprefix("PMC"):
            emit(end, end, gap + f"[PMC{title[1]}]")
        elif table:
            lines = block.split("\n")
            rows = {i: _row_parts(line) for i, line in enumerate(lines) if ROW.match(line)}
            if not rows or not all(rows.values()):
                fallbacks.append(table[1])
                emit(raw_at, end, gap, table[1])
            else:
                simple = not COMPLEX.search(body)
                drop = redundant_maps(lines,rows) if encoding in ("headers","lean","paths") else set()
                at = raw_at
                for i, line in enumerate(lines):
                    line_end = at + len(line)
                    line_gap = "\n" if i else gap
                    if i in rows:
                        prefix = ROW.match(line)[0]
                        header = lean and all(line[a:b].startswith("(th") for a,b,*_ in rows[i])
                        if lean:
                            emit(at+2, at+len(prefix), line_gap + ("Header " if header else ""))
                        else:
                            emit(at, at + len(prefix), line_gap)
                        for j, (a, b, row, col, jump) in enumerate(rows[i]):
                            if header and line[a:b].startswith("(th) "):
                                a += 5
                            emit(at + a, at + b, (" | " if j else "") + jump,
                                 f"{table[1]}:r{row}:c{col}")
                    elif encoding == "paths" and i in drop and not simple and line.startswith("  col "):
                        col = line.split()[1]
                        path_start = at + line.index("<- ") + 3
                        emit(path_start, line_end, line_gap + f"c{col}: ", f"{table[1]}:path{col}")
                    elif i not in drop and not (encoding == "extended" and simple and i < len(lines)-1 and
                              line.startswith(("  row_hdr default:", "  col ")) and
                              re.match(r"^  (?:row_hdr default:|col \d+ rows)", line)):
                        strip = 2 if lean and line.startswith("  [n") else 0
                        emit(at+strip, line_end, line_gap, f"{table[1]}:line{i}")
                    at = line_end + 1
        elif head.startswith(("[Body", "[Abstract")) and " | " in head:
            path = head[1:].partition(" | ")[0].removeprefix("Body > ")
            at = raw_at + len(head) + 1
            heading = gap + "[" + path + "]"
            for line in body.splitlines():
                p = PARAGRAPH.match(line)
                if not p or not p[2]:
                    emit(at, at + len(line), heading + "\n", f"block{index}")
                    heading = ""
                else:
                    first = True
                    offset = at + p.start(2)
                    for sentence in SENTENCE_BREAK.split(p[2]):
                        a = text.index(sentence, offset, at + len(line))
                        b = a + len(sentence)
                        key = (p[1], sentence)
                        if key in seen and len(sentence) > 45:
                            links.append([p[1] + ":duplicate", a, b, *seen[key]])
                        else:
                            tag = "\n" if lean else f"\n[{p[1]}] "
                            emit(a, b, heading + tag if first else " ", p[1])
                            seen[key] = links[-1][3:5]
                            first, heading = False, ""
                        offset = b
                at += len(line) + 1
        else:
            emit(raw_at, end, gap, f"block{index}")
        blocks.append([index, raw_at, end, min(start, visible_pos), visible_pos])
        raw_at = end + 2
    emit(len(text), len(text))
    visible = "".join(output)
    manifest["rendered_sha256"] = digest(visible)
    if restore_evidence(visible, manifest) != text:
        raise ValueError("lossy evidence map")
    if any(text[a:b] != visible[c:d] for _, a, b, c, d in links):
        raise ValueError("evidence location changed")
    return Rendering(visible, manifest)
