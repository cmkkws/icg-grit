"""Yun rule input from visible strings only. Local coordinates never become model citations."""
import json
import re
from rag_pipeline import serialize_table_coord_row


def markdown(text):
    rows, notes = [], []
    for line in text.splitlines():
        if line.startswith("|") and line.endswith("|"):
            values = [v.strip().replace(r"\|","|") for v in re.split(r"(?<!\\)\|",line[1:-1])]
            if not all(re.fullmatch(r":?-+:?",v) for v in values):
                rows.append(values)
        else:
            notes.append(line)
    # The first displayed row is the only explicit Markdown header.
    cells = [(r,c,"th" if r==0 else "td",v,1,1)
             for r,row in enumerate(rows) for c,v in enumerate(row)]
    return "\n".join(notes), cells


def visible_grid(text, fmt):
    if fmt=="L0":
        caption,cells = markdown(text)
        notes = []
    else:
        data = json.loads(text)
        if fmt=="L4-Compact":
            return data
        notes = [dict(id=f"n{i}",text=n["text"]) for i,n in enumerate(data.get("notes",[]),1)]
        caption = data.get("caption") or ""
        caption = caption.get("text","") if isinstance(caption,dict) else caption
        caption = (data.get("label") or "")+" "+caption
        if fmt=="L2-L3":
            cells = [(int(r),*cell) for grid in data["grids"] for r,row in grid["rows"].items() for cell in row]
        else:
            cells = [(c["row"],c["column"],c["kind"],c["text"],c["rowspan"],c["colspan"])
                     for grid in data["tables"] for c in grid["cells"]]
    headers = {}
    mapping = []
    values = []
    for r,c,kind,value,rs,cs in cells:
        values.append(dict(r=r,c=c,kind=kind,text=value,rs=rs,cs=cs))
        if kind=="th":
            for col in range(c,c+cs):
                headers.setdefault(col,[]).append([r,c])
        elif headers.get(c):
            mapping.append(dict(c=c,rows=[f"{r}-{r}"],hdr=list(headers[c])))
    if fmt in ("L4","LOO-4"):
        mapping = [dict(c=c["column"],rows=[f"{c['row']}-{c['row']}"],hdr=c["headers"]["column_candidates"])
                   for grid in data["tables"] for c in grid["cells"] if c["headers"].get("column_candidates")]
    return dict(caption=caption,notes=notes,tables=[dict(cells=values,col_headers=mapping,
                rows=max((v["r"]+1 for v in values),default=0),cols=max((v["c"]+1 for v in values),default=0))])


def normalize_spans(text):
    def expand(match):
        prefix, spans, suffix = match.groups()
        return "\n".join(prefix+(s if "-" in s else f"{s}-{s}")+suffix for s in spans.split(","))
    return re.sub(r"(?m)^(  (?:col \d+ rows|row \d+ cols)\()([\d,-]+)(\) <- .*)$",expand,text)


def rule_text(fmt, visible):
    """Only (kind, displayed text) pairs are accepted. No XML, ID maps or hidden cells."""
    parts = []
    ordinal = 0
    for kind,text in visible:
        if kind!="table" or fmt=="Coord-Row" or not fmt:
            parts.append(normalize_spans(text) if kind=="table" else text)
            continue
        ordinal += 1
        data = visible_grid(text,fmt)
        if fmt=="L4-Compact":
            for grid in data["tables"]:
                grid["col_headers"] = [
                    {**h,"rows":[span if "-" in span else f"{span}-{span}"]}
                    for h in grid.get("col_headers",[]) for span in h["rows"]]
        parts.append(normalize_spans(serialize_table_coord_row({**data,"id":data.get("id") or f"t{ordinal}"})))
    return "\n\n".join(parts)
