"""Rank source chunks once. Serialization never changes ranking or matched membership."""
import re
from dataclasses import dataclass, field, replace
from sources import yun
from eval_retrieval import OkapiBM25, tokenize_lexical
from stage12_pipeline import pack_context_v2, outcome_abbreviations, delivered_cells

from sources import without_tables, Piece, icg, walk, table_piece, full_pieces, cfg, compact
import retrieval_runner as rr


@dataclass
class Evidence:
    pieces: list
    sep: str = "\n\n"
    fmt: str = ""
    cells: dict = field(default_factory=dict)
    protected: tuple = ()

    @property
    def text(self):
        if self.pieces and self.fmt in ("L4", "LOO-4", "L4-Compact"):
            nodes = []
            for p in self.pieces:
                if p.kind == "table":
                    nodes.append(p.text)
                    continue
                text = p.text
                # Split merged Stage-12 prose back into its cited paragraphs.
                if not p.refs:
                    nodes.append(compact({"text": text}))
                    continue
                pattern = r"\[(" + "|".join(map(re.escape, p.refs)) + r")\] "
                parts = re.split(pattern, text)
                if parts[0]:
                    nodes.append(compact({"text": parts[0]}))
                for nid, body in zip(parts[1::2], parts[2::2]):
                    nodes.append(compact({"node_id" if self.fmt == "L4" else "id":nid, "text":body}))
            return "[" + ",".join(nodes) + "]"
        return self.sep.join(p.text for p in self.pieces)

    @property
    def refs(self):
        return {k: v for p in self.pieces for k, v in p.refs.items()}

    @property
    def ids(self):
        return [p.key for p in self.pieces]

    @property
    def blocks(self):
        return [dict(text=p.text, modality=p.kind, short_ids=sorted(set(p.refs.values())))
                for p in self.pieces]


def case_queries(bundle,c):
    if "task" in c:
        return yun._case_queries(bundle,c)
    return dict(q_outcome=" ".join(c[k] for k in ("question_text","outcome","timepoint","arm_1_name","arm_2_name")),
                q_design=icg.DESIGN_QUERY)


def rank(cases, papers, ranker, dry):
    if ranker not in cfg.RANKERS:
        raise ValueError(ranker)
    items = []
    for q, c in cases.items():
        p = papers[c["pmcid"]]
        if p.bundle is None:
            p.bundle = icg.chunk_paper_v2(p.doc, p.roles, include_figures=True)
        query = case_queries(p.bundle,c)
        items.append((q, p.bundle.chunks, query))
    if dry or ranker == "R0":
        result = {}
        for q,chunks,query in items:
            bm = OkapiBM25(chunks)
            result[q] = (bm.score(query["q_outcome"]),bm.score(query["q_design"]))
        return result
    # rank_with_models mixes BM25 into every dense arm. Retain only the frozen
    # pure dense score and apply the matching cross-encoder to its top 20.
    import gc
    import torch
    import eval_dense_rerank as dense
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = rr.RETRIEVAL_CONDITIONS[ranker]
    encoder = dense.MedCPTBiEncoder if spec["embedder"] == "medcpt" else dense.Qwen3BiEncoder
    queries = {q: query for q, _, query in items}
    answers = [{"question_id": q, "pmid": c["pmcid"]} for q, c in cases.items()]
    bundles = {pmc: paper.bundle for pmc, paper in papers.items()}
    model = encoder(device)
    try:
        vectors = {k: model.encode_docs([c.search_text for c in b.chunks]) for k,b in bundles.items()}
        outcome = model.encode_queries([v["q_outcome"] for v in queries.values()])
        design = model.encode_queries([v["q_design"] for v in queries.values()])
        empty = {q: {} for q in cases}
        design_scores, scores, _ = dense.score_dense_queries(bundles, answers, vectors, outcome, design, empty, empty)
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    if spec["reranker"]:
        cross = dense.MedCPTReranker if spec["reranker"] == "medcpt_ce" else dense.Qwen3Reranker
        model = cross(device)
        try:
            scores = dense.rerank_queries(model, bundles, answers, queries, scores, top_k=20)
        finally:
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    return {q: (s,design_scores[q]) for q,s in scores.items()}


def render_chunks(paper, fmt):
    bundle = paper.bundle
    wraps = {w["node_id"]: w for region in paper.doc["regions"] for w in walk(region["blocks"])
             if w["kind"] == "table-wrap"}
    pieces = {}
    for ch in bundle.chunks:
        key = ch.chunk_id
        if ch.kind in ("table", "table_stub"):
            nid = ch.node_ids[0]
            pieces[key] = table_piece(key, wraps[nid], bundle.nid_to_short[nid], bundle.nid_to_short, fmt)
            continue
        text = ch.payload_text
        refs = {}
        def replace(m):
            sid = m[1]
            if fmt in ("L0", "LOO-4", "L2-L3"):
                return ""
            label = bundle.short_to_nid[sid] if fmt == "L4" else sid
            refs[label] = sid
            return f"[{label}] "
        text = re.sub(r"^\[([^\]\n]+) \| [^\]\n]+\]\n", r"\1\n", text)
        text = re.sub(r"\[([pf]\d+)\] *", replace, text)
        pieces[key] = Piece(key, "figure" if ch.kind == "figure" else "text", text, refs)
    return pieces


def project(wrap, coords):
    grids = []
    for grid in wrap["tables"]:
        cells = [c for c in grid["cells"] if (c["row"],c["column"]) in coords]
        keep = {c["node_id"] for c in cells}
        grids.append({**grid, "cells":[{**c, "headers":{
            k:[nid for nid in vs if nid in keep] for k,vs in c["headers"].items()}} for c in cells]})
    return {**wrap, "tables":grids}


def pack(paper, case, scores, budget, overhead, exclude):
    bundle = paper.bundle
    if exclude:
        bundle = replace(bundle,chunks=[c for c in bundle.chunks if c.chunk_id not in exclude])
    query = case_queries(bundle,case)
    if "task" in case:
        terms = tokenize_lexical(" ".join((query["q_outcome"],case["intervention"],case["comparator"])))
    else:
        terms = list(dict.fromkeys(icg._tokenize(" ".join(case[k] for k in
                                   ("outcome","timepoint","arm_1_name","arm_2_name")))))
    aliases = outcome_abbreviations(case["outcome"],"\n".join(c.payload_text for c in bundle.chunks))
    packed = pack_context_v2(bundle,*scores,total_budget=budget,prompt_overhead=overhead,
                             methods_min_chunks=1,query_terms=terms,prune_oversized_tables=True,
                             row_outcome_aliases=aliases)
    protected = tuple(packed["selected_chunk_ids"][:packed["methods_protected"]])
    return {k:packed["context_text"][m["start"]:m["end"]] for k,m in packed["selected_payloads"].items()}, protected


class Inputs:
    def __init__(self, dev, papers, dry, count):
        self.dev, self.papers, self.dry, self.count = dev, papers, dry, count
        self.rendered, self.ranks, self.matched, self.plans = {}, {}, {}, {}

    def prepare(self, run):
        if run.ranker:
            key = "R0" if self.dry else run.ranker
            if key not in self.ranks:
                self.ranks[key] = rank(self.dev, self.papers, key, self.dry)
            self.scores = self.ranks[key]
            self.order = {q:[c.chunk_id for c in sorted(self.papers[self.dev[q]["pmcid"]].bundle.chunks,
                          key=lambda c:(-s[0][c.chunk_id],c.order_index))] for q,s in self.scores.items()}

    def pieces(self, paper, fmt, full):
        key = (id(paper), fmt, full)
        if key not in self.rendered:
            self.rendered[key] = full_pieces(paper, fmt) if full else render_chunks(paper, fmt)
        return self.rendered[key]

    def get(self, run, q, overhead, exclude=()):
        case = self.dev[q]
        paper = self.papers[case["pmcid"]]
        if not run.ranker:
            pieces = self.pieces(paper, run.fmt, True)
            if run.name == "No-Table":
                pieces = without_tables(pieces)
            return Evidence(pieces, "" if "task" in case else "\n\n", run.fmt)
        if run.stage == 2 and q in self.matched:
            selected, protected = self.matched[q]
        else:
            cache_key = (q,id(self.scores),run.budget,overhead,tuple(exclude))
            if cache_key not in self.plans:
                self.plans[cache_key] = pack(paper,case,self.scores[q],run.budget,overhead,exclude)
            selected, protected = self.plans[cache_key]
            if run.stage == 2:
                self.matched[q] = selected, protected
        parts = self.pieces(paper, run.fmt, False)
        bundle = paper.bundle
        wraps = {w["node_id"]:w for reg in paper.doc["regions"] for w in walk(reg["blocks"])
                 if w["kind"]=="table-wrap"}
        result = Evidence([],fmt=run.fmt,protected=protected)
        for ch in bundle.chunks:
            key = ch.chunk_id
            if key not in selected:
                continue
            payload = selected[key]
            part = parts[key]
            if ch.kind == "table":
                nid = ch.node_ids[0]
                tid = bundle.nid_to_short[nid]
                coords = {(r,c) for t,r,c in delivered_cells(payload) if t==tid}
                if not coords and any(t["cells"] for t in wraps[nid]["tables"]):
                    raise ValueError(f"No cells in selected payload {q}/{key}")
                result.cells[key] = sorted(coords)
                part = table_piece(key,project(wraps[nid],coords),tid,bundle.nid_to_short,run.fmt)
            elif ch.payload_text != payload:
                # Never expand a prefix selected by the upstream abstract fallback.
                part = render_chunks(replace(paper,bundle=replace(bundle,chunks=[
                    replace(ch,payload_text=payload)])),run.fmt)[key]
            result.pieces.append(part)
        return result

    def reference_tables(self, run, q, evidence):
        p = self.papers[self.dev[q]["pmcid"]]
        parts = self.pieces(p, "L4", run.ranker is None)
        if run.ranker:
            bundle = p.bundle
            tables = {ch.chunk_id:ch.node_ids[0] for ch in bundle.chunks if ch.kind=="table"}
            wraps = {w["node_id"]:w for reg in p.doc["regions"] for w in walk(reg["blocks"])
                     if w["kind"]=="table-wrap"}
            from sources import structured
            return [structured(project(wraps[tables[k]],set(evidence.cells[k])),"L4")
                    if k in evidence.cells else parts[k].text for k in evidence.ids if parts[k].kind=="table"]
        same = parts
        return [v.text for v in same if v.kind == "table"]


def model_versions(ranker, dry):
    if dry or ranker in (None,"R0"):
        return {}
    from huggingface_hub.constants import HF_HUB_CACHE
    from pathlib import Path
    names = (["ncbi/MedCPT-Query-Encoder","ncbi/MedCPT-Article-Encoder"]
             if ranker in ("R1","R3") else ["Qwen/Qwen3-Embedding-0.6B"])
    if ranker=="R3":
        names.append("ncbi/MedCPT-Cross-Encoder")
    if ranker=="R4":
        names.append("Qwen/Qwen3-Reranker-0.6B")
    return {name:(Path(HF_HUB_CACHE)/("models--"+name.replace("/","--"))/"refs"/"main").read_text().strip()
            for name in names}
