"""Step 5 offline Evidence Recall evaluator (BM25 + pluggable Dense/Reranker hooks) across 2K/4K/8K & Oracle."""

from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag_pipeline import (
    Chunk,
    PaperBundle,
    build_queries,
    chunk_paper,
    delivered_cells,
    pack_context,
    pack_oracle_context,
    rrf_fuse,
)

PARSED_BASE = Path(__file__).resolve().parents[2] / "outputs" / "parsed-dev-93"
PAPERS_DIR = PARSED_BASE / "papers"
QGEN_DIR = PARSED_BASE / "question-pilot-v2" / "question-generation"
RESULTS_OUT = Path(__file__).resolve().parent / "results" / "dev8_bm25_recall.json"

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", re.I)


def tokenize_lexical(text: str) -> list[str]:
    return [m.group(0).casefold() for m in TOKEN_RE.finditer(text or "")]


class OkapiBM25:
    """In-paper Okapi BM25 ranker over chunk search_text."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize_lexical(c.search_text) for c in self.chunks]
        self.doc_tf = [Counter(toks) for toks in self.doc_tokens]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.avg_dl = sum(self.doc_len) / len(self.doc_len) if self.doc_len else 1.0
        self.n_docs = len(self.chunks)
        df: Counter[str] = Counter()
        for tf in self.doc_tf:
            df.update(tf.keys())
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score(self, query: str) -> dict[str, float]:
        q_terms = tokenize_lexical(query)
        scores: dict[str, float] = {}
        for chunk, tf, dl in zip(self.chunks, self.doc_tf, self.doc_len):
            s = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self.avg_dl)))
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                s += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / (f + norm)
            scores[chunk.chunk_id] = s
        return scores


def load_dev8_dataset() -> tuple[dict[str, str], dict[str, str], dict[str, str], list[dict[str, Any]]]:
    body_roles: dict[str, str] = {}
    with (PARSED_BASE / "heading-analysis" / "body_heading_roles.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("node_id"):
                body_roles[row["node_id"]] = row.get("role") or ""
    sub_roles: dict[str, str] = {}
    with (PARSED_BASE / "heading-analysis" / "subheading_roles.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("node_id"):
                sub_roles[row["node_id"]] = row.get("subheading_role") or row.get("candidate_role") or ""

    q_texts: dict[str, str] = {}
    for fname in ("core_questions.json", "supplemental_questions.json"):
        for item in json.loads((QGEN_DIR / fname).read_text(encoding="utf-8")):
            q_texts[item["question_id"]] = item["question"]

    answers = json.loads((QGEN_DIR / "answer_records_for_review.json").read_text(encoding="utf-8"))
    return body_roles, sub_roles, q_texts, answers


def _gold_evidence_targets(bundle: PaperBundle, answer_rec: Mapping[str, Any]) -> dict[str, set[str]]:
    """Classify required global node IDs into target table vs prose/context evidence nodes."""
    nid_to_rc = {nid: (tid, r, c) for (tid, r, c), nid in bundle.cell_rc_to_nid.items()}
    prose_chunk_nids = {nid for ch in bundle.chunks if ch.kind == "prose" for nid in ch.node_ids}

    table_nid = answer_rec["table"]
    required_cell_rcs: set[tuple[str, int, int]] = set()
    required_prose_nids: set[str] = set()
    other_table_nids: set[str] = {table_nid}

    raw_ids: list[str] = [table_nid]
    if answer_rec.get("measurement_context") and answer_rec["measurement_context"].get("source"):
        raw_ids.append(answer_rec["measurement_context"]["source"])
    for arm in answer_rec["arms"]:
        for key in ("arm_sources", "aggregation_unit_sources", "measurement_unit_sources", "time_sources"):
            raw_ids.extend(arm.get(key) or ())
        for vr in arm["value_records"]:
            raw_ids.extend(vr.get("source_ids") or ())

    for nid in raw_ids:
        if nid in nid_to_rc:
            tid, r, c = nid_to_rc[nid]
            required_cell_rcs.add((tid, r, c))
            if tid in bundle.short_to_nid:
                other_table_nids.add(bundle.short_to_nid[tid])
        elif nid in prose_chunk_nids:
            required_prose_nids.add(nid)
        elif nid in bundle.nid_to_short and bundle.nid_to_short[nid].startswith("t"):
            other_table_nids.add(nid)

    return {
        "table_nids": other_table_nids,
        "prose_nids": required_prose_nids,
        "cell_rcs": {f"{tid}:{r},{c}" for tid, r, c in required_cell_rcs},
    }


def evaluate_packed_recall(bundle: PaperBundle, packed: Mapping[str, Any], targets: Mapping[str, set[str]]) -> dict[str, Any]:
    """Check whether packed context includes target tables, exact Coord-Row cells, and attribution prose nodes."""
    packed_nids = set(packed["packed_node_ids"])
    cells = packed.get("packed_cells")
    if cells is None:
        cells = delivered_cells(packed["context_text"])
    cell_ids = {f"{tid}:{r},{c}" for tid, r, c in cells}

    table_hits = sum(1 for nid in targets["table_nids"] if nid in packed_nids)
    prose_hits = sum(1 for nid in targets["prose_nids"] if nid in packed_nids)
    cell_hits = len(targets["cell_rcs"] & cell_ids)

    n_tbl = len(targets["table_nids"])
    n_prose = len(targets["prose_nids"])
    n_cell = len(targets["cell_rcs"])

    table_full = table_hits == n_tbl
    prose_full = prose_hits == n_prose
    cell_full = cell_hits == n_cell
    full_hit = table_full and prose_full and cell_full
    return {
        "tokens": packed["actual_context_tokens"],
        "table_recall": table_hits / n_tbl if n_tbl else 1.0,
        "cell_recall": cell_hits / n_cell if n_cell else 1.0,
        "prose_recall": prose_hits / n_prose if n_prose else 1.0,
        "full_hit": int(full_hit),
        "table_hit": int(table_full),
        "prose_hit": int(prose_full),
    }


def run_benchmark(output: Path = RESULTS_OUT) -> dict[str, Any]:
    body_roles, sub_roles, q_texts, answers = load_dev8_dataset()
    bundles: dict[str, PaperBundle] = {}
    bm25_by_pmid: dict[str, OkapiBM25] = {}
    for rec in answers:
        pmid = rec["pmid"]
        if pmid not in bundles:
            doc = json.loads((PAPERS_DIR / f"PMID{pmid}.json").read_text(encoding="utf-8"))
            b = chunk_paper(doc, body_roles, sub_roles)
            bundles[pmid] = b
            bm25_by_pmid[pmid] = OkapiBM25(b.chunks)

    modes = [
        ("bm25_single_pure", "single", 0),
        ("bm25_multi_enrich_title_methods1", "multi", 1),
    ]
    budgets = (2048, 4096, 8192)
    report: dict[str, Any] = {"questions": len(answers), "oracle": [], "configs": {}}

    oracle_rows = []
    for rec in answers:
        b = bundles[rec["pmid"]]
        targets = _gold_evidence_targets(b, rec)
        all_req = targets["table_nids"] | targets["prose_nids"]
        oracle_packed = pack_oracle_context(b, all_req)
        ev = evaluate_packed_recall(b, oracle_packed, targets)
        oracle_rows.append({"question_id": rec["question_id"], **ev})
    report["oracle"] = {
        "mean_tokens": round(sum(r["tokens"] for r in oracle_rows) / len(oracle_rows), 1),
        "max_tokens": max(r["tokens"] for r in oracle_rows),
        "full_hit_rate": sum(r["full_hit"] for r in oracle_rows) / len(oracle_rows),
        "per_question": oracle_rows,
    }

    for mode_name, query_kind, methods_min in modes:
        for budget in budgets:
            rows = []
            for rec in answers:
                pmid = rec["pmid"]
                b = bundles[pmid]
                bm25 = bm25_by_pmid[pmid]
                targets = _gold_evidence_targets(b, rec)
                q_obj = build_queries(
                    q_texts[rec["question_id"]],
                    outcome=rec.get("outcome", ""),
                    when=rec.get("time", ""),
                    arm_1=rec["arms"][0]["arm"],
                    arm_2=rec["arms"][1]["arm"],
                    title_text=b.title_text,
                    abstract_text=b.abstract_text,
                )
                if query_kind == "single":
                    scores = bm25.score(q_obj["single"])
                    design_scores = scores
                else:
                    s_out = bm25.score(q_obj["q_outcome"])
                    s_des = bm25.score(q_obj["q_design"])
                    out_rank = [cid for cid, _ in sorted(s_out.items(), key=lambda x: (-x[1], x[0]))]
                    des_rank = [cid for cid, _ in sorted(s_des.items(), key=lambda x: (-x[1], x[0]))]
                    scores = rrf_fuse([(0.7, out_rank), (0.3, des_rank)])
                    design_scores = s_des

                packed = pack_context(
                    b,
                    scores,
                    design_scores,
                    total_budget=budget,
                    prompt_overhead=550,
                    methods_min_chunks=methods_min if budget == 2048 else (methods_min * 2 if methods_min else 0),
                    query_terms=tokenize_lexical(q_obj["q_outcome"]),
                )
                ev = evaluate_packed_recall(b, packed, targets)
                rows.append({"question_id": rec["question_id"], "aliases": q_obj["matched_aliases"], **ev})

            n = len(rows)
            report["configs"][f"{mode_name}@{budget}"] = {
                "mean_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
                "table_hit_rate": sum(r["table_hit"] for r in rows) / n,
                "mean_cell_recall": round(sum(r["cell_recall"] for r in rows) / n, 3),
                "mean_prose_recall": round(sum(r["prose_recall"] for r in rows) / n, 3),
                "full_hit_rate": sum(r["full_hit"] for r in rows) / n,
                "per_question": rows,
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS_OUT.with_name("dev8_bm25_recall_cell_ids.json"))
    rep = run_benchmark(parser.parse_args().out)
    print("ORACLE:", {k: v for k, v in rep["oracle"].items() if k != "per_question"})
    for name, cfg in rep["configs"].items():
        print(name, "->", {k: v for k, v in cfg.items() if k != "per_question"})
