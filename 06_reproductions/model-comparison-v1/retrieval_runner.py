"""Controlled R0..R6 (+Pop) retrieval ranking and caching using existing local HF models."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

HERE = Path(__file__).resolve().parent
REPRO = HERE.parents[0]
LINKER_DIR = REPRO / "evidence-linker-v1"
FROZEN_RAG_DIR = REPRO / "attribution-eval-v1"
for _p in (str(LINKER_DIR), str(FROZEN_RAG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_retrieval import OkapiBM25  # noqa: E402
from rag_pipeline import Chunk, count_tokens  # noqa: E402

RETRIEVAL_CONDITIONS: dict[str, dict[str, str | None]] = {
    "R0": {"embedder": None, "reranker": None},
    "R1": {"embedder": "medcpt", "reranker": None},
    "R2": {"embedder": "qwen3_emb", "reranker": None},
    "R3": {"embedder": "medcpt", "reranker": "medcpt_ce"},
    "R4": {"embedder": "qwen3_emb", "reranker": "qwen3_rerank"},
    "R5": {"embedder": "medcpt", "reranker": "qwen3_rerank"},
    "R6": {"embedder": "qwen3_emb", "reranker": "medcpt_ce"},
}

POP_QUERY = (
    "randomized allocated enrolled excluded lost to follow-up completed analyzed "
    "intention-to-treat per-protocol sample size n patients eyes teeth sites"
)


def rrf_fuse(ranked_lists: Sequence[tuple[float, Sequence[str]]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for weight, ids in ranked_lists:
        for rank, cid in enumerate(ids, 1):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
    return scores


def build_queries(question: Mapping[str, Any], *, include_pop: bool = False) -> dict[str, str]:
    iv = str(question.get("intervention") or question.get("intervention_arm") or "")
    cp = str(question.get("comparator") or question.get("comparator_arm") or "")
    oc = str(question.get("outcome") or question.get("outcome_name") or "")
    tp = str(question.get("timepoint") or "")
    q_outcome = f"{iv} vs {cp} {oc} {tp} mean SD standard deviation events sample size".strip()
    q_design = "randomized split-mouth paired-eye parallel unit of analysis patients eyes teeth sites"
    out = {"q_outcome": q_outcome, "q_design": q_design}
    if include_pop:
        out["q_pop"] = f"{iv} {cp} {POP_QUERY}".strip()
    return out


def pack_top_chunks(
    chunks: Sequence[Chunk],
    ranked_ids: Sequence[str],
    *,
    token_budget: int = 3400,
    top_k_candidates: int = 20,
) -> tuple[str, list[str]]:
    by_id = {c.chunk_id: c for c in chunks}
    selected_ids = list(ranked_ids[:top_k_candidates])
    # Preserve document order among selected chunks up to token_budget
    order_index = {c.chunk_id: idx for idx, c in enumerate(chunks)}
    ordered_sel = sorted(selected_ids, key=lambda cid: order_index.get(cid, 10**9))
    chosen: list[Chunk] = []
    used = 0
    for cid in ordered_sel:
        c = by_id.get(cid)
        if c is None:
            continue
        t = count_tokens(c.payload_text)
        if used + t > token_budget and chosen:
            continue
        chosen.append(c)
        used += t
    # Always sort chosen in original document order
    chosen.sort(key=lambda c: order_index.get(c.chunk_id, 10**9))
    return "\n\n".join(c.payload_text for c in chosen), [c.chunk_id for c in chosen]


def rank_bm25_only(chunks: Sequence[Chunk], queries: Mapping[str, str]) -> list[str]:
    bm25 = OkapiBM25(list(chunks))
    s_out = bm25.score(queries["q_outcome"])
    s_des = bm25.score(queries["q_design"])
    r_out = [k for k, _ in sorted(s_out.items(), key=lambda x: (-x[1], x[0]))]
    r_des = [k for k, _ in sorted(s_des.items(), key=lambda x: (-x[1], x[0]))]
    parts: list[tuple[float, Sequence[str]]] = [(0.7, r_out), (0.3, r_des)]
    if "q_pop" in queries:
        s_pop = bm25.score(queries["q_pop"])
        r_pop = [k for k, _ in sorted(s_pop.items(), key=lambda x: (-x[1], x[0]))]
        parts = [(0.55, r_out), (0.20, r_des), (0.25, r_pop)]
    fused = rrf_fuse(parts)
    return [k for k, _ in sorted(fused.items(), key=lambda x: (-x[1], x[0]))]


def rank_with_models(
    items: Sequence[tuple[str, Sequence[Chunk], Mapping[str, str]]],
    condition: str,
    *,
    cache_path: Path | None = None,
    device: str = "cuda",
) -> dict[str, list[str]]:
    """Compute or load ranked chunk_ids for `items = [(qid, chunks, queries), ...]`."""
    if cache_path is not None and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cfg = RETRIEVAL_CONDITIONS[condition]
    emb_name = cfg["embedder"]
    rr_name = cfg["reranker"]

    results: dict[str, list[str]] = {}
    if emb_name is None and rr_name is None:
        for qid, chunks, queries in items:
            results[qid] = rank_bm25_only(chunks, queries)
    else:
        import gc
        import torch
        from eval_dense_rerank import MedCPTBiEncoder, MedCPTReranker, Qwen3BiEncoder, Qwen3Reranker

        use_dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        # Group chunks by unique chunk-list signature (paper level)
        embedder = MedCPTBiEncoder(use_dev) if emb_name == "medcpt" else Qwen3BiEncoder(use_dev)
        doc_cache: dict[int, tuple[list[str], Any]] = {}
        try:
            stage1_ranked: dict[str, list[str]] = {}
            for qid, chunks, queries in items:
                key = id(chunks)
                if key not in doc_cache:
                    cids = [c.chunk_id for c in chunks]
                    vecs = embedder.encode_docs([c.search_text for c in chunks])
                    doc_cache[key] = (cids, vecs)
                cids, dvecs = doc_cache[key]
                bm25 = OkapiBM25(list(chunks))
                b_out = [k for k, _ in sorted(bm25.score(queries["q_outcome"]).items(), key=lambda x: (-x[1], x[0]))]
                b_des = [k for k, _ in sorted(bm25.score(queries["q_design"]).items(), key=lambda x: (-x[1], x[0]))]
                q_vecs = embedder.encode_queries([queries["q_outcome"], queries["q_design"]] + ([queries["q_pop"]] if "q_pop" in queries else []))
                d_out_scores = (dvecs @ q_vecs[0]).tolist()
                d_out = [cids[i] for i in sorted(range(len(cids)), key=lambda i: (-d_out_scores[i], cids[i]))]
                parts: list[tuple[float, Sequence[str]]] = [(0.35, b_out), (0.15, b_des), (0.50, d_out)]
                if "q_pop" in queries:
                    b_pop = [k for k, _ in sorted(bm25.score(queries["q_pop"]).items(), key=lambda x: (-x[1], x[0]))]
                    d_pop_scores = (dvecs @ q_vecs[2]).tolist()
                    d_pop = [cids[i] for i in sorted(range(len(cids)), key=lambda i: (-d_pop_scores[i], cids[i]))]
                    parts = [(0.25, b_out), (0.10, b_des), (0.40, d_out), (0.125, b_pop), (0.125, d_pop)]
                fused = rrf_fuse(parts)
                stage1_ranked[qid] = [k for k, _ in sorted(fused.items(), key=lambda x: (-x[1], x[0]))]
        finally:
            del embedder, doc_cache
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if rr_name is None:
            results = stage1_ranked
        else:
            reranker = MedCPTReranker(use_dev) if rr_name == "medcpt_ce" else Qwen3Reranker(use_dev)
            try:
                for qid, chunks, queries in items:
                    by_id = {c.chunk_id: c.search_text for c in chunks}
                    top20 = stage1_ranked[qid][:20]
                    docs = [by_id[cid] for cid in top20 if cid in by_id]
                    rr_scores = reranker.score_pairs(queries["q_outcome"], docs)
                    reranked = [cid for cid, _ in sorted(zip(top20, rr_scores), key=lambda x: (-x[1], x[0]))]
                    tail = [cid for cid in stage1_ranked[qid] if cid not in set(reranked)]
                    results[qid] = reranked + tail
            finally:
                del reranker
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return results
