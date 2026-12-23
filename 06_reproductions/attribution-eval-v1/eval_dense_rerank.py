"""Step 5 full offline Evidence Recall & timing benchmark: BM25 vs MedCPT vs Qwen3-Embedding + 2x2 Rerankers."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_retrieval import (
    OkapiBM25,
    _gold_evidence_targets,
    evaluate_packed_recall,
    load_dev8_dataset,
    tokenize_lexical,
)
from rag_pipeline import (
    PaperBundle,
    build_queries,
    chunk_paper,
    pack_context,
    pack_oracle_context,
    rrf_fuse,
)

PAPERS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "parsed-dev-93" / "papers"
RESULTS_OUT = Path(__file__).resolve().parent / "results" / "dev8_dense_rerank_recall.json"
BUDGETS = (2048, 4096, 8192)
QUERY_INSTRUCT = (
    "Given a clinical trial numeric attribution query, retrieve the relevant table or "
    "methods/results passage needed to extract the value, unit, and sample size"
)
RERANK_INSTRUCT = (
    "Given a clinical trial numeric attribution query, judge whether the document chunk contains "
    "relevant outcome statistics, treatment arm mappings, analysis unit, or sample denominator evidence"
)
QWEN_RERANK_PREFIX = (
    "<|im_start|>system\n"
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
QWEN_RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class MedCPTBiEncoder:
    """NCBI MedCPT dual encoder using [CLS] pooling (max_length=512)."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.q_tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
        self.q_mod = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").to(device).eval()
        self.a_tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")
        self.a_mod = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder").to(device).eval()

    @torch.no_grad()
    def encode_docs(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = self.a_tok(batch, truncation=True, padding=True, max_length=512, return_tensors="pt").to(self.device)
            out = self.a_mod(**enc).last_hidden_state[:, 0, :]
            vecs.append(out.float().cpu().numpy())
        return _l2_normalize(np.vstack(vecs))

    @torch.no_grad()
    def encode_queries(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = self.q_tok(batch, truncation=True, padding=True, max_length=128, return_tensors="pt").to(self.device)
            out = self.q_mod(**enc).last_hidden_state[:, 0, :]
            vecs.append(out.float().cpu().numpy())
        return _l2_normalize(np.vstack(vecs))


class Qwen3BiEncoder:
    """Qwen3-Embedding-0.6B with last-token pooling and query instructions."""

    def __init__(self, device: str, model_id: str = "Qwen/Qwen3-Embedding-0.6B") -> None:
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.mod = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

    @staticmethod
    def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
        if left_padding:
            return last_hidden_states[:, -1]
        seq_len = attention_mask.sum(dim=1) - 1
        return last_hidden_states[torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device), seq_len]

    @torch.no_grad()
    def _encode(self, texts: Sequence[str], batch_size: int = 8) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = self.tok(batch, padding=True, truncation=True, max_length=2048, return_tensors="pt").to(self.device)
            out = self.mod(**enc)
            emb = self._last_token_pool(out.last_hidden_state, enc["attention_mask"])
            emb = torch.nn.functional.normalize(emb.float(), p=2, dim=1)
            vecs.append(emb.cpu().numpy())
        return np.vstack(vecs)

    def encode_docs(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        formatted = [f"Instruct: {QUERY_INSTRUCT}\nQuery:{q}" for q in texts]
        return self._encode(formatted)


class MedCPTReranker:
    """NCBI MedCPT-Cross-Encoder reranker (max_length=512)."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Cross-Encoder")
        self.mod = AutoModelForSequenceClassification.from_pretrained("ncbi/MedCPT-Cross-Encoder").to(device).eval()

    @torch.no_grad()
    def score_pairs(self, query: str, docs: Sequence[str], batch_size: int = 16) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(docs), batch_size):
            sub = list(docs[i : i + batch_size])
            pairs = [[query, d] for d in sub]
            enc = self.tok(pairs, truncation=True, padding=True, max_length=512, return_tensors="pt").to(self.device)
            logits = self.mod(**enc).logits.squeeze(-1).float().cpu().tolist()
            if isinstance(logits, float):
                logits = [logits]
            scores.extend(float(x) for x in logits)
        return scores


class Qwen3Reranker:
    """Qwen3-Reranker-0.6B using yes/no causal logits."""

    def __init__(self, device: str, model_id: str = "Qwen/Qwen3-Reranker-0.6B") -> None:
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.mod = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
        self.yes_id = self.tok.convert_tokens_to_ids("yes")
        self.no_id = self.tok.convert_tokens_to_ids("no")

    @torch.no_grad()
    def score_pairs(self, query: str, docs: Sequence[str], batch_size: int = 4) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(docs), batch_size):
            sub = list(docs[i : i + batch_size])
            prompts = [
                f"{QWEN_RERANK_PREFIX}<Instruct>: {RERANK_INSTRUCT}\n<Query>: {query}\n<Document>: {d}{QWEN_RERANK_SUFFIX}"
                for d in sub
            ]
            enc = self.tok(prompts, padding=True, truncation=True, max_length=2048, return_tensors="pt").to(self.device)
            logits = self.mod(**enc).logits[:, -1, :]
            pair_logits = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=-1).float()
            probs = torch.nn.functional.softmax(pair_logits, dim=-1)[:, 1].cpu().tolist()
            scores.extend(float(x) for x in probs)
        return scores


def _rank_ids(score_map: Mapping[str, float]) -> list[str]:
    return [cid for cid, _ in sorted(score_map.items(), key=lambda x: (-x[1], x[0]))]


def score_bm25_queries(answers, bm25_by_pmid, queries):
    outcome_scores, design_scores, fused_scores = {}, {}, {}
    for rec in answers:
        qid = rec["question_id"]
        bm25 = bm25_by_pmid[rec["pmid"]]
        outcome = bm25.score(queries[qid]["q_outcome"])
        design = bm25.score(queries[qid]["q_design"])
        outcome_scores[qid] = outcome
        design_scores[qid] = design
        fused_scores[qid] = rrf_fuse([(0.7, _rank_ids(outcome)), (0.3, _rank_ids(design))])
    return outcome_scores, design_scores, fused_scores


def score_dense_queries(bundles, answers, doc_vecs, outcome_vecs, design_vecs, bm25_out, bm25_des):
    design_scores, dense_scores, hybrid_scores = {}, {}, {}
    for idx, rec in enumerate(answers):
        qid = rec["question_id"]
        pmid = rec["pmid"]
        vectors = doc_vecs[pmid]
        outcome_values = vectors @ outcome_vecs[idx]
        design_values = vectors @ design_vecs[idx]
        chunks = bundles[pmid].chunks
        outcome = {chunk.chunk_id: float(outcome_values[i]) for i, chunk in enumerate(chunks)}
        design = {chunk.chunk_id: float(design_values[i]) for i, chunk in enumerate(chunks)}
        outcome_rank = _rank_ids(outcome)
        design_rank = _rank_ids(design)
        design_scores[qid] = design
        dense_scores[qid] = rrf_fuse([(0.7, outcome_rank), (0.3, design_rank)])
        hybrid_scores[qid] = rrf_fuse([
            (0.35, _rank_ids(bm25_out[qid])),
            (0.35, outcome_rank),
            (0.15, _rank_ids(bm25_des[qid])),
            (0.15, design_rank),
        ])
    return design_scores, dense_scores, hybrid_scores


def rerank_queries(reranker, bundles, answers, queries, pool_scores, top_k=20):
    reranked = {}
    for rec in answers:
        qid = rec["question_id"]
        chunks = {chunk.chunk_id: chunk for chunk in bundles[rec["pmid"]].chunks}
        pool = pool_scores[qid]
        candidate_ids = _rank_ids(pool)[:top_k]
        scores = reranker.score_pairs(queries[qid]["q_outcome"], [chunks[cid].search_text for cid in candidate_ids])
        ranked = {cid: float(score) for cid, score in zip(candidate_ids, scores)}
        floor = min(ranked.values(), default=0.0) - 10.0
        for cid in chunks:
            if cid not in ranked:
                ranked[cid] = floor + pool.get(cid, 0.0)
        reranked[qid] = ranked
    return reranked


def _eval_config(
    bundles: Mapping[str, PaperBundle],
    answers: Sequence[Mapping[str, Any]],
    q_objs: Mapping[str, Mapping[str, str]],
    targets_by_qid: Mapping[str, Mapping[str, set[str]]],
    outcome_scores_by_qid: Mapping[str, Mapping[str, float]],
    design_scores_by_qid: Mapping[str, Mapping[str, float]],
    methods_min_2k: int = 1,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for budget in BUDGETS:
        rows = []
        for rec in answers:
            qid = rec["question_id"]
            b = bundles[rec["pmid"]]
            packed = pack_context(
                b,
                outcome_scores_by_qid[qid],
                design_scores_by_qid[qid],
                total_budget=budget,
                prompt_overhead=550,
                methods_min_chunks=methods_min_2k if budget == 2048 else methods_min_2k * 2,
                query_terms=tokenize_lexical(q_objs[qid]["q_outcome"]),
            )
            ev = evaluate_packed_recall(b, packed, targets_by_qid[qid])
            rows.append({"question_id": qid, **ev})
        n = len(rows)
        out[f"@{budget}"] = {
            "mean_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
            "table_hit_rate": round(sum(r["table_hit"] for r in rows) / n, 3),
            "mean_cell_recall": round(sum(r["cell_recall"] for r in rows) / n, 3),
            "mean_prose_recall": round(sum(r["prose_recall"] for r in rows) / n, 3),
            "full_hit_rate": round(sum(r["full_hit"] for r in rows) / n, 3),
            "per_question": rows,
        }
    return out


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    body_roles, sub_roles, q_texts, answers = load_dev8_dataset()

    bundles: dict[str, PaperBundle] = {}
    bm25_by_pmid: dict[str, OkapiBM25] = {}
    q_objs: dict[str, dict[str, str]] = {}
    targets_by_qid: dict[str, dict[str, set[str]]] = {}

    for rec in answers:
        pmid = rec["pmid"]
        if pmid not in bundles:
            doc = json.loads((PAPERS_DIR / f"PMID{pmid}.json").read_text(encoding="utf-8"))
            b = chunk_paper(doc, body_roles, sub_roles)
            bundles[pmid] = b
            bm25_by_pmid[pmid] = OkapiBM25(b.chunks)
        b = bundles[pmid]
        qid = rec["question_id"]
        q_objs[qid] = build_queries(
            q_texts[qid],
            outcome=rec.get("outcome", ""),
            when=rec.get("time", ""),
            arm_1=rec["arms"][0]["arm"],
            arm_2=rec["arms"][1]["arm"],
            title_text=b.title_text,
            abstract_text=b.abstract_text,
        )
        targets_by_qid[qid] = _gold_evidence_targets(b, rec)

    timings: dict[str, float] = {}
    all_qids = [rec["question_id"] for rec in answers]
    q_out_list = [q_objs[qid]["q_outcome"] for qid in all_qids]
    q_des_list = [q_objs[qid]["q_design"] for qid in all_qids]

    t0 = time.perf_counter()
    bm25_out, bm25_des, bm25_fused = score_bm25_queries(answers, bm25_by_pmid, q_objs)
    timings["bm25_total_sec"] = round(time.perf_counter() - t0, 3)

    def run_dense_family(name: str, encoder: Any):
        t_doc0 = time.perf_counter()
        doc_vecs: dict[str, np.ndarray] = {}
        for pmid, b in bundles.items():
            doc_vecs[pmid] = encoder.encode_docs([c.search_text for c in b.chunks])
        timings[f"{name}_doc_encode_sec"] = round(time.perf_counter() - t_doc0, 2)

        t_q0 = time.perf_counter()
        q_out_vecs = encoder.encode_queries(q_out_list)
        q_des_vecs = encoder.encode_queries(q_des_list)
        timings[f"{name}_query_encode_sec"] = round(time.perf_counter() - t_q0, 2)

        return score_dense_queries(bundles, answers, doc_vecs, q_out_vecs, q_des_vecs, bm25_out, bm25_des)

    medcpt = MedCPTBiEncoder(device)
    med_des, med_fused, med_hybrid = run_dense_family("medcpt", medcpt)
    del medcpt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    qwen_emb = Qwen3BiEncoder(device)
    qw_des, qw_fused, qw_hybrid = run_dense_family("qwen3_emb_0.6b", qwen_emb)
    del qwen_emb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def timed_rerank(name, reranker, pool_scores):
        start = time.perf_counter()
        scores = rerank_queries(reranker, bundles, answers, q_objs, pool_scores)
        timings[f"{name}_rerank_8q_sec"] = round(time.perf_counter() - start, 2)
        return scores

    med_ce = MedCPTReranker(device)
    rr_med_to_medce = timed_rerank("med_to_medce", med_ce, med_hybrid)
    rr_qw_to_medce = timed_rerank("qw_to_medce", med_ce, qw_hybrid)
    del med_ce
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    qw_rerank = Qwen3Reranker(device)
    rr_qw_to_qwrr = timed_rerank("qw_to_qwrr", qw_rerank, qw_hybrid)
    rr_med_to_qwrr = timed_rerank("med_to_qwrr", qw_rerank, med_hybrid)
    del qw_rerank
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    configs = {
        "1_bm25_multi": _eval_config(bundles, answers, q_objs, targets_by_qid, bm25_fused, bm25_des),
        "2_medcpt_only": _eval_config(bundles, answers, q_objs, targets_by_qid, med_fused, med_des),
        "3_qwen3_emb_only": _eval_config(bundles, answers, q_objs, targets_by_qid, qw_fused, qw_des),
        "4_hybrid_bm25_medcpt": _eval_config(bundles, answers, q_objs, targets_by_qid, med_hybrid, med_des),
        "5_hybrid_bm25_qwen3": _eval_config(bundles, answers, q_objs, targets_by_qid, qw_hybrid, qw_des),
        "6_rerank_medcpt_to_medce_domain": _eval_config(bundles, answers, q_objs, targets_by_qid, rr_med_to_medce, med_des),
        "7_rerank_qwen3_to_qwrr_sota": _eval_config(bundles, answers, q_objs, targets_by_qid, rr_qw_to_qwrr, qw_des),
        "8_rerank_medcpt_to_qwrr_cross": _eval_config(bundles, answers, q_objs, targets_by_qid, rr_med_to_qwrr, med_des),
        "9_rerank_qwen3_to_medce_cross": _eval_config(bundles, answers, q_objs, targets_by_qid, rr_qw_to_medce, qw_des),
    }

    summary = {"device": device, "timings": timings, "configs": configs}
    RESULTS_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("TIMINGS:", json.dumps(timings, indent=2))
    for cname, res in configs.items():
        line = " | ".join(
            f"{b}: tbl={res[b]['table_hit_rate']} cell={res[b]['mean_cell_recall']} prose={res[b]['mean_prose_recall']} FULL={res[b]['full_hit_rate']}"
            for b in ("@2048", "@4096", "@8192")
        )
        print(f"{cname}: {line}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS_OUT.with_name("dev8_dense_rerank_recall_cell_ids.json"))
    RESULTS_OUT = parser.parse_args().out
    main()
