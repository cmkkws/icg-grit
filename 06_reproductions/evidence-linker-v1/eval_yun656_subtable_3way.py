"""Build the controlled Yun-656 context cache or run the opt-in extraction benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import FunctionType
from typing import Any, Callable, Mapping

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from canonical_normalizer import canonicalize_document, parse_yun_xml_preserving_tables
from subtable_indexer import (
    CONDITIONS, MAX_CONTEXT_TOKENS, PROMPT_OVERHEAD, TOTAL_BUDGET,
    SubtableChunk, _Grid, _active_candidates, _candidate_bm25, build_dual_subtable_chunks, pack_3way_context,
)
from eval_retrieval import OkapiBM25
from rag_pipeline import build_queries, chunk_paper, count_tokens, delivered_cells, rrf_fuse
from yun_link_helpers import _split_multi_grid_wraps

REPRO = HERE.parent
YUN_JSONL = REPRO / "paper-aligned-v2" / "prepared" / "yun.jsonl"
YUN_XML_DIR = REPRO / "yun-2024" / "upstream" / "evaluation" / "data" / "abstract_and_results_xml_files"
DEV_CASES = REPRO / "chat-sol-high-66-20261107" / "inputs" / "cases.json"
TASKS = {"binary_outcomes": "B", "continuous_outcomes": "C"}
RANKERS = ("hybrid_rerank", "bm25")
SPLIT_SIZES = {
    "all_656": 656, "binary_171": 171, "continuous_485": 485,
    "dev_66": 66, "heldout_pmcid_isolated_267": 267,
}
HYBRID_TOP_K = 20
HYBRID_MIN_GRID_QUOTA = 6
GENERATED_SLICE_COUNTS = (
    "decomposed_tables", "starved_decomposed_tables",
    "generated_subtables", "generated_subtables_with_single_numeric_rows",
)
PROTOCOL = {
    "version": 5, "ranker": RANKERS[0], "conditions": list(CONDITIONS),
    "total_budget": TOTAL_BUDGET, "prompt_overhead": PROMPT_OVERHEAD,
    "max_context_tokens": MAX_CONTEXT_TOKENS, "small_table_max_tokens": 1000,
    "subtable_target_tokens": 550, "methods_min_chunks": 1,
    "context_tokenizer": "cl100k_base",
    "cond1_table_level": "Restored table-level parse without Evidence Linker",
    "cond1_packer": "Legacy Methods quota can use tables, join margin 4, stops below 80 tokens",
    "cond2_cond3_packer": "Prose-only Methods quota, exact serialized token count, no early stop",
    "cond3_pinned": "Title, condition 2 tables and all condition 2 Methods prose",
    "bm25_corpus": "Base prose and intact source tables only",
    "subtable_priority": "Best row cluster at its parent rank, later clusters yield one place each",
    "hybrid_top_k": HYBRID_TOP_K,
    "hybrid_min_grid_quota": HYBRID_MIN_GRID_QUOTA,
    "hybrid_rerank_pools": "All base chunks once, then up to 20 active slices with coverage by table grid",
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_cases(pmcids: set[str] | None = None) -> dict[str, dict[str, Any]]:
    dev = _read_json(DEV_CASES)
    dev_keys = {(item["task"], str(item["id"])) for item in dev}
    dev_papers = {str(item["pmcid"]) for item in dev}
    cases = {}
    with YUN_JSONL.open(encoding="utf-8-sig") as source:
        for line in source:
            if not line.strip():
                continue
            item = json.loads(line)
            if item["task"] not in TASKS:
                continue
            row = item["row"]
            paper = str(row["pmcid"])
            if pmcids is not None and paper not in pmcids:
                continue
            sid = f"{TASKS[item['task']]}_{item['id']}"
            if sid in cases:
                raise ValueError(f"Duplicate Yun sample ID {sid}")
            cases[sid] = {
                "sample_id": sid, "id": str(item["id"]), "pmcid": paper, "task": item["task"],
                **{key: str(row.get(key) or "") for key in ("intervention", "comparator", "outcome")},
                "in_yun66_dev": (item["task"], str(item["id"])) in dev_keys,
                "pmcid_isolated_from_yun66": paper not in dev_papers,
                "row": row,
            }
    if pmcids is not None and (missing := pmcids - {c["pmcid"] for c in cases.values()}):
        raise ValueError(f"No extraction cases found for PMCIDs {sorted(missing)}")
    return cases


def _splits(cases: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    return {
        "all_656": list(cases),
        "binary_171": [s for s, c in cases.items() if c["task"] == "binary_outcomes"],
        "continuous_485": [s for s, c in cases.items() if c["task"] == "continuous_outcomes"],
        "dev_66": [s for s, c in cases.items() if c["in_yun66_dev"]],
        "heldout_pmcid_isolated_267": [s for s, c in cases.items() if c["pmcid_isolated_from_yun66"]],
    }


def _summary_splits(splits: dict[str, list[str]], split: str) -> dict[str, list[str]]:
    if split == "all_656":
        return splits
    selected = set(splits[split])
    summary_splits = {split: splits[split]}
    for name, sids in splits.items():
        if name in ("all_656", split):
            continue
        members = [sid for sid in sids if sid in selected]
        if members:
            # Count suffixes refer to complete canonical splits.
            label = name if len(members) == SPLIT_SIZES[name] else name.rsplit("_", 1)[0]
            summary_splits[label] = members
    return summary_splits


def _restored_bundle(pmcid: str):
    raw = (YUN_XML_DIR / f"PMC{pmcid}.xml").read_text(encoding="utf-8")
    doc, roles = parse_yun_xml_preserving_tables(raw, pmcid)
    for region in doc["regions"]:
        region["blocks"] = _split_multi_grid_wraps(region.get("blocks", []))
    canon = canonicalize_document(doc, body_roles=roles)
    bundle = chunk_paper(doc, body_roles=roles)
    return build_dual_subtable_chunks(bundle, canon), canon


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _case_queries(bundle, case: Mapping[str, Any]) -> dict[str, str]:
    intervention, comparator, outcome = (case[key] for key in ("intervention", "comparator", "outcome"))
    return build_queries(
        f"Intervention: {intervention}. Comparator: {comparator}. Outcome: {outcome}.",
        outcome=outcome, arm_1=intervention, arm_2=comparator,
        title_text=bundle.title_text, abstract_text=bundle.abstract_text,
    )


def _hybrid_slice_shortlist(slices: Mapping[str, SubtableChunk], fused_ids) -> list[str]:
    grid_by_id = {cid: (ch.table_short_id, ch.grid_index) for cid, ch in slices.items()}
    n = len(set(grid_by_id.values()))
    if not n:
        return []
    quota = max(HYBRID_MIN_GRID_QUOTA, HYBRID_TOP_K // n)
    by_grid = defaultdict(list)
    for cid in dict.fromkeys(fused_ids):
        if cid in grid_by_id:
            peers = by_grid[grid_by_id[cid]]
            if len(peers) < quota:
                peers.append(cid)
    # Reserve one slot for each grid before filling remaining slots by fused rank.
    first = [peers[0] for peers in by_grid.values()][:HYBRID_TOP_K]
    extras = {cid for peers in by_grid.values() for cid in peers[1:]}
    return first + [cid for cid in dict.fromkeys(fused_ids) if cid in extras][:HYBRID_TOP_K - len(first)]


def _hybrid_paper_scorer(chunks, vectors, query_vectors, reranker, rank_ids):
    chunk_by_id = {ch.chunk_id: ch for ch in chunks}
    base = OkapiBM25([ch for ch in chunk_by_id.values() if not isinstance(ch, SubtableChunk)])
    slices = {ch.chunk_id: ch for ch in _active_candidates(chunks) if isinstance(ch, SubtableChunk)}
    active = _candidate_bm25(base, list(slices.values()))
    doc_index = {ch.chunk_id: index for index, ch in enumerate(chunks)}

    def score(_base_chunks, candidates, queries):
        is_baseline = not any(isinstance(ch, SubtableChunk) for ch in candidates)
        index = base if is_baseline else active
        candidate_ids = [ch.chunk_id for ch in index.chunks]
        outcome_query, design_query = queries["q_outcome"], queries["q_design"]
        if not candidate_ids:
            return {}, {}
        candidate_vectors = vectors[[doc_index[cid] for cid in candidate_ids]]
        dense_design = dict(zip(candidate_ids, map(float, candidate_vectors @ query_vectors[design_query])))
        if is_baseline:
            scores = reranker.score_pairs(outcome_query, [chunk_by_id[cid].search_text for cid in candidate_ids])
            return dict(zip(candidate_ids, map(float, scores), strict=True)), dense_design
        bm25_outcome = index.score(outcome_query)
        bm25_design = index.score(design_query)
        dense_outcome = dict(zip(candidate_ids, map(float, candidate_vectors @ query_vectors[outcome_query])))
        fused = rrf_fuse([
            (0.35, rank_ids(bm25_outcome)), (0.35, rank_ids(dense_outcome)),
            (0.15, rank_ids(bm25_design)), (0.15, rank_ids(dense_design)),
        ])
        top_ids = _hybrid_slice_shortlist(slices, rank_ids(fused))
        scores = reranker.score_pairs(outcome_query, [slices[cid].search_text for cid in top_ids])
        reranked = dict(zip(top_ids, map(float, scores), strict=True))
        floor = min(reranked.values()) - 10.0
        return {cid: reranked.get(cid, floor + fused[cid]) for cid in candidate_ids}, dense_design

    return score


def _hybrid_scorers(papers, queries_by_case):
    import torch
    from eval_dense_rerank import Qwen3BiEncoder, Qwen3Reranker, _rank_ids

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = Qwen3BiEncoder(device)
    doc_vectors = {
        pmcid: encoder.encode_docs([ch.search_text for ch in bundle.chunks])
        for pmcid, (bundle, _) in papers.items() if bundle.chunks
    }
    texts = list(dict.fromkeys(
        queries[key] for queries in queries_by_case.values() for key in ("q_outcome", "q_design")
    ))
    query_vectors = dict(zip(texts, encoder.encode_queries(texts), strict=True))
    del encoder
    if device == "cuda":
        torch.cuda.empty_cache()
    reranker = Qwen3Reranker(device)
    return {
        pmcid: _hybrid_paper_scorer(bundle.chunks, doc_vectors[pmcid], query_vectors, reranker, _rank_ids)
        for pmcid, (bundle, _) in papers.items() if bundle.chunks
    }


def _source_diagnostics(bundle, canon):
    active_slices = {ch.chunk_id: ch for ch in _active_candidates(bundle.chunks) if isinstance(ch, SubtableChunk)}
    slices_by_grid = defaultdict(list)
    for ch in active_slices.values():
        slices_by_grid[ch.table_short_id, ch.grid_index].append(ch.subtable)
    # Dense fusion ranks every active slice. Coverage depends only on which grids exist and the cap.
    shortlisted = _hybrid_slice_shortlist(active_slices, active_slices)
    covered = {(active_slices[cid].table_short_id, active_slices[cid].grid_index) for cid in shortlisted}
    decomposed = {tid for tid, _ in slices_by_grid}
    parents = {ch.short_ids[0]: ch for ch in bundle.chunks if ch.kind == "table"}
    intact = {
        tid: delivered_cells(ch.payload_text) for tid, ch in parents.items() if tid not in decomposed
    }
    comparison_values = {}
    numeric_values = {}
    isolated_slices = 0
    for table in canon["tables"]:
        tid = table.short_table_id
        slices = slices_by_grid.get((tid, table.grid_index))
        if not slices:
            continue
        grid = _Grid(table, parents[tid].table_compact)
        isolated_slices += sum(bool(grid.single_numeric_rows(part.value_coords)) for part in slices)
        groups_by_section = {}
        for row in grid.body_rows:
            section = grid.active_sections[row]
            if section not in groups_by_section:
                groups_by_section[section], _ = grid.comparison_columns(
                    set(range(table.col_count)), sections=frozenset({section}),
                )
            groups = groups_by_section[section]
            cells = [c for c in grid.by_row[row] if c.col not in grid.stubs]
            comparison_values[tid, row] = [
                {(tid, row, c.col) for c in cells if c.raw_text
                 and any(col in group for col in range(c.col, c.col + c.colspan))}
                for group in groups
            ]
            numeric_values[tid, row] = {(tid, row, col) for col in grid.numeric_body_cols[row]}
    return {
        "intact": intact, "decomposed": decomposed, "comparison_values": comparison_values,
        "numeric_values": numeric_values,
        "decomposed_tables": len(slices_by_grid),
        "starved_decomposed_tables": len(slices_by_grid.keys() - covered),
        "generated_subtables": sum(map(len, slices_by_grid.values())),
        "generated_subtables_with_single_numeric_rows": isolated_slices,
    }


def _case_diagnostics(bundle, source_diagnostics, packed):
    intact = source_diagnostics["intact"]
    comparison_values = source_diagnostics["comparison_values"]
    numeric_values = source_diagnostics["numeric_values"]
    c1, c2 = (packed[condition] for condition in CONDITIONS[:2])
    c1_cells, c2_cells = (
        {tuple(rc) for rc in ctx["packed_cells"]} for ctx in (c1, c2)
    )
    selected = set(c2["selected_chunk_ids"])
    slices = [ch for ch in bundle.chunks if isinstance(ch, SubtableChunk) and ch.chunk_id in selected]
    by_row = defaultdict(set)
    for ch in slices:
        tid = ch.table_short_id
        for row, col in ch.subtable.value_coords:
            if (tid, row, col) in c2_cells:
                by_row[tid, row].add((tid, row, col))
    shattered = sorted(
        key for key, actual in by_row.items()
        if any(actual & group and not group <= actual for group in comparison_values.get(key, ()))
    )
    one_numeric = sum(
        len(numeric_values[key]) > 1 and len(actual & numeric_values[key]) == 1
        for key, actual in by_row.items()
    )
    c1_tids = {tid for tid, _, _ in c1_cells}
    c2_tids = {tid for tid, _, _ in c2_cells}
    decomposed = source_diagnostics["decomposed"]
    c2_sub_tids = c2_tids & decomposed
    # Match the review audit even when cond1's row fallback delivers a partial table.
    baseline_scores = c1["table_outcome_scores"]
    missing = c1_tids - c2_tids
    dropped = sorted(missing - decomposed) if c2_sub_tids else []
    lower_parent_drops = [
        tid for tid in sorted(missing)
        if any(baseline_scores[parent] < baseline_scores[tid] for parent in c2_sub_tids)
    ]
    full_delivery_drops = [tid for tid in lower_parent_drops if (coords := intact.get(tid)) and coords <= c1_cells]
    return {
        "cond2_selected_slice_rows": len(by_row),
        "cond2_shattered_comparison_rows": shattered,
        "cond2_single_numeric_slice_rows": one_numeric,
        "cond2_drops_intact_cond1_table": dropped,
        "cond2_drops_intact_cond1_table_with_lower_scoring_parent_slice": [
            tid for tid in lower_parent_drops if tid not in decomposed
        ],
        "cond2_drops_any_cond1_table_with_lower_scoring_parent": lower_parent_drops,
        "cond2_drops_fully_delivered_cond1_table_with_lower_scoring_parent_slice": full_delivery_drops,
    }


def build_cache(cases: Mapping[str, Mapping[str, Any]], *, ranker: str = "bm25") -> dict[str, Any]:
    if ranker not in RANKERS:
        raise ValueError(f"Unknown ranker {ranker!r}")
    papers = {pmcid: _restored_bundle(pmcid) for pmcid in dict.fromkeys(c["pmcid"] for c in cases.values())}
    queries_by_case = {sid: _case_queries(papers[case["pmcid"]][0], case) for sid, case in cases.items()}
    scorers = _hybrid_scorers(papers, queries_by_case) if ranker == "hybrid_rerank" and cases else {}
    source_diagnostics = {pmcid: _source_diagnostics(*paper) for pmcid, paper in papers.items()}
    by_case = {}
    diagnostics = {}
    for sid, case in cases.items():
        pmcid = case["pmcid"]
        bundle, canon = papers[pmcid]
        packed = pack_3way_context(
            bundle, canon, queries_by_case[sid], scorer_fn=scorers.get(pmcid),
        )
        by_case[sid] = {
            condition: {**ctx, "context_sha256": _sha256(ctx["context_text"])}
            for condition, ctx in packed.items()
        }
        diagnostics[sid] = _case_diagnostics(bundle, source_diagnostics[pmcid], packed)
    generated_slice_diagnostics = {
        "papers": len(papers),
        **{key: sum(d[key] for d in source_diagnostics.values()) for key in GENERATED_SLICE_COUNTS},
    }
    return {
        "protocol": {**PROTOCOL, "ranker": ranker}, "contexts": by_case, "diagnostics": diagnostics,
        "generated_slice_diagnostics": generated_slice_diagnostics,
    }


def _validate_cache(cache: Mapping[str, Any], cases: Mapping[str, Any], ranker: str) -> None:
    if (
        ranker not in RANKERS
        or cache["protocol"] != {**PROTOCOL, "ranker": ranker}
        or cache["contexts"].keys() != cases.keys()
        or cache["diagnostics"].keys() != cases.keys()
    ):
        raise ValueError("The context cache does not match this protocol and case set")
    generated = cache.get("generated_slice_diagnostics")
    if (
        not isinstance(generated, Mapping)
        or generated.keys() != {"papers", *GENERATED_SLICE_COUNTS}
        or any(type(count) is not int or count < 0 for count in generated.values())
        or generated["papers"] != len({case["pmcid"] for case in cases.values()})
        or generated["generated_subtables_with_single_numeric_rows"] > generated["generated_subtables"]
        or not generated["starved_decomposed_tables"] <= generated["decomposed_tables"] <= generated["generated_subtables"]
        or generated["decomposed_tables"] - generated["starved_decomposed_tables"] > HYBRID_TOP_K * generated["papers"]
        or (generated["papers"] == 0 and generated["generated_subtables"] > 0)
    ):
        raise ValueError("The context cache has invalid generated slice diagnostics")
    for sid, packed in cache["contexts"].items():
        if packed.keys() != set(CONDITIONS):
            raise ValueError(f"{sid} has incomplete conditions")
        for condition, ctx in packed.items():
            text = ctx["context_text"]
            if (
                count_tokens(text) != ctx["actual_context_tokens"]
                or ctx["actual_context_tokens"] > MAX_CONTEXT_TOKENS
                or ctx["context_sha256"] != _sha256(text)
            ):
                raise ValueError(f"{sid} {condition} has an invalid context or token count")


def _context_summary(contexts: Mapping[str, Any], splits: Mapping[str, list[str]],
                     diagnostics: Mapping[str, Any], generated_slice_diagnostics: Mapping[str, int],
                     *, split: str = "all_656") -> dict[str, Any]:
    summary = {}
    for name, sids in splits.items():
        row: dict[str, Any] = {"n": len(sids)}
        for index, condition in enumerate(CONDITIONS):
            tokens = [contexts[sid][condition]["actual_context_tokens"] for sid in sids]
            row[condition] = {
                "mean_tokens": round(statistics.mean(tokens), 2) if tokens else 0,
                "max_tokens": max(tokens, default=0),
                "reused_contexts": sum(
                    any(contexts[sid][earlier]["context_text"] == contexts[sid][condition]["context_text"]
                        for earlier in CONDITIONS[:index]) for sid in sids
                ),
            }
        summary[name] = row
    selected_cases = [diagnostics[sid] for sid in splits[split]]
    arm_rows = [case["cond2_shattered_comparison_rows"] for case in selected_cases]
    summary[split].update({
        "cond2_selected_slice_rows": sum(case["cond2_selected_slice_rows"] for case in selected_cases),
        "cond2_cases_with_arm_shattering": sum(bool(rows) for rows in arm_rows),
        "cond2_shattered_comparison_rows": sum(map(len, arm_rows)),
        "cond2_cases_with_single_numeric_slice": sum(bool(case["cond2_single_numeric_slice_rows"]) for case in selected_cases),
        "cond2_drops_intact_cond1_table": sum(bool(case["cond2_drops_intact_cond1_table"]) for case in selected_cases),
        "cond2_drops_intact_cond1_table_with_lower_scoring_parent_slice": sum(
            bool(case["cond2_drops_intact_cond1_table_with_lower_scoring_parent_slice"]) for case in selected_cases
        ),
        "cond2_drops_any_cond1_table_with_lower_scoring_parent": sum(
            bool(case["cond2_drops_any_cond1_table_with_lower_scoring_parent"]) for case in selected_cases
        ),
        "cond2_drops_fully_delivered_cond1_table_with_lower_scoring_parent_slice": sum(
            bool(case["cond2_drops_fully_delivered_cond1_table_with_lower_scoring_parent_slice"])
            for case in selected_cases
        ),
    })
    summary["generated_slice_diagnostics"] = dict(generated_slice_diagnostics)
    if len(selected_cases) != len(contexts):
        summary["generated_slice_diagnostics"]["scope"] = "full_context_cache"
    return summary


def _write_json(path: Path, value: Any) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def _model_alias(model: Path) -> str:
    return model.stem.lower()


def _build_llama_server_cmd(server: Path, model: Path, port: int, parallel: int,
                            ctx_size: int | None, *, fit: str | None = None) -> list[str]:
    is_27b = "27b" in model.name.casefold()
    if ctx_size is None:
        ctx_size = 8192 if is_27b and parallel == 1 else 5120 * parallel
    if fit is None and is_27b:
        fit = "on"
    cmd = [
        str(server), "--model", str(model), "--alias", _model_alias(model), "--host", "127.0.0.1",
        "--port", str(port), "--ctx-size", str(ctx_size), "--parallel", str(parallel),
        "--n-gpu-layers", "auto" if is_27b else "99", "--flash-attn", "on", "--reasoning", "auto",
    ]
    if fit is not None:
        cmd.extend(["--fit", fit])
    if is_27b and fit == "on":
        cmd.extend(["--fit-target", "4096"])
    return cmd


def _infer_one(base_url: str, model_alias: str, case: dict[str, Any], ctx_text: str, ctx_tok: int) -> dict[str, Any]:
    from eval_yun656_8b import build_yun_messages, build_yun_schema, http_json, json_to_yun_yaml, parse_json_payload

    body = {
        "model": model_alias,
        "messages": build_yun_messages(case, ctx_text),
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 256,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "response_format": {"type": "json_object", "schema": build_yun_schema(case["task"])},
    }
    t0 = time.perf_counter()
    resp = http_json(f"{base_url}/v1/chat/completions", payload=body, timeout=300)
    elapsed = round(time.perf_counter() - t0, 2)
    content = resp["choices"][0]["message"].get("content") or ""
    parsed = parse_json_payload(content)
    return {
        "ok": parsed is not None, "elapsed_sec": elapsed, "context_tokens": ctx_tok,
        "usage": resp.get("usage"), "parsed": parsed,
        "yaml_output": json_to_yun_yaml(parsed or {}, case["task"]),
    }


def _checkpoint_metadata(model: Path, cache: Mapping[str, Any]) -> dict[str, Any]:
    hashes = {
        sid: {condition: ctx["context_sha256"] for condition, ctx in packed.items()}
        for sid, packed in cache["contexts"].items()
    }
    return {
        "version": 1,
        "model_path": os.path.normcase(str(model.resolve())),
        "contexts_sha256": _sha256(json.dumps([cache["protocol"], hashes], sort_keys=True)),
    }


def _load_predictions(output_dir: Path, model: Path, cache: Mapping[str, Any],
                      metadata: dict[str, Any]) -> dict[str, Any]:
    from eval_yun656_8b import DEFAULT_8B_MODEL

    saved = _read_json(output_dir / "predictions.json")
    if not isinstance(saved, dict):
        raise ValueError("The prediction checkpoint must contain condition records")
    if "_checkpoint" in saved:
        if saved["_checkpoint"] != metadata:
            raise ValueError("The prediction checkpoint does not match this model path and context cache")
    else:
        # The original harness only recorded the model filename, and only after scoring.
        if metadata["model_path"] != os.path.normcase(str(DEFAULT_8B_MODEL.resolve())):
            raise ValueError("Legacy predictions can only be resumed with the default 8B model path")
        evaluation_path = output_dir / "evaluation.json"
        if evaluation_path.is_file():
            evaluation = _read_json(evaluation_path)
            if (
                evaluation.get("model", "").casefold() != model.name.casefold()
                or evaluation.get("protocol") != cache["protocol"]
            ):
                raise ValueError("The saved evaluation does not match the legacy model and cache protocol")
    predictions = {condition: saved.get(condition, {}) for condition in CONDITIONS}
    if any(
        not isinstance(records, dict) or any(record is not None and not isinstance(record, dict) for record in records.values())
        for records in predictions.values()
    ):
        raise ValueError("The prediction checkpoint contains malformed condition records")
    return predictions


@dataclass(frozen=True)
class _InferenceJob:
    sid: str
    text: str
    tokens: int
    conditions: list[str]


def _plan_inference(
    cases: Mapping[str, Any], contexts: Mapping[str, Any], predictions: dict[str, Any],
) -> tuple[list[_InferenceJob], bool]:
    jobs = []
    reused = False
    for sid in cases:
        by_text: dict[str, list[str]] = {}
        for condition in CONDITIONS:
            text = contexts[sid][condition]["context_text"]
            by_text.setdefault(text, []).append(condition)
        for text, conditions in by_text.items():
            pending = [c for c in conditions if (predictions[c].get(sid) or {}).get("ok") is not True]
            if not pending:
                continue
            previous = next((c for c in conditions if c not in pending), None)
            if previous is None:
                jobs.append(_InferenceJob(sid, text, contexts[sid][pending[0]]["actual_context_tokens"], pending))
                continue
            result = dict(predictions[previous][sid])
            origin = result.get("reused_from") or previous
            result.pop("restored_from", None)
            for condition in pending:
                if origin == condition:
                    # Its saved sibling still carries this condition's original successful response.
                    predictions[condition][sid] = {**result, "reused_from": None, "restored_from": previous}
                else:
                    predictions[condition][sid] = {**result, "reused_from": origin}
            reused = True
    return jobs, reused


def _store_prediction(predictions: dict[str, Any], job: _InferenceJob, result: dict[str, Any]) -> None:
    source = job.conditions[0]
    for condition in job.conditions:
        predictions[condition][job.sid] = {**result, "reused_from": None if condition == source else source}


def _infer_contexts(
    base_url: str, model_alias: str, cases: dict[str, Any], jobs: list[_InferenceJob],
    predictions: dict[str, Any], parallel: int, save_predictions: Callable[[], None],
) -> None:
    pool = ThreadPoolExecutor(max_workers=parallel)
    remaining = {}
    dirty = False
    try:
        for job in jobs:
            future = pool.submit(_infer_one, base_url, model_alias, cases[job.sid], job.text, job.tokens)
            remaining[future] = job
        for index, future in enumerate(as_completed(remaining), 1):
            _store_prediction(predictions, remaining[future], future.result())
            dirty = True
            del remaining[future]
            if index % 25 == 0 or index == len(jobs):
                save_predictions()
                dirty = False
                print(f"Extraction requests completed {index}/{len(jobs)}", flush=True)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        # Save results that finished before the failure, even below the checkpoint interval.
        for future, job in remaining.items():
            if future.done() and not future.cancelled() and future.exception() is None:
                _store_prediction(predictions, job, future.result())
                dirty = True
        if dirty:
            save_predictions()


def _scorer_for_tasks(scorer, tasks: set[str]):
    fields = scorer.__globals__["FIELDS"]
    if tasks == fields.keys():
        return scorer
    # Both frozen scorers aggregate over FIELDS and assume every listed task has cases.
    return FunctionType(
        scorer.__code__, {**scorer.__globals__, "FIELDS": {task: fields[task] for task in tasks}},
        scorer.__name__, scorer.__defaults__, scorer.__closure__,
    )


def _run_benchmark(args: argparse.Namespace, cases: dict[str, Any], cache: dict[str, Any],
                   splits: dict[str, list[str]], summary: dict[str, Any], output_dir: Path) -> None:
    from eval_yun656_8b import (
        DEFAULT_8B_MODEL, DEFAULT_LLAMA_SERVER, _summarize_split, compute_direct_json_eval,
        score_yun_outputs, wait_until_ready,
    )

    model = args.model or DEFAULT_8B_MODEL
    server = args.llama_server or DEFAULT_LLAMA_SERVER
    metadata = _checkpoint_metadata(model, cache)
    predictions_path = output_dir / "predictions.json"
    predictions = {condition: {} for condition in CONDITIONS}
    if args.resume and predictions_path.exists():
        predictions = _load_predictions(output_dir, model, cache, metadata)

    def save_predictions() -> None:
        _write_json(predictions_path, {"_checkpoint": metadata, **predictions})

    jobs, reused = _plan_inference(cases, cache["contexts"], predictions)
    if reused:
        save_predictions()
    if jobs:
        base_url = f"http://127.0.0.1:{args.port}"
        cmd = _build_llama_server_cmd(server, model, args.port, args.parallel, args.ctx_size, fit=args.fit)
        with (output_dir / "llama-server.log").open("a" if args.resume else "w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_until_ready(base_url, proc)
                _infer_contexts(base_url, _model_alias(model), cases, jobs, predictions, args.parallel, save_predictions)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    tasks = {case["task"] for case in cases.values()}
    score_official = _scorer_for_tasks(score_yun_outputs, tasks)
    score_direct = _scorer_for_tasks(compute_direct_json_eval, tasks)
    official = {}
    direct = {}
    for condition in CONDITIONS:
        target_predictions = {sid: predictions[condition][sid] for sid in cases}
        official[condition] = score_official(cases, target_predictions, output_dir / condition)
        direct[condition] = score_direct(cases, target_predictions, official[condition]["per_case"])
    for label, sids in splits.items():
        summary[label]["comparisons"] = {
            f"{new}_vs_{old}": _summarize_split(
                sids, official[old]["per_case"], official[new]["per_case"],
                direct[old]["per_case"], direct[new]["per_case"],
            )
            for old, new in ((CONDITIONS[0], CONDITIONS[1]), (CONDITIONS[0], CONDITIONS[2]),
                             (CONDITIONS[1], CONDITIONS[2]))
        }
    _write_json(output_dir / "evaluation.json", {
        "protocol": {**PROTOCOL, "ranker": args.ranker}, "model": model.name,
        "parallel": args.parallel, "split": args.split, "splits": summary,
        "official": official, "direct_json": direct,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run-cache-only", action="store_true", help="Pack and verify contexts (BM25 by default)")
    mode.add_argument("--run-inference", action="store_true", help="Opt in to the GPU benchmark")
    parser.add_argument("--ranker", choices=RANKERS,
                        help="Defaults to the saved ranker, or hybrid_rerank for inference and bm25 for cache-only runs")
    parser.add_argument("--split", choices=SPLIT_SIZES, default="all_656", help="Cases to summarize, extract and score")
    parser.add_argument("--smoke-pmcids", nargs="+", metavar="PMCID", help="Restrict a cache-only run to these papers")
    parser.add_argument("--from-cache", type=Path, help="Use a previously saved cache with matching cases and protocol")
    parser.add_argument("--output-dir", type=Path, help="Directory under this reproduction for cache and results")
    parser.add_argument("--resume", action="store_true", help="Reuse saved contexts and predictions in an existing output directory")
    parser.add_argument("--model", type=Path, help="GGUF path (defaults to Qwen3-8B-Q4_K_M)")
    parser.add_argument("--llama-server", type=Path)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--ctx-size", type=int, help="Override the server context size")
    parser.add_argument("--fit", choices=("on", "off"), help="Override llama-server model fitting")
    parser.add_argument("--port", type=int, default=18008)
    args = parser.parse_args()
    if args.parallel < 1 or not 1 <= args.port <= 65535:
        parser.error("Parallelism and port must be positive, with port at most 65535")
    if args.ctx_size is not None and args.ctx_size < 1:
        parser.error("--ctx-size must be positive")
    if args.run_inference and args.smoke_pmcids:
        parser.error("--smoke-pmcids is cache-only")

    output_dir = args.output_dir
    if args.resume and output_dir is None:
        parser.error("--resume requires --output-dir")
    if args.run_inference and output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output_dir = HERE / "results" / f"yun656-subtable-3way-{stamp}"
    saved_contexts_path = None
    if output_dir is not None:
        output_dir = output_dir.resolve()
        if not output_dir.is_relative_to(HERE) or output_dir == HERE:
            parser.error("--output-dir must be inside this reproduction")
        if args.resume:
            if not output_dir.is_dir():
                parser.error("--resume requires an existing output directory")
            if (output_dir / "contexts.json").is_file():
                saved_contexts_path = output_dir / "contexts.json"
            elif args.run_inference and (output_dir / "predictions.json").exists():
                raise ValueError("Cannot resume saved predictions without their saved contexts.json")
        elif output_dir.exists():
            parser.error("--output-dir already exists, use --resume to reuse it")

    pmcids = {p.upper().removeprefix("PMC") for p in args.smoke_pmcids} if args.smoke_pmcids else None
    cases = load_cases(pmcids)
    splits = _splits(cases)
    sizes = {name: len(sids) for name, sids in splits.items()}
    if pmcids is None and sizes != SPLIT_SIZES:
        raise ValueError(f"Unexpected Yun split sizes {sizes}")
    target_cases = {sid: cases[sid] for sid in splits[args.split]}
    if not target_cases:
        parser.error(f"No cases in --split {args.split} for these inputs")

    saved_cache = _read_json(saved_contexts_path) if saved_contexts_path is not None else None
    cache = saved_cache
    if args.from_cache is not None and (
        saved_contexts_path is None or args.from_cache.resolve() != saved_contexts_path.resolve()
    ):
        cache = _read_json(args.from_cache)
    if args.ranker is None:
        default_ranker = "hybrid_rerank" if args.run_inference else "bm25"
        args.ranker = cache["protocol"]["ranker"] if cache is not None else default_ranker
    if cache is None:
        cache = build_cache(cases, ranker=args.ranker)
    _validate_cache(cache, cases, args.ranker)
    if saved_cache is not None and saved_cache is not cache:
        _validate_cache(saved_cache, cases, args.ranker)
        if saved_cache["contexts"] != cache["contexts"]:
            raise ValueError("--from-cache contexts do not match the saved contexts.json")
        cache = saved_cache

    summary_splits = _summary_splits(splits, args.split)
    summary = _context_summary(
        cache["contexts"], summary_splits, cache["diagnostics"], cache["generated_slice_diagnostics"], split=args.split,
    )
    if output_dir is not None:
        if not args.resume:
            output_dir.mkdir(parents=True, exist_ok=False)
        if saved_contexts_path is None and (not args.resume or args.run_inference):
            _write_json(output_dir / "contexts.json", cache)
    if args.run_inference:
        _run_benchmark(args, target_cases, cache, summary_splits, summary, output_dir)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    # The read-only imported evaluator also starts Python subprocesses.
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    main()
