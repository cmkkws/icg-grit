"""Automated end-to-end comparison runner for M1 (MiniCPM5) and M2 (Qwen3.8-27B).

Runs without manual intervention across:
  - Stage 0 (preflight): validates weights, runtime, caches, and prepares Yun/ICG cohorts.
  - Stage 1 (smoke): 5-question VRAM/JSON-Schema/speed check on each model.
  - Stage 2 (dev): controlled axis selection on Yun_DEV43 + ICG_TRAIN54 with 1%p Pareto rule.
  - Stage 3 (final): P0..P3 evaluation on Yun_TEST200 + ICG_TEST70 (2,160 question-runs).

Supports full per-question JSONL checkpoint/resume and `--dry-run` (Zero-GPU).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import hashlib
import json
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
REPRO = HERE.parents[0]
PROJECT = REPRO.parent
LINKER_DIR = REPRO / "evidence-linker-v1"
FROZEN_RAG_DIR = REPRO / "attribution-eval-v1"
YUN_REPRO_DIR = FROZEN_RAG_DIR / "yun-reproduction"
YUN_UPSTREAM_DIR = REPRO / "yun-2024" / "upstream" / "evaluation"
for _p in (str(HERE), str(LINKER_DIR), str(FROZEN_RAG_DIR), str(YUN_REPRO_DIR), str(YUN_UPSTREAM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import icg_prepare  # noqa: E402
import retrieval_runner  # noqa: E402
import yun_prepare  # noqa: E402

from canonical_normalizer import canonicalize_document  # noqa: E402
from evidence_compression import render_evidence  # noqa: E402
from icg_v7_adapter import build_context_for_record  # noqa: E402
from icg_v7_refinement import (  # noqa: E402
    admit_icg_v3_refinement,
    apply_icg_v2_guards,
    build_icg_v3_refinement_messages,
    detect_icg_v3_triggers,
)
from icg_v7_schema import build_icg_v2_messages, build_icg_v2_schema, validate_icg_v2_prediction  # noqa: E402
from icg_v7_scorer import aggregate_icg_v7, score_icg_v7_question  # noqa: E402
from rag_pipeline import Chunk, count_tokens  # noqa: E402
from stage12_pipeline import chunk_paper_v2  # noqa: E402

MODELS_JSON = HERE / "models.json"
MODELS_ROOT = Path.home() / "Desktop" / "data_auto" / ".local" / "models" / HERE.name
SERVER_EXE = Path.home() / "Desktop" / "data_auto" / ".local" / "llama.cpp-b13019" / "llama-server.exe"
RESULTS_DIR = HERE / "results"
DEFAULT_MODELS = ("minicpm5", "qwen27b")
SLOT_CTX = 8192


def _http_json(url: str, payload: Mapping[str, Any] | None = None, timeout: int = 300) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def find_free_port(start_port: int = 18301) -> int:
    for port in range(start_port, start_port + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free port found in range")


def resolve_gguf(model_key: str, cfg: Mapping[str, Any]) -> Path:
    item = cfg["files"][0]
    if item.get("local_relpath"):
        return (MODELS_ROOT / item["local_relpath"]).resolve()
    return MODELS_ROOT / model_key / Path(item["path"]).name


class ServerSession:
    """Context manager that launches llama-server for one model and shuts it down cleanly."""

    def __init__(self, model_key: str, cfg: Mapping[str, Any], port: int, log_path: Path, ctx_size: int = SLOT_CTX):
        self.model_key = model_key
        self.cfg = cfg
        self.port = port
        self.log_path = log_path
        self.ctx_size = ctx_size
        self.base_url = f"http://127.0.0.1:{port}"
        self.proc: subprocess.Popen[Any] | None = None
        self._log_fp: Any = None

    def __enter__(self) -> "ServerSession":
        gguf = resolve_gguf(self.model_key, self.cfg)
        if not gguf.is_file():
            raise FileNotFoundError(f"Missing GGUF for {self.model_key}: {gguf}")
        cmd = [
            str(SERVER_EXE),
            "--model", str(gguf),
            "--alias", self.model_key,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx-size", str(self.ctx_size),
            "--parallel", "1",
            *self.cfg.get("recommended_server_args", []),
        ]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fp = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self._log_fp, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.model_key} llama-server exited early ({self.proc.returncode}); see {self.log_path}")
            try:
                h = _http_json(f"{self.base_url}/health", timeout=5)
                if h.get("status") in ("ok", "no slot available"):
                    models = _http_json(f"{self.base_url}/v1/models", timeout=10)
                    ids = {str(m.get("id") or "").lower() for m in models.get("data", ())}
                    if self.model_key.lower() in ids:
                        return self
            except (HTTPError, URLError, OSError, ValueError):
                pass
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for {self.model_key} server on port {self.port}")

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self._log_fp is not None:
            self._log_fp.close()

    def chat_json(
        self,
        messages: Sequence[Mapping[str, str]],
        schema: Mapping[str, Any],
        *,
        max_tokens: int = 1536,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model_key,
            "messages": list(messages),
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": max_tokens,
            "stream": False,
            "response_format": {"type": "json_object", "schema": dict(schema)},
        }
        t0 = time.monotonic()
        try:
            resp = _http_json(f"{self.base_url}/v1/chat/completions", payload=payload, timeout=300)
        except HTTPError as err:
            body = err.read().decode("utf-8", errors="ignore")
            return {
                "ok": False,
                "error": f"HTTP {err.code}: {body[:300]}",
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "parsed": None,
            }
        dt = round(time.monotonic() - t0, 3)
        choice = (resp.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        usage = resp.get("usage") or {}
        parsed = _parse_json(content)
        return {
            "ok": parsed is not None,
            "finish_reason": choice.get("finish_reason"),
            "error": None if parsed is not None else "invalid_json",
            "elapsed_sec": dt,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
            "parsed": parsed,
            "raw_text": content,
        }


def _parse_json(text: str) -> Any:
    s = (text or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()
    try:
        return json.loads(s)
    except ValueError:
        l, r = s.find("{"), s.rfind("}")
        if l >= 0 and r > l:
            try:
                return json.loads(s[l : r + 1])
            except ValueError:
                return None
        return None


def split_sections_mapreduce(sections: Sequence[tuple[str, str]], budget_tokens: int = 4096, max_chunks: int = 4) -> list[str]:
    """Split full-text sections into up to `max_chunks` non-overlapping Markdown parts within `budget_tokens`."""
    sub_blocks: list[str] = []
    for title, text in sections:
        block = f"[{title}]\n{text}".strip()
        if count_tokens(block) <= budget_tokens:
            sub_blocks.append(block)
            continue
        # Split oversized single section (e.g. Yun single-markdown paper) on paragraph boundaries
        paras = [p.strip() for p in str(text).split("\n\n") if p.strip()]
        p_cur: list[str] = []
        p_tok = 0
        prefix = f"[{title}]\n"
        for p in paras:
            pt = count_tokens(p)
            if p_cur and p_tok + pt > budget_tokens:
                sub_blocks.append(prefix + "\n\n".join(p_cur))
                p_cur = [p]
                p_tok = pt
            else:
                p_cur.append(p)
                p_tok += pt
        if p_cur:
            sub_blocks.append(prefix + "\n\n".join(p_cur))

    chunks: list[str] = []
    cur: list[str] = []
    cur_t = 0
    for block in sub_blocks:
        bt = count_tokens(block)
        if cur and cur_t + bt > budget_tokens and len(chunks) + 1 < max_chunks:
            chunks.append("\n\n".join(cur))
            cur = [block]
            cur_t = bt
        else:
            cur.append(block)
            cur_t += bt
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks[:max_chunks]


def load_jsonl_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        records[str(row["question_id"])] = row
    return records


def append_jsonl_checkpoint(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _chunks_for_yun(item: Mapping[str, Any], part_filter: str = "both") -> list[Chunk]:
    from rag_pipeline import count_tokens

    lines = [ln.strip() for ln in str(item["markdown"]).split("\n\n") if ln.strip()]
    chunks: list[Chunk] = []
    for idx, blk in enumerate(lines, 1):
        is_tbl = blk.startswith("|") or "\n|" in blk or blk.lower().startswith("table")
        if part_filter == "text" and is_tbl:
            continue
        if part_filter == "table" and not is_tbl:
            continue
        kind = "table" if is_tbl else "prose"
        chunks.append(
            Chunk(
                chunk_id=f"y_{idx}",
                kind=kind,
                section_role="results",
                section_path="markdown",
                order_index=idx,
                search_text=blk,
                payload_text=blk,
                token_count=count_tokens(blk),
                node_ids=(f"y_{idx}",),
                short_ids=(f"y_{idx}",),
            )
        )
    if chunks:
        return chunks
    full_md = str(item["markdown"])
    return [
        Chunk(
            chunk_id="y_1",
            kind="prose",
            section_role="results",
            section_path="markdown",
            order_index=1,
            search_text=full_md,
            payload_text=full_md,
            token_count=count_tokens(full_md),
            node_ids=("y_1",),
            short_ids=("y_1",),
        )
    ]


def _chunks_for_icg(rec: Mapping[str, Any], part_filter: str = "both") -> list[Chunk]:
    from icg_v7_adapter import parse_yun_xml_preserving_tables

    xml_path = PROJECT / rec["xml_relpath"]
    raw_xml = xml_path.read_text(encoding="utf-8", errors="replace")
    parsed_doc, roles = parse_yun_xml_preserving_tables(
        raw_xml,
        str(rec["pmcid"]),
        separate_table_footnotes=True,
        preserve_figures=True,
    )
    bundle = chunk_paper_v2(parsed_doc, body_roles=roles, include_figures=True)
    chunks = list(bundle.chunks)
    if part_filter == "text":
        filtered = [c for c in chunks if c.kind != "table"]
        return filtered or chunks
    if part_filter == "table":
        filtered = [c for c in chunks if c.kind == "table"]
        return filtered or chunks
    return chunks


def _format_evidence(
    chunks: Sequence[Chunk],
    ranked_ids: Sequence[str],
    *,
    table_repr: str,
    input_budget: int,
    pmcid: str = "",
) -> str:
    packed, _ = retrieval_runner.pack_top_chunks(chunks, ranked_ids, token_budget=max(512, input_budget - 550), top_k_candidates=20)
    if table_repr == "compressed_coord":
        return render_evidence(packed, pmcid, encoding="extended").text
    return packed


def _score_yun_run(yun_items: Sequence[Mapping[str, Any]], preds_by_qid: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    from eval_yun66 import json_to_yun_yaml, score_yun_outputs
    from eval_yun66_linked import compute_direct_json_eval

    all_cohorts = yun_prepare.select_cases()
    gold_by_sid: dict[str, Mapping[str, Any]] = {}
    for cohort_cases in all_cohorts.values():
        gold_by_sid.update(cohort_cases)

    cases = {}
    preds = {}
    for item in yun_items:
        qid = str(item["question_id"])
        sid = str(item["sample_id"])
        cases[sid] = gold_by_sid[sid]
        parsed = (preds_by_qid.get(qid) or {}).get("parsed") or {}
        preds[sid] = {"parsed": parsed, "yaml_output": json_to_yun_yaml(parsed, item["task"])}
    with tempfile.TemporaryDirectory() as tmp:
        off = score_yun_outputs(cases, preds, Path(tmp))
        dir_eval = compute_direct_json_eval(cases, preds, off["per_case"])
    n = len(cases)
    off_em = int((off.get("summary") or {}).get("combined", {}).get("correct", 0))
    dir_em = sum(1 for v in dir_eval["per_case"].values() if v.get("all_fields_correct"))
    return {"n": n, "official_correct": off_em, "official_em": round(off_em / n, 4) if n else 0.0,
            "direct_correct": dir_em, "direct_em": round(dir_em / n, 4) if n else 0.0}


def _score_icg_run(icg_recs: Sequence[Mapping[str, Any]], preds_by_qid: Mapping[str, Mapping[str, Any]], input_format: str = "plain_md") -> dict[str, Any]:
    per_q = []
    for rec in icg_recs:
        qid = rec["question_id"]
        row = preds_by_qid.get(qid) or {}
        parsed = row.get("parsed")
        per_q.append(score_icg_v7_question(parsed, rec, delivered_blocks=None, input_format=input_format))
    agg = aggregate_icg_v7(per_q)
    h = agg.get("headline") or {}
    cov = agg.get("coverage_risk_and_abstention") or {}
    strict_cnt_str = str(h.get("strict_core_em_count") or "0/0").split("/", 1)[0]
    strict_correct = int(strict_cnt_str) if strict_cnt_str.isdigit() else 0
    return {
        "n": len(per_q),
        "strict_correct": strict_correct,
        "strict_em": round(float(h.get("strict_core_em") or 0.0), 4),
        "practical_em": round(float(h.get("practical_attribution_em") or 0.0), 4),
        "caer": round(float(h.get("caer") or 0.0), 4),
        "coverage": round(float(cov.get("coverage_on_reported_gold") or 0.0), 4),
        "selective_risk": round(float(cov.get("selective_risk_on_reported_gold") or 0.0), 4),
    }


def _select_pareto_1pct(
    candidates: Sequence[str],
    dev_results: Mapping[str, Mapping[str, Any]],
    models: Sequence[str],
    bm_key: str,
    score_key: str,
) -> str:
    best_score = max(
        sum(float(dev_results[t][m][bm_key].get(score_key) or 0.0) for m in models) / len(models)
        for t in candidates
    )
    eligible = [
        t for t in candidates
        if (sum(float(dev_results[t][m][bm_key].get(score_key) or 0.0) for m in models) / len(models)) >= best_score - 0.01 - 1e-9
    ]
    return min(
        eligible,
        key=lambda t: (
            sum(float(dev_results[t][m][bm_key].get("avg_total_tokens") or 0.0) for m in models),
            sum(float(dev_results[t][m][bm_key].get("median_sec") or 0.0) for m in models),
        ),
    )


def _summarize_metrics(rows: Sequence[Mapping[str, Any]], score_dict: Mapping[str, Any]) -> dict[str, Any]:
    n = max(1, len(rows))
    times = [float(r.get("elapsed_sec") or 0.0) for r in rows]
    sorted_t = sorted(times)
    p95_idx = min(len(sorted_t) - 1, max(0, int(round(0.95 * (len(sorted_t) - 1)))))
    fails = sum(1 for r in rows if not r.get("ok"))
    return {
        **score_dict,
        "avg_prompt_tokens": round(sum(r.get("prompt_tokens", 0) for r in rows) / n, 2),
        "avg_completion_tokens": round(sum(r.get("completion_tokens", 0) for r in rows) / n, 2),
        "avg_total_tokens": round(sum(r.get("total_tokens", 0) for r in rows) / n, 2),
        "median_sec": round(statistics.median(times), 3) if times else 0.0,
        "p95_sec": round(sorted_t[p95_idx], 3) if sorted_t else 0.0,
        "total_calls": sum(int(r.get("n_calls") or 1) for r in rows),
        "fail_count": fails,
        "fail_rate": round(fails / n, 4),
    }


def run_benchmark_condition(
    session: ServerSession | None,
    benchmark: str,
    items: Sequence[Mapping[str, Any]],
    *,
    tag: str,
    out_dir: Path,
    retrieval_id: str | None,
    include_pop: bool = False,
    part_filter: str = "both",
    table_repr: str = "markdown",
    input_budget: int = 4096,
    max_tokens: int = 1536,
    attribution_level: str = "none",
    dry_run: bool = False,
) -> dict[str, Any]:
    ckpt_path = out_dir / "predictions.jsonl"
    done = load_jsonl_checkpoint(ckpt_path)
    if len(done) == len(items):
        icg_fmt = "coord_row" if table_repr in ("coord_row", "compressed_coord") else "plain_md"
        score_dict = _score_yun_run(items, done) if benchmark.startswith("Yun") else _score_icg_run(items, done, input_format=icg_fmt)
        summary = _summarize_metrics(list(done.values()), score_dict)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return summary

    if dry_run:
        return {"dry_run": True, "benchmark": benchmark, "tag": tag, "questions": len(items), "already_done": len(done)}

    ranked_map: dict[str, list[str]] = {}
    if retrieval_id is not None:
        cache_file = RESULTS_DIR / "retrieval_cache" / f"{benchmark}_{tag}_{retrieval_id}{'_pop' if include_pop else ''}_{part_filter}.json"
        pack_items = []
        for it in items:
            qid = str(it["question_id"])
            chunks = _chunks_for_yun(it, part_filter) if benchmark.startswith("Yun") else _chunks_for_icg(it, part_filter)
            queries = retrieval_runner.build_queries(it, include_pop=include_pop)
            pack_items.append((qid, chunks, queries))
        ranked_map = retrieval_runner.rank_with_models(pack_items, retrieval_id, cache_path=cache_file)

    assert session is not None
    for it in items:
        qid = str(it["question_id"])
        if qid in done:
            continue
        if benchmark.startswith("Yun"):
            schema = it["schema"]
            if retrieval_id is None:
                from eval_yun66 import build_yun_messages
                sections = [("Abstract and Results", str(it["markdown"]))]
                parts = split_sections_mapreduce(sections, budget_tokens=input_budget)
                if len(parts) == 1:
                    msgs = build_yun_messages({"task": it["task"], "intervention": it["intervention"], "comparator": it["comparator"], "outcome": it["outcome"]}, parts[0])
                    res = session.chat_json(msgs, schema, max_tokens=max_tokens)
                    res_calls = 1
                else:
                    merged_res = {"ok": False, "parsed": None, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "elapsed_sec": 0.0, "error": None}
                    for p in parts:
                        msgs = build_yun_messages({"task": it["task"], "intervention": it["intervention"], "comparator": it["comparator"], "outcome": it["outcome"]}, p)
                        r = session.chat_json(msgs, schema, max_tokens=max_tokens)
                        merged_res["prompt_tokens"] += r["prompt_tokens"]
                        merged_res["completion_tokens"] += r["completion_tokens"]
                        merged_res["total_tokens"] += r["total_tokens"]
                        merged_res["elapsed_sec"] = round(merged_res["elapsed_sec"] + r["elapsed_sec"], 3)
                        if r["ok"] and merged_res["parsed"] is None:
                            merged_res["parsed"] = r["parsed"]
                            merged_res["ok"] = True
                    res = merged_res
                    res_calls = len(parts)
            else:
                from eval_yun66 import build_yun_messages
                chunks = _chunks_for_yun(it, part_filter)
                ev_txt = _format_evidence(chunks, ranked_map[qid], table_repr=table_repr, input_budget=input_budget, pmcid=str(it["pmcid"]))
                msgs = build_yun_messages({"task": it["task"], "intervention": it["intervention"], "comparator": it["comparator"], "outcome": it["outcome"]}, ev_txt)
                res = session.chat_json(msgs, schema, max_tokens=max_tokens)
                res_calls = 1
        else:
            mode = "plain_md" if retrieval_id is None else ("coord_row" if table_repr in ("coord_row", "compressed_coord") else "plain_md_matched")
            schema = build_icg_v2_schema(it["arm_1_name"], it["arm_2_name"], it["required_statistics"], input_format=mode)
            if retrieval_id is None:
                sections = icg_prepare.render_icg_fulltext_sections(it)
                parts = split_sections_mapreduce(sections, budget_tokens=input_budget)
                merged_res = {"ok": False, "parsed": None, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "elapsed_sec": 0.0, "error": None}
                for p in parts:
                    msgs = build_icg_v2_messages(it, p, input_format="plain_md", input_mode="fulltext")
                    r = session.chat_json(msgs, schema, max_tokens=max_tokens)
                    merged_res["prompt_tokens"] += r["prompt_tokens"]
                    merged_res["completion_tokens"] += r["completion_tokens"]
                    merged_res["total_tokens"] += r["total_tokens"]
                    merged_res["elapsed_sec"] = round(merged_res["elapsed_sec"] + r["elapsed_sec"], 3)
                    if r["ok"] and merged_res["parsed"] is None:
                        merged_res["parsed"] = r["parsed"]
                        merged_res["ok"] = True
                res = merged_res
                res_calls = len(parts)
            else:
                if table_repr == "markdown" and part_filter == "both" and not include_pop and retrieval_id == "R0":
                    built = build_context_for_record(it, mode=mode, total_budget=input_budget)
                    ev_txt = built["context_text"]
                else:
                    chunks = _chunks_for_icg(it, part_filter)
                    ev_txt = _format_evidence(chunks, ranked_map[qid], table_repr=table_repr, input_budget=input_budget, pmcid=str(it["pmcid"]))
                msgs = build_icg_v2_messages(it, ev_txt, input_format=mode, input_mode="excerpt")
                res = session.chat_json(msgs, schema, max_tokens=max_tokens)
                res_calls = 1
                # Apply A1/A2/A3 attribution guards & optional single conditional 2nd pass
                if res["ok"] and attribution_level in ("A1", "A2", "A3"):
                    ok_v, _ = validate_icg_v2_prediction(res["parsed"], it, input_format=mode)
                    if ok_v:
                        guarded, _ = apply_icg_v2_guards(res["parsed"], it, ev_txt, input_format=mode)
                        res["parsed"] = guarded
                        if attribution_level in ("A2", "A3"):
                            trigs = detect_icg_v3_triggers(guarded, it, ev_txt, input_format=mode, pass1_transport_ok=True)
                            if trigs:
                                m2 = build_icg_v3_refinement_messages(it, ev_txt, guarded, trigs, input_format=mode)
                                r2 = session.chat_json(m2, schema, max_tokens=max_tokens)
                                res["prompt_tokens"] += r2["prompt_tokens"]
                                res["completion_tokens"] += r2["completion_tokens"]
                                res["total_tokens"] += r2["total_tokens"]
                                res["elapsed_sec"] = round(res["elapsed_sec"] + r2["elapsed_sec"], 3)
                                res_calls += 1
                                if r2["ok"]:
                                    admitted, _ = admit_icg_v3_refinement(guarded, r2["parsed"], it, ev_txt, triggers=trigs, input_format=mode)
                                    if admitted is not None:
                                        res["parsed"] = admitted

        row = {
            "question_id": qid,
            "pmcid": str(it["pmcid"]),
            "ok": bool(res["ok"]),
            "error": res.get("error"),
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "total_tokens": res["total_tokens"],
            "elapsed_sec": res["elapsed_sec"],
            "n_calls": res_calls,
            "parsed": res["parsed"],
        }
        append_jsonl_checkpoint(ckpt_path, row)
        done[qid] = row

    if len(done) == len(items):
        icg_fmt = "coord_row" if table_repr in ("coord_row", "compressed_coord") else "plain_md"
        score_dict = _score_yun_run(items, done) if benchmark.startswith("Yun") else _score_icg_run(items, done, input_format=icg_fmt)
        summary = _summarize_metrics(list(done.values()), score_dict)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return summary
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "smoke", "dev", "final", "all"), default="all")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), choices=list(DEFAULT_MODELS))
    parser.add_argument("--benchmarks", nargs="+", default=None, choices=("yun", "icg"))
    parser.add_argument("--recompute-only", action="store_true")
    parser.add_argument("--port", type=int, default=18301)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_bms = set(args.benchmarks or ("yun", "icg"))

    models_cfg = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    prep_dir = RESULTS_DIR / "prepared"
    yun_manifest = yun_prepare.prepare(yun_prepare.select_cases(), prep_dir, check_scorer=True)
    icg_manifest = icg_prepare.prepare(prep_dir)

    yun_dev = [json.loads(ln) for ln in (prep_dir / "Yun_DEV43.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    yun_test = [json.loads(ln) for ln in (prep_dir / "Yun_TEST200.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    icg_cohorts = icg_prepare.load_icg_cohorts()
    icg_train = icg_cohorts[icg_prepare.TRAIN]
    icg_test = icg_cohorts[icg_prepare.TEST]

    preflight_report = {
        "server_exists": SERVER_EXE.is_file(),
        "models": {m: {"gguf": str(resolve_gguf(m, models_cfg[m])), "exists": resolve_gguf(m, models_cfg[m]).is_file()} for m in args.models},
        "yun": {"dev": yun_manifest["Yun_DEV43"], "test": yun_manifest["Yun_TEST200"], "scorer_checked": yun_manifest["scorer_checked"]},
        "icg": {"train": icg_manifest["ICG_TRAIN54"], "test": icg_manifest["ICG_TEST70"]},
    }
    if args.stage == "preflight" or args.dry_run:
        print(json.dumps(preflight_report, indent=2, ensure_ascii=False))
        if args.dry_run:
            return

    stages = ["smoke", "dev", "final"] if args.stage == "all" else [args.stage]

    if "smoke" in stages:
        smoke_summary = {}
        yun_smoke = (
            [it for it in yun_dev if it["task"] == "binary_outcomes"][:1]
            + [it for it in yun_dev if it["task"] == "continuous_outcomes"][:2]
        )
        for m in args.models:
            port = find_free_port(args.port)
            with ServerSession(m, models_cfg[m], port, RESULTS_DIR / "smoke" / f"server_{m}.log") as srv:
                s_yun = run_benchmark_condition(srv, "Yun_DEV43", yun_smoke, tag="smoke_P0", out_dir=RESULTS_DIR / "smoke" / m / "yun_p0", retrieval_id=None)
                s_icg = run_benchmark_condition(srv, "ICG_TRAIN54", icg_train[:2], tag="smoke_P1", out_dir=RESULTS_DIR / "smoke" / m / "icg_p1", retrieval_id="R0")
                smoke_summary[m] = {"yun_3": s_yun, "icg_2": s_icg}
        (RESULTS_DIR / "smoke_summary.json").write_text(json.dumps(smoke_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    dev_sel_path = RESULTS_DIR / "dev_selection.json"
    if "dev" in stages:
        dev_results: dict[str, Any] = defaultdict(dict)
        # Controlled Dev screening: retrieval R0..R6 + R0+Pop, representation, attribution A1..A3
        dev_configs = [
            ("R0", "R0", False, "both", "markdown", 4096, 1536, "none"),
            ("R1", "R1", False, "both", "markdown", 4096, 1536, "none"),
            ("R2", "R2", False, "both", "markdown", 4096, 1536, "none"),
            ("R3", "R3", False, "both", "markdown", 4096, 1536, "none"),
            ("R4", "R4", False, "both", "markdown", 4096, 1536, "none"),
            ("R5", "R5", False, "both", "markdown", 4096, 1536, "none"),
            ("R6", "R6", False, "both", "markdown", 4096, 1536, "none"),
            ("R0_pop", "R0", True, "both", "markdown", 4096, 1536, "none"),
            ("repr_coord", "R0", False, "both", "coord_row", 4096, 1536, "none"),
            ("repr_comp", "R0", False, "both", "compressed_coord", 4096, 1536, "none"),
            ("attr_A1", "R0", False, "both", "markdown", 4096, 1536, "A1"),
            ("attr_A2", "R0", False, "both", "markdown", 4096, 1536, "A2"),
            ("attr_A3", "R0", True, "both", "markdown", 4096, 1536, "A3"),
        ]
        for m in args.models:
            need_server = not args.recompute_only and any(
                len(load_jsonl_checkpoint(RESULTS_DIR / "dev" / bm / m / tag / "predictions.jsonl")) < bm_len
                for tag, *_ in dev_configs
                for bm, bm_len in (
                    ([("Yun_DEV43", len(yun_dev))] if "yun" in run_bms else [])
                    + ([("ICG_TRAIN54", len(icg_train))] if "icg" in run_bms else [])
                )
            )
            srv_ctx = (
                ServerSession(m, models_cfg[m], find_free_port(args.port), RESULTS_DIR / "dev" / f"server_{m}.log")
                if need_server else contextlib.nullcontext(None)
            )
            with srv_ctx as srv:
                for tag, rid, pop, pf, trepr, ibud, mtok, alev in dev_configs:
                    y_res = (
                        run_benchmark_condition(
                            srv, "Yun_DEV43", yun_dev, tag=tag, out_dir=RESULTS_DIR / "dev" / "Yun_DEV43" / m / tag,
                            retrieval_id=rid, include_pop=pop, part_filter=pf, table_repr=trepr,
                            input_budget=ibud, max_tokens=mtok, attribution_level=alev, dry_run=args.recompute_only,
                        )
                        if "yun" in run_bms else {}
                    )
                    i_res = (
                        run_benchmark_condition(
                            srv, "ICG_TRAIN54", icg_train, tag=tag, out_dir=RESULTS_DIR / "dev" / "ICG_TRAIN54" / m / tag,
                            retrieval_id=rid, include_pop=pop, part_filter=pf, table_repr=trepr,
                            input_budget=ibud, max_tokens=mtok, attribution_level=alev, dry_run=args.recompute_only,
                        )
                        if "icg" in run_bms else {}
                    )
                    dev_results[tag][m] = {"yun": y_res, "icg": i_res}
        if args.benchmarks is None and all(
            all(dev_results[t][m]["yun"].get("n") == len(yun_dev) and dev_results[t][m]["icg"].get("n") == len(icg_train) for m in args.models)
            for t, *_ in dev_configs
        ):
            r_cands = ("R0", "R1", "R2", "R3", "R4", "R5", "R6", "R0_pop")
            best_r_yun = _select_pareto_1pct(r_cands, dev_results, args.models, "yun", "official_em")
            best_r_icg = _select_pareto_1pct(r_cands, dev_results, args.models, "icg", "strict_em")
            best_repr_yun = _select_pareto_1pct(("R0", "repr_coord", "repr_comp"), dev_results, args.models, "yun", "official_em")
            best_repr_icg = _select_pareto_1pct(("R0", "repr_coord", "repr_comp"), dev_results, args.models, "icg", "strict_em")
            best_attr = _select_pareto_1pct(("attr_A1", "attr_A2", "attr_A3"), dev_results, args.models, "icg", "strict_em")
            repr_map = {"R0": "markdown", "repr_coord": "coord_row", "repr_comp": "compressed_coord"}
            selection = {
                "best_retrieval_yun": best_r_yun,
                "best_retrieval_icg": best_r_icg,
                "best_repr_yun": repr_map[best_repr_yun],
                "best_repr_icg": repr_map[best_repr_icg],
                "best_attribution": best_attr.replace("attr_", ""),
                "dev_results": dev_results,
            }
            dev_sel_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if "final" in stages:
        sel = json.loads(dev_sel_path.read_text(encoding="utf-8")) if dev_sel_path.is_file() else {
            "best_retrieval_yun": "R0", "best_retrieval_icg": "R0",
            "best_repr_yun": "markdown", "best_repr_icg": "markdown", "best_attribution": "A2",
        }
        r_yun_tag = sel.get("best_retrieval_yun") or sel.get("best_retrieval", "R0")
        r_icg_tag = sel.get("best_retrieval_icg") or sel.get("best_retrieval", "R0")
        best_r_yun, use_pop_yun = r_yun_tag.replace("_pop", ""), ("_pop" in r_yun_tag)
        best_r_icg, use_pop_icg = r_icg_tag.replace("_pop", ""), ("_pop" in r_icg_tag)
        repr_yun = sel.get("best_repr_yun", "markdown")
        repr_icg = sel.get("best_repr_icg", "markdown")
        best_a = sel["best_attribution"]
        p_configs_yun = [
            ("P0", None, False, "markdown", "none"),
            ("P1", best_r_yun, use_pop_yun, repr_yun, "none"),
            ("P2", None, False, "markdown", best_a),
            ("P3", best_r_yun, use_pop_yun, repr_yun, best_a),
        ]
        p_configs_icg = [
            ("P0", None, False, "markdown", "none"),
            ("P1", best_r_icg, use_pop_icg, repr_icg, "none"),
            ("P2", None, False, "markdown", best_a),
            ("P3", best_r_icg, use_pop_icg, repr_icg, best_a),
        ]
        final_rows = []
        for m in args.models:
            need_server = not args.recompute_only and any(
                (bm_flag == "yun" and len(load_jsonl_checkpoint(RESULTS_DIR / "final" / "Yun_TEST200" / m / pname / "predictions.jsonl")) < len(yun_test))
                or (bm_flag == "icg" and len(load_jsonl_checkpoint(RESULTS_DIR / "final" / "ICG_TEST70" / m / pname / "predictions.jsonl")) < len(icg_test))
                for pname, *_ in p_configs_yun
                for bm_flag in run_bms
            )
            srv_ctx = (
                ServerSession(m, models_cfg[m], find_free_port(args.port), RESULTS_DIR / "final" / f"server_{m}.log")
                if need_server else contextlib.nullcontext(None)
            )
            with srv_ctx as srv:
                for (pname, r_y, p_y, rep_y, a_y), (_, r_i, p_i, rep_i, a_i) in zip(p_configs_yun, p_configs_icg):
                    if "yun" in run_bms:
                        y_res = run_benchmark_condition(
                            srv, "Yun_TEST200", yun_test, tag=pname, out_dir=RESULTS_DIR / "final" / "Yun_TEST200" / m / pname,
                            retrieval_id=r_y, include_pop=p_y, table_repr=rep_y, attribution_level=a_y, dry_run=args.recompute_only,
                        )
                        final_rows.append(("Yun_TEST200", m, pname, y_res))
                    if "icg" in run_bms:
                        i_res = run_benchmark_condition(
                            srv, "ICG_TEST70", icg_test, tag=pname, out_dir=RESULTS_DIR / "final" / "ICG_TEST70" / m / pname,
                            retrieval_id=r_i, include_pop=p_i, table_repr=rep_i, attribution_level=a_i, dry_run=args.recompute_only,
                        )
                        final_rows.append(("ICG_TEST70", m, pname, i_res))
        if args.benchmarks is None and all("n" in r for _, _, _, r in final_rows):
            lines = ["benchmark\tmodel\tversion\tscore\tem\tavg_in\tavg_out\tavg_total\tmedian_sec\tp95_sec\tcalls\tfail_rate"]
            for bm, m, pname, r in final_rows:
                score_str = f"{r.get('official_correct', r.get('strict_correct'))}/{r['n']}"
                em = r.get("official_em", r.get("strict_em"))
                lines.append(f"{bm}\t{m}\t{pname}\t{score_str}\t{em}\t{r['avg_prompt_tokens']}\t{r['avg_completion_tokens']}\t{r['avg_total_tokens']}\t{r['median_sec']}\t{r['p95_sec']}\t{r['total_calls']}\t{r['fail_rate']}")
            (RESULTS_DIR / "final_comparison_table.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
