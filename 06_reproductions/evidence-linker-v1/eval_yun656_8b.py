import os
"""Evaluate ALL 656 Yun questions on Qwen3-8B-Q4_K_M (--parallel 4): Baseline 4K vs Evidence Linker v1 4K.

- Runs Baseline 4K on all 656 cases, then Evidence Linker v1 4K on all changed cases (reusing byte-identical baseline preds).
- Evaluates with BOTH unmodified official Yun 2024 evaluator AND Direct JSON evaluator (C17-safe).
- Reports All-656, Dev-66 subset, and PMCID-Isolated Held-out generalization splits separately.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ATTR_DIR = PROJECT / "reproductions" / "attribution-eval-v1"
YUN_REPRO_DIR = ATTR_DIR / "yun-reproduction"
DUAL_CACHE_PATH = HERE / "results" / "yun656_dual_4k_cache.json"
OUT_RESULT_PATH = HERE / "results" / "yun656_qwen3_8b_baseline_vs_linked.json"
DEFAULT_8B_MODEL = Path(os.environ.get("ICG_8B_MODEL_PATH", "models/Qwen3-8B-Q4_K_M.gguf"))

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(YUN_REPRO_DIR))

from eval_yun66 import (
    DEFAULT_LLAMA_SERVER,
    FIELDS,
    build_yun_messages,
    build_yun_schema,
    http_json,
    json_to_yun_yaml,
    parse_json_payload,
    score_yun_outputs,
    wait_until_ready,
    wilson,
)
from eval_yun66_linked import compute_direct_json_eval


def _infer_one(base_url: str, sid: str, case: dict[str, Any], ctx_text: str, ctx_tok: int) -> tuple[str, dict[str, Any]]:
    msgs = build_yun_messages(case, ctx_text)
    schema = build_yun_schema(case["task"])
    body = {
        "model": "qwen3-8b-q4_k_m",
        "messages": msgs,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 256,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
        "response_format": {"type": "json_object", "schema": schema},
    }
    t0 = time.perf_counter()
    resp = http_json(f"{base_url}/v1/chat/completions", payload=body, timeout=300)
    dt = round(time.perf_counter() - t0, 2)
    content = resp["choices"][0]["message"].get("content") or ""
    parsed = parse_json_payload(content)
    yaml_str = json_to_yun_yaml(parsed or {}, case["task"])
    return sid, {
        "ok": parsed is not None,
        "elapsed_sec": dt,
        "context_tokens": ctx_tok,
        "usage": resp.get("usage"),
        "parsed": parsed,
        "yaml_output": yaml_str,
    }


def _summarize_split(
    sids: list[str],
    base_off: dict[str, Any],
    new_off: dict[str, Any],
    base_dir: dict[str, Any],
    new_dir: dict[str, Any],
) -> dict[str, Any]:
    n = len(sids)
    bo = sum(1 for s in sids if base_off[s]["all_fields_correct"])
    no = sum(1 for s in sids if new_off[s]["all_fields_correct"])
    bd = sum(1 for s in sids if base_dir[s]["all_fields_correct"])
    nd = sum(1 for s in sids if new_dir[s]["all_fields_correct"])
    rec_o = [s for s in sids if new_off[s]["all_fields_correct"] and not base_off[s]["all_fields_correct"]]
    reg_o = [s for s in sids if base_off[s]["all_fields_correct"] and not new_off[s]["all_fields_correct"]]
    rec_d = [s for s in sids if new_dir[s]["all_fields_correct"] and not base_dir[s]["all_fields_correct"]]
    reg_d = [s for s in sids if base_dir[s]["all_fields_correct"] and not new_dir[s]["all_fields_correct"]]

    slots_tot = sum(len(base_dir[s]["fields"]) for s in sids)
    slots_base_ok = sum(sum(int(v["ok"]) for v in base_dir[s]["fields"].values()) for s in sids)
    slots_new_ok = sum(sum(int(v["ok"]) for v in new_dir[s]["fields"].values()) for s in sids)
    slots_rec = sum(
        1 for s in sids for f, bv in base_dir[s]["fields"].items()
        if new_dir[s]["fields"][f]["ok"] and not bv["ok"]
    )
    slots_dmg = sum(
        1 for s in sids for f, bv in base_dir[s]["fields"].items()
        if bv["ok"] and not new_dir[s]["fields"][f]["ok"]
    )
    return {
        "n": n,
        "baseline_official": {"correct": bo, "em": round(bo / n, 4) if n else 0.0, "ci95": wilson(bo, n) if n else [0, 0]},
        "linked_official": {"correct": no, "em": round(no / n, 4) if n else 0.0, "ci95": wilson(no, n) if n else [0, 0]},
        "delta_official_cases": no - bo,
        "baseline_direct_json": {"correct": bd, "em": round(bd / n, 4) if n else 0.0},
        "linked_direct_json": {"correct": nd, "em": round(nd / n, 4) if n else 0.0},
        "delta_direct_json_cases": nd - bd,
        "recovered_official": rec_o,
        "regressed_official": reg_o,
        "recovered_direct_json": rec_d,
        "regressed_direct_json": reg_d,
        "slots_total": slots_tot,
        "slots_baseline_ok": slots_base_ok,
        "slots_linked_ok": slots_new_ok,
        "slots_recovered": slots_rec,
        "slots_damaged": slots_dmg,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_8B_MODEL)
    p.add_argument("--port", type=int, default=18008)
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--ctx-size", type=int, default=20480)
    args = p.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"8B model not found: {args.model}")

    cache = json.loads(DUAL_CACHE_PATH.read_text(encoding="utf-8"))
    cases_dict: dict[str, dict[str, Any]] = cache["cases"]
    sids = list(cases_dict.keys())

    if OUT_RESULT_PATH.exists():
        state = json.loads(OUT_RESULT_PATH.read_text(encoding="utf-8"))
    else:
        state = {
            "model": args.model.name,
            "parallel": args.parallel,
            "baseline_preds": {},
            "linked_preds": {},
            "evaluation": {},
        }

    base_pending = [s for s in sids if not (s in state["baseline_preds"] and state["baseline_preds"][s].get("ok"))]
    linked_changed_sids = [s for s in sids if cases_dict[s]["context_changed_vs_baseline"]]
    linked_pending = [s for s in linked_changed_sids if not (s in state["linked_preds"] and state["linked_preds"][s].get("ok"))]

    print(
        f"Yun-656 Qwen3-8B Eval: total={len(sids)} | base_pending={len(base_pending)} | linked_changed_pending={len(linked_pending)}",
        flush=True,
    )

    proc = None
    base_url = f"http://127.0.0.1:{args.port}"
    lock = threading.Lock()
    t_run0 = time.perf_counter()

    try:
        if base_pending or linked_pending:
            cmd = [
                str(DEFAULT_LLAMA_SERVER),
                "--model", str(args.model),
                "--alias", "qwen3-8b-q4_k_m",
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "--ctx-size", str(args.ctx_size),
                "--parallel", str(args.parallel),
                "--n-gpu-layers", "99",
                "--flash-attn", "on",
                "--reasoning", "auto",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            wait_until_ready(base_url, proc, timeout_sec=180)
            print("llama-server (Qwen3-8B-Q4_K_M) ready!", flush=True)

        # Phase 1: Baseline 4K (all pending)
        if base_pending:
            done_cnt = 0
            with ThreadPoolExecutor(max_workers=args.parallel) as ex:
                futs = {
                    ex.submit(
                        _infer_one,
                        base_url,
                        sid,
                        cases_dict[sid],
                        cases_dict[sid]["baseline_rag_4k_text"],
                        cases_dict[sid]["baseline_rag_4k_tokens"],
                    ): sid
                    for sid in base_pending
                }
                for fut in as_completed(futs):
                    sid, res = fut.result()
                    with lock:
                        state["baseline_preds"][sid] = res
                        done_cnt += 1
                        if done_cnt % 25 == 0 or done_cnt == len(base_pending):
                            OUT_RESULT_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                            elapsed = round(time.perf_counter() - t_run0, 1)
                            print(f"[8B Baseline] {done_cnt}/{len(base_pending)} done ({elapsed}s elapsed)", flush=True)

        # Populate byte-identical cases into linked_preds deterministically
        for s in sids:
            if not cases_dict[s]["context_changed_vs_baseline"] and s in state["baseline_preds"]:
                state["linked_preds"][s] = {**state["baseline_preds"][s], "reused_identical_baseline": True}

        # Phase 2: Evidence Linker v1 4K (only changed contexts)
        if linked_pending:
            done_cnt = 0
            t_p2 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=args.parallel) as ex:
                futs = {
                    ex.submit(
                        _infer_one,
                        base_url,
                        sid,
                        cases_dict[sid],
                        cases_dict[sid]["linked_rag_4k_text"],
                        cases_dict[sid]["linked_rag_4k_tokens"],
                    ): sid
                    for sid in linked_pending
                }
                for fut in as_completed(futs):
                    sid, res = fut.result()
                    with lock:
                        state["linked_preds"][sid] = {**res, "reused_identical_baseline": False}
                        done_cnt += 1
                        if done_cnt % 25 == 0 or done_cnt == len(linked_pending):
                            OUT_RESULT_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                            elapsed = round(time.perf_counter() - t_p2, 1)
                            print(f"[8B Linked] {done_cnt}/{len(linked_pending)} done ({elapsed}s elapsed)", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    # Score BOTH runs with official unmodified Yun 2024 evaluator + Direct JSON evaluator
    base_ev = score_yun_outputs(cases_dict, state["baseline_preds"], HERE / "results" / "yun656_8b_base_eval")
    link_ev = score_yun_outputs(cases_dict, state["linked_preds"], HERE / "results" / "yun656_8b_linked_eval")
    base_dir = compute_direct_json_eval(cases_dict, state["baseline_preds"], base_ev["per_case"])
    link_dir = compute_direct_json_eval(cases_dict, state["linked_preds"], link_ev["per_case"])

    dev66_sids = [s for s in sids if cases_dict[s]["in_yun66_dev"]]
    isolated_sids = [s for s in sids if cases_dict[s]["pmcid_isolated_from_yun66"]]
    binary_sids = [s for s in sids if cases_dict[s]["task"] == "binary_outcomes"]
    cont_sids = [s for s in sids if cases_dict[s]["task"] == "continuous_outcomes"]

    summary = {
        "total_runtime_sec": round(time.perf_counter() - t_run0, 1),
        "all_656": _summarize_split(sids, base_ev["per_case"], link_ev["per_case"], base_dir["per_case"], link_dir["per_case"]),
        "binary_171": _summarize_split(binary_sids, base_ev["per_case"], link_ev["per_case"], base_dir["per_case"], link_dir["per_case"]),
        "continuous_485": _summarize_split(cont_sids, base_ev["per_case"], link_ev["per_case"], base_dir["per_case"], link_dir["per_case"]),
        "dev_yun66_subset": _summarize_split(dev66_sids, base_ev["per_case"], link_ev["per_case"], base_dir["per_case"], link_dir["per_case"]),
        "heldout_pmcid_isolated": _summarize_split(isolated_sids, base_ev["per_case"], link_ev["per_case"], base_dir["per_case"], link_dir["per_case"]),
    }
    state["evaluation"] = {
        "summary": summary,
        "baseline_official_summary": base_ev["summary"],
        "linked_official_summary": link_ev["summary"],
    }
    OUT_RESULT_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\n=== YUN-656 QWEN3-8B BASELINE 4K vs EVIDENCE LINKER V1 4K ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
