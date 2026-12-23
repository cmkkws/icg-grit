"""Evaluate Yun-66 with Evidence Linker v1 4K cache using identical Qwen3.8-27B & official Yun evaluator.

Strictly controlled against frozen baseline `attribution-eval-v1/results/yun66_rag_4k_think_off.json`:
- Identical model, prompt, JSON schema, temperature=0.0, seed=42, thinking=off.
- Reuses frozen baseline prediction ONLY when context_text is byte-for-byte identical (optional --rerun-all flag).
- Scores with BOTH unmodified official Yun evaluator AND direct JSON comparison (C17-safe), plus paired diff vs baseline.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ATTR_DIR = PROJECT / "reproductions" / "attribution-eval-v1"
YUN_REPRO_DIR = ATTR_DIR / "yun-reproduction"
BASELINE_RESULT_PATH = ATTR_DIR / "results" / "yun66_rag_4k_think_off.json"
LINKED_CACHE_PATH = HERE / "results" / "yun66_linked_cache.json"
OUT_RESULT_PATH = HERE / "results" / "yun66_linked_4k_think_off.json"

sys.path.insert(0, str(YUN_REPRO_DIR))

from eval_yun66 import (
    DEFAULT_LLAMA_SERVER,
    DEFAULT_MODEL_PATH,
    FIELDS,
    build_yun_messages,
    build_yun_schema,
    http_json,
    json_to_yun_yaml,
    parse_json_payload,
    score_yun_outputs,
    wait_until_ready,
)


def compute_direct_json_eval(
    cases_dict: dict[str, dict[str, Any]],
    preds_by_sid: dict[str, Any],
    official_per_case: dict[str, Any],
) -> dict[str, Any]:
    """Direct JSON comparison against official gold values (avoids Yun YAML negative-number regex bug on C17)."""
    per_case: dict[str, Any] = {}
    by_task: dict[str, Counter] = {t: Counter() for t in FIELDS}
    for sid, c in cases_dict.items():
        task = c["task"]
        pred = (preds_by_sid[sid].get("parsed") or {})
        off_fields = official_per_case[sid]["fields"]
        fields_cmp = {}
        for f, info in off_fields.items():
            arm, stat = f.split("_", 1)
            val = (pred.get(arm) or {}).get(stat)
            gold = info["gold"]
            if gold == "x":
                ok = val is None
            else:
                try:
                    ok = (val is not None) and (abs(float(val) - float(gold)) <= 1e-6)
                except (TypeError, ValueError):
                    ok = str(val) == str(gold)
            fields_cmp[f] = {"gold": gold, "pred": val, "ok": ok}
        all_ok = all(v["ok"] for v in fields_cmp.values())
        per_case[sid] = {"task": task, "all_fields_correct": all_ok, "fields": fields_cmp}
        by_task[task]["n"] += 1
        by_task[task]["correct"] += int(all_ok)
        by_task[task]["fields"] += len(fields_cmp)
        by_task[task]["fields_correct"] += sum(int(v["ok"]) for v in fields_cmp.values())

    tot_n = sum(c["n"] for c in by_task.values())
    tot_ok = sum(c["correct"] for c in by_task.values())
    return {
        "summary": {
            **{t: {**dict(c), "exact_match": round(c["correct"] / c["n"], 4)} for t, c in by_task.items()},
            "combined": {
                "n": tot_n,
                "correct": tot_ok,
                "exact_match": round(tot_ok / tot_n, 4),
                "fields": sum(c["fields"] for c in by_task.values()),
                "fields_correct": sum(c["fields_correct"] for c in by_task.values()),
            },
        },
        "per_case": per_case,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18003)
    p.add_argument("--ctx-size", type=int, default=8192)
    p.add_argument("--rerun-all", action="store_true", help="Re-run all 66 cases even when 4K context is byte-identical to frozen baseline.")
    args = p.parse_args()

    cache = json.loads(LINKED_CACHE_PATH.read_text(encoding="utf-8"))
    cases_dict: dict[str, dict[str, Any]] = cache["cases"]
    baseline = json.loads(BASELINE_RESULT_PATH.read_text(encoding="utf-8"))

    if OUT_RESULT_PATH.exists():
        state = json.loads(OUT_RESULT_PATH.read_text(encoding="utf-8"))
    else:
        state = {
            "run_tag": "yun66_evidence_linker_v1_4k_think_off",
            "mode": "rag_4k_evidence_linker_v1",
            "thinking": "off",
            "preds": {},
            "evaluation": {},
        }

    # For byte-identical contexts (no structure change, no co-packing), optionally reuse frozen baseline (deterministic temp=0 seed=42)
    reused_sids: list[str] = []
    if not args.rerun_all:
        for sid, c in cases_dict.items():
            if sid in state["preds"] and state["preds"][sid].get("ok"):
                continue
            if not c.get("context_changed_vs_baseline", True) and sid in baseline["preds"] and baseline["preds"][sid].get("ok"):
                state["preds"][sid] = {**baseline["preds"][sid], "reused_identical_baseline": True}
                reused_sids.append(sid)

    sids = list(cases_dict.keys())
    pending = [sid for sid in sids if not (sid in state["preds"] and state["preds"][sid].get("ok"))]
    print(f"Yun-66 Linked Eval: total={len(sids)}, reused_byte_identical={len(reused_sids)}, to_infer={len(pending)}", flush=True)
    if pending:
        print(f"Pending SIDs: {pending}", flush=True)

    proc = None
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        if pending:
            cmd = [
                str(DEFAULT_LLAMA_SERVER),
                "--model", str(DEFAULT_MODEL_PATH),
                "--alias", "qwen3.8-27b-q4_k_m",
                "--host", "127.0.0.1",
                "--port", str(args.port),
                "--ctx-size", str(args.ctx_size),
                "--parallel", "1",
                "--n-gpu-layers", "auto",
                "--fit", "on",
                "--fit-target", "4096",
                "--flash-attn", "on",
                "--reasoning", "auto",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            wait_until_ready(base_url, proc, timeout_sec=180)

        for idx, sid in enumerate(pending, 1):
            c = cases_dict[sid]
            ctx_text = c["rag_4k_text"]
            ctx_tok = c["rag_4k_tokens"]
            msgs = build_yun_messages(c, ctx_text)
            schema = build_yun_schema(c["task"])
            body = {
                "model": "qwen3.8-27b-q4_k_m",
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
            yaml_str = json_to_yun_yaml(parsed or {}, c["task"])
            state["preds"][sid] = {
                "ok": parsed is not None,
                "elapsed_sec": dt,
                "context_tokens": ctx_tok,
                "link_markup_tokens": c.get("link_markup_tokens", 0),
                "usage": resp.get("usage"),
                "parsed": parsed,
                "yaml_output": yaml_str,
                "reused_identical_baseline": False,
            }
            OUT_RESULT_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[yun66_linked] {idx}/{len(pending)} done ({sid}, {dt}s, tok={ctx_tok})", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    # Official Yun evaluator + Direct JSON evaluator + Paired diff vs baseline yun66_rag_4k_think_off
    ev = score_yun_outputs(cases_dict, state["preds"], HERE / "results" / "yun66_linked_eval_artifacts")
    direct_new = compute_direct_json_eval(cases_dict, state["preds"], ev["per_case"])
    direct_base = compute_direct_json_eval(cases_dict, baseline["preds"], baseline["evaluation"]["per_case"])

    recovered_off, regressed_off = [], []
    recovered_dir, regressed_dir = [], []
    slot_recovered, slot_damaged = 0, 0

    for sid in sids:
        b_ok = baseline["evaluation"]["per_case"][sid]["all_fields_correct"]
        n_ok = ev["per_case"][sid]["all_fields_correct"]
        if n_ok and not b_ok:
            recovered_off.append(sid)
        elif b_ok and not n_ok:
            regressed_off.append(sid)

        bd_ok = direct_base["per_case"][sid]["all_fields_correct"]
        nd_ok = direct_new["per_case"][sid]["all_fields_correct"]
        if nd_ok and not bd_ok:
            recovered_dir.append(sid)
        elif bd_ok and not nd_ok:
            regressed_dir.append(sid)

        for f, bf in direct_base["per_case"][sid]["fields"].items():
            nf = direct_new["per_case"][sid]["fields"][f]
            if nf["ok"] and not bf["ok"]:
                slot_recovered += 1
            elif bf["ok"] and not nf["ok"]:
                slot_damaged += 1

    comparison = {
        "baseline_official_summary": baseline["evaluation"]["summary"]["combined"],
        "new_official_summary": ev["summary"]["combined"],
        "baseline_direct_json_summary": direct_base["summary"]["combined"],
        "new_direct_json_summary": direct_new["summary"]["combined"],
        "official_by_task": {t: ev["summary"][t] for t in ("binary_outcomes", "continuous_outcomes")},
        "direct_by_task": {t: direct_new["summary"][t] for t in ("binary_outcomes", "continuous_outcomes")},
        "paired_vs_baseline_4k": {
            "recovered_official": recovered_off,
            "regressed_official": regressed_off,
            "recovered_direct_json": recovered_dir,
            "regressed_direct_json": regressed_dir,
            "slots_recovered_direct": slot_recovered,
            "slots_damaged_direct": slot_damaged,
        },
        "paired_vs_qwen_v3": ev["summary"].get("paired_vs_qwen_v3"),
        "inferred_cases_count": len(pending),
        "reused_byte_identical_count": len(reused_sids),
    }
    state["evaluation"] = ev
    state["direct_json_evaluation"] = direct_new
    state["comparison_vs_baseline"] = comparison
    OUT_RESULT_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== YUN-66 EVIDENCE LINKER V1 vs BASELINE 4K ===")
    print(json.dumps(comparison, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
