"""Evaluate Yun 2024 fixed 66-question subset using Coord-Row + RAG (@4K / Full) and score with unmodified Yun evaluator."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any
import urllib.request

ATTR_DIR = Path(__file__).resolve().parents[1]
REPRO_DIR = ATTR_DIR.parent
YUN_EVAL_DIR = REPRO_DIR / "yun-2024" / "upstream" / "evaluation"
YUN_VENV_PY = REPRO_DIR / "yun-2024" / ".venv" / "Scripts" / "python.exe"
CASE_RESULTS_BASELINE = REPRO_DIR / "chat-sol-high-66-20261107" / "results" / "case-results.json"

DEFAULT_LLAMA_SERVER = Path(os.environ.get("ICG_LLAMA_SERVER", "llama-server"))
DEFAULT_MODEL_PATH = Path(os.environ.get("ICG_27B_MODEL_PATH", "models/Qwen3.8-27B-Q4_K_M.gguf"))
CACHE_PATH = ATTR_DIR / "cache" / "yun66_packed_contexts.json"
RESULTS_DIR = ATTR_DIR / "results"

FIELDS = {
    "binary_outcomes": [
        "intervention_events",
        "intervention_group_size",
        "comparator_events",
        "comparator_group_size",
    ],
    "continuous_outcomes": [
        "intervention_mean",
        "intervention_standard_deviation",
        "intervention_group_size",
        "comparator_mean",
        "comparator_standard_deviation",
        "comparator_group_size",
    ],
}


def build_yun_schema(task: str) -> dict[str, Any]:
    num_or_null = {"type": ["number", "null"]}
    if task == "binary_outcomes":
        arm_schema = {
            "type": "object",
            "properties": {"events": num_or_null, "group_size": num_or_null},
            "required": ["events", "group_size"],
            "additionalProperties": False,
        }
    else:
        arm_schema = {
            "type": "object",
            "properties": {
                "mean": num_or_null,
                "standard_deviation": num_or_null,
                "group_size": num_or_null,
            },
            "required": ["mean", "standard_deviation", "group_size"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {"intervention": arm_schema, "comparator": arm_schema},
        "required": ["intervention", "comparator"],
        "additionalProperties": False,
    }


def build_yun_messages(case: dict[str, Any], context_text: str) -> list[dict[str, str]]:
    task = case["task"]
    if task == "binary_outcomes":
        task_line = "Extract a 2x2 event and group_size summary in JSON format"
        fields_desc = '"events" and "group_size"'
    else:
        task_line = "Extract mean, standard_deviation, and group_size in JSON format"
        fields_desc = '"mean", "standard_deviation", and "group_size"'

    user_prompt = (
        f"Article:\n{context_text}\n\n"
        f"Based on the given trial article, {task_line} for the following Intervention, Comparator, and Outcome:\n"
        f"Intervention: {case['intervention']}\n"
        f"Comparator: {case['comparator']}\n"
        f"Outcome: {case['outcome']}\n\n"
        f"Include the fields {fields_desc} for both \"intervention\" and \"comparator\".\n"
        "If any of the numerical information is unavailable or not extractable or not easy to calculate, return null for that field.\n"
        "If there are numerical data for pre and post-intervention, choose the post-intervention data. "
        "If there are multiple timeframes for the outcome, choose the one closest to the outcome timepoint of interest or the very last one.\n"
        "Return valid JSON only matching the requested schema."
    )
    return [
        {"role": "system", "content": "You are a helpful assistant for conducting meta-analyses of randomized controlled trials."},
        {"role": "user", "content": user_prompt},
    ]


def json_to_yun_yaml(parsed: dict[str, Any], task: str) -> str:
    keys = ("events", "group_size") if task == "binary_outcomes" else ("mean", "standard_deviation", "group_size")

    def fmt_val(v: Any) -> str:
        if v is None:
            return "x"
        if isinstance(v, bool):
            return "x"
        if isinstance(v, (int, float)):
            if isinstance(v, float) and v.is_integer():
                return str(int(v))
            return str(v)
        return str(v)

    lines = []
    for arm in ("intervention", "comparator"):
        lines.append(f"{arm}:")
        arm_obj = parsed.get(arm) or {}
        for k in keys:
            lines.append(f"  {k}: {fmt_val(arm_obj.get(k))}")
    return "\n".join(lines) + "\n"


def http_json(url: str, payload: dict | None = None, timeout: int = 300) -> dict:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_until_ready(base_url: str, proc: subprocess.Popen | None, timeout_sec: int = 180) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            health = http_json(f"{base_url}/health", timeout=2)
            if health.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError("Timed out waiting for llama-server readiness")


def parse_json_payload(text: str) -> dict[str, Any] | None:
    raw = text.strip()
    if "<think>" in raw and "</think>" in raw:
        raw = raw.split("</think>", 1)[-1].strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def wilson(correct: int, n: int) -> list[float]:
    z = 1.959963984540054
    p = correct / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(centre - half, 4), round(centre + half, 4)]


def score_yun_outputs(cases_by_sid: dict[str, dict[str, Any]], preds_by_sid: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "yun_eval_artifacts"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    per_case: dict[str, Any] = {}

    for task, fields in FIELDS.items():
        subset = [c for c in cases_by_sid.values() if c["task"] == task]
        rows_out = []
        for c in subset:
            sid = c["sample_id"]
            row = dict(c["row"])
            row["is_chunked"] = False
            row["output"] = preds_by_sid[sid]["yaml_output"]
            rows_out.append(row)

        task_json = eval_dir / f"{task}.json"
        metrics_dir = eval_dir / "metrics"
        task_json.write_text(json.dumps(rows_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [
                str(YUN_VENV_PY),
                "-X", "utf8",
                str(YUN_EVAL_DIR / "evaluate_output.py"),
                "--task", task,
                "--output_path", task_json.as_posix(),
                "--metrics_path", metrics_dir.as_posix(),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Yun evaluator failed for {task}: {proc.stderr[-1000:]}")

        ev_script = "\n".join([
            "import contextlib, io, json, sys",
            f"sys.path.insert(0, {YUN_EVAL_DIR.as_posix()!r})",
            "from evaluate_output import MetaAnalysisTaskEvaluator",
            f"ev = MetaAnalysisTaskEvaluator({task!r}, {task_json.as_posix()!r}, {metrics_dir.as_posix()!r})",
            "with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):",
            f"    getattr(ev, '_MetaAnalysisTaskEvaluator__preprocess_{task}_results')()",
            "print(json.dumps(ev.data, ensure_ascii=False))",
        ])
        ev_proc = subprocess.run(
            [str(YUN_VENV_PY), "-X", "utf8", "-c", ev_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if ev_proc.returncode != 0:
            raise RuntimeError(f"Yun preprocess failed for {task}: {ev_proc.stderr[-1000:]}")
        ev_data = json.loads(ev_proc.stdout)

        lookup = {str(c["id"]): c for c in subset}
        correct = field_correct = known_tot = known_ok = num_on_x = x_on_num = x_ok = 0
        for row in ev_data:
            c = lookup[str(row["id"])]
            sid = c["sample_id"]
            cmp = {f: {"gold": row[f], "pred": row[f + "_output"], "ok": row[f] == row[f + "_output"]} for f in fields}
            all_ok = all(v["ok"] for v in cmp.values())
            correct += int(all_ok)
            field_correct += sum(int(v["ok"]) for v in cmp.values())
            for v in cmp.values():
                if v["gold"] != "x":
                    known_tot += 1
                    known_ok += int(v["ok"])
                    x_on_num += int(v["pred"] == "x")
                else:
                    x_ok += int(v["ok"])
                    num_on_x += int(v["pred"] != "x")
            per_case[sid] = {"task": task, "pmcid": c["pmcid"], "all_fields_correct": all_ok, "fields": cmp}

        summary[task] = {
            "n": len(subset),
            "correct": correct,
            "exact_match": round(correct / len(subset), 4),
            "wilson_95_ci": wilson(correct, len(subset)),
            "fields": len(subset) * len(fields),
            "fields_correct": field_correct,
            "known_gold_fields": known_tot,
            "known_gold_fields_correct": known_ok,
            "pred_numeric_when_gold_x": num_on_x,
            "pred_x_when_gold_numeric": x_on_num,
            "correct_x_fields": x_ok,
        }

    comb_n = sum(summary[t]["n"] for t in FIELDS)
    comb_ok = sum(summary[t]["correct"] for t in FIELDS)
    summary["combined"] = {
        "n": comb_n,
        "correct": comb_ok,
        "exact_match": round(comb_ok / comb_n, 4),
        "wilson_95_ci": wilson(comb_ok, comb_n),
        "fields": sum(summary[t]["fields"] for t in FIELDS),
        "fields_correct": sum(summary[t]["fields_correct"] for t in FIELDS),
        "known_gold_fields": sum(summary[t]["known_gold_fields"] for t in FIELDS),
        "known_gold_fields_correct": sum(summary[t]["known_gold_fields_correct"] for t in FIELDS),
    }

    if CASE_RESULTS_BASELINE.exists():
        base_rows = json.loads(CASE_RESULTS_BASELINE.read_text(encoding="utf-8"))
        qwen_v3_map = {r["sample_id"]: r["all_fields_correct"] for r in base_rows if r["model"] == "qwen_v3"}
        paired = Counter()
        for sid, res in per_case.items():
            cur = res["all_fields_correct"]
            b = qwen_v3_map.get(sid, False)
            paired["both_correct" if cur and b else "new_only_correct" if cur else "v3_only_correct" if b else "both_wrong"] += 1
        summary["paired_vs_qwen_v3"] = dict(paired)

    return {"summary": summary, "per_case": per_case}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["rag_4k", "full_coord"], default="rag_4k")
    p.add_argument("--thinking", choices=["off", "low"], default="off")
    p.add_argument("--ctx-size", type=int, default=8192)
    p.add_argument("--port", type=int, default=18002)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    cases_dict: dict[str, dict[str, Any]] = cache["cases"]
    sids = list(cases_dict.keys())[: args.limit] if args.limit > 0 else list(cases_dict.keys())
    cases_sub = {s: cases_dict[s] for s in sids}

    run_tag = f"yun66_{args.mode}_think_{args.thinking}"
    out_path = args.out or (RESULTS_DIR / f"{run_tag}.json")
    if out_path.exists():
        state = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        state = {"run_tag": run_tag, "mode": args.mode, "thinking": args.thinking, "preds": {}, "evaluation": {}}

    proc = None
    base_url = f"http://127.0.0.1:{args.port}"
    pending = [sid for sid in sids if not (sid in state["preds"] and state["preds"][sid].get("ok"))]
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

        is_on = args.thinking != "off"
        for idx, sid in enumerate(sids, 1):
            if sid in state["preds"] and state["preds"][sid].get("ok"):
                continue
            c = cases_sub[sid]
            ctx_text = c["rag_4k_text"] if args.mode == "rag_4k" else c["full_coord_text"]
            ctx_tok = c["rag_4k_tokens"] if args.mode == "rag_4k" else c["full_coord_tokens"]
            c_copy = dict(c)
            c_copy["_is_full"] = args.mode == "full_coord"
            msgs = build_yun_messages(c_copy, ctx_text)
            schema = build_yun_schema(c["task"])

            body = {
                "model": "qwen3.8-27b-q4_k_m",
                "messages": msgs,
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 1024 if is_on else 256,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": is_on},
                "reasoning_effort": "none" if not is_on else args.thinking,
                "response_format": {"type": "json_object", "schema": schema},
            }
            t0 = time.perf_counter()
            resp = http_json(f"{base_url}/v1/chat/completions", payload=body, timeout=300)
            dt = round(time.perf_counter() - t0, 2)
            choice = resp["choices"][0]
            content = choice["message"].get("content") or ""
            parsed = parse_json_payload(content)
            yaml_str = json_to_yun_yaml(parsed or {}, c["task"])
            state["preds"][sid] = {
                "ok": parsed is not None,
                "elapsed_sec": dt,
                "context_tokens": ctx_tok,
                "usage": resp.get("usage"),
                "parsed": parsed,
                "yaml_output": yaml_str,
            }
            out_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            if idx % 10 == 0 or idx == len(sids):
                print(f"[{run_tag}] {idx}/{len(sids)} done (last={sid} {dt}s)", flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    if len(state["preds"]) == 66 and all(sid in state["preds"] for sid in cases_dict):
        ev = score_yun_outputs(cases_dict, state["preds"], RESULTS_DIR / run_tag)
        valid = [v for v in state["preds"].values() if v.get("ok")]
        ev["timings"] = {
            "total_sec": round(sum(v["elapsed_sec"] for v in valid), 2),
            "mean_sec": round(sum(v["elapsed_sec"] for v in valid) / len(valid), 2),
            "mean_prompt_tokens": round(sum((v.get("usage") or {}).get("prompt_tokens", 0) for v in valid) / len(valid), 1),
            "mean_completion_tokens": round(sum((v.get("usage") or {}).get("completion_tokens", 0) for v in valid) / len(valid), 1),
        }
        state["evaluation"] = ev
        out_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("YUN-66 EVALUATION SUMMARY:", json.dumps(ev["summary"], indent=2, ensure_ascii=False))
        print("TIMINGS:", json.dumps(ev["timings"], indent=2))


if __name__ == "__main__":
    main()
