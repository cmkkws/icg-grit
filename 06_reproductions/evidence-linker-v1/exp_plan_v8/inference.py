"""Build requests offline. Only the explicit live context manager can contact llama.cpp."""
import copy
import json
import math
import time
from contextlib import contextmanager
from functools import lru_cache

import yaml
from sources import Path, cfg, sha, compact
import icg_v7_schema as schema
import grounded_extractor as grounded
from eval_yun66 import build_yun_schema
import run_pipeline as local

NO_IDS = ("L0", "L2-L3", "LOO-4")
ARMS = ("intervention", "comparator")


def input_format(fmt):
    return "plain_md_matched" if fmt in NO_IDS else "coord_row"


def build(run, case, text):
    if "task" in case:
        if run.stage == 5:
            return grounded.build_grounded_messages(case, text), grounded.build_grounded_schema(case["task"]), "json"
        system, suffix = case["original"]
        return [system, {"role": "user", "content": "Article: "+text+suffix}], build_yun_schema(case["task"]), "yaml"
    fmt = input_format(run.fmt)
    messages = schema.build_icg_v2_messages(case, text, input_format=fmt,
                                            input_mode="excerpt" if run.ranker else "full_text")
    shape = schema.build_icg_v2_schema(case["arm_1_name"], case["arm_2_name"],
                                       case["required_statistics"], input_format=fmt)
    if not run.ranker:
        messages[0]["content"] = messages[0]["content"].replace(
            "FULL REPORT (title, abstract, body, tables, footnotes, and figure captions)",
            "DIRECT INPUT (abstract, results, tables and accompanying notes)")
    messages[1]["content"] = messages[1]["content"].replace(f"SOURCE CONTEXT ({fmt})", f"SOURCE CONTEXT ({run.fmt})", 1)
    if run.fmt == "L4":
        for arm in ("arm_1", "arm_2"):
            props = shape["properties"][arm]["properties"]["value_records"]["items"]["properties"]
            props["evidence_ref_ids"]["items"].pop("pattern", None)
        messages[0]["content"] = messages[0]["content"].replace(
            "compact evidence_ref_ids present in the context (e.g., p5, t2:r4,c2, n1, f1;",
            "exact node_id strings from the supplied JSON (")
    elif run.fmt in ("L4-Compact", "Coord-Row"):
        messages[0]["content"] += ("\nFor table tN and coordinate [R,C] or JSON r=R,c=C, "
                                   "cite tN:rR,cC. Cite pN and nN without brackets.")
    return messages, shape, "json"


def normalize_refs(raw, evidence, fmt):
    if fmt != "L4" or not isinstance(raw, dict):
        return raw
    pred = copy.deepcopy(raw)
    refs = evidence.refs
    for arm in ("arm_1", "arm_2"):
        for rec in pred[arm]["value_records"]:
            rec["evidence_ref_ids"] = [refs[r] for r in rec["evidence_ref_ids"]]
    return pred


def yaml_body(text):
    import re
    match = re.fullmatch(r"\s*```(?:yaml|yml)?[ \t]*\r?\n(.*?)\r?\n```\s*", text, re.I | re.S)
    return match[1]+"\n" if match else text


def parse_yaml(text, shape):
    text = yaml_body(text)
    result = yaml.safe_load(text)
    if not isinstance(result, dict) or set(result) != set(ARMS):
        raise ValueError("Yun arm structure")
    for arm in ARMS:
        expected = shape["properties"][arm]["properties"]
        if not isinstance(result[arm], dict) or set(result[arm]) != set(expected):
            raise ValueError("Yun fields")
        for k, value in result[arm].items():
            if str(value).lower() == "x" or value is None:
                result[arm][k] = None
            elif isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError("Invalid numeric output")
    return result


def profile(effort, max_tokens):
    if effort not in cfg.EFFORTS or max_tokens <= 0:
        raise ValueError("Invalid reasoning or output limit")
    base = json.loads(local.MODELS_JSON.read_text(encoding="utf-8"))["qwen27b"]
    args = base["recommended_server_args"] = [
        "--n-gpu-layers", "999", "--fit", "off", "--flash-attn", "on", "-lv", "4",
        "-ctk", "q4_0", "-ctv", "q4_0", "-b", "128", "-ub", "64",
    ]
    for flag in ("--reasoning", "--reasoning-budget", "--reasoning-effort"):
        if flag in args:
            i = args.index(flag)
            del args[i:i+2]
    on = effort != "off"
    args.extend(["--reasoning", "on" if on else "off", "--reasoning-budget", "-1",
                 "--no-context-shift", "--reasoning-format", "deepseek"])
    if on:
        args.extend(["--reasoning-effort", effort])
    opts = dict(model="qwen27b", temperature=0, seed=42, max_tokens=max_tokens, stream=False,
                chat_template_kwargs={"enable_thinking": on}, reasoning_effort=effort if on else "none")
    return base, opts


class Counter:
    """Local BPE only. No transformers model, network, CUDA, or llama runtime."""
    def __init__(self):
        from tokenizers import Tokenizer
        root = Path.home()/".cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots"
        path = next(iter(sorted(root.glob("*/tokenizer.json"))), None)
        if path is None:
            raise FileNotFoundError("Offline Qwen tokenizer.json required")
        self.path = str(path)
        self.version = sha(path.read_bytes())
        self.tok = Tokenizer.from_file(str(path))
        self.tok.no_truncation()
        self.tok.no_padding()

    @lru_cache(30000)
    def __call__(self, text):
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    @lru_cache(1024)
    def prompt(self, wire):
        messages = json.loads(wire)
        return self("".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n"
                            for m in messages)+"<|im_start|>assistant\n")


@contextmanager
def session(args, run, folder, counter):
    base, options = profile(run.effort, args.max_tokens)
    if args.dry_run:
        yield Client(None, options, counter, args.ctx_size)
        return
    if not args.execute:
        raise PermissionError("Explicit --execute required")
    gguf = local.resolve_gguf("qwen27b", base)
    import hashlib
    with gguf.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != base["files"][0]["sha256"]:
            raise ValueError("Unexpected Qwen GGUF")
    server = local.ServerSession("qwen27b", base, local.find_free_port(args.port),
                                 folder/"server.log", ctx_size=args.ctx_size)
    try:
        with server:
            import re
            log = (folder/"server.log").read_text(encoding="utf-8", errors="replace")
            loaded = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
            if not loaded or int(loaded[1]) == 0 or loaded[1] != loaded[2]:
                raise RuntimeError("Full GPU layer placement not confirmed. See server.log")
            print(loaded[0], flush=True)
            props = local._http_json(server.base_url+"/props")
            actual = props["default_generation_settings"]["n_ctx"]
            if actual != args.ctx_size:
                raise ValueError(f"Server resized context to {actual}")
            build = re.search(r"common_params_print_info: (build [^\r\n]+)", log)
            with (folder/"runtime.json").open("x", encoding="utf-8") as fp:
                json.dump(dict(command=server.proc.args, build=build[1] if build else props.get("build_info"),
                               actual_ctx=actual,offload=loaded[0], options=options),fp,indent=2)
            yield Client(server.base_url, options, counter, actual)
    finally:
        if server.proc is not None and server.proc.poll() is None:
            server.__exit__(None, None, None)


class Client:
    def __init__(self, url, opts, counter, ctx):
        self.url, self.opts, self.count, self.ctx = url, opts, counter, ctx

    def measure(self, messages):
        if not self.url:
            return self.count.prompt(compact(messages))
        prompt = local._http_json(self.url+"/apply-template", payload={
            "messages": messages, "chat_template_kwargs": self.opts["chat_template_kwargs"],
            "reasoning_effort": self.opts["reasoning_effort"], "add_generation_prompt": True})["prompt"]
        return self.tokens(prompt)

    def tokens(self, text):
        return len(local._http_json(self.url+"/tokenize", payload={
            "content": text, "add_special": False, "parse_special": True})["tokens"])

    def call(self, request, *, empty=False, budget=None):
        messages, shape, mode = request
        payload = dict(self.opts, messages=messages)
        if mode == "json":
            payload["response_format"] = {"type": "json_object", "schema": shape}
        n = self.measure(messages)
        row = dict(required_input_tokens=n, prompt_tokens=n, request_sha256=sha(compact(payload)), schema_sha256=sha(compact(shape)),
                   wire=mode, parsed=None, status="dry_run", truncated=False, completion_tokens=None,
                   reasoning_tokens=None, elapsed_sec=None, sent=False)
        if empty or n+self.opts["max_tokens"] > self.ctx or (budget and n > budget):
            row["status"] = "missing_input" if empty else "overflow"
            row["limit"] = "input_budget" if budget and n > budget else "server_context"
            return row
        if not self.url:
            return row
        start = time.monotonic()
        row.update(sent=True, status="failed")
        try:
            resp = local._http_json(self.url+"/v1/chat/completions", payload=payload, timeout=1800)
            choice = resp["choices"][0]
            msg, usage = choice["message"], resp["usage"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            r = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if r is None and reasoning:
                r = self.tokens(reasoning)
            if self.opts["reasoning_effort"] == "none" and r is None:
                r = 0
            finish = choice["finish_reason"]
            row.update(raw=content, finish_reason=finish, sent_input_tokens=usage["prompt_tokens"], prompt_tokens=usage["prompt_tokens"],
                       completion_tokens=usage["completion_tokens"], reasoning_tokens=r,
                       truncated=bool(finish == "length" or resp.get("truncated") or choice.get("truncated")))
            if row["truncated"]:
                row["status"] = "truncated"
            elif finish == "stop":
                parsed = json.loads(content) if mode == "json" else parse_yaml(content, shape)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected an object")
                compact(parsed)
                row.update(parsed=parsed, status="ok")
        except (OSError, ValueError, TypeError, KeyError, IndexError, yaml.YAMLError) as exc:
            row["error"] = str(exc)
        finally:
            row["elapsed_sec"] = round(time.monotonic()-start, 4)
        return row
