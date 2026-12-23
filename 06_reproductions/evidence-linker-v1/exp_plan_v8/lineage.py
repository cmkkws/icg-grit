"""Validate immutable result directories, including the original full v8 run."""
import json
import re
import warnings
from dataclasses import asdict
from sources import OUT, sha, compact, cfg


def control_checkpoint(args, run, versions, dev, inp, counter, ancestry):
    return _checkpoint(args.resume_control, args, run, versions, dev, inp, counter, ancestry)


def r0_checkpoint(key, args, run, versions, dev, inp, counter, ancestry):
    if run != cfg.Run(3, "R0", cfg.F_STAR, "R0", 4096) or args.part != "search":
        raise ValueError("Expected initial R0 search")
    inp.prepare(run)
    return _checkpoint(key, args, run, versions, dev, inp, counter, ancestry)


def _checkpoint(key, args, run, versions, dev, inp, counter, ancestry):
    import inference as net
    if not re.fullmatch(r"live_\d{8}T\d{6}_[a-f0-9]{10}", key):
        raise ValueError("Expected live checkpoint run ID")
    search = run.stage == 3
    if not search and run != cfg.control_run():
        raise ValueError("Unexpected checkpoint condition")
    folder = OUT / key / f"{run.stage}_{run.name}"
    if search and (folder.parent/"3_R1").exists():
        raise ValueError("R0-only recovery would discard subsequent work")
    meta = json.loads((folder/"config.json").read_text(encoding="utf-8"))
    server, opts = net.profile(run.effort, args.max_tokens)
    if (meta["dry_run"] or meta["condition"] != asdict(run) or meta["model"] != cfg.MODEL
            or meta["full_run"] != args.full_run or meta["data"] != versions
            or meta["lineage"][0]["sha256"] != ancestry["lineage"][0]["sha256"]
            or meta["ctx_size"] != args.ctx_size or meta["allow_sd_derivation"] is not False
            or meta["server"] != server or meta["request_options"] != opts):
        raise ValueError("Incompatible checkpoint")
    offline = net.Client(None, opts, counter, args.ctx_size)
    raw = (folder/"checkpoint.jsonl").read_bytes()
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        q = row["question_id"]
        case = dev[row["benchmark"]][q]
        evidence = inp.get(run, q, row["packing_reserve"] if search else 0)
        if search:
            evidence.pieces = [p for p in evidence.pieces if p.key in row["chunk_ids"]]
            if (evidence.ids != row["chunk_ids"] or row["input_budget"] != run.budget
                    or row["ranking_sha256"] != sha(compact(inp.order[q]))
                    or row["thinking"] != run.effort or row["status"] != "ok"):
                raise ValueError(f"Invalid ranking or saved response: {q}")
        request = net.build(run, case, evidence.text)
        expected = offline.call(request)
        call, = row["calls"]
        if (q in rows or row["dry_run"] or row["model"] != cfg.MODEL
                or row["source_xml_sha256"] != inp.papers[case["pmcid"]].xml_sha256
                or row["context_sha256"] != sha(evidence.text)
                or call["messages_sha256"] != sha(compact(request[0]))
                or call["request_sha256"] != expected["request_sha256"]
                or call["schema_sha256"] != expected["schema_sha256"]
                or call["status"] != row["status"]):
            raise ValueError(f"Incompatible saved request: {q}")
        rows[q] = row
    if not rows or len(rows) >= sum(map(len,dev.values())):
        raise ValueError("Expected a partial checkpoint")
    return rows, dict(source=key, checkpoint_sha256=sha(raw), verified=len(rows),
                      reused=0 if args.dry_run else len(rows))


def read_parent(run_id, versions, dev, *, dry, expected, limits=None, allow_live=False):
    if not re.fullmatch(r"(live|dry)_\d{8}T\d{6}_[a-f0-9]{10}", run_id or ""):
        raise ValueError("Provide the previous run directory ID")
    root = OUT / run_id
    config = root / "config.json"
    meta = json.loads(config.read_text(encoding="utf-8"))
    if (meta["model"] != cfg.MODEL or meta["data"] != versions
            or meta["allow_sd_derivation"] is not False
            or meta["dry_run"] != run_id.startswith("dry_")
            or (meta["dry_run"] != dry and not (dry and allow_live))):
        raise ValueError("Incompatible dataset, model, split or execution mode")
    if limits and (meta["ctx_size"], meta["max_tokens"]) != limits:
        raise ValueError("Use the same context and output limits as the original full run")
    planned = {f"{r['stage']}_{r['name']}": r for r in meta["plan"]}
    if set(planned) != set(expected) or len(meta["plan"]) != len(expected):
        raise ValueError("Missing or unexpected prior conditions")
    ids = {q:b for b, cases in dev.items() for q in cases}
    files = {"config.json":sha(config.read_bytes())}
    groups = {}
    for key, spec in expected.items():
        if planned[key] != asdict(spec):
            raise ValueError(f"Previous settings do not match {key}")
        file = root / key / "predictions.jsonl"
        raw = file.read_bytes()
        files[key] = sha(raw)
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        if len(rows) != len(ids) or {r["question_id"]: r["benchmark"] for r in rows} != ids:
            raise ValueError(f"Incomplete or duplicated cohort in {key}")
        for r in rows:
            if (r["model"] != cfg.MODEL or r["thinking"] != spec.effort or
                    r["dry_run"] != meta["dry_run"] or not r["context_sha256"] or
                    not r.get("status") or (not meta["dry_run"] and
                    ("official_em" if r["benchmark"]=="yun" else "strict_em") not in r)):
                raise ValueError(f"Invalid prediction in {key}")
        groups[key] = {b:{r["question_id"]:r for r in rows if r["benchmark"] == b} for b in dev}
    return meta, groups, {"id":run_id,"sha256":sha(compact(files)), "files":files}


def validate(args, runs, versions, dev):
    first = runs[0]
    limits = (args.ctx_size,args.max_tokens)
    control = first.name == "No-Table"
    matched = first.stage == 2 and first.ranker
    if first.stage == 2 and not (control or matched):
        if args.full_run or args.parent_run:
            raise ValueError("Unexpected parent for full run")
        return {}, {}
    if first.stage != 2 and args.dry_run and not args.parent_run:
        return {}, {}
    chain = []
    notices = []
    def verify(key, specs, original=False):
        expected = {f"{r.stage}_{r.name}":r for r in specs}
        meta, groups, ref = read_parent(key, versions, dev, dry=args.dry_run,
                expected=expected, limits=limits if original else None, allow_live=control)
        if chain and chain[-1]["parent"] != ref["sha256"]:
            raise ValueError("Prior run content changed")
        parents = meta.get("lineage", [])
        chain.append({**ref,"parent":parents[0]["sha256"] if parents else None})
        return meta, groups, parents[0]["id"] if parents else None

    parent = args.parent_run
    previous = {}
    if first.stage == 5:
        meta, previous, parent = verify(parent, [cfg.Run(4,t,first.fmt,first.ranker,first.budget,t)
                                                 for t in cfg.EFFORTS])
    if first.stage >= 4:
        _, _, parent = verify(parent,[cfg.Run(3,f"budget_{b}",first.fmt,first.ranker,b) for b in cfg.BUDGETS])
    if first.stage >= 4 or (first.stage == 3 and args.part == "budget"):
        _, _, parent = verify(parent,[cfg.Run(3,r,first.fmt,r,4096) for r in cfg.RANKERS])
    if first.stage != 2 and cfg.EXP2_INPUT_MODE == "r0_matched":
        meta, _, parent = verify(parent,[cfg.Run(2,f,f,"R0",4096) for f in cfg.FORMATS])
        if meta["exp2_input_mode"] != "r0_matched":
            raise ValueError("Expected matched comparison")
    meta, full, _ = verify(args.full_run if first.stage == 2 else parent,
                            [cfg.Run(2,f,f) for f in cfg.FORMATS], first.stage == 2)
    if meta["exp2_input_mode"] != "full":
        raise ValueError("Expected full experiment 2")
    overflow = sum(r["status"] == "overflow" for b in full["2_L4"].values() for r in b.values())
    if matched and overflow < 12:
        raise ValueError("r0_matched requires >=12/120 L4 overflows")
    if first.stage >= 3 and cfg.EXP2_INPUT_MODE == "full" and overflow >= 12:
        notices.append(f"L4 overflow {overflow}/120. Option A: full + common subset, no matched run.")
        warnings.warn(notices[0], RuntimeWarning)
    return dict(lineage=chain, warnings=notices, full_l4_overflow=overflow), full if control else previous
