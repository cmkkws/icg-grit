"""Qwen-only plan 08. Default transport is disabled, explicit mode required."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import exp_config as cfg
from sources import sha, compact, OUT


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", choices=("2","3","4","5","all"), required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    p.add_argument("--part", choices=["search","budget"], default="search")
    p.add_argument("--thinking", choices=cfg.EFFORTS, type=str.lower)
    p.add_argument("--ctx-size", type=int, default=16384)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--port", type=int, default=18301)
    p.add_argument("--parent-run", help="Previous stage run ID for live experiments 3-5")
    p.add_argument("--confirm-matched", action="store_true", help="Explicit live opt-in for the optional six-format rerun")
    p.add_argument("--no-table", action="store_true", help="Run the separate full L0 text-only control")
    p.add_argument("--resume-control", help="Verify a partial live No-Table checkpoint and reuse it in a new run")
    p.add_argument("--full-run", help="Previous full experiment 2 run ID, required in matched mode")
    a = p.parse_args(argv)
    if a.resume_control and not a.no_table:
        p.error("--resume-control is only available with --no-table")
    try:
        runs, choices = cfg.plan(a.experiment, a.dry_run, a.part, a.thinking)
    except ValueError as exc:
        p.error(str(exc))
    if a.execute and runs[0].stage == 2 and runs[0].ranker and not a.confirm_matched:
        p.error("Option A: matched rerun skipped. Only use --confirm-matched for a separately approved comparison.")
    if a.no_table:
        if a.experiment != "2" or cfg.EXP2_INPUT_MODE != "full" or not a.full_run:
            p.error("--no-table requires --experiment 2 --full-run ID and full mode")
        runs = [cfg.control_run()]
    if a.max_tokens <= 0 or a.ctx_size <= a.max_tokens or not 0 < a.port < 65536:
        p.error("Positive max-tokens, larger context, and valid port required")
    if any(r.stage != 2 and r.budget + a.max_tokens > a.ctx_size for r in runs):
        p.error("ctx-size must accommodate the input budget plus max-tokens")
    return a, runs, choices


def save(path, obj):
    with path.open("x", encoding="utf-8") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=2, allow_nan=False)


def lines(path, rows):
    with path.open("x", encoding="utf-8") as fp:
        for row in rows:
            fp.write(compact(row)+"\n")


def module_hashes():
    from sources import E, REPRO, HERE
    files = list(HERE.glob("*.py"))
    for root, names in (
        (E, "canonical_normalizer stage12_pipeline grounded_extractor quote_repair icg_v7_adapter "
            "icg_v7_schema icg_v7_scorer icg_v7_refinement eval_yun66_linked eval_yun656_subtable_3way "
            "audit_serialization_reference sd_arithmetic yun_link_helpers refinement_evidence grounded_guards"),
        (REPRO/"model-comparison-v1", "retrieval_runner run_pipeline"),
        (REPRO/"attribution-eval-v1", "rag_pipeline eval_retrieval eval_dense_rerank"),
        (REPRO/"attribution-eval-v1"/"yun-reproduction", "eval_yun66"),
        (REPRO/"yun-2024"/"upstream"/"evaluation", "evaluate_output")):
        files.extend(root/(name+".py") for name in names.split())
    return {p.relative_to(REPRO).as_posix(): sha(p.read_bytes()) for p in sorted(files)}


def question(run, q, case, inp, client, previous):
    import inference as net
    import rules
    overhead = client.count.prompt(compact(net.build(run, case, "")[0])) + 16
    ev = inp.get(run, q, overhead)
    request = net.build(run, case, ev.text)
    if run.stage != 2:
        # Stage-12 packs with its own tokenizer. Repack row clusters for the actual template.
        reserve = overhead
        for _ in range(3):
            excess = client.measure(request[0]) - run.budget
            if excess <= 0:
                break
            reserve += min(excess+8, max(1,(run.budget-reserve)//2))
            smaller = inp.get(run,q,reserve)
            if not smaller.pieces:
                break
            ev = smaller
            request = net.build(run,case,ev.text)
        while ev.pieces and client.measure(request[0]) > run.budget:
            removable = [p for p in ev.pieces if p.key not in ev.protected]
            last = max(removable or ev.pieces, key=lambda x: inp.order[q].index(x.key))
            ev.cells.pop(last.key,None)
            ev.pieces.remove(last)
            request = net.build(run, case, ev.text)
    calls = []
    context_hash = sha(ev.text)
    def ask(req, source, reason):
        if reason == "first" and previous is not None:
            if previous["context_sha256"] != context_hash:
                raise RuntimeError("Paired evidence drift")
            call = dict(previous["calls"][0], reused=True)
            if call["messages_sha256"] != sha(compact(req[0])):
                raise RuntimeError("First-pass prompt drift")
        else:
            call = client.call(req, empty=not source.text.strip(),
                               budget=run.budget if run.stage != 2 else None)
            call.update(reason=reason, context_sha256=sha(source.text), messages_sha256=sha(compact(req[0])),
                        selected_chunk_ids=source.ids if run.ranker else None,selected_cells=source.cells)
            if "task" not in case and call["parsed"]:
                try:
                    pred = net.normalize_refs(call["parsed"], source, run.fmt)
                    valid, errors = net.schema.validate_icg_v2_prediction(
                        pred, case, input_format=net.input_format(run.fmt))
                    if not valid:
                        raise ValueError(str(errors))
                    call["parsed"] = pred
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    call.update(status="invalid_structure", parsed=None, error=str(exc))
            elif reason == "first" and run.stage == 5 and call["parsed"] is not None:
                if not net.grounded.valid_grounded_json(call["parsed"], req[1]):
                    call.update(status="invalid_structure", parsed=None)
        calls.append(call)
        return call["parsed"]

    pred = ask(request, ev, "first")
    first = calls[0]
    audit = {}
    if run.stage == 5 and pred is not None:
        if "task" in case:
            if run.bundle:
                pred, audit = rules.yun_bundle(case, pred, ev, ask, lambda: inp.get(run, q, overhead, ev.ids))
            else:
                pred = rules.raw_fields(case["task"], pred)
        elif run.bundle:
            pred, audit = rules.icg_bundle(run, case, pred, ev, ask)
    def total(key):
        values = [c[key] for c in calls if c["sent"]]
        return sum(values) if values and None not in values else None

    row = dict(question_id=q, pmcid=case["pmcid"], context_sha256=context_hash,
               dry_run=client.url is None, model=cfg.MODEL, thinking=run.effort,
               source_xml_sha256=inp.papers[case["pmcid"]].xml_sha256, chunk_ids=ev.ids if run.ranker else None,
               status=first["status"], parsed=pred, calls=calls, audit=audit,
               table_tokens=[client.count(v.text) for v in ev.pieces if v.kind == "table"],
               l4_table_tokens=sum(client.count(t) for t in inp.reference_tables(run, q, ev)),
               input_tokens=first["prompt_tokens"], total_input_tokens=sum(c["prompt_tokens"] for c in calls),
               output_tokens=total("completion_tokens"), reasoning_tokens=total("reasoning_tokens"),
               elapsed_sec=total("elapsed_sec"), reused_first_pass=previous is not None)
    import metrics
    row.update(prompt_sha256=first["messages_sha256"],selected_chunk_ids=row["chunk_ids"],
               selected_cells=ev.cells,prompt_reserve=overhead,input_budget=run.budget,
               packing_reserve=reserve if run.stage != 2 else overhead,
               ranking_sha256=sha(compact(inp.order[q])) if run.ranker else None)
    row["cost"] = None if client.url is None else metrics.cost(calls)
    row["total_input_tokens"] = row["cost"]["standalone_input_tokens"] if row["cost"] else row["total_input_tokens"]
    if first["wire"] == "yaml" and pred is not None:
        row["yaml_output"] = net.yaml_body(first["raw"])
    return row, ev


def run_all(args, runs, choices, *, sequence=None):
    from sources import icg, yun, load_dev, load_paper
    from retrieval import Inputs, rr
    import inference as net
    import metrics
    dev = load_dev()
    all_cases = {**dev["yun"], **dev["icg"]}
    counter = net.Counter()
    versions = {p.name: sha(p.read_bytes()) for p in (icg.DEFAULT_DEV_JSON, yun.DEV_CASES, yun.YUN_JSONL)}
    papers = {pmc:load_paper("yun" if "task" in c else "icg", c)
              for pmc, c in {c["pmcid"]:c for c in all_cases.values()}.items()}
    versions["xml"] = sha(compact(sorted(p.xml_sha256 for p in papers.values())))
    versions["tokenizer"] = counter.version
    import lineage
    ancestry, parent_data = lineage.validate(args, runs, versions, dev)
    cached = {}
    if sequence is not None:
        runs, cached, parent_data = sequence.prepare(
            args, runs, versions, dev, ancestry, module_hashes())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    root = OUT / (("dry_" if args.dry_run else "live_")+stamp+"_"+uuid.uuid4().hex[:10])
    root.mkdir(parents=True, exist_ok=False)
    print(root, flush=True)
    inp = Inputs(all_cases, papers, args.dry_run, counter)
    restored = {}
    if args.resume_control:
        restored, ancestry["recovery"] = lineage.control_checkpoint(
            args, runs[0], versions, dev, inp, counter, ancestry)
    if (sequence is not None and sequence.resume_r0 and runs[0].stage == 3
            and args.part == "search"):
        proof = ancestry
        if args.dry_run:
            _, _, ref = lineage.read_parent(sequence.full, versions, dev, dry=False,
                    expected={"2_"+f:cfg.Run(2,f,f) for f in cfg.FORMATS})
            proof = {"lineage":[ref]}
        restored, ancestry["recovery"] = lineage.r0_checkpoint(
            sequence.resume_r0, args, runs[0], versions, dev, inp, counter, proof)
        print("R0 verified", ancestry["recovery"], flush=True)
    metadata = dict(**ancestry, revision=2, tokenizer_path=counter.path, model=cfg.MODEL, dry_run=args.dry_run, selected=cfg.settings(), effective=choices,
                    exp2_input_mode=cfg.EXP2_INPUT_MODE, full_run=args.full_run, allow_sd_derivation=False,
                    ctx_size=args.ctx_size, max_tokens=args.max_tokens, data=versions, modules=module_hashes(),
                    token_counter="offline Qwen3 BPE + estimated chat template" if args.dry_run else
                                  "llama.cpp prompt/usage, offline Qwen3 BPE for tables",
                    packing="stage12_pipeline.pack_context_v2, protected design, row pruning, whole-chunk budget check",
                    scope=("Full L0 prose and figure captions without table wraps, titles, cells or notes."
                           if args.no_table else "Stage-12 selected evidence" if runs[0].ranker else
                           "Yun released abstract+results. ICG direct abstract+results and all tables with notes."),
                    benchmarks={"yun": "Dev-66", "icg": "Dev-54"})
    save(root/"config.json", dict(metadata, plan=[asdict(r) for r in runs]))
    if args.dry_run:
        metrics.scorer_smoke(dev, root/"scorer_check")
        import checks
        metadata["checks"] = checks.offline(dev, counter)
    by_condition, store = {}, {}
    for run in runs:
        key = f"{run.stage}_{run.name}"
        folder = root/key
        folder.mkdir()
        server, opts = net.profile(run.effort, args.max_tokens)
        reuse = run.stage == 2 and run.name == "L0" and not run.ranker
        import rules
        from retrieval import model_versions
        condition = dict(metadata, retrieval_versions=model_versions(run.ranker,args.dry_run),
                         active_rules=asdict(rules.GUARDS) if run.bundle else {},
                         condition=asdict(run), request_options=opts, server=server,
                         retrieval=rr.RETRIEVAL_CONDITIONS.get(run.ranker),
                         rank_method=("stage12_bm25" if run.ranker and (run.ranker == "R0" or args.dry_run) else
                                      "dense_rrf_70_30" if run.ranker else None),
                         rule_bundle=("Yun hc-11 + quote_repair + conditional V3, ICG V2 guards + conditional V3"
                                      if run.bundle else None),
                         bm25_stub=bool(args.dry_run and run.ranker and run.ranker != "R0"),
                         l0_reusable_for_exp1=reuse and not args.dry_run, l0_full_protocol=reuse)
        if key in cached:
            origin, data, scores = cached[key]
            save(folder/"config.json", dict(condition, reused_from=origin))
            for bench, rows in data.items():
                for row in rows.values():
                    row["reused_from"] = origin
                    row["reused_first_pass"] = True
                    for call in row["calls"]:
                        call["reused"] = True
                    if not args.dry_run:
                        row["cost"] = metrics.cost(row["calls"])
                if not args.dry_run:
                    scores[bench]["cost"] = metrics.cost_summary(list(rows.values()))
            store[key], by_condition[key] = data, scores
            lines(folder/"predictions.jsonl", (row for b in data.values() for row in b.values()))
            print(key, "reused", origin, flush=True)
            continue
        save(folder/"config.json", condition)
        if args.no_table:
            for bench, cases in dev.items():
                for q, case in cases.items():
                    saved = parent_data["2_L0"][bench][q]
                    text = inp.get(cfg.Run(2,"L0","L0"),q,0).text
                    if (sha(text) != saved["context_sha256"] or
                        sha(compact(net.build(run,case,text)[0])) != saved["calls"][0]["messages_sha256"]):
                        raise ValueError(f"L0 evidence or prompt changed: {q}")
        inp.prepare(run)
        scores, data = {}, {}
        with net.session(args, run, folder, counter) as client:
            for bench, cases in dev.items():
                rows, per_question = {}, []
                for q, case in cases.items():
                    prev = store["5_first_pass"][bench][q] if run.bundle else None
                    if restored and run == runs[0] and not args.dry_run:
                        prev = restored.get(q)
                    row, ev = question(run, q, case, inp, client, prev)
                    row["benchmark"] = bench
                    if args.no_table:
                        original = parent_data["2_L0"][bench][q]
                        row["l0_context_sha256"] = original["context_sha256"]
                        row["context_unchanged"] = row["context_sha256"] == original["context_sha256"]
                        row["removed_tables"] = len(original["table_tokens"])
                    if run.stage == 5:
                        previous_key = "4_"+run.effort
                        reference = store.get(previous_key) or parent_data.get(previous_key)
                        row.update(metrics.context_change(row,reference[bench][q] if reference else None))
                    rows[q] = row
                    if not args.dry_run:
                        with (folder/"checkpoint.jsonl").open("a", encoding="utf-8") as fp:
                            fp.write(compact(row)+"\n")
                        if row["status"] == "failed" and "HTTP Error" in row["calls"][0].get("error", ""):
                            raise RuntimeError(row["calls"][0]["error"])
                        if len(rows) == 5 and not any(x["status"] == "ok" for x in rows.values()) and all(
                                x["calls"][0]["sent"] for x in rows.values()):
                            raise RuntimeError("First five requests failed. Inspect checkpoint.")
                    if bench == "icg" and not args.dry_run:
                        per_question.append(metrics.score_icg(case, row, ev, run.fmt))
                if bench == "yun" and not args.dry_run:
                    metrics.score_yun(cases, rows, folder)
                headline = metrics.v7.aggregate_icg_v7(per_question)["headline"] if per_question else None
                scores[bench] = metrics.summary(rows, bench, args.dry_run, headline)
                data[bench] = rows
        store[key], by_condition[key] = data, scores
        lines(folder/"predictions.jsonl", (row for b in data.values() for row in b.values()))
        if reuse:
            lines(folder/"l0_exp1.jsonl", (dict(row, model=cfg.MODEL, thinking="low",
                  reusable=not args.dry_run, dry_run=args.dry_run) for b in data.values() for row in b.values()))
            exported = [json.loads(line) for line in (folder/"l0_exp1.jsonl").read_text(encoding="utf-8").splitlines()]
            if len(exported) != 120 or any(
                    r["context_sha256"] != sha(inp.get(run, r["question_id"], 0).text) for r in exported):
                raise ValueError("L0 hash export failed")
        print(key, {k: v["status_counts"] for k, v in scores.items()}, flush=True)
    if args.no_table and not args.dry_run:
        store.update(parent_data)
    for key, scores in by_condition.items():
        baseline = ("2_L4" if key.startswith("2_") else "5_first_pass" if key.startswith("5_") else
                    "3_budget_4096" if key.startswith("3_budget") else "3_R0" if key.startswith("3_") else "4_low")
        for bench, report in scores.items():
            report["paired"] = {}
            refs = [baseline,"2_L0"] if baseline == "2_L4" else [baseline]
            if args.no_table:
                refs = ["2_L0"]
                report["unchanged_ids"] = [q for q,r in store[key][bench].items() if r["context_unchanged"]]
            if ancestry.get("exploratory_cross"):
                refs = ["4_"+key.split("_")[-1]]
            for ref in refs:
                report["paired"][ref] = (None if args.dry_run else
                                         metrics.pair(store[key][bench], (store.get(ref) or parent_data[ref])[bench], bench))
        save(root/key/"summary.json", scores)
    if args.dry_run:
        metadata["checks"]["artifacts"] = checks.artifacts(store)
    overflow = (sum(v["overflow"] for v in by_condition["2_L4"].values())
                if "2_L4" in by_condition and cfg.EXP2_INPUT_MODE == "full" else None)
    if args.no_table:
        overflow = ancestry["full_l4_overflow"]
    comparisons = metrics.full_comparison(store) if not args.dry_run and "2_L4" in store and cfg.EXP2_INPUT_MODE == "full" else None
    save(root/"summary.json", dict(metadata, conditions=by_condition, full_comparison=comparisons, l4_overflow=overflow,
                                   r0_matched_eligible=overflow >= 12 if overflow is not None else None))
    print("Complete", root.name, flush=True)
    return root


if __name__ == "__main__":
    args, runs, choices = arguments()
    run_all(args, runs, choices)
