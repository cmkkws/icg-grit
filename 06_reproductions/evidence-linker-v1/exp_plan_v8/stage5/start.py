"""Stage 5 only. Example: python -B stage5/start.py --dry-run"""
import argparse
import csv
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import traceback
import uuid

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
import exp_config as cfg
from sources import OUT, compact, icg, yun, load_dev, load_paper, sha
import handoff
from handoff import require
import inference as net
import lineage
import metrics
from retrieval import Inputs, model_versions
from views import A, B, PRE, C, D, E, STAGES, DESCRIPTIONS, snapshots, events, incremental


def stamp():
    return datetime.now(timezone.utc).isoformat()


def append(path, data):
    with path.open("a", encoding="utf-8") as fp:
        fp.write(compact(data)+"\n")


def status(queue, state, **info):
    record = dict(time=stamp(), state=state, **info)
    if queue:
        append(queue/"history.jsonl", record)
        tmp = queue/"next.json"
        tmp.write_text(compact(record),encoding="utf-8")
        tmp.replace(queue/"status.json")
    print(compact(record), flush=True)


def versions_and_papers(dev, count):
    items = {c["pmcid"]:c for cases in dev.values() for c in cases.values()}
    papers = {pmc:load_paper("yun" if "task" in c else "icg", c) for pmc,c in items.items()}
    hashes = {p.name:sha(p.read_bytes()) for p in (icg.DEFAULT_DEV_JSON, yun.DEV_CASES, yun.YUN_JSONL)}
    hashes.update(xml=sha(compact(sorted(p.xml_sha256 for p in papers.values()))),tokenizer=count.version)
    return hashes, papers


def write_summary(root, meta, dev, store, per_question):
    dry = meta["dry_run"]
    by_stage = {}
    report = []
    changes = []
    for i, stage in enumerate(STAGES):
        folder = root/stage
        prev = STAGES[i-1] if i else A
        by_stage[stage] = {}
        for bench, cases in dev.items():
            rows = store[stage][bench]
            require(rows.keys() == cases.keys(), "Unpaired cohort")
            headline = None
            if not dry:
                if bench == "yun":
                    metrics.score_yun(cases,rows,folder)
                else:
                    headline = metrics.v7.aggregate_icg_v7(per_question[stage])["headline"]
            summary = metrics.summary(rows,bench,dry,headline)
            extra = incremental(stage, rows)
            summary["incremental"] = extra
            refs = dict.fromkeys((prev,A))
            summary["paired"] = {k:None if dry else metrics.pair(rows,store[k][bench],bench) for k in refs}
            by_stage[stage][bench] = summary
            score = summary["scores"]
            primary, secondary = (("official_em","direct_em") if bench=="yun"
                                  else ("strict_em","practical_em"))
            delta = summary["paired"][prev]
            common = (delta or {}).get("common_numeric_caer",{})
            report.append(dict(stage=stage, bench=bench, n=len(rows), prior=prev,
                primary=primary, correct=(score[primary] or {}).get("correct"),
                secondary=secondary, secondary_correct=(score[secondary] or {}).get("correct"),
                caer=score.get("caer"), common_n=common.get("n"),
                prior_common_caer=common.get("baseline",{}).get("rate"),
                current_common_caer=common.get("current",{}).get("rate"),
                gains=delta[primary]["gains"] if delta and i else None,
                losses=delta[primary]["losses"] if delta and i else None,
                corrections=extra["quote_repairs"], triggers=sum(extra["triggers"].values()),
                triggered_questions=extra["triggered_questions"],
                gains_vs_first=summary["paired"][A][primary]["gains"] if not dry else None,
                losses_vs_first=summary["paired"][A][primary]["losses"] if not dry else None,
                requested_questions=extra["requested_questions"], sent=extra["sent"],
                admitted=extra["admitted"], rejected=extra["rejected"],
                failed_or_skipped=extra["failed_or_skipped"], added_input=extra["input_tokens"],
                added_output=extra["output_tokens"], added_reasoning=extra["reasoning_tokens"],
                added_seconds=extra["elapsed_sec"],overflow=summary["overflow_calls"],
                failed_calls=summary["failed_calls"],truncated=summary["truncated_calls"]))
            for q,row in rows.items():
                old = store[prev][bench][q]
                changes.append(dict(stage=stage, benchmark=bench, question_id=q, prior=prev,
                    input_sha256=row["context_sha256"], changed=row["parsed"]!=old["parsed"],
                    primary_delta=None if dry else int(row[primary])-int(old[primary]),
                    secondary_delta=None if dry else int(row[secondary])-int(old[secondary]),
                    triggers=compact(row["audit"].get("triggers",[])) if stage==D else
                             '["hc11_reretrieve"]' if stage==E and row["incremental_requests"] else "[]",
                    decisions=compact(row["stage_decisions"]), added_requests=row["incremental_requests"]))
        run.lines(folder/"predictions.jsonl", (r for b in store[stage].values() for r in b.values()))
        run.save(folder/"summary.json",by_stage[stage])
    for filename, rows in (("stage_metrics.tsv",report),("changes.tsv",changes)):
        with (root/filename).open("x",encoding="utf-8-sig",newline="") as fp:
            writer = csv.DictWriter(fp,fieldnames=list(rows[0]),delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    actual = sum(r["sent"] for r in report)
    require(actual==sum(c["sent"] for b in store[E].values() for r in b.values() for c in r["calls"]),
            "Inconsistent incremental cost")
    if dry:
        import checks
        meta["checks"]["artifacts"] = checks.artifacts(store)
        require(actual == 0,"Unexpected live call")
    run.save(root/"summary.json",dict(meta,completed=stamp(),actual_requests=actual,
        conditions={k:by_stage[k] for k in (A,E)}, diagnostics={k:by_stage[k] for k in (B,PRE,C,D)}))


def experiment(dry, job=None, queue=None, *, select_low_ranker=False):
    dev = load_dev()
    require({b:len(v) for b,v in dev.items()} == {"yun":66,"icg":54}, "Dev only")
    count = net.Counter()
    versions, papers = versions_and_papers(dev,count)
    if dry:
        proof = {}
        cli = ["--dry-run","--ctx-size","32768","--max-tokens","4096"]
    else:
        require(job and queue,"Live execution requires a verified sequence")
        parent, proof = handoff.resolve(job,dev,versions)
        cli = ["--execute","--ctx-size",str(job["ctx"]),"--max-tokens",str(job["max_tokens"]),
               "--parent-run",parent]
    args, runs, choices = run.arguments(["--experiment","5",*cli])
    raw, spec = runs
    ancestry, previous = lineage.validate(args,runs,versions,dev)
    if not dry:
        require([r["id"] for r in ancestry["lineage"]] ==
                list(reversed(proof["runs"][:3]))+[job["parent"]], "Wrong stage chain")
        require(all(r["sha256"]==proof["source_hashes"][name] for r,name in
                    zip(ancestry["lineage"],("effort","budget","search"))), "Source changed")
    if select_low_ranker:
        require(not dry and spec.effort=="low" and cfg.R_STAR=="R3", "Expected R3 LOW baseline")
        eligible=[k for k in proof["exploratory_ranking"] if k.endswith("_low")]
        require(set(eligible)=={"R3_low","R4_low"}, "Missing LOW comparison")
        proof["policy"]="Best LOW cell by sequence.priority, fixed winning R3 budget"
        proof["low_ranking"]=eligible
        if eligible[0]=="R4_low":
            expected={f"4_cross_R4_{t}":cfg.Run(4,f"cross_R4_{t}",cfg.F_STAR,"R4",cfg.BUDGET_STAR,t)
                      for t in ("low","medium")}
            _,groups,ref=lineage.read_parent(proof["runs"][3],versions,dev,dry=False,expected=expected,
                                             limits=(job["ctx"],job["max_tokens"]))
            require(ref["sha256"]==proof["source_hashes"]["cross"], "Cross results changed")
            ancestry["selected_cross"]=ref
            previous={"4_low":groups["4_cross_R4_low"]}
            cfg.R_STAR="R4"
            args,runs,choices=run.arguments(["--experiment","5",*cli])
            raw,spec=runs
    prefix = "dry_" if dry else "live_"
    root = OUT/(prefix+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"_"+uuid.uuid4().hex[:10])
    root.mkdir(parents=True)
    status(queue,"preparing",output=root.name,settings=choices)
    import rules
    server, opts = net.profile(spec.effort,args.max_tokens)
    meta = dict(**ancestry, revision=3, started=stamp(), handoff=proof, job=job, model=cfg.MODEL,
                data=versions, modules=run.module_hashes(), stage5_modules=handoff.code_hashes(),
                ctx_size=args.ctx_size, max_tokens=args.max_tokens, dry_run=dry, server=server,
                request_options=opts, allow_sd_derivation=False, effective=choices, selected=cfg.settings(),
                exp2_input_mode=cfg.EXP2_INPUT_MODE, benchmarks={"yun":"Dev-66","icg":"Dev-54"},
                plan=[asdict(s) for s in runs], views=DESCRIPTIONS, tokenizer_path=count.path,
                retrieval_versions=model_versions(spec.ranker,dry), bm25_stub=dry and spec.ranker!="R0",
                yun_bundle_options=asdict(rules.GUARDS), icg_bundle="ICG v2 guards and conditional v3",
                accounting="Grouped first and secondary calls. Added costs in incremental. Stage rows are paired views.")
    run.save(root/"config.json",meta)
    store = {}
    per_question = {}
    for stage in STAGES:
        (root/stage).mkdir()
        run.save(root/stage/"config.json",dict(meta,view=stage,
            condition=asdict(raw if stage==A else spec),diagnostic=stage not in (A,E),
            view_actions=dict(zip(("yun","icg"),DESCRIPTIONS[stage]))))
        store[stage]={b:{} for b in dev}
        per_question[stage]=[]
    if dry:
        import checks
        metrics.scorer_smoke(dev,root/"scorer_check")
        meta["checks"]=checks.offline(dev,count)
    inp=Inputs({**dev["yun"],**dev["icg"]},papers,dry,count)
    inp.prepare(spec)
    prior=None if dry else previous["4_"+spec.effort]
    completed=0
    with net.session(args,spec,root,count) as client:
        status(queue,"running",output=root.name,completed=0)
        for bench,cases in dev.items():
            for q,case in cases.items():
                trace, ev = run.question(spec,q,case,inp,client,None)
                trace["benchmark"]=bench
                trace.update(metrics.context_change(trace,prior[bench][q] if prior else None))
                if not dry:
                    append(root/"checkpoint.jsonl",trace)
                    for call in trace["calls"]:
                        if "HTTP Error" in call.get("error",""):
                            raise RuntimeError(call["error"])
                rows=snapshots(spec,case,ev,trace)
                for stage,row in rows.items():
                    row["stage_decisions"]=events(stage,row)
                    if bench=="icg" and not dry:
                        per_question[stage].append(metrics.score_icg(case,row,ev,spec.fmt))
                    store[stage][bench][q]=row
                completed+=1
                if len(store[A][bench])==5 and not dry and all(
                        r["calls"][0]["sent"] and r["status"]!="ok" for r in store[A][bench].values()):
                    raise RuntimeError("First five responses failed")
                if completed==1 or completed%10==0:
                    status(queue,"running",output=root.name,completed=completed)
    write_summary(root,meta,dev,store,per_question)
    status(queue,"complete",output=root.name,completed=completed)
    return root


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--execute",action="store_true")
    mode.add_argument("--check",action="store_true",help="Check current parent and hashes without waiting")
    parser.add_argument("--sequence")
    parser.add_argument("--search-run")
    args=parser.parse_args()
    if args.dry_run:
        return experiment(True)
    job=handoff.preflight(args.sequence,args.search_run)
    if args.check:
        print(compact(job))
        return
    queue=OUT/("follow5_"+args.sequence)
    queue.mkdir(exist_ok=False)
    with (queue/"process.log").open("x",encoding="utf-8",buffering=1) as log:
        sys.stdout=sys.stderr=log
        try:
            run.save(queue/"job.json",dict(job,worker=os.getpid(),created=stamp()))
            status(queue,"waiting",sequence=args.sequence,watch_pid=job["pid"],worker=os.getpid())
            handoff.wait_for_exit(job)
            status(queue,"verifying",sequence=args.sequence)
            with handoff.claim_gpu():
                experiment(False,job,queue)
        except BaseException as exc:
            traceback.print_exc()
            status(queue,"failed",error=str(exc),kind=type(exc).__name__)
            raise SystemExit(1)


if __name__=="__main__":
    main()
