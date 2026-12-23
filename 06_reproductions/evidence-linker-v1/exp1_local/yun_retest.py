"""Paper-disjoint, previously exposed Yun re-evaluation; no ICG loader."""
import argparse
import json
import os
from pathlib import Path
from dataclasses import asdict
from contextlib import nullcontext
import uuid
from compare import s, yun, sha, require, check, compact, PROFILES, PLANS, run, retrieval, net, metrics, session

SEED="Yun-66-20261221:"
ROOT=s.ROOT/"05_outputs"/"yun_retest66_local"
MODELS=["qwen27b","qwen8b","minicpm5"]


def roster():
    all_cases=yun.load_cases()
    dev66={q for q,c in all_cases.items() if c["in_yun66_dev"]}
    roster_path=s.E/"results/yun-rag-auto132-run/cohort.json"
    dev132={x["id"] for x in json.loads(roster_path.read_bytes())["members"]}
    blocked={all_cases[q]["pmcid"] for q in dev66|dev132}
    pool=sorted((q for q,c in all_cases.items() if c["pmcid"] not in blocked),key=lambda q:sha(SEED+q))
    require((len(all_cases),len(dev66),len(dev132),len(blocked),len(pool))==(656,66,132,51,267),"Pool drift")
    selected={}
    seen=set()
    for repeat in (False,True):
        for q in pool:
            c=all_cases[q]
            if q in selected or (not repeat and c["pmcid"] in seen):
                continue
            if sum(k[0]==q[0] for k in selected)<dict(B=17,C=49)[q[0]]:
                selected[q]=c
                seen.add(c["pmcid"])
    require(len(selected)==66 and len(seen)==59 and not seen&blocked and
            not set(selected)&(dev66|dev132),"Overlap or quota failure")
    with yun.YUN_JSONL.open(encoding="utf-8-sig") as fp:
        for item in map(json.loads,fp):
            q=f"{yun.TASKS.get(item['task'])}_{item['id']}"
            if q not in selected:
                continue
            case=selected[q]
            md=s.markdown(case["pmcid"])
            messages=item["requests"][0]["payload"]["messages"]
            require(not item["is_chunked"] and messages[1]["content"].startswith("Article: "+md),q)
            case["original"]=(messages[0],messages[1]["content"][len("Article: ")+len(md):])
    roster=dict(previously_exposed=True,prior_pool="Yun 656 / historical267",
                sampling="SHA256(seed+ID), one per paper first, then fill Dev66 task quotas",
                seed=SEED,eligible=len(pool),excluded_papers=sorted(blocked),
                excluded_question_ids=sorted(dev66|dev132),tasks=dict(B=17,C=49),
                sources={p.name:sha(p.read_bytes()) for p in [yun.YUN_JSONL,yun.DEV_CASES,roster_path]},
                members=[dict(id=q,pmcid=c["pmcid"],task=c["task"]) for q,c in selected.items()])
    return selected,roster


def paper(c):
    try:
        return s.load_paper("yun",c)
    except ValueError as exc:
        if str(exc)!="Markdown vs XML table count mismatch":
            raise
        # Only L0 uses blocks. Preserve verbatim Markdown, including unlabeled tables.
        pm=c["pmcid"].removeprefix("PMC")
        raw=(yun.YUN_XML_DIR/f"PMC{pm}.xml").read_bytes()
        doc,roles=s.icg.parse_yun_xml_preserving_tables(raw.decode("utf8"),pm,
              separate_table_footnotes=True,preserve_figures=True)
        for reg in doc["regions"]:
            reg["blocks"]=s.icg._split_multi_grid_wraps(reg["blocks"])
        return s.Paper(doc,roles,[{"kind":"p","text":s.markdown(pm)}],sha(raw))


def freeze(file,value):
    if file.exists():
        require(json.loads(file.read_bytes())==json.loads(compact(value)),"Drift: "+str(file))
    else:
        run.save(file,value)


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    for flag in ["execute","resume","dry-run"]:
        mode.add_argument("--"+flag,action="store_true")
    args=parser.parse_args()
    dry=args.dry_run
    cases,manifest=roster()
    ROOT.mkdir(parents=True,exist_ok=True)
    freeze(ROOT/"roster.json",manifest)
    root=ROOT/("dry_"+uuid.uuid4().hex[:8] if dry else "live")
    root.mkdir(exist_ok=args.resume)
    import msvcrt
    lock=(root/"active.lock").open("a+b")
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    require(not (root/"summary.json").exists(),"Already completed")
    if args.resume:
        require((root/"config.json").exists(),"No frozen run")
    count=net.Counter()
    papers={pm:paper(c) for pm,c in {c["pmcid"]:c for c in cases.values()}.items()}
    inputs=retrieval.Inputs(cases,papers,dry,count)
    for q,c in cases.items():
        require(inputs.get(PLANS["A"],q,0).text==s.markdown(c["pmcid"]),"Full text drift "+q)
    meta=dict(manifest=sha((ROOT/"roster.json").read_bytes()),plans={k:asdict(v) for k,v in PLANS.items()},
              models=MODELS,profiles=PROFILES,tokenizer=count.version,modules=run.module_hashes(),
              scripts={p.name:sha(p.read_bytes()) for p in [Path(__file__),Path(__file__).with_name("compare.py")]},
              xml={k:v.xml_sha256 for k,v in papers.items()},versions=retrieval.model_versions("R3",dry),
              dry_run=dry,verbatim_L0_unsegmented=["5976949"],automatic_retry=False)
    freeze(root/"config.json",meta)
    if not dry:
        require(net.local.SERVER_EXE==Path(PROFILES["server"]),"Server mismatch")
        for f,d in PROFILES["server_sha256"].items():
            check(net.local.SERVER_EXE.with_name(f),d)
        for key in MODELS:
            spec=PROFILES["models"][key]
            check(spec["path"],spec["sha256"])
    inputs.prepare(PLANS["B"])
    freeze(root/"ranking.json",{q:sha(compact(inputs.order[q])) for q in cases})
    report={}
    for key in MODELS:
        model=root/key
        model.mkdir(exist_ok=True)
        spec=PROFILES["models"][key]
        scratch=model/uuid.uuid4().hex[:8]
        scratch.mkdir()
        report[key]={}
        complete=all((model/k/(q+".row")).exists() for k in PLANS for q in cases)
        with (nullcontext() if complete else session(key,scratch,count,dry)) as client:
            for label,plan in PLANS.items():
                folder=model/label
                folder.mkdir(exist_ok=True)
                inputs.prepare(plan)
                rows={}
                for i,(q,c) in enumerate(cases.items(),1):
                    f=folder/(q+".row")
                    if f.exists():
                        row=json.loads(f.read_bytes())
                        require(row["question_id"]==q and row["source_xml_sha256"]==papers[c["pmcid"]].xml_sha256,q)
                    else:
                        row,ev=run.question(plan,q,c,inputs,client,None)
                        row.update(benchmark="yun",model=Path(spec["path"]).stem,thinking=spec["reasoning"])
                        if c["pmcid"]=="5976949" and label=="A":
                            row["unsegmented_table_token_count"]=True
                        tmp=f.with_suffix(".partial")
                        with tmp.open("xb") as fp:
                            fp.write(compact(row).encode())
                            fp.flush()
                            os.fsync(fp.fileno())
                        tmp.rename(f)
                        print(key,label,i,row["status"],flush=True)
                        require(not any("HTTP Error" in str(x.get("error")) or "urlopen error" in str(x.get("error")) for x in row["calls"]),"Transport error")
                    rows[q]=row
                if not dry:
                    metrics.score_yun(cases,rows,scratch/label)
                totals=metrics.summary(rows,"yun",dry)
                if label=="A":
                    baseline=rows
                elif not dry:
                    totals["paired"]=metrics.pair(rows,baseline,"yun")
                dest=folder/"predictions.jsonl"
                if not dest.exists():
                    run.lines(dest,rows.values())
                require(list(map(json.loads,dest.read_bytes().splitlines()))==json.loads(compact(list(rows.values()))),"Output mismatch")
                freeze(folder/"summary.json",totals)
                report[key][label]=totals
    run.save(root/"summary.json",dict(completed=True,dry_run=dry,results=report))
    print("Complete",root,flush=True)


if __name__=="__main__":
    main()
