"""Fixed 4 diagnostics + 8 new Dev cases. Five-role RRF union with leader protection."""
import csv
import argparse
import subprocess
import sys
import uuid
from pathlib import Path
import pilot as p
from search import fuse, ordered

prior = p.OUT / "pilot_live_746c1d98817e/1/predictions.jsonl"
spec = p.replace(p.SPEC, name="R7-B-expanded", ranker="R7-B-expanded")


class Protected(p.Inputs):
    def get(self, run, q, overhead, exclude=()):
        ev = super().get(run, q, overhead, exclude)
        ev.protected = tuple(dict.fromkeys([*ev.protected, *self.leaders[q].values()]))
        return ev


def inputs(dev, ids, base, folder, count):
    papers, scores, order, leaders = {}, {}, {}, {}
    for q in ids:
        paper = p.paper(dev[q])
        b = base[q]
        if (paper.xml_sha256 != b["source_xml_sha256"] or b["input_budget"] != spec.budget
                or b["thinking"] != spec.effort or b["model"] != p.src.cfg.MODEL or b["dry_run"]):
            raise ValueError("Baseline drift")
        ranks = p.read(folder/(q+".json"))["rankings"]
        heads = leaders[q] = {k:v[0]["id"] for k,v in ranks.items() if v}
        rrf = fuse([[x["id"] for x in v] for v in ranks.values()])
        priority = {k:v+int(k in heads.values()) for k,v in rrf.items()}
        order[q] = ordered(priority)
        design = {x["id"]:x["score"] for x in ranks["design"]}
        floor = min(design.values(), default=0)-1
        scores[q] = priority, {k:design.get(k,floor) for k in priority}
        paper.bundle = p.replace(paper.bundle, chunks=[c for c in paper.bundle.chunks if c.chunk_id in priority])
        if not priority or len(paper.bundle.chunks)!=len(priority):
            raise ValueError("Invalid rank union")
        papers[dev[q]["pmcid"]] = paper
    inp = Protected(dev,papers,False,count)
    inp.order,inp.scores,inp.leaders = order,scores,leaders
    return inp


def sample(dev, base, first):
    audit = p.src.ROOT/"03_reports/2026-12-20_dev54_adjudication/coverage.csv"
    with audit.open(encoding="utf-8-sig") as f:
        eligible = {x["question_id"] for x in csv.DictReader(f) if x["status"] in ("유지","재심 미대상")}
    if len(eligible)!=35 or set(dev)!=set(base) or set(first)!=set(p.select(dev,base)[0]):
        raise ValueError("Sample drift")
    def image(q):
        return any(v["source_flags"]==dict(text=0,table=0,figure=1)
                   for a in dev[q]["gold_arms"].values() for v in a["value_records"])
    groups = []
    for ok in (0,1):
        pool = [q for q in eligible-set(first) if not image(q)
                and base[q]["status"]=="ok" and base[q]["strict_em"]==ok]
        pool.sort(key=lambda q:(base[q]["input_tokens"]<6500,p.src.sha("pilot-7b-v1:"+q)))
        if len(pool)<4:
            raise ValueError("Insufficient cases")
        groups.append(pool[:4])
    return [q for pair in zip(*groups) for q in pair]


def summarize(rows):
    delta = [r["strict_em"]-r["baseline"]["strict_em"] for r in rows]
    stats = dict(n=len(rows),gains=delta.count(1),losses=delta.count(-1),
                 calls=sum(r["calls"][0]["sent"] for r in rows),
                 failures=sum(r["status"]!="ok" for r in rows),
                 missing_leaders=sum(len(r["missing_roles"]) for r in rows))
    for k in ("strict_em","numeric_correct","practical_em","input_tokens"):
        stats[k]=[sum(r["baseline"][k] for r in rows),sum(r[k] for r in rows)]
    return stats


def main():
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--execute",action="store_true")
    ap.add_argument("--rank",type=Path)
    args=ap.parse_args()
    args.ctx_size,args.max_tokens,args.port=32768,4096,18301
    dev=p.src.load_dev()["icg"]
    base={x["question_id"]:x for x in map(p.json.loads,p.BASE.read_bytes().splitlines()) if x["benchmark"]=="icg"}
    first={x["question_id"]:x for x in map(p.json.loads,prior.read_bytes().splitlines())}
    new=sample(dev,base,first)
    ids=new+list(first)
    if args.rank:
        p.rank_batch(dev,ids,args.rank,args.dry_run)
        return
    root=p.OUT/(("expanded_dry_" if args.dry_run else "expanded_live_")+uuid.uuid4().hex[:12])
    root.mkdir(parents=True)
    print(root,ids,flush=True)
    count=p.net.Counter()
    p.save(root/"config.json",dict(new=new,diagnostics=list(first),spec=vars(spec),dry=args.dry_run,
          selection="Dev35 non-figure-only, 4 R3 misses and 4 hits, prioritize >=6500 then SHA pilot-7b-v1",
          packing="union of five rankings at depth 20, heads prioritized and protected; ignore legacy hits",
          baseline=str(p.BASE),baseline_sha=p.src.sha(p.BASE.read_bytes()),prior_sha=p.src.sha(prior.read_bytes()),
          versions=p.model_versions("R3",args.dry_run),code={f.name:p.src.sha(f.read_bytes()) for f in Path(__file__).parent.glob("*.py")}))
    subprocess.run([sys.executable,"-B","-X","utf8",__file__,"--dry-run" if args.dry_run else "--execute","--rank",str(root)],check=True)
    inp=inputs(dev,ids,base,root,count)
    rows=[]
    with p.net.session(args,spec,root,count) as client:
        original=client.call
        for i,q in enumerate(ids,1):
            def cached(req,**kwargs):
                if args.execute and q in first and p.src.sha(p.src.compact(req[0]))==first[q]["prompt_sha256"]:
                    call=first[q]["calls"][0]
                    if call["schema_sha256"]==p.src.sha(p.src.compact(req[1])) and first[q]["status"]=="ok":
                        return dict(call,reused=True,sent=False,elapsed_sec=0)
                return original(req,**kwargs)
            client.call=cached
            row,ev=p.run.question(spec,q,dev[q],inp,client,None)
            row.update(benchmark="icg",group="new" if q in new else "diagnostic",
                       candidates=inp.order[q],leaders=inp.leaders[q],
                       missing_roles=[k for k,v in inp.leaders[q].items() if v not in ev.ids],
                       baseline={k:base[q][k] for k in ("strict_em","numeric_correct","practical_em","input_tokens")})
            if args.execute:
                p.metrics.score_icg(dev[q],row,ev,spec.fmt)
            rows.append(row)
            with (root/"predictions.jsonl").open("a",encoding="utf8") as f:
                f.write(p.src.compact(row)+"\n")
            print(i,q,row["status"],base[q]["strict_em"],row.get("strict_em"),row["missing_roles"],row["calls"][0]["sent"],flush=True)
            if row["status"]=="failed" or args.dry_run and row["status"]!="dry_run":
                raise RuntimeError("Unexpected failure")
    result={"complete":True,"dry":args.dry_run}
    if args.execute:
        result.update(new=summarize(rows[:8]),diagnostic=summarize(rows[8:]))
    p.save(root/"summary.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
