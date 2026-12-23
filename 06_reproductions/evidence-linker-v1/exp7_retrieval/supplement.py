"""Dev-12 factorial pilot. Preserve R3 verbatim. Never use gold for packing."""
import argparse
import json
from pathlib import Path
import uuid
import unit_pilot as u
from unit_pilot import p, src, net
from retrieval import render_chunks
from search import queries, ROLES

OLD = p.OUT / "unit_live_005218c72732"
LIMITS = (8192, 10240)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def candidates(case, q, ev):
    saved = p.read(u.SAMPLE.parent / (q + ".json"))
    require(saved["queries"] == queries(case) and set(saved["rankings"]) == set(ROLES), q)
    pieces = render_chunks(p.paper(case), u.SPEC.fmt)
    # First unseen hit per role, shared hits appended once, ties by ID.
    hits = {}
    for role, ranking in saved["rankings"].items():
        for i, item in enumerate(ranking, 1):
            key = item["id"]
            if key not in ev.ids and pieces[key].text.strip() and pieces[key].text not in ev.text:
                hits.setdefault(key, {})[role] = i
                break
    return [(pieces[k],hits[k]) for k in sorted(hits,key=lambda k:(min(hits[k].values()),-len(hits[k]),k))]


def pack(case, ev, hits, client, limit):
    selected = []
    for piece, ranks in hits:
        trial = p.replace(ev, pieces=ev.pieces+[piece])
        if client.measure(u.request("A",case,trial,None)[0]) <= limit:
            ev = trial
            selected.append(dict(key=piece.key,ranks=ranks))
    return ev, selected


def report(rows):
    groups = {k:{r["question_id"]:r for r in rows if r["arm"]==k} for k in "ABCD"}
    require(all(len(v)==12 for v in groups.values()), "Incomplete cohort")
    result = {}
    for k, data in groups.items():
        result[k] = {m:sum(x[m] for x in data.values()) for m in
                     ("strict_em","practical_em","numeric_correct","unit","caer_error")}
        result[k]["mean_prompt"] = sum(x["call"]["prompt_tokens"] for x in data.values())/12
    for a,b in ("AB","AC","BD","CD","AD"):
        stats = u.compare(groups[a],list(groups[b].values()))
        stats.pop("additional_calls")
        result[a+b] = stats
    return result


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run",action="store_true")
    mode.add_argument("--execute",action="store_true")
    args = parser.parse_args()
    args.ctx_size,args.max_tokens,args.port = 32768,4096,18301
    sample = p.read(u.SAMPLE)
    ids = sample["new"]+sample["diagnostics"]
    dev = src.load_dev()["icg"]
    require(len(ids)==len(set(ids))==12 and set(ids)<=dev.keys() and not sample["dry"],"Dev only")
    prior = OLD/"predictions.jsonl"
    settings = p.read(OLD/"config.json")
    require(settings["baseline_sha"]==sample["baseline_sha"]==src.sha(p.BASE.read_bytes())
            and settings["definitions"]==u.DEFS and not settings["dry"],"Reference drift")
    base = {x["question_id"]:x for x in map(json.loads,p.BASE.read_bytes().splitlines()) if x["question_id"] in ids}
    defs = {x["question_id"]:x for x in map(json.loads,prior.read_bytes().splitlines()) if x["mode"]=="B"}
    counter = net.Counter()
    opts = net.profile("low",4096)[1]
    offline = net.Client(None,opts,counter,args.ctx_size)
    cache, sources, fresh = {}, {}, []
    for q in ids:
        a = base[q]
        ev = u.restore(dev[q],a,u.SPEC.fmt)
        sources[q] = ev,candidates(dev[q],q,ev)
        raw = u.score(q,"A",dev,ev,a,offline)
        raw["call"] = a["calls"][0]
        for m,row in (("A",raw),("B",defs[q])):
            req = u.request(m,dev[q],ev,a)
            key = offline.call(req)["request_sha256"]
            require(row["call"]["request_sha256"]==key and row["call"]["status"]=="ok"
                    and row["context_sha256"]==src.sha(ev.text) and row["parsed"]==row["call"]["parsed"],q)
            cache[q,key] = row,"historical"
    root = p.OUT/(("supplement_dry_" if args.dry_run else "supplement_live_")+uuid.uuid4().hex[:12])
    root.mkdir()
    print(root,flush=True)
    p.save(root/"config.json",dict(dry=args.dry_run,ids=ids,spec=vars(u.SPEC),options=opts,ctx=args.ctx_size,
        limits=LIMITS,definitions=u.DEFS,definitions_outside_budget=True,baseline=str(p.BASE),
        baseline_sha=settings["baseline_sha"],definitions_source=str(prior),definitions_sha=src.sha(prior.read_bytes()),
        ranking_dir=str(u.SAMPLE.parent),rank_sha={q:src.sha((u.SAMPLE.parent/(q+".json")).read_bytes()) for q in ids},
        code_sha=src.sha(Path(__file__).read_bytes()),arms=dict(A="R3",B="supplement",C="R3+defs",D="supplement+defs")))
    summary = {}
    with net.session(args,u.SPEC,root,counter) as client:
        for limit in LIMITS:
            rows = []
            for q in ids:
                orig, hits = sources[q]
                ev,added = pack(dev[q],orig,hits,client,limit)
                require(ev.text.startswith(orig.text) and ev.ids[:len(orig.ids)]==orig.ids,q)
                for arm in "ABCD":
                    source = ev if arm in "BD" else orig
                    m = "B" if arm in "CD" else "A"
                    req = u.request(m,dev[q],source,base[q])
                    key = offline.call(req)["request_sha256"]
                    if (q,key) in cache:
                        row,origin = cache[q,key]
                    else:
                        require(arm in "BD" and added,"Not a new context")
                        # The original prompt path in unit_pilot.score is replay-only.
                        row = u.score(q,"original" if m=="A" else m,dev,source,base[q],client)
                        require(row["call"]["request_sha256"]==key,"Request drift")
                        origin = "new"
                        cache[q,key] = row,"same_request"
                        fresh.append(row["call"])
                    record = dict(row,arm=arm,mode=m,limit=limit,origin=origin,chunk_ids=source.ids,
                                  added=added if arm in "BD" else [])
                    rows.append(record)
                    with (root/"predictions.jsonl").open("a",encoding="utf8") as f:
                        f.write(src.compact(record)+"\n")
                    require(row["call"]["status"]!="failed",row["call"].get("error","Transport"))
                print(limit,q,len(added),len(fresh),flush=True)
            summary[limit] = dict(changed=sum(bool(x["added"]) for x in rows if x["arm"]=="B"),
                                  metrics=report(rows) if args.execute else {})
    p.save(root/"summary.json",dict(complete=True,dry=args.dry_run,results=summary,
        distinct_new=len(fresh),sent=sum(x["sent"] for x in fresh),
        failures=sum(x["status"]!="ok" for x in fresh) if args.execute else 0))


if __name__=="__main__":
    main()
