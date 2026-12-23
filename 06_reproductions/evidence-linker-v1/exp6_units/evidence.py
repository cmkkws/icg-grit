"""Recreate the actual RAG input. No access to undisplayed table cells for decisions."""
import re
from collections import Counter
from sources import load_paper, sha, walk, table_piece
from retrieval import Evidence, render_chunks, project

ARMS=("arm_1","arm_2")

def restore(case,row,fmt):
    paper=load_paper("icg",case)
    if row["source_xml_sha256"]!=paper.xml_sha256 or case["pmcid"]!=row["pmcid"]:
        raise ValueError("Source changed")
    from sources import icg
    paper.bundle=icg.chunk_paper_v2(paper.doc,paper.roles,include_figures=True)
    rendered=render_chunks(paper,fmt)
    bundle=paper.bundle
    chunks={c.chunk_id:c for c in bundle.chunks}
    wraps={w["node_id"]:w for region in paper.doc["regions"] for w in walk(region["blocks"])
           if w["kind"]=="table-wrap"}
    ev=Evidence([],fmt=fmt)
    for key in row["chunk_ids"]:
        c=chunks[key]
        if c.kind=="table":
            nid=c.node_ids[0]
            coords=set(map(tuple,row["selected_cells"][key]))
            piece=table_piece(key,project(wraps[nid],coords),bundle.nid_to_short[nid],bundle.nid_to_short,fmt)
        else:
            piece=rendered[key]
        ev.pieces.append(piece)
    if sha(ev.text)!=row["context_sha256"]:
        raise ValueError("Context cannot be verified: "+case["question_id"])
    return ev

def clean(s):
    return " ".join((s or "").split())

# Never treat a bare n or an assignment statement as direct unit support.
ENTITY=r"\b(?:patients?|participants?|subjects?|volunteers?|eyes?|eyelids?|teeth|tooth|implants?|sites?|quadrants?|pockets?|restorations?|procedures?|surgeries|operations?|trainees?|sockets?|membranes?|lesions?)\b"
ROLE=r"\b(?:per|each|averaged?|mean|analy[sz]\w*|evaluat\w*|assess\w*|measure\w*|observations?|included|count\w*|reported|recorded|denominator|outcomes?|results?|graded|follow.up|completed)\b"

def evidence(arm,ev,scope):
    records=(arm or {}).get("value_records") or []
    blocks={p.key:clean(p.text) for p in ev.pieces}
    found=[]
    stats=Counter()
    for v in records:
        if not v or not v.get("statistic"):
            continue
        quote=clean(v.get("evidence_quote"))
        if not quote:
            continue
        matched=[k for k,t in blocks.items() if quote in t]
        if not matched:
            stats["unverified"]+=1
            continue
        stats["verified"]+=1
        if len(quote)<10 or not re.search(r"[a-zA-Z]{3}",quote):
            continue
        for k in matched[:1]:
            found.append((k,quote,v["statistic"]))
    def useful(text):
        return (re.search(ENTITY,text,re.I) and re.search(ROLE,text,re.I) and len(text)<=400
                and not re.search(r"\b(?:sample size calculation|power analysis|screened for eligibility)\b",text,re.I))
    candidates=[r for r in found if useful(r[1])]
    if scope=="context":
        for k,t in blocks.items():
            for sentence in re.split(r"(?<=[.!?])\s+",t):
                label=clean((arm or {}).get("arm_name")).casefold()
                if not label or not re.search(r"(?<!\w)"+re.escape(label)+r"(?!\w)",sentence.casefold()):
                    continue
                if useful(sentence) and re.search(r"unit of analysis|per (?:each )?\w+|averaged|each \w+ was|were evaluated|analy[sz]ed",sentence,re.I):
                    candidates.append((k,sentence,"context"))
    seen=set()
    out=[]
    for key,text,kind in sorted(candidates,key=lambda x: (x[2]=="context",x[2]!="analysis_denominator")):
        if text not in seen:
            out.append(dict(chunk=key,text=text,source=kind))
            seen.add(text)
        if len(out)==5:
            break
    return dict(spans=out,counts=dict(stats))
