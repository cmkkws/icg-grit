"""Read only the reported answer and visible L2-L3 text. No identifiers or gold."""
import re
import json

UNITS = {"patient": "patients?|participants?|subjects?|volunteers?", "eye": "eyes?",
         "site": "sites?|implants?|eyelids?|sockets?", "tooth": "teeth|tooth",
         "quadrant": "quadrants?", "other": "restorations?"}
COUNT = re.compile(r"(?<![\w.,-])(\d+)\s+("+"|".join(UNITS.values())+r")\b", re.I)
TIME = re.compile(r"\b(\d+)[ -]*(hours?|days?|weeks?|months?|years?)\b", re.I)
ROLE = {"analysis":r"analy[sz]ed|evaluated|assessed|measured|included in the analysis",
        "followup":r"followed|completed|follow.up", "allocation":r"assigned|randomi[sz]ed|allocated",
        "enrollment":r"enrolled|recruited|screened"}

def norm(s):
    return " ".join((s or "").split())

def matches(s, name):
    return bool(name and re.search(r"(?<!\w)"+re.escape(norm(name))+r"(?!\w)", s, re.I))

def times(s):
    s=re.sub(r"(?<!\d )\b(hour|day|week|month|year)[ -]*(\d+)\b(?!\.\d)",r"\2 \1",s,flags=re.I)
    found={(int(n),u.lower().rstrip("s")) for n,u in TIME.findall(s)}
    if matches(s,"baseline"):
        found.add((0,"baseline"))
    return found

def sharing(s):
    if re.search(r"\b(?:some|subset of) (?:patients|participants) contributed to both arms",s,re.I):
        return "partial"
    if re.search(r"\b(?:each|every) (?:patient|participant|subject) contributed (?:one eye to each|to both) (?:arm|group)s?\b",s,re.I):
        return "all"
    if re.search(r"\b(?:no (?:patient|participant) contributed to both arms|one eye per (?:patient|participant) in (?:a )?parallel groups?)\b",s,re.I):
        return "none"
    return "unknown"

def table_lines(key,t):
    cap=(t.get("caption") or {}).get("text","")
    for i,n in enumerate(t.get("notes") or []):
        yield f"{key}/note{i}", norm(n.get("text","") if isinstance(n,dict) else str(n))
    for g,grid in enumerate(t.get("grids",[])):
        heads=[]
        labels={}
        data=False
        for r,row in grid["rows"].items():
            if not row:
                continue
            if data and all(cell[1]=="th" for cell in row):
                heads=[]
                labels={}
                data=False
            for col,kind,text,rs,cs in row:
                if kind=="th":
                    if col==0 and any(c[1]=="td" for c in row):
                        for j in range(int(r),int(r)+(rs or 1)):
                            labels[j]=text
                    else:
                        heads.append((col,col+(cs or 1),text))
                    yield f"{key}/g{g}/r{r}c{col}/head",norm(text)
                else:
                    data=True
                    if col==0:
                        for j in range(int(r),int(r)+(rs or 1)):
                            labels[j]=text
                    header=" ".join(h for a,b,h in heads if a<=col<b and h)
                    label=labels.get(int(r)) if col else ""
                    yield f"{key}/g{g}/r{r}c{col}",norm(" ".join([cap or "",header,label or "",text or ""]))

def visible(pieces):
    for key,text in pieces:
        try:
            table=json.loads(text) if text.lstrip().startswith("{") else {}
        except json.JSONDecodeError:
            table={}
        if "grids" in table:
            yield from table_lines(key,table)
        else:
            for i,s in enumerate(re.split(r"(?<=[.!?])\s+|\n+",text)):
                yield f"{key}/s{i}",norm(s)

def inspect(s,arm,other,outcome,time):
    relation=sharing(s)
    clauses=re.split(r"(?<=[.!?])\s+",s)
    if len(clauses)>1:
        candidates=[c for c in clauses if COUNT.search(c) or re.search(r"\bn\s*=",c,re.I)]
        if len(candidates)==1:
            s=candidates[0]
    roles=[k for k,v in ROLE.items() if re.search(r"\b(?:"+v+r")\b",s,re.I)]
    counts=[(int(n),next(k for k,v in UNITS.items() if re.fullmatch(v,u,re.I))) for n,u in COUNT.findall(s)]
    named=matches(s,arm) and not matches(s,other)
    def tokens(t):
        return " ".join(re.findall(r"\w+",t.casefold()))
    linked=named and matches(tokens(s),tokens(outcome)) and bool(times(time)) and times(s)==times(time)
    risk=re.search(r"\b(?:not|excluded|missing|lost|without|planned|power|either|or|per|respectively|no|only|fewer|less|approximately|about)\b|\b\d+\s*(?:(?:out\s+)?of|/|–|-|to)\s*\d+\b",s,re.I)
    ns=[int(v) for v in re.findall(r"\bn\s*=\s*(\d+)\b(?!\.\d)",s,re.I)]
    direct=bool(linked and len(counts)==1 and roles==["analysis"] and not risk and len(s)<=450
                and (not ns or ns==[counts[0][0]]))
    design=bool(re.search(r"\b(?:contralateral|fellow eye|other eye|one eye of each|split[- ]mouth|paired[- ]eye|one eye per|both eyes|opposite side)\b",s,re.I))
    return dict(roles=roles,counts=counts,shared=relation,named=named,linked=bool(linked),direct=direct,
                design_cue=design,explicit_n=ns)

def decide(spans,n,unit):
    if isinstance(n,str) and n.isdigit():
        n=int(n)
    unit=unit.casefold() if unit else None
    facts={tuple(x["counts"][0]) for x in spans if x["direct"]}
    shared={x["shared"] for x in spans}-{"unknown"}
    relation=next(iter(shared)) if len(shared)==1 else "unknown"
    if len(facts)!=1 or n is None or unit is None:
        return dict(verdict="unknown",reason="ambiguous" if len(facts)>1 else "missing_link_or_prediction",shared=relation)
    count,entity=next(iter(facts))
    # Preserve raw observations when a one-eye design may normalize to patient.
    if {unit,entity}=={"patient","eye"} and count==n:
        return dict(verdict="unknown",reason="needs_design",shared=relation)
    diff=[k for k,x,y in [("n",n,count),("unit",unit,entity)] if x!=y]
    return dict(verdict="conflict" if diff else "agree",reason=",".join(diff) or "direct",shared=relation)

def mixed_counts(counts):
    return len({n for n,u in counts})>1 and len({u for n,u in counts})>1

def possible_inversion(counts,n,unit):
    return (mixed_counts(counts) and any(x==n and u!=unit for x,u in counts)
            and any(x!=n and u==unit for x,u in counts) and (n,unit) not in counts)

def audit(pieces,answer,other,outcome,time):
    name=answer["arm_name"]
    records=answer["value_records"]
    n=next((v["value"] for v in records if v["statistic"]=="analysis_denominator" and v["value_status"]=="reported"),None)
    unit=answer["aggregation_unit"]["value"]
    quotes={}
    context=list(visible(pieces))
    for v in records:
        q=norm(v.get("evidence_quote"))
        if q:
            quotes[q]=[k for k,t in pieces if q in norm(t)]
    verified=[(keys[0],q) for q,keys in quotes.items() if keys]
    d0=dict(n=n,unit=unit,verified=len(verified),quoted=len(quotes),locations=quotes)
    spans=[]
    for source,lines in [("quote",verified),("context",context)]:
        for key,s in lines:
            if not s:
                continue
            info=inspect(s,name,other,outcome,time)
            if source=="quote" and info["direct"]:
                enclosing=[t for k,t in context if s in t]
                info["direct"]=bool(enclosing) and all(inspect(t,name,other,outcome,time)["direct"] for t in enclosing)
            info["mixed_counts"]=mixed_counts(info["counts"])
            info["review_inversion"]=possible_inversion(info["counts"],n,unit)
            if source=="quote" or info["shared"]!="unknown" or info["mixed_counts"] or info["design_cue"] or (info["named"] and
                    (info["counts"] or info["roles"] or info["linked"] or re.search(r"\bn\s*=",s,re.I))):
                spans.append(dict(source=source,location=key,text=s,**info))
        if source=="quote":
            d1=decide(spans,n,unit)
    return dict(D0=d0,D1=d1,D2=decide(spans,n,unit),spans=spans)
