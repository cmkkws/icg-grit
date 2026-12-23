"""No access to the gold labels or scoring machinery."""
from copy import deepcopy
import re
from criteria import UNITS
from evidence import ARMS,clean

MODES=("E1","E2","E3","E4")
DEFAULTS={"E1":0.60,"E2":0.70,"E3":0.75,"E4":0.70}

def decide(original, evidence, rules, matrix, mode, threshold, margin, veto):
    if not evidence["spans"]:
        return dict(action="abstain",reason="no_verified_unit_evidence",alignment=None,contradiction=None)
    ranked={}
    nli={}
    diagnostic={}
    supported={}
    direct=False
    conflicts=set()
    for k,span in enumerate(evidence["spans"]):
        for rule,(cos,rank,support,contra) in zip(rules,matrix[span["text"]],strict=True):

            score={"E1":cos,"E2":rank,"E3":support,
                   "E4":((cos+1)/2+rank+support)/3}[mode]
            if score>diagnostic.get(rule.unit,-2):
                diagnostic[rule.unit]=score
            if support>supported.get(rule.unit,(-1,0))[0]:
                supported[rule.unit]=(support,contra)
            if span["source"]!="analysis_denominator":
                continue
            direct=True
            if support>=veto:
                conflicts.add(rule.unit)
            if support>nli.get(rule.unit,{}).get("entailment",-1):
                nli[rule.unit]=dict(entailment=support,contradiction=contra,span=k,subtype=rule.subtype)
            if rule.unit not in ranked or score>ranked[rule.unit]["score"]:
                ranked[rule.unit]=dict(score=score,span=k,subtype=rule.subtype,
                                       entailment=support,contradiction=contra)
    aux=dict(alignment=diagnostic.get(original),
             contradiction=supported[original][1]>=veto if original in supported and mode in ("E3","E4") else None)
    if not direct:
        return dict(aux,action="abstain",reason="indirect_support_only")
    order=sorted(UNITS,key=lambda u:-ranked[u]["score"])
    best=order[0]
    high=ranked[best]
    gap=high["score"]-ranked[order[1]]["score"]
    # Only report contradiction for the NLI hypothesis selected by support,
    # never for an arbitrary alternative subtype of the same class.
    current=ranked.get(original)
    out=dict(aux,candidate=best,by_unit=ranked,nli=nli,gap=gap,mode=mode)
    reason=None
    if not current:
        reason="unknown_unit"
    elif high["score"]<threshold or gap<margin or gap<=0:
        reason="low_score_or_margin"
    elif mode in ("E3","E4") and (len(conflicts)>1 or nli[best]["contradiction"]>=veto):
        reason="conflicting_evidence"
    elif mode=="E4" and nli[best]["entailment"]<veto:
        reason="insufficient_entailment"
    if reason:
        return dict(out,action="abstain",reason=reason)
    return dict(out,action="keep" if original==best else "propose",reason="passed")

def guard(arm,ev,decision,timepoint):
    # Only let a directly grounded analysis-N passage change the original label.
    if decision["action"]=="abstain":
        return decision["reason"]
    top=decision["nli" if decision["mode"] in ("E3","E4") else "by_unit"][decision["candidate"]]
    span=ev["spans"][top["span"]]
    if span["source"]!="analysis_denominator":
        return "indirect_support_only"
    if not arm or (arm.get("aggregation_unit") or {}).get("status")!="reported":
        return "unknown_unit"
    matches=[r.get("value") for r in (arm.get("value_records") or []) if r and
             r.get("statistic")=="analysis_denominator" and r.get("value_status")=="reported"
             and clean(r.get("evidence_quote"))==span["text"]]
    n=matches[0] if len(matches)==1 else None
    if n is None or not str(n).removesuffix(".0").isdigit() or float(n)<=0:
        return "missing_analysis_n"
    text=span["text"]
    if not re.search(r"(?<![\d.])"+str(int(float(n)))+r"(?!\d|\.\d)",text):
        return "n_not_grounded"
    if re.search(r"randomi[sz]|enroll|recruit|screen|baseline|allocated|excluded|drop.out",text,re.I):
        return "n_role_unclear"
    # Reject competing group sizes and explicit incompatible time points.
    dates=r"\b(\d+)[ -]*(hr|hour|day|wk|week|mo|month|yr|year)s?\b"
    def stamps(t):
        scales={"hr":("hour",1),"day":("hour",24),"week":("hour",168),"wk":("hour",168),
                "mo":("month",1),"year":("month",12),"yr":("month",12)}
        normalized=set()
        for k,u in re.findall(dates,(t or "").lower()):
            unit,scale=scales.get(u,(u,1))
            normalized.add((int(k)*scale,unit))
        return normalized
    if stamps(text) and stamps(text)!=stamps(timepoint):
        return "timepoint_unclear"
    plain=re.sub(dates,"",text,flags=re.I)
    plain=re.sub(r"\b\d+(?:\.\d+)?\s*%|\b\d+\.\d+\b","",plain)
    numbers=re.findall(r"\b\d+\b",plain)
    if set(numbers)!={str(int(float(n)))}:
        return "multiple_counts"
    entities=set()
    patterns={"patient":r"patients?|participants?|subjects?|volunteers?",
              "eye":r"eyes?", "site":r"sites?|pockets?|eyelids?|sockets?|lesions?",
              "implant":r"implants?", "tooth":r"tooth|teeth", "quadrant":r"quadrants?",
              "other":r"restorations?|procedures?|surgeries|operations?|trainees?|membranes?"}
    for kind,pattern in patterns.items():
        if re.search(r"\b(?:"+pattern+r")\b",text,re.I):
            entities.add(kind)
    if len(entities)!=1:
        return "entity_ambiguous"
    expected="implant" if top["subtype"]=="implant" else decision["candidate"]
    if expected not in entities:
        return "candidate_entity_mismatch"
    return None

def paired_edit(pred,info,decisions,timepoint=""):
    result=deepcopy(pred)
    if all(decisions[a]["action"]=="keep" for a in ARMS):
        return result,"unchanged"
    for a in ARMS:
        blocked=guard((pred or {}).get(a,{}),info[a],decisions[a],timepoint)
        if blocked:
            return result,blocked
    if decisions[ARMS[0]]["candidate"]!=decisions[ARMS[1]]["candidate"]:
        return result,"arms_disagree"
    for a in ARMS:
        if decisions[a]["action"]=="propose":
            result[a]["aggregation_unit"]["value"]=decisions[a]["candidate"]
    return result,"changed" if pred!=result else "unchanged"
