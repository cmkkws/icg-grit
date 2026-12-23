"""Cumulative diagnostics for a single v8 bundle trace. No model calls here."""
from collections import Counter
from dataclasses import replace

import metrics
import rules
from retrieval import Evidence
from sources import compact, sha

A, B, PRE, C, D, E = STAGES = (
    "5_first_pass", "5_B_basic", "5_C_before_quote", "5_C_after_quote",
    "5_D_refinement", "5_bundle",
)
DESCRIPTIONS = {
    A: ("direct fields", "schema-checked raw response"),
    B: ("base resolver, cochrane_t", "V2 field and reference cleanup"),
    PRE: ("safety and audits without quote repair", "same as B"),
    C: ("safety and audits with quote repair", "complete V2"),
    D: ("conditional refinements on original evidence", "V2 + conditional V3"),
    E: ("D plus conditional retrieval of remaining chunks", "same as D"),
}


def before_retry(case, raw, ev, calls):
    """Reproduce D only when a retry occurred. Fail on any different request."""
    pending = iter(calls)

    def replay(req, source, reason):
        call = next(pending, None)
        if (not call or call["reason"] != reason or call["context_sha256"] != sha(source.text)
                or call["messages_sha256"] != sha(compact(req[0]))
                or call["schema_sha256"] != sha(compact(req[1])) or call["wire"] != req[2]):
            raise ValueError("D refinement request differs from the recorded request")
        return call["parsed"]

    result = rules.yun_bundle(case, raw, ev, replay, lambda: Evidence([]))
    if next(pending, None) is not None:
        raise ValueError("Unused D refinement response")
    return result


def snapshots(spec, case, ev, trace):
    full = trace["calls"]
    raw = full[0]["parsed"]
    is_yun = "task" in case
    retry = full[-1]["reason"] == "hc11_reretrieve"
    d_end = len(full) - int(retry)
    if full[0]["reason"] != "first" or any(
            c["reason"] == "hc11_reretrieve" for c in full[:d_end]):
        raise ValueError("Invalid request order")
    results = {stage: (None, {}) for stage in STAGES}
    if raw is not None:
        final = trace["parsed"], trace["audit"]
        results[E] = final
        results[D] = before_retry(case, raw, ev, full[1:d_end]) if retry else final
        if is_yun:
            results[A] = rules.raw_fields(case["task"], raw), {}
            ctx = rules.visible_context(ev)
            for stage, opts in ((B, rules.g.GuardOptions()),
                                (PRE, replace(rules.GUARDS, repair_evidence_quote=False)),
                                (C, rules.GUARDS)):
                resolved = rules.g.resolve_grounded_prediction(
                    case["task"], raw, evidence_context=ctx, case=case,
                    guard_options=opts, ci_method="cochrane_t")
                results[stage] = ({a: resolved[a] for a in rules.ARMS}, {"audit": resolved["audit"]})
        else:
            results[A] = raw, {}
            fmt = rules.input_format(spec.fmt)
            # V2 uses block text as its repair candidate pool. Keep the context and
            # visible reference IDs for validation but offer no replacement lines.
            no_candidates = [dict(block, text="") for block in ev.blocks]
            clean, audit = rules.v3.apply_icg_v2_guards(raw, case, ev.text, no_candidates, input_format=fmt)
            if any(r["action"] == "verbatim_quote_repaired" for r in audit["repairs"]):
                raise ValueError("ICG pre-repair snapshot contains a repair")
            results[B] = results[PRE] = clean, {"guards": audit}
            guarded, audit = rules.v3.apply_icg_v2_guards(raw, case, ev.text, ev.blocks, input_format=fmt)
            results[C] = guarded, {"guards": audit}
        if d_end == 1 and results[C][0] != results[D][0]:
            raise ValueError("Prediction changed without a refinement")
    elif len(full) != 1:
        raise ValueError("Additional request after invalid first response")

    rows = {}
    for stage, (pred, audit) in results.items():
        end = len(full) if stage == E else d_end if stage == D else 1
        start = {A: 0, D: 1, E: d_end}.get(stage, end)
        calls = [dict(c, reused=i < start) for i, c in enumerate(full[:end])]
        def total(field):
            vals = [c[field] for c in calls if c["sent"]]
            return sum(vals) if vals and None not in vals else None
        cost = None if trace["dry_run"] else metrics.cost(calls)
        rows[stage] = dict(trace, stage=stage, parsed=pred, audit=audit, calls=calls,
                           reused_first_pass=stage != A, cost=cost,
                           output_tokens=total("completion_tokens"), reasoning_tokens=total("reasoning_tokens"),
                           elapsed_sec=total("elapsed_sec"), incremental_requests=end-start,
                           total_input_tokens=(cost["standalone_input_tokens"] if cost else
                                               sum(c["prompt_tokens"] for c in calls)))
    if sum(r["incremental_requests"] for r in rows.values()) != len(full):
        raise ValueError("Request counted twice")
    return rows


def events(stage, row):
    """One decision per additional request, even when several triggers share one call."""
    audit = row["audit"]
    out = []
    if stage == D:
        calls = row["calls"][1:]
        if row["benchmark"] == "yun":
            decisions = audit.get("decisions", [])
            if len(calls) != len(decisions):
                raise ValueError("Missing Yun admission decision")
            for call, decision in zip(calls, decisions):
                out.append((call, decision))
        elif calls:
            out.append((calls[0], audit.get("admission", {})))
    if stage == E and row["incremental_requests"]:
        accepted = next((d["hc11_accepted"] for d in audit.get("decisions", [])
                         if "hc11_accepted" in d), None)
        reason = "no_valid_answer" if accepted is None else "accepted" if accepted else "rejected"
        out.append((row["calls"][-1], {"admitted": bool(accepted), "reason": reason}))
    return [dict(type=c["reason"], sent=c["sent"], status=c["status"],
                 admitted=bool(d.get("admitted")), reason=d.get("reason","no_valid_answer"))
            for c,d in out]


def incremental(stage, rows):
    decisions = [d for r in rows.values() for d in r["stage_decisions"]]
    fresh = [c for r in rows.values() for c in r["calls"] if not c["reused"]]
    sent = [c for c in fresh if c["sent"]]
    def total(field):
        values = [c.get(field) for c in sent]
        return sum(values) if None not in values else None
    return dict(triggered_questions=sum(bool(r["audit"].get("triggers")) for r in rows.values())
                                    if stage==D else len(decisions) if stage==E else 0,
                requested_questions=sum(bool(r["incremental_requests"]) for r in rows.values()),
                attempted=len(fresh), sent=len(sent),
                calls_by_reason=dict(Counter(c["reason"] for c in fresh)),
                status_counts=dict(Counter(c["status"] for c in fresh)),
                triggers=({"hc11_reretrieve":len(decisions)} if stage==E and decisions else
                          dict(Counter(t["type"] for r in rows.values()
                                       for t in r["audit"].get("triggers", []) if stage == D))),
                decisions=dict(Counter(d["reason"] for d in decisions)),
                admitted=sum(d["admitted"] for d in decisions),
                rejected=sum(not d["admitted"] and d["status"]=="ok" for d in decisions),
                failed_or_skipped=sum(d["status"]!="ok" for d in decisions),
                quote_repairs=(sum(sum(bool(a.get("quote_repair")) for a in r["audit"].get("audit",{}).values())
                                   + sum(x["action"]=="verbatim_quote_repaired"
                                         for x in r["audit"].get("guards",{}).get("repairs",[]))
                                   for r in rows.values()) if stage==C else 0),
                input_tokens=total("sent_input_tokens"), output_tokens=total("completion_tokens"),
                reasoning_tokens=total("reasoning_tokens"), elapsed_sec=total("elapsed_sec"))
