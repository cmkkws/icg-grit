"""Use frozen Yun and v7 ICG metrics. Never report mock scores."""
import math
import statistics
from collections import Counter
from sources import icg
import icg_v7_scorer as v7
from eval_yun66 import score_yun_outputs, json_to_yun_yaml, FIELDS
from eval_yun66_linked import compute_direct_json_eval
from inference import input_format


def stats(seq):
    a = sorted(x for x in seq if x is not None)
    return {"n": len(a), "mean": round(statistics.mean(a), 3) if a else None,
            "median": statistics.median(a) if a else None,
            "p90": a[math.ceil(len(a)*.9)-1] if a else None, "max": a[-1] if a else None}


def score_yun(cases, rows, folder):
    preds = {}
    for q, case in cases.items():
        row = rows[q]
        parsed = row["parsed"] or {}
        preds[q] = {"parsed": parsed, "yaml_output": row.get("yaml_output") or json_to_yun_yaml(parsed, case["task"])}
    official = score_yun_outputs(cases, preds, folder)["per_case"]
    direct = compute_direct_json_eval(cases, preds, official)["per_case"]
    for q, row in rows.items():
        row["official_em"] = int(official[q]["all_fields_correct"] and row["status"] == "ok")
        row["direct_em"] = int(direct[q]["all_fields_correct"] and row["status"] == "ok")


def score_icg(case, row, evidence, fmt):
    result = v7.score_icg_v7_question(row["parsed"], case, context_text=evidence.text,
                                      delivered_blocks=evidence.blocks, input_format=input_format(fmt))
    row.update(strict_em=result["strict_core_em"], practical_em=result["practical_attribution_em"],
               numeric_correct=result["numeric_only_em_unordered"], caer_error=result["caer_error"])
    return result


def scorer_smoke(dev, folder):
    # Synthetic roundtrip, in a separate directory. Never fed to the runner.
    inputs = {}
    for q, case in dev["yun"].items():
        pred = {"intervention": {}, "comparator": {}}
        for field in FIELDS[case["task"]]:
            arm, stat = field.split("_", 1)
            value = case["row"][field]
            pred[arm][stat] = None if value in ("", "x", None) else value
        inputs[q] = {"parsed": pred, "status": "ok"}
    score_yun(dev["yun"], inputs, folder/"synthetic_yun")
    if not all("official_em" in r and "direct_em" in r for r in inputs.values()):
        raise ValueError("Yun smoke test failed")
    for fmt in ("plain_md_matched", "coord_row"):
        scores = [v7.score_icg_v7_question(icg.gold_record_as_perfect_prediction(c, input_format=fmt),
                                          c, input_format=fmt) for c in dev["icg"].values()]
        if v7.aggregate_icg_v7(scores)["headline"]["strict_core_em_count"] != "54/54":
            raise ValueError(f"ICG scorer smoke failed {fmt}")


def rate(n, d):
    return {"correct": n, "n": d, "rate": round(n/d, 6) if d else None}


def pair(rows, prev, bench):
    if rows.keys() != prev.keys():
        raise ValueError("Unpaired cohorts")
    keys = ("official_em", "direct_em") if bench == "yun" else ("strict_em", "practical_em")
    out = {}
    for k in keys:
        gain = [q for q in rows if rows[q][k] > prev[q][k]]
        loss = [q for q in rows if rows[q][k] < prev[q][k]]
        out[k] = {"gains": len(gain), "losses": len(loss), "gain_ids": gain, "loss_ids": loss}
    if bench == "icg":
        common = [q for q in rows if rows[q]["numeric_correct"] and prev[q]["numeric_correct"]]
        out["common_numeric_caer"] = {"n": len(common), "ids": common}
        for k, source in (("baseline", prev), ("current", rows)):
            errors = sum(bool(source[q]["caer_error"]) for q in common)
            out["common_numeric_caer"][k] = dict(errors=errors, rate=errors/len(common) if common else None)
    return out


def summary(rows, bench, dry, headline=None):
    data = list(rows.values())
    tables = [t for r in data for t in r["table_tokens"]]
    ref = sum(r["l4_table_tokens"] for r in data)
    scores = {}
    for key in (("official_em", "direct_em") if bench == "yun" else ("strict_em", "practical_em")):
        scores[key] = None if dry else rate(sum(r[key] for r in data), len(rows))
    if bench == "icg":
        scores.update({k: (None if dry else headline[k]) for k in ("caer", "caer_count", "caer_eligible_n")})
    return dict(n=len(rows), dry_run=dry, scores=scores,
                context_changes=dict(Counter(r["context_change_reason"] for r in data if "context_change_reason" in r)),
                cost=None if dry else cost_summary(data), table_tokens=stats(tables),
                table_tokens_per_question=stats(sum(r["table_tokens"]) for r in data),
                table_l4_ratio_pct=round(100*sum(tables)/ref, 3) if ref else None,
                table_saving_pct=round(100*(1-sum(tables)/ref), 3) if ref else None,
                input_tokens=stats(r["input_tokens"] for r in data),
                total_input_tokens=stats(r["total_input_tokens"] for r in data),
                output_tokens=stats(r["output_tokens"] for r in data),
                reasoning_tokens=stats(r["reasoning_tokens"] for r in data),
                elapsed_sec=stats(r["elapsed_sec"] for r in data),
                overflow=sum(r["status"] == "overflow" for r in data),
                overflow_calls=sum(c["status"] == "overflow" for r in data for c in r["calls"]),
                secondary_failures=sum(c["status"] not in ("ok","dry_run") for r in data for c in r["calls"][1:]),
                input_missing=sum(r["status"] in ("overflow","missing_input") for r in data),
                failures=sum(r["status"] not in ("ok","dry_run") for r in data),
                truncated=sum(any(c["truncated"] for c in r["calls"]) for r in data),
                truncated_calls=sum(c["truncated"] for r in data for c in r["calls"]),
                failed_calls=sum(c["status"] not in ("dry_run","ok") for r in data for c in r["calls"]),
                status_counts=dict(Counter(r["status"] for r in data)))


def full_comparison(store):
    result = {}
    for bench, baseline in store["2_L4"].items():
        result[bench] = {}
        for label, ids in (("all",list(baseline)),
                           ("l4_input_fit",[q for q,r in baseline.items() if r["status"] != "overflow"])):
            formats = {}
            subset = {key:{q:data[bench][q] for q in ids} for key,data in store.items() if key.startswith("2_")}
            for key, rows in subset.items():
                scores = {k:rate(sum(r[k] for r in rows.values()),len(ids))
                          for k in (("official_em","direct_em") if bench=="yun" else ("strict_em","practical_em"))}
                if bench == "icg":
                    errors = sum(bool(r["caer_error"]) for r in rows.values())
                    n = sum(r["numeric_correct"] for r in rows.values())
                    scores["caer"] = dict(errors=errors,n=n,rate=errors/n if n else None)
                formats[key] = dict(scores=scores,status=dict(Counter(r["status"] for r in rows.values())),
                                    paired={ref:pair(rows,subset[ref],bench) for ref in ("2_L0","2_L4")})
            result[bench][label] = dict(n=len(ids),ids=ids,formats=formats)
    return result


def cost(calls):
    def sum_sent(items, field):
        values = [c.get(field) for c in items if c["sent"]]
        if field == "sent_input_tokens":
            values = [c.get(field, c["prompt_tokens"]) for c in items if c["sent"]]
        return None if None in values else sum(values)
    fresh = [c for c in calls if not c.get("reused")]
    out = {"required_input_tokens":sum(c.get("required_input_tokens", c["prompt_tokens"]) for c in calls),
           "sent_input_tokens":sum_sent(fresh,"sent_input_tokens"),
           "standalone_input_tokens":sum_sent(calls,"sent_input_tokens"),
           "sent_output_tokens":sum_sent(fresh,"completion_tokens"),
           "secondary_input_tokens":sum_sent(calls[1:],"sent_input_tokens"),
           "secondary_output_tokens":sum_sent(calls[1:],"completion_tokens"),
           "elapsed_per_question":sum_sent(fresh,"elapsed_sec"),
           "standalone_elapsed_sec":sum_sent(calls,"elapsed_sec"),
           "actual_calls":sum(c["sent"] for c in fresh)}
    n, r = sum_sent(calls,"completion_tokens"), sum_sent(calls,"reasoning_tokens")
    out["answer_tokens"] = n-r if n is not None and r is not None and n>=r else None
    return out


def cost_summary(rows):
    records = [cost(r["calls"]) for r in rows]
    sent = [c for r in rows for c in r["calls"] if c["sent"] and not c.get("reused")]
    result = {k:stats(rec[k] for rec in records) for k in records[0]}
    result["elapsed_per_call"] = stats(c["elapsed_sec"] for c in sent)
    result["actual_call_count"] = len(sent)
    result["rules"] = dict(
        triggered=dict(Counter(t["type"] for r in rows for t in r["audit"].get("triggers",[]))),
        decisions=dict(Counter(str(d.get("reason",d.get("admitted",d.get("hc11_accepted"))))
                               for r in rows for d in r["audit"].get("decisions",[]))),
        quote_repairs=sum(bool(r["audit"].get("audit",{}).get(a,{}).get("quote_repair"))
                          for r in rows for a in ("intervention","comparator")))
    result["rule_requests"] = dict(Counter(c["reason"] for r in rows for c in r["calls"][1:]))
    return result


def context_change(row, prior):
    if prior is None:
        return dict(context_changed=None,context_change_reason="no_stage4_reference")
    changed = row["context_sha256"]!=prior["context_sha256"]
    if not changed:
        reason = "unchanged"
    elif row["ranking_sha256"]!=prior.get("ranking_sha256"):
        reason = "ranking_changed"
    elif row["input_budget"]!=prior.get("input_budget"):
        reason = "budget_changed"
    elif row["benchmark"]=="yun" and row["prompt_reserve"]!=prior.get("prompt_reserve"):
        reason = "grounded_prompt_budget"
    else:
        reason = "other_context_change"
    return dict(context_changed=changed,context_change_reason=reason,
                prior_context_sha256=prior["context_sha256"],prior_prompt_reserve=prior.get("prompt_reserve"),
                prior_prompt_sha256=prior.get("prompt_sha256"))
