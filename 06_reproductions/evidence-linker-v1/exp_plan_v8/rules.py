"""Only experiment 5 can request additional evidence or refinement."""
import grounded_extractor as g
from evidence_adapter import rule_text
import icg_v7_refinement as v3
from inference import ARMS, build, input_format
from refinement_evidence import effect_only

GUARDS = g.GuardOptions(
    scoped_group_size=True, strict_group_split=True, strict_event_percent=True,
    audit_conflicts=True, monotonic_refinement=True, separate_table_footnotes=True,
    repair_evidence_quote=True, audit_denominator_columns=True, refine_denominator_columns=True,
    refine_outcome_scope=True, effect_only_reretrieve=True)


def raw_fields(task, parsed):
    fields = ({"events": "events"} if task == "binary_outcomes" else
              {"mean": "mean", "standard_deviation": "sd_value"})
    fields["group_size"] = "group_size"
    return {arm: {key: parsed[arm][field] for key, field in fields.items()} for arm in ARMS}


def visible_context(evidence):
    return rule_text(evidence.fmt, [(p.kind,p.text) for p in evidence.pieces])


def yun_bundle(case, parsed, evidence, ask, retry):
    ctx = visible_context(evidence)
    task = case["task"]
    def resolve(value):
        return g.resolve_grounded_prediction(task, value, evidence_context=ctx, case=case, guard_options=GUARDS)

    resolved = resolve(parsed)
    triggers = g.detect_refinement_triggers(case, parsed, resolved, ctx,
                                            monotonic_refinement=True, guard_options=GUARDS)
    proposal = parsed
    decisions = []
    for trigger in triggers:
        answer = ask((g.build_refinement_messages(case, parsed, evidence.text, trigger),
                      g.build_refinement_schema(trigger), "json"), evidence, trigger["type"])
        if not answer:
            decisions.append({"trigger_type":trigger["type"],"admitted":False,"reason":"no_valid_answer"})
        if answer:
            proposal = g.apply_refinement(proposal, trigger, answer, ctx, outcome=case["outcome"],
                                          case=case, guard_options=GUARDS, decisions=decisions)
    resolved = resolve(proposal)
    fields = ("mean",) if task == "continuous_outcomes" else ("events", "event_percent")
    if (len(evidence.ids) <= 5 and all(parsed[a][k] is None for a in ARMS for k in fields)
            and effect_only(parsed, ctx)):
        extra = retry()
        if extra.pieces:
            raw = ask((g.build_grounded_messages(case, extra.text), g.build_grounded_schema(task), "json"),
                      extra, "hc11_reretrieve")
            if raw and g.valid_grounded_json(raw, g.build_grounded_schema(task)):
                candidate, accepted = g.resolve_reretrieved_prediction(
                    task, raw, evidence_context=visible_context(extra), ci_method="cochrane_t", case=case, guard_options=GUARDS)
                decisions.append({"hc11_accepted": accepted})
                if accepted:
                    resolved = candidate
    return {k: resolved[k] for k in ARMS}, {"decisions": decisions, "triggers":triggers, "audit": resolved["audit"]}


def icg_bundle(run, case, parsed, evidence, ask):
    fmt, text, blocks = input_format(run.fmt), evidence.text, evidence.blocks
    guarded, audit = v3.apply_icg_v2_guards(parsed, case, text, blocks, input_format=fmt)
    triggers = v3.detect_icg_v3_triggers(guarded, case, text, blocks, input_format=fmt)
    if triggers:
        messages = v3.build_icg_v3_refinement_messages(case, text, guarded, triggers, input_format=fmt)
        _, shape, _ = build(run, case, text)
        if run.fmt == "L4":
            messages[0]["content"] = messages[0]["content"].replace(
                "compact evidence_ref_ids present in the context (e.g., p5, t2:r4,c2, n1, f1;",
                "exact node_id identifiers without brackets (")
        answer = ask((messages, shape, "json"), evidence, "icg_v3")
        if answer:
            guarded, decision = v3.admit_icg_v3_refinement(
                guarded, answer, case, text, blocks, triggers, input_format=fmt)
            audit["admission"] = decision
    return guarded, {"guards": audit, "triggers": triggers}
