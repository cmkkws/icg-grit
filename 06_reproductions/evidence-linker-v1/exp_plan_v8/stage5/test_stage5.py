"""Local fixtures only. No model, port or GPU needed."""
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import start as s
import handoff as h
import rules
import views as v
from retrieval import Piece, Evidence
from sources import compact, sha


def fixture(case, spec, retry=False):
    bench = "yun" if "task" in case else "icg"
    ev = Evidence([Piece("sample", "text", "Group I and Group II each included 12 patients.", {})],
                  fmt=spec.fmt)
    first = s.net.build(spec, case, ev.text)
    if bench == "yun":
        raw = {a: {k: ("none" if k=="dispersion_kind" else [] if r["type"]=="array" else None)
                   for k, r in arm["properties"].items()} for a, arm in first[1]["properties"].items()}
        raw["intervention"]["group_size"] = 12
    else:
        raw = s.icg.gold_record_as_perfect_prediction(case, input_format=s.net.input_format(spec.fmt))
        raw["arm_1"]["measurement_unit"] = {"status":"reported","value":"synthetic"}
    calls = []

    def ask(req, evidence, reason):
        answer = raw if reason == "first" or bench == "icg" else None
        calls.append(dict(reason=reason, context_sha256=sha(evidence.text), parsed=answer,
                          messages_sha256=sha(compact(req[0])), schema_sha256=sha(compact(req[1])),
                          wire=req[2], sent=True, elapsed_sec=2, truncated=False, completion_tokens=10,
                          reasoning_tokens=3, prompt_tokens=100, sent_input_tokens=100,
                          status="ok" if answer else "failed"))
        return answer

    ask(first, ev, "first")
    if bench == "yun":
        pred, audit = rules.yun_bundle(case,raw,ev,ask,lambda: ev if retry else Evidence([]))
    else:
        pred, audit = rules.icg_bundle(spec,case,raw,ev,ask)
    return dict(benchmark=bench, parsed=pred, audit=audit, calls=calls, status="ok", dry_run=False,
                context_sha256=sha(ev.text), table_tokens=[], l4_table_tokens=0, input_tokens=100), ev


class FollowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = s.load_dev()
        cls.spec = s.cfg.Run(5,"bundle","L2-L3","R0",4096,"low",True)

    def test_retry_replay_and_request_integrity(self):
        case = dict(next(c for c in self.dev["yun"].values() if c["task"]=="binary_outcomes"),
                    intervention="Group I or Group II")
        with patch.object(rules,"effect_only",return_value=True):
            trace, ev = fixture(case,self.spec,True)
            rows = v.snapshots(self.spec,case,ev,trace)
            self.assertGreater(len(v.events(v.D,rows[v.D])),0)
            self.assertEqual(len(v.events(v.E,rows[v.E])),1)
            self.assertEqual(sum(r["cost"]["actual_calls"] for r in rows.values()),len(trace["calls"]))
            self.assertEqual(rows[v.E]["cost"]["sent_input_tokens"],100)
            trace["calls"][1]["messages_sha256"]="wrong"
            with self.assertRaisesRegex(ValueError,"differs"):
                v.snapshots(self.spec,case,ev,trace)

    def test_icg_no_retry(self):
        case = next(iter(self.dev["icg"].values()))
        trace, ev = fixture(case,self.spec)
        rows = v.snapshots(self.spec,case,ev,trace)
        self.assertEqual(len(v.events(v.D,rows[v.D])),1)
        self.assertEqual(rows[v.D]["parsed"],rows[v.E]["parsed"])
        self.assertEqual(rows[v.E]["incremental_requests"],0)
        self.assertFalse(any(x["action"]=="verbatim_quote_repaired"
                             for x in rows[v.PRE]["audit"]["guards"]["repairs"]))

    def test_parent_exit(self):
        for code in (0,1):
            with subprocess.Popen([sys.executable,"-B","-c",f"import time; time.sleep(.15); exit({code})"]) as proc:
                with self.assertRaisesRegex(ValueError,"Parent failed") if code else nullcontext():
                    h.wait_for_exit(dict(pid=proc.pid))

    def test_missing_and_dry_sequence(self):
        with self.assertRaises(ValueError):
            h.preflight("sequence_dry_abcdefabcdef","")
        job=dict(sequence="missing",search="missing")
        with TemporaryDirectory() as tmp, patch.object(h,"OUT",Path(tmp)), patch.object(h,"preflight",return_value=job):
            with self.assertRaises(FileNotFoundError):
                h.resolve(job,{},{})

    def test_sequence_and_report(self):
        # Build a temporary previous sequence through the actual ranking and lineage code.
        with TemporaryDirectory() as folder, patch.multiple(s.cfg,R_STAR=None,BUDGET_STAR=None,
                F_STAR="L2-L3",THINKING_STAR="low",EXP2_INPUT_MODE="full"):
            root = Path(folder)
            with patch.object(s,"OUT",root), patch.object(h,"OUT",root), \
                 patch.object(h.sequence,"OUT",root), patch.object(s.lineage,"OUT",root):
                self.check_sequence(root)

    def check_sequence(self,root):
        seq = h.sequence
        versions = {"synthetic":True}
        names = iter(f"live_20000101T000000_{i:010d}" for i in range(5))
        def generate(args,specs,choices,sequence=None):
            ancestry,_ = s.lineage.validate(args,specs,versions,self.dev)
            modules = s.run.module_hashes()
            if sequence:
                specs,_,_ = sequence.prepare(args,specs,versions,self.dev,ancestry,modules)
            path = root/next(names)
            path.mkdir()
            s.run.save(path/"config.json",dict(**ancestry,model=s.cfg.MODEL,data=versions,modules=modules,
                allow_sd_derivation=False,dry_run=False,exp2_input_mode="full",effective=choices,
                ctx_size=32768,max_tokens=4096,plan=[asdict(x) for x in specs]))
            scores={}
            for spec in specs:
                key=seq.key(spec)
                (path/key).mkdir()
                rows = [dict(benchmark=b,question_id=q,model=s.cfg.MODEL,thinking=spec.effort,
                             status="ok",context_sha256="mock",dry_run=False,strict_em=0,practical_em=0,
                             official_em=0,direct_em=0,numeric_correct=False,caer_error=False)
                        for b in self.dev for q in self.dev[b]]
                s.run.lines(path/key/"predictions.jsonl",rows)
                scores[key]={b:s.metrics.summary(
                    {r["question_id"]:dict(r,table_tokens=[],l4_table_tokens=0,input_tokens=0,
                       total_input_tokens=0,output_tokens=0,reasoning_tokens=0,elapsed_sec=0,calls=[],audit={})
                     for r in rows if r["benchmark"]==b}, b,False,dict(caer=None,caer_count=0,caer_eligible_n=0))
                     for b in self.dev}
                if key in ("3_R4","3_budget_8192","4_xhigh","4_cross_R0_xhigh"):
                    scores[key]["yun"]["scores"]["official_em"]["correct"]=1
                s.run.save(path/key/"summary.json",scores[key])
            s.run.save(path/"summary.json",dict(conditions=scores,dry_run=False,reuse={}))
            return path
        full=generate(*s.run.arguments(["--experiment","2","--execute"]))
        runner=seq.Sequence(False,full.name)
        with patch.object(s.run,"run_all",side_effect=generate):
            runner.execute()
        s.cfg.R_STAR=s.cfg.BUDGET_STAR=None
        job=h.preflight(runner.path.name,runner.history["search"][0].name)
        def answer(spec,q,case,*args):
            trace,ev=fixture(case,spec)
            trace.update(question_id=q,ranking_sha256="synthetic",input_budget=spec.budget,prompt_reserve=100)
            return trace,ev
        with patch.object(s,"versions_and_papers",return_value=(versions,{})), \
             patch.object(s,"Inputs"), patch.object(s,"model_versions",return_value={}), \
             patch.object(s.net,"session",return_value=nullcontext(None)),patch.object(s.run,"question",side_effect=answer):
            path=s.experiment(False,job,root)
        summary=h.read(path/"summary.json")
        self.assertEqual(set(summary["conditions"]),{v.A,v.E})
        self.assertEqual(len(summary["diagnostics"]),4)
        self.assertEqual(len((path/"changes.tsv").read_text(encoding="utf-8-sig").splitlines()),721)
        self.assertEqual(summary["effective"]["THINKING_STAR"],"low")
        self.assertEqual(summary["effective"]["R_STAR"],"R4")
        self.assertEqual(summary["effective"]["BUDGET_STAR"],8192)
        self.assertGreater(summary["actual_requests"],120)
        s.cfg.R_STAR=s.cfg.BUDGET_STAR=None
        changed=runner.history["search"][0]/"3_R0"/"predictions.jsonl"
        changed.write_bytes(changed.read_bytes().replace(b'"mock"',b'"changed"',1))
        with self.assertRaisesRegex(ValueError,"results changed"):
            h.resolve(job,self.dev,versions)


if __name__=="__main__":
    unittest.main()
