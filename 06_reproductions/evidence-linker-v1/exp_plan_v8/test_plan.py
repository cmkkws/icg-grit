import json
import unittest
from unittest.mock import patch
from pathlib import Path

import exp_config as cfg
import run
from sources import load_dev, load_paper, full_pieces, markdown, compact, icg, without_ids
from retrieval import Evidence, Inputs, rr
import inference as net
from metrics import pair, stats


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = load_dev()
        cls.count = net.Counter()

    def test_order_and_gates(self):
        with patch.multiple(cfg, F_STAR=None, R_STAR=None, BUDGET_STAR=None, EXP2_INPUT_MODE="full"):
            plan, star = cfg.plan("all", True)
            self.assertEqual([p.fmt for p in plan[:6]], list(cfg.FORMATS))
            self.assertTrue(all(p.ranker is None and p.effort == "low" for p in plan[:6]))
            self.assertEqual([p.ranker for p in plan[6:11]], list(cfg.RANKERS))
            self.assertEqual([p.budget for p in plan[11:14]], [2048,4096,8192])
            self.assertEqual([p.effort for p in plan[14:18]], list(cfg.EFFORTS))
            self.assertEqual([p.bundle for p in plan[18:]], [False, True])
            self.assertIsNone(cfg.F_STAR)
            for st in ("3","4","5","all"):
                with self.assertRaises(ValueError):
                    cfg.plan(st,False)
        with patch.multiple(cfg,F_STAR="L4",R_STAR=None):
            self.assertEqual(len(cfg.plan("3",False)[0]),5)
            with self.assertRaisesRegex(ValueError,"R_STAR"):
                cfg.plan("3",False,"budget")
        with patch.object(cfg,"R_STAR","R5"), self.assertRaises(ValueError):
            cfg.plan("all",True)

    def test_no_rag_full_and_l0(self):
        with patch.object(rr,"rank_bm25_only",side_effect=AssertionError):
            for case in self.dev["yun"].values():
                paper = load_paper("yun",case)
                text = Evidence(full_pieces(paper,"L0"),"","L0").text
                self.assertEqual(text,markdown(case["pmcid"]))
                msgs, shape, wire = net.build(cfg.Run(2,"L0","L0"),case,text)
                self.assertEqual(wire,"yaml")
                self.assertTrue(msgs[1]["content"].startswith("Article: "+text))

    def test_all_formats_and_matched(self):
        for bench,cs in self.dev.items():
            q,c = next(iter(cs.items()))
            paper = load_paper(bench,c)
            inp = Inputs({q:c},{c["pmcid"]:paper},True,self.count)
            groups = []
            with patch.object(rr, "rank_with_models", side_effect=AssertionError):
                for fmt in cfg.FORMATS:
                    for ranker in cfg.RANKERS:
                        trial = cfg.Run(3,ranker,fmt,ranker,4096)
                        inp.prepare(trial)
                        evidence = inp.get(trial,q,500)
                        self.assertTrue(evidence.pieces)
                        if fmt in ("L4","LOO-4","L4-Compact"):
                            self.assertIsInstance(json.loads(evidence.text), list)
                        if fmt in net.NO_IDS:
                            self.assertFalse(evidence.refs)
                        if bench == "icg":
                            _,shape,_ = net.build(trial,c,evidence.text)
                            props = shape["properties"]["arm_1"]["properties"]["value_records"]["items"]["properties"]
                            self.assertEqual(props["evidence_ref_ids"]["maxItems"],0 if fmt in net.NO_IDS else 6)
                    m = cfg.Run(2,fmt,fmt,"R0",4096)
                    groups.append(inp.get(m,q,500).ids)
            self.assertTrue(all(ids==groups[0] for ids in groups))

    def test_ablation(self):
        c = next(iter(self.dev["icg"].values()))
        paper = load_paper("icg",c)
        def doc(fmt):
            return json.loads(Evidence(full_pieces(paper,fmt),fmt=fmt).text)
        self.assertEqual(without_ids(doc("L4")),doc("LOO-4"))

    def test_first_pass_identical(self):
        q,c = next(iter(self.dev["icg"].items()))
        paper = load_paper("icg",c)
        inp = Inputs({q:c},{c["pmcid"]:paper},True,self.count)
        r,b = cfg.plan("5",True)[0]
        inp.prepare(r)
        client = net.Client(None,net.profile("low",4096)[1],self.count,16384)
        row,_ = run.question(r,q,c,inp,client,None)
        with patch.object(client,"call",side_effect=AssertionError):
            after,_ = run.question(b,q,c,inp,client,row)
        self.assertEqual(row["context_sha256"], after["context_sha256"])
        self.assertTrue(after["reused_first_pass"])

    def test_overflow_and_transport(self):
        for t in cfg.EFFORTS:
            base,opts = net.profile(t,64)
            self.assertEqual(opts["chat_template_kwargs"]["enable_thinking"],t != "off")
            self.assertEqual(opts["reasoning_effort"],"none" if t=="off" else t)
            args = base["recommended_server_args"]
            self.assertEqual(args[args.index("--reasoning-budget")+1],"-1")
        request = ([{"role":"user","content":"example"}],{"type":"object"},"json")
        with patch.object(net.local,"_http_json",side_effect=AssertionError):
            dry = net.Client(None,opts,self.count,65)
            self.assertEqual(dry.call(request)["status"],"overflow")
        # A pure mock, no live transport, weights or server.
        fake = net.Client("mock",opts,self.count,1000)
        response = {"choices":[{"message":{"content":"{}"},"finish_reason":"length"}],
                    "usage":{"completion_tokens":64,"prompt_tokens":15}}
        with patch.object(fake,"measure",return_value=15), patch.object(net.local,"_http_json",return_value=response):
            row = fake.call(request)
            self.assertTrue(row["truncated"])
            self.assertIsNone(row["parsed"])

    def test_common_caer(self):
        a = dict(strict_em=0,practical_em=1,numeric_correct=1,caer_error=True)
        b = dict(strict_em=1,practical_em=1,numeric_correct=1,caer_error=False)
        p = pair({"a":b,"b":a},{"a":a,"b":dict(a,numeric_correct=0)},"icg")
        self.assertEqual(p["common_numeric_caer"]["n"],1)
        self.assertEqual(p["common_numeric_caer"]["current"]["rate"],0)
        self.assertEqual(p["strict_em"]["gain_ids"],["a"])
        self.assertEqual(stats(range(1,11))["p90"],9)

    def test_visible_only_rules(self):
        from rules import visible_context
        from sources import Piece, table_piece
        from quote_repair import tables
        from refinement_evidence import effect_only
        from retrieval import project
        wrap = dict(node_id="SECRET_TABLE",label="Trial",caption={"text":"Efficacy"},notes=[],
                    tables=[dict(node_id="SECRET_GRID",row_count=3,column_count=2,cells=[])])
        cells = wrap["tables"][0]["cells"]
        for r,values in enumerate([["Outcome","OR"],["Pain","4"],["UNSEEN","999999"]]):
            for c,value in enumerate(values):
                cells.append(dict(node_id=f"SECRET_{r}_{c}",text=value,row=r,column=c,
                        kind="td" if r else "th",rowspan=1,colspan=1,
                        headers={"column_candidates":[f"SECRET_0_{c}"] if r else [],"row_candidates":[]}))
        selected = project(wrap,{(r,c) for r in range(2) for c in range(2)})
        for fmt in cfg.FORMATS:
            with self.subTest(fmt=fmt):
                part = table_piece("k",selected,"t8",{},fmt)
                view = visible_context(Evidence([part],fmt=fmt))
                self.assertNotIn("UNSEEN",view)
                self.assertNotIn("999999",view)
                self.assertTrue(list(tables(view)))
                self.assertTrue(effect_only({"arm":{"evidence_quote":"Pain | 4"}},view))
                if fmt in net.NO_IDS:
                    self.assertNotIn("SECRET",view)
                    self.assertNotIn("[t8]",view)
                    poisoned = Piece("other","table",part.text,{"SECRET_TABLE":"UNSEEN"})
                    self.assertEqual(view,visible_context(Evidence([poisoned],fmt=fmt)))
        plain = Piece("k","table","| Outcome | Value |\n| --- | --- |\n| Pain | 4 |",{"OR":"t8"})
        self.assertFalse(effect_only({"arm":{"evidence_quote":"Pain | 4"}},
                                     visible_context(Evidence([plain],fmt="L0"))))
        stripped = json.loads(table_piece("k",selected,"t8",{},"LOO-4").text)
        for cell in stripped["tables"][0]["cells"]:
            cell["headers"]["column_candidates"]=[]
        plain.text=compact(stripped)
        self.assertFalse(effect_only({"arm":{"evidence_quote":"Pain | 4"}},
                                     visible_context(Evidence([plain],fmt="LOO-4"))))

    def test_control_is_body_only(self):
        for bench, cases in self.dev.items():
            for q,c in cases.items():
                p = load_paper(bench,c)
                inp = Inputs({q:c},{c["pmcid"]:p},True,self.count)
                original = inp.get(cfg.Run(2,"L0","L0"),q,0)
                control = inp.get(cfg.Run(2,"No-Table","L0"),q,0)
                self.assertEqual(control.text, original.sep.join(piece.text for piece in original.pieces
                                                                if piece.kind!="table"))
                self.assertTrue(control.text.strip())
                self.assertNotIn("::::table-wrap",control.text)
                self.assertFalse(any(piece.kind=="table" for piece in control.pieces))
                if q=="C_321":
                    self.assertNotIn("Training Component MI AU MI LEAF",control.text)

    def test_cost_with_reuse_and_overflow(self):
        from metrics import cost
        first = dict(prompt_tokens=50,completion_tokens=15,reasoning_tokens=10,
                     sent=True,reused=True,elapsed_sec=1.2)
        failed = dict(prompt_tokens=7000,sent=False,status="overflow")
        values = cost([first,failed])
        self.assertEqual(values["required_input_tokens"],7050)
        self.assertEqual(values["sent_input_tokens"],0)
        self.assertEqual(values["standalone_input_tokens"],50)
        self.assertEqual(values["secondary_input_tokens"],0)
        self.assertEqual(values["answer_tokens"],5)

    def test_l4_subset_keeps_truncation(self):
        from metrics import full_comparison
        def row(status):
            return dict(status=status,official_em=int(status=="ok"),direct_em=0)
        data={"yun":{"a":row("ok"),"b":row("truncated"),"c":row("overflow")}}
        scores = full_comparison({"2_L4":data,"2_L0":data})["yun"]["l4_input_fit"]
        self.assertEqual(scores["ids"],["a","b"])
        self.assertEqual(scores["formats"]["2_L4"]["scores"]["official_em"]["rate"],0.5)

    def test_legacy_full_and_option_a(self):
        from tempfile import TemporaryDirectory
        from dataclasses import asdict
        import lineage
        key = "live_20261219T011847_0123456789"
        plan = cfg.plan("2",False)[0]
        dev = {"yun":{"A":{}}, "icg":{str(i):{} for i in range(12)}}
        with TemporaryDirectory() as tmp, patch.object(lineage,"OUT",Path(tmp)):
            root = Path(tmp)/key
            root.mkdir()
            run.save(root/"config.json",dict(plan=list(map(asdict,plan)),model=cfg.MODEL,data={},
                      allow_sd_derivation=False,dry_run=False,ctx_size=32768,max_tokens=4096,exp2_input_mode="full"))
            for trial in plan:
                folder = root/("2_"+trial.name)
                folder.mkdir()
                run.lines(folder/"predictions.jsonl",(dict(model=cfg.MODEL,thinking="low",context_sha256="abc",
                     dry_run=False,question_id=q,benchmark=bench,official_em=0,strict_em=0,
                     status="overflow" if trial.name=="L4" and bench=="icg" else "ok")
                     for bench in dev for q in dev[bench]))
            with patch.object(cfg,"F_STAR","L0"):
                args,runs,_ = run.arguments(["--experiment","3","--execute","--parent-run",key])
                with self.assertWarnsRegex(RuntimeWarning,"Option A"):
                    meta,_ = lineage.validate(args,runs,{},dev)
                self.assertEqual(meta["full_l4_overflow"],12)
                with self.assertRaises(ValueError):
                    lineage.validate(args,runs,{"changed":"dataset"},dev)
                (root/"2_L4"/"predictions.jsonl").write_text("",encoding="utf8")
                with self.assertRaisesRegex(ValueError,"Incomplete"):
                    lineage.validate(args,runs,{},dev)

    def test_rule_one(self):
        with self.assertRaises(ValueError):
            icg.assert_no_sd_derivation({"allow_sd_derivation":True})


if __name__ == "__main__":
    unittest.main()
