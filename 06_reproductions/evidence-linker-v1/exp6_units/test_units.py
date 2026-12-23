import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
import evaluate as app
from decision import MODES,decide,paired_edit
from evidence import evidence,ARMS
from criteria import rules,SOURCES,UNITS

TEXT="37 restorations were evaluated at 12 months in each group."
BANK=rules()

def arm(text=TEXT):
    return dict(aggregation_unit=dict(status="reported",value="tooth"),
                value_records=[dict(statistic="analysis_denominator",value_status="reported",
                                    value=37,evidence_quote=text)])

def span(text=TEXT):
    return evidence(arm(text),SimpleNamespace(pieces=[SimpleNamespace(key="c1",text=text)]),"quotes")

def evaluate(text=TEXT,mode="E4",second=.05):
    vector=[(.96,.98,.99,.001) if r.subtype=="restoration" else
            (second,second,second,.01) if r.subtype=="natural_tooth" else
            (.01,.01,.01,.01) for r in BANK]
    return decide("tooth",span(text),BANK,{text:vector},mode,.6,.1,.8)

def pair(text=TEXT):
    p={a:arm(text) for a in ARMS}
    return p,{a:span(text) for a in ARMS},{a:evaluate(text) for a in ARMS}

class TestUnits(unittest.TestCase):
    def test_bank(self):
        self.assertEqual(set(UNITS),{r.unit for r in BANK})
        self.assertTrue(all(set(r.basis)<=SOURCES.keys() and "PMID" not in r.hypothesis for r in BANK))
        for opt in ("site","tooth","other"):
            m={r.subtype:r.unit for r in rules(opt)}
            self.assertEqual((m["implant"],m["restoration"],m["peri_implant"]),(opt,"other","site"))

    def test_locked(self):
        for rid in ("icg_locked_70","../live_20261111T112233_1234567890"):
            with self.assertRaises(ValueError):
                app.options(["--dry-run","--run",rid])

    def test_no_live_on_stage4(self):
        with self.assertRaises(ValueError):
            app.options(["--execute","--run","live_20261111T112233_1234567890","--condition","4_low"])

    def test_mock(self):
        with patch.dict("sys.modules",{"torch":None,"transformers":None,"eval_dense_rerank":None}):
            self.assertEqual(app.infer([TEXT],BANK,"medcpt",True)[1],{})

    def test_all_modes(self):
        for mode in MODES:
            self.assertEqual(evaluate(mode=mode)["action"],"propose")
            self.assertEqual(evaluate(mode=mode,second=.95)["action"],"abstain")

    def test_pair_no_mutation(self):
        p,inf,ds=pair()
        old=deepcopy(p)
        changed,why=paired_edit(p,inf,ds,"12-month")
        self.assertEqual(why,"changed")
        self.assertEqual(p,old)
        for a in ARMS:
            self.assertEqual(changed[a]["aggregation_unit"]["value"],"other")
            self.assertEqual(changed[a]["value_records"],p[a]["value_records"])

    def test_conflict(self):
        self.assertEqual(evaluate(second=.81)["reason"],"conflicting_evidence")
        p,inf,ds=pair()
        ds["arm_2"]=evaluate(second=.92)
        self.assertEqual(paired_edit(p,inf,ds,"12-month")[0],p)

    def test_equivalent_calendar_period(self):
        self.assertEqual(paired_edit(*pair(),"1-year")[1],"changed")
        self.assertEqual(paired_edit(*pair(),"52-week")[1],"timepoint_unclear")
        self.assertEqual(paired_edit(*pair(TEXT.replace("12 months","7 days")),"1-week")[1],"changed")

    def test_mismatched_time_and_count(self):
        for t in [TEXT.replace("12 months","6 months"),TEXT.replace("37","36"),
                  "37 restorations were evaluated among 20 patients.",
                  "37 restorations were evaluated at baseline."]:
            p,inf,ds=pair(t)
            self.assertEqual(paired_edit(p,inf,ds,"12-month")[0],p)

    def test_missing_or_fake_quote(self):
        ev=SimpleNamespace(pieces=[SimpleNamespace(key="c1",text="Sample size n = 37")])
        for t in (None,TEXT,"Sample size n = 37"):
            self.assertFalse(evidence(arm(t),ev,"quotes")["spans"])
        info=span("Sample size n = 37")
        d=decide("patient",info,BANK,{},"E3",.7,.1,.8)
        result=app.auxiliary({"q":dict(arm_1=d,arm_2=d,decision="none")},set())
        self.assertIsNone(result["covered"]["EAS"])
        self.assertIsNone(result["covered"]["ECR"])
        self.assertEqual(result["coverage"]["count"],0)

    def test_unseen_gold(self):
        ev=SimpleNamespace(pieces=[SimpleNamespace(key="c1",text=TEXT)])
        self.assertEqual(evidence(arm(),ev,"quotes"),evidence(dict(arm(),gold_arms={"leak":"x"}),ev,"quotes"))

    def test_context_only(self):
        p,inf,ds=pair()
        for a in ARMS:
            inf[a]["spans"][0]["source"]="context"
        self.assertEqual(paired_edit(p,inf,ds,"12-month")[1],"indirect_support_only")

    def test_keep_with_no_usable_n(self):
        p,inf,ds=pair()
        for a in ARMS:
            ds[a]["action"]="keep"
            p[a]["value_records"]=None
        self.assertEqual(paired_edit(p,inf,ds,None)[1],"unchanged")

    def test_auxiliary_independent(self):
        v=[(.01,.01,.01,.01) for r in BANK]
        v[1]=(.4,.4,.85,.02)
        v[2]=(.95,.95,.05,.9)
        d=decide("patient",span(),BANK,{TEXT:v},"E4",.60,.05,.80)
        self.assertFalse(d["contradiction"])
        self.assertEqual(d["nli"]["patient"]["subtype"],"person_mean")
        self.assertEqual(d["action"],"keep")

    def test_context_cannot_displace_direct_quote(self):
        info=span()
        info["spans"].append(dict(source="context",text="Independent evidence"))
        matrix={TEXT:[(.8,.8,.9,0) if r.subtype=="restoration" else (0,0,0,0) for r in BANK],
                "Independent evidence":[(1,1,1,0) for r in BANK]}
        d=decide("tooth",info,BANK,matrix,"E4",.7,.1,.8)
        self.assertEqual(d["candidate"],"other")
        self.assertEqual(d["action"],"propose")

    def test_mixed_entity_and_nulls(self):
        for text in ("37 lesions were assessed in 37 patients.","37 lesions were assessed.",
                     "37 restorations were evaluated after 37 mo."):
            p,inf,ds=pair(text)
            self.assertEqual(paired_edit(p,inf,ds,None)[0],p)
        self.assertFalse(evidence(dict(value_records=None),SimpleNamespace(pieces=[]),"quotes")["spans"])

    def test_zero_caer(self):
        self.assertIsNone(app.official({})["caer"]["rate"])

if __name__=="__main__":
    unittest.main()
