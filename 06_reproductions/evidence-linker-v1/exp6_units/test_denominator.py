import unittest
from denominator import audit,inspect,decide,table_lines

class Checks(unittest.TestCase):
    def test_inversion(self):
        from denominator import possible_inversion
        counts=inspect("14 patients contributed 28 eyes","Arm A","Arm B","pain","1-day")["counts"]
        self.assertTrue(possible_inversion(counts,28,"patient"))
        self.assertFalse(possible_inversion(counts,14,"patient"))
        self.assertFalse(possible_inversion(counts,28,"eye"))
        self.assertFalse(possible_inversion(counts,14,"site"))
        self.assertFalse(possible_inversion(counts+[(28,"patient")],28,"patient"))

    def test_pairs(self):
        for label,phrase,n,unit,expected,shared in [
            ("bilateral","14 eyes were analyzed. Each patient contributed one eye to each arm",14,"eye","agree","all"),
            ("bilateral_total","14 eyes were analyzed. Each patient contributed one eye to each arm",28,"patient","conflict","all"),
            ("parallel","14 eyes were analyzed. One eye per patient in parallel groups",14,"patient","unknown","none"),
            ("parallel_wrong","14 eyes were analyzed. One eye per patient in parallel groups",19,"eye","conflict","none"),
            ("dropout","11 patients were analyzed",11,"patient","agree","unknown"),
            ("allocated","14 patients were randomized",14,"patient","unknown","unknown"),
            ("implant","28 implants were evaluated",28,"site","agree","unknown"),
            ("multiple","28 implants in 14 patients were evaluated",28,"site","unknown","unknown"),
            ("partial","8 eyes were assessed. Some patients contributed to both arms",8,"eye","agree","partial"),
            ("partial_missing","8 eyes enrolled. Some patients contributed to both arms",8,"eye","unknown","partial"),
            ("known","14 eyes were assessed",14,"eye","agree","unknown"),
            ("total","28 eyes and 14 patients were enrolled",14,"eye","unknown","unknown")]:
            with self.subTest(label):
                x=inspect("Arm A haze at 1 week: "+phrase,"Arm A","Arm B","haze","1-week")
                y=decide([x],n,unit)
                self.assertEqual((y["verdict"],y["shared"]),(expected,shared))

    def test_scope(self):
        for phrase in ("14 of 20 eyes","14 out of 20 eyes","14/20 eyes","14–20 eyes"):
            self.assertFalse(inspect("A haze 1 week "+phrase+" analyzed","A","B","haze","1-week")["direct"])
        self.assertTrue(inspect("Each patient contributed one eye to each arm. A haze week 1 n = 14 eyes analyzed","A","B","haze","1-week")["direct"])
        self.assertFalse(inspect("A haze week 1 n = 14 analyzed","A","B","haze","1-week")["direct"])
        for text in ["B haze 1 week 12 eyes analyzed","A haze 2 weeks 12 eyes analyzed",
                     "A pain 1 week 12 eyes analyzed","A and B haze 1 week 12 eyes analyzed",
                     "A haze 1 week 12 eyes not analyzed"]:
            self.assertFalse(inspect(text,"A","B","haze","1-week")["direct"])

    def test_table(self):
        import json
        table={"caption":{"text":"haze at 1 week"},"notes":[{"text":"12 eyes assigned"}],
               "grids":[{"rows":{"0":[[1,"th","Arm A",1,1],[2,"th","Arm B",1,1]],
                                 "1":[[0,"td","analyzed",1,1],[1,"td","14 eyes",1,1],[2,"td","9 eyes",1,1]]}}]}
        a=dict(arm_name="Arm A",aggregation_unit={"value":"eye"},value_records=[
            dict(statistic="analysis_denominator",value_status="reported",value=14,evidence_quote="made up")])
        out=audit([("t",json.dumps(table))],a,"Arm B","haze","1-week")
        self.assertEqual(out["D0"]["verified"],0)
        self.assertEqual(out["D1"]["verdict"],"unknown")
        self.assertEqual(out["D2"]["verdict"],"agree")

    def test_cropped(self):
        q="A haze 1 week 14 eyes analyzed"
        a=dict(arm_name="A",aggregation_unit={"value":"eye"},value_records=[
            dict(statistic="analysis_denominator",value_status="reported",value=14,evidence_quote=q)])
        for prefix in ("B and ","Not "):
            out=audit([("p",prefix+q)],a,"B","haze","1-week")
            self.assertEqual(out["D1"]["verdict"],"unknown")
            self.assertEqual(out["D2"]["verdict"],"unknown")
