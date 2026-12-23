"""Dev integration test: archived answers exercise code paths, never report performance."""
from unittest.mock import patch
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import report_api as app

source=app.s.ROOT/"05_outputs/exp1_local_dev/live_20261220T211444_888fc2850d/qwen27b"
saved={}
for plan in "AB":
    for line in (source/plan/"predictions.jsonl").read_bytes().splitlines():
        row=json.loads(line)
        saved[plan,row["question_id"]]=row["calls"]


class Replay:
    def spent(self):
        return 0

    def request(self,slot,body):
        _,plan,bench,q,index=json.loads(slot)
        calls=saved[plan,q]
        raw=(calls[index].get("raw") or "") if index<len(calls) else ""
        return dict(raw=raw,truncated=False,finish_reason="stop",sent_input_tokens=1,
                    prompt_tokens=1,completion_tokens=1,reasoning_tokens=0,elapsed_sec=0)


rank=app.retrieval.rank
with TemporaryDirectory() as tmp, patch.object(app.retrieval,"rank",
        side_effect=lambda a,b,c,d:rank(a,b,c,True)), patch.object(app.api,"send",side_effect=AssertionError):
    root=Path(tmp)
    (root/"config.json").write_text("{}")
    app.evaluate("dev",root/"dev","deepseek",app.net.Counter(),Replay(),False)
    for plan in "AB":
        rows=list(map(json.loads,(root/"dev"/plan/"predictions.jsonl").read_bytes().splitlines()))
        assert len(rows)==120 and sum("official_em" in r for r in rows)==66
        assert sum("strict_em" in r for r in rows)==54
    print("Replay OK")
