import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import report_api as app
import transport as api


def vertex():
    return dict(modelVersion="gemini-4-neon",usageMetadata=dict(promptTokenCount=20,
        totalTokenCount=37,thoughtsTokenCount=12),candidates=[dict(finishReason="STOP",
        content=dict(parts=[dict(text='{"a":1}')]))])


class TestAPI(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)/"db"
        auth=patch.object(api,"credentials",return_value="mock")
        auth.start()
        self.addCleanup(auth.stop)
        send=patch.object(api,"send",return_value=vertex())
        self.send=send.start()
        self.addCleanup(send.stop)

    def ledger(self,cap=api.UNIT):
        ledger=api.Ledger(self.path,"vertex",cap)
        self.addCleanup(ledger.db.close)
        return ledger

    def test_budget(self):
        with self.assertRaisesRegex(RuntimeError,"budget stop"):
            self.ledger(50).request("a",{})
        self.send.assert_not_called()

    def test_resume(self):
        first=self.ledger()
        row=first.request("a",{})
        self.assertEqual(first.spent(),20*30+17*150)
        self.assertEqual(row,self.ledger().request("a",{}))
        with self.assertRaisesRegex(RuntimeError,"drift"):
            first.request("a",dict(changed=True))
        self.send.assert_called_once()

    def test_timeout(self):
        self.send.side_effect=TimeoutError()
        with self.assertRaises(TimeoutError):
            self.ledger().request("a",{})
        for slot in ("a","b"):
            with self.assertRaisesRegex(RuntimeError,"Unresolved"):
                self.ledger().request(slot,{})
        self.send.assert_called_once()

    def test_bad_usage(self):
        del self.send.return_value["usageMetadata"]
        for _ in range(2):
            with self.assertRaises(KeyError):
                self.ledger().request("a",{})
        self.send.assert_called_once()

    def test_options(self):
        messages=[dict(role="system",content="test"),dict(role="user",content="question")]
        body=api.payload("deepseek",messages,{"type":"object"},"json")
        self.assertEqual(body["reasoning_effort"],"low")
        self.assertEqual(body["max_tokens"],4096)
        self.assertEqual(body["response_format"]["type"],"json_object")
        self.assertEqual(messages[0]["content"],"test")
        self.assertNotIn("response_format",api.payload("deepseek",messages,{},"yaml"))
        cfg=api.payload("vertex",messages,{},"json")["generationConfig"]
        self.assertEqual(cfg["thinkingConfig"]["thinkingLevel"],"LOW")
        self.assertEqual(cfg["maxOutputTokens"],4096)
        self.assertNotIn("temperature",cfg)
        self.assertNotIn("responseMimeType",api.payload("vertex",messages,{},"yaml")["generationConfig"])

    def test_deepseek(self):
        self.send.return_value=dict(model="deepseek-flash",usage=dict(prompt_tokens=13,
            completion_tokens=70,completion_tokens_details=dict(reasoning_tokens=40)),
            choices=[dict(finish_reason="length",message={"content":"partial"})])
        ledger=api.Ledger(self.path,"deepseek",api.UNIT)
        self.addCleanup(ledger.db.close)
        row=ledger.request("b",{})
        self.assertTrue(row["truncated"])
        self.assertEqual(row["reasoning_tokens"],40)
        self.assertEqual(ledger.spent(),13*3+70*12)

    def test_frozen(self):
        app.freeze(self.path,{"a":1})
        with self.assertRaises(ValueError):
            app.freeze(self.path,{"a":2})

    def test_locked(self):
        with patch.object(app.s.icg,"load_icg_split") as loader:
            with self.assertRaises(ValueError):
                app.gold("locked_70")
            loader.assert_not_called()
        self.send.assert_not_called()

    def test_unauthorized(self):
        with patch.dict(api.os.environ,{"DEEPSEEK_API_KEY":""}):
            with self.assertRaises(RuntimeError):
                original_credentials("deepseek")

    def test_limits(self):
        with self.assertRaises(ValueError):
            self.ledger(26*api.UNIT)
        self.ledger()
        with self.assertRaises(RuntimeError):
            self.ledger(2*api.UNIT)

    def test_gate(self):
        client=app.Client("vertex",app.net.Counter(),self.ledger())
        client.scope=("dev","A","icg","dummy")
        client.index=0
        req=([dict(role="user",content="sample")],{},"json")
        self.assertEqual(client.call(req,budget=1)["status"],"overflow")
        self.send.assert_not_called()
        self.assertEqual(client.call(req)["parsed"],{"a":1})
        self.send.return_value["candidates"][0]["finishReason"]="MAX_TOKENS"
        self.assertIsNone(client.call(req)["parsed"])

original_credentials=api.credentials
if __name__=="__main__":
    unittest.main()

