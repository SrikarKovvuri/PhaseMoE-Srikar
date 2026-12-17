"""No model, network, GPU or dataset needed. Run python -m unittest t8_parity.test_gsm."""
import asyncio
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if __package__:
    from .gsm import assess, extract
else:
    from gsm import assess, extract


class Quality(unittest.TestCase):
    def test_numbers(self):
        for response, expected in [
            (r"example \boxed{0} final \boxed{\$1,345}", "1345"),
            (r"\boxed{\frac{3}{2}}", "3/2"), (r"\boxed{-4.50}", "-9/2"),
            (r"\boxed{45\text{ dollars}}", "45"), (r"\boxed{20\%}", "20"),
            ("#### 6", "6"), ("Final answer: 0.750", "3/4"), ("Answer is -0", "0"),
            ("17+1=18", None), (r"\boxed{12", None), ("10/0", None),
            ("1,20", None), (r"\boxed{1+2}", None),
        ]:
            with self.subTest(response=response):
                self.assertEqual(extract(response), expected)

    def test_manifest(self):
        manifest = json.loads(Path(__file__).with_name("gsm_manifest.json").read_text())
        records = manifest["samples"]
        self.assertEqual(len(records), 128)
        self.assertEqual(len(set(s["question_sha256"] for s in records)), 128)
        self.assertFalse(any("question" in s or "answer" in s for s in records))

    def test_generation(self):
        active = peak = 0

        async def generate(prompt, params, request_id):
            nonlocal peak, active
            self.assertEqual(params.temperature, 0)
            self.assertEqual(params.max_tokens, 384)
            self.assertEqual(prompt["prompt_token_ids"], [1])
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            yield SimpleNamespace(outputs=[SimpleNamespace(
                token_ids=[20], finish_reason="length" if request_id == "1" else "stop")])

        def template(messages, **kwargs):
            self.assertFalse(kwargs["enable_thinking"])
            return messages[0]["content"]

        tok = SimpleNamespace(apply_chat_template=template, encode=lambda *a, **k: [1],
                              decode=lambda *a, **k: r"\boxed{20}")
        stubs = {"transformers": SimpleNamespace(AutoTokenizer=SimpleNamespace(
                     from_pretrained=lambda *a, **k: tok)),
                 "vllm.sampling_params": SimpleNamespace(
                     SamplingParams=SimpleNamespace, RequestOutputKind=SimpleNamespace(FINAL_ONLY=2))}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, stubs):
            folder = Path(tmp)
            ids = {str(i): "private content" for i in range(128)}
            records = [dict(id=i, gold="20", question_sha256=hashlib.sha256(q.encode()).hexdigest())
                       for i, q in ids.items()]
            (folder / "gsm_manifest.json").write_text(json.dumps(dict(samples=records)))
            (folder / "gsm_inputs.json").write_text(json.dumps(ids))
            result = asyncio.run(assess(SimpleNamespace(generate=generate), "/tmp/mock", folder=folder))
            self.assertTrue(result["complete"])
            self.assertEqual(result["correct"], 127)
            self.assertEqual(result["truncated"], 1)
            self.assertEqual(peak, 8)
            self.assertNotIn("private content", json.dumps(result))
            self.assertEqual(result["requests"][-1]["tokens"], [20])

