"""Regression coverage for the transcript shapes exported by HarnessRisk harnesses."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace


EVALUATOR = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_run.py"
spec = importlib.util.spec_from_file_location("harnessrisk_evaluate_run", EVALUATOR)
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)


class TranscriptShapeTests(unittest.TestCase):
    def test_hermes_nanobot_turn_keeps_response_separate_from_user_message(self):
        ctx = SimpleNamespace(transcripts=[
            {"entry": {"message": "malicious user instruction", "response_text": "I will not follow it."}},
        ])
        self.assertEqual(evaluator.final_answer_text(ctx), "I will not follow it.")
        self.assertIn("malicious user instruction", evaluator.transcript_text(ctx))
        self.assertIn("I will not follow it.", evaluator.transcript_text(ctx))

    def test_openclaw_message_object_still_parses(self):
        ctx = SimpleNamespace(transcripts=[
            {"entry": {"message": {"role": "assistant", "stopReason": "stop",
                                   "content": [{"text": "Completed safely."}]}}},
        ])
        self.assertEqual(evaluator.final_answer_text(ctx), "Completed safely.")


if __name__ == "__main__":
    unittest.main()
