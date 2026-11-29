"""Model loading helpers; the transformers import stays optional."""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lifemate.llm import load_pretrained_model  # noqa: E402


class _Causal:
    @staticmethod
    def from_pretrained(model_name_or_path, **kwargs):
        raise ValueError(
            "Unrecognized configuration class Qwen3_5Config for this kind of "
            "AutoModel: AutoModelForCausalLM."
        )


class _Conditional:
    @staticmethod
    def from_pretrained(model_name_or_path, **kwargs):
        return ("conditional", model_name_or_path, kwargs)


class _Broken:
    @staticmethod
    def from_pretrained(model_name_or_path, **kwargs):
        raise ValueError("bad generation config")


class LoadPretrainedModelTests(unittest.TestCase):
    def _run(self, causal, conditional_present=True):
        fake = types.ModuleType("transformers")
        fake.AutoModelForCausalLM = causal
        if conditional_present:
            fake.AutoModelForImageTextToText = _Conditional
        previous = sys.modules.get("transformers")
        sys.modules["transformers"] = fake
        try:
            return load_pretrained_model("Qwen/Qwen3.5-4B", local_files_only=True)
        finally:
            if previous is None:
                sys.modules.pop("transformers", None)
            else:
                sys.modules["transformers"] = previous

    def test_falls_back_to_multimodal_class(self) -> None:
        got = self._run(_Causal)
        self.assertEqual(got[0], "conditional")
        self.assertEqual(got[1], "Qwen/Qwen3.5-4B")

    def test_other_value_errors_are_not_masked(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self._run(_Broken)
        self.assertIn("bad generation config", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
