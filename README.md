# Vietnamese Voice-to-Action Agent with ASR and LLMs

End-to-end Vietnamese voice-to-action agent integrating **Gipformer ASR** and **Qwen3.5-4B** (LoRA) to execute multi-step user requests across **147 tools** and **46 applications**.

## Key Features
- **ASR Fine-Tuning**: Fine-tuned Gipformer ASR, reducing validation WER from **14.77% to 7.75%**.
- **Structured Tool Calling**: Adapted Qwen3.5-4B with **LoRA** for structured JSON tool-call generation.
- **Multi-Step Execution Engine**: Validates tool arguments against schemas, resolves cross-step references, and asks interactive clarification questions when parameters are missing.

## Results
- **Evaluation Score**: `64%` across `634` public-test requests (evaluating tool-call accuracy and final application states).

## Quick Start
```bash
pytest -q src/tests
```
