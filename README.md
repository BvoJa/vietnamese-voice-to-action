# Vietnamese Voice-to-Action Agent

Speak a Vietnamese command, get multi-step tool calls executed across **147 tools** and **46 simulated applications**. End-to-end pipeline integrating **Gipformer ASR** and **Qwen3.5-4B** (LoRA) with schema validation, cross-step reference resolution, and interactive clarification.

## Stack

| Layer | Choice |
|---|---|
| ASR | Gipformer ASR (fine-tuned on Vietnamese speech) |
| LLM | Qwen3.5-4B + LoRA for structured JSON tool-call generation |
| Tool Catalog | 147 tools across 46 applications (`zaic_tools`) |
| Execution Loop | Argument validation, cross-step reference resolution, interactive `ask` |

## Results

| Metric | Value |
|---|---|
| ASR Validation WER | **14.77% → 7.75%** (after fine-tuning) |
| Public-Test Evaluation Score | **64%** across 634 requests |

- **Public-Test Score** evaluates both tool-call accuracy and final application states across multi-step requests.
- **Validation WER** is measured on the held-out validation split before full-data submission training.

## Layout

```text
src/lifemate/   asr, catalog, prompts, planner, caller, resolvers, runtime,
                scoring, sft, validation, cli
zaic_tools/     46 simulated app modules, executor, schema validation
scripts/        dataset builders, Kaggle runners, evaluation, submission merge
docs/           SFT data mix plan, SWCE, CodeAct notes
src/tests/      unit and pipeline tests
```

## Demo

Live demo: https://vietnamese-voice-to-action.vercel.app

![Demo](assets/demo.png)
