# Caller SFT: TypeScript inputs, semantic-weighted CE, validation 200

Caller training uses the 200 IDs in the user-provided `split.txt`. It excludes
those IDs before generating any SFT examples. Missing, duplicate or unknown IDs
fail preprocessing; there is no fallback to the old validation set or a random
split. This split change is intentional and follows the explicit request.
Planner-only training retains its existing validation and ordinary CE behavior.

## Runtime schema invariant

The renderer is `lifemate.catalog.render_tool_schema_ts` in
`src/lifemate/catalog.py`; fallback signatures use `compact_tool_line_ts`.
Neither renderer is changed by this task.

Both paths call `lifemate.prompts.caller_messages(..., schema_style="ts")`:

- Training: `scripts/lifemate_sft.py` calls `sft.build_examples`, then
  `sft.caller_steps` creates each gold step and calls `caller_messages`.
- Inference: `caller.Caller.next_action` calls the same `caller_messages`.

Focused apps in training remain `sample.gold_apps[:top_k]`. Runtime inference
retains its existing focused-app selection. Training targets remain JSON
`call`, `ask` and `finish` actions, not TypeScript calls or interface declarations.
Renderer errors propagate; there is no error handler that substitutes DSL or
JSON Schema. The trainer imports the TS renderer explicitly, so an old source
bundle lacking it fails before training.

Tests construct real builder examples for all three actions, spy on the runtime
TS renderer and prohibit calls to the legacy DSL renderers. They also compare
training prompts with runtime prompts and check tool/parameter names,
required/optional fields, alternatives, nested objects, arrays, enums and
supported constraint comments.

## Semantic weights

`src/lifemate/sft_loss.py` contains the configurable `SemanticWeights` defaults:

| Segment | Weight |
|---|---:|
| Action value | 2.0 |
| Tool identifier; app identifier for `need_app` | 2.0 |
| Argument keys, including names in `ask.params` | 1.5 |
| Argument scalar values, recursively inside objects and arrays | 2.0 |
| JSON structural content | 0.75 |
| Appended EOS | 1.0 |
| Prompt and padding | 0.0 |

Weights can be changed through the `SEMANTIC_WEIGHTS = SemanticWeights(...)`
constant in the trainer. All configured semantic weights must be finite and
positive. EOS uses its configured default of 1.0.

The gold JSON is parsed and reconstructed using the existing compact,
`ensure_ascii=False` serialization. Reconstruction must match the target exactly.
Semantic spans come from that structured traversal, not regex searches. Outer
JSON keys, container punctuation and string delimiters are structural. Escaped
string contents retain their semantic role.

For fast tokenizers, each token receives the overlap-length-weighted average of
its semantic character spans. Offset token IDs must exactly match the actual
target IDs already selected by the trainer. Slow byte-BPE tokenizers use UTF-8
byte overlap instead, and must reconstruct the exact original JSON bytes.
Unsupported or unreliable alignment raises an error; it never assigns uniform
weights as a fallback.

Prompt labels remain `-100`. Prompt weights are zero, including every token of
the TypeScript tool schemas. Target token IDs, JSON serialization and labels
remain unchanged, and EOS is appended exactly as before.

## Loss and configuration

The default is:

```bash
LIFEMATE_CALLER_LOSS=swce
```

For every example, causal token CE is unreduced and computed in FP32:

```python
loss_i = (valid_weights * token_ce).sum() / (valid_weights.sum() + 1e-8)
loss = loss_i.mean()
```

The optimized branch keeps `T+1` logits: the last prompt position predicts the
first target token, and the last JSON position predicts EOS. The full-logits
fallback uses the normal causal shift with the same semantic weights. It does
not use `outputs.loss` while SW-CE is active.

`LIFEMATE_CALLER_LOSS=ce` retains the previous CE branches. Non-Caller examples
also retain ordinary CE. The tests execute the trainer's actual loss branches
on a small CPU LoRA model and compare losses and LoRA gradients between full
and optimized logits. They verify gradient accumulation still divides by the
existing `GRAD_ACCUM`, CE numerical equivalence, per-example normalization,
padding masking, and finite FP16/BF16 losses and gradients.

No changes are made to LoRA settings, optimizer, scheduler, accumulation,
checkpoint/resume, JSON decoding, inference behavior or derivability filtering.
The final partial accumulation window now synchronizes DDP gradients and rescales
them by `GRAD_ACCUM / actual_microbatches` after unscaling, before clipping.
For this run, 1,957 microsteps per rank produce 245 optimizer updates; the last
update averages five microbatches per rank instead of dropping them.

## Caller length cutoff

Caller preprocessing now keeps examples with at most 4,587 total tokens and
drops examples with 4,588 or more, in both `swce` and `ce` modes. This implements
the requested P95 threshold of 4,587.90: token counts are integers, so an example
exceeds that threshold exactly when it has at least 4,588 tokens. No example is
truncated. Total length includes prompt, JSON target and appended EOS.

The 80 examples rejected by the existing derivability filter remain excluded;
of the remaining 4,122, the new cutoff keeps 3,915 and drops 207 (5.02%).
The constant is `CALLER_MAX_LEN` in the trainer and is recorded as
`caller_length_limit` in its report. `LIFEMATE_MAX_LEN` continues to control
non-Caller examples only. History/trace rendering is unchanged. GPU memory
usage has not been measured for this change.

For the next Kaggle run, point to the supplied split explicitly:

```bash
LIFEMATE_TASKS=caller \
LIFEMATE_CALLER_LOSS=swce \
LIFEMATE_VALIDATION_IDS_FILE=/kaggle/working/Pipeline/split.txt \
LIFEMATE_EVAL_N=200 \
python /kaggle/working/Pipeline/scripts/lifemate_sft.py
```

Use the current BvoJa source package, including `sft_loss.py`, and attach the
original training data plus all 200 validation environment states for evaluation.
The older planner-only bundle with 100 states is not sufficient for this eval.
No GPU training is launched by the tests or preflight.

## CPU preflight

`reports/caller_swce_preflight_2026-11-04/summary.json` records verification with
the real Qwen3.5 tokenizer, revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`:

- 1,345 training samples and 200 held-out samples.
- 4,202 raw caller examples; unchanged derivability filtering removes 80.
- All 4,122 remaining examples pass target-ID and weight alignment checks.
- The initial capped preflight found 2,702 examples at or below 3,584 tokens and
  1,420 above it. That historical result is not the current retention policy.
- Before length filtering: 4,122 examples, comprising 2,777 `call`, 1,156 `finish`, 189 `ask`.

`token_length_summary.json` records the current complete token distribution;
`token_lengths.csv` lists each sample ID, step, action, prompt length, target/EOS
length and total length. Tokens are counted with the actual trainer chat template
and the real Qwen3.5 tokenizer. Total length ranges from 1,747 to 5,966 tokens,
with mean 3,350.04, median 3,266, P95 4,587.90 and P99 5,062.79. All sequences
are included in this length inventory; 1,420 (34.45%) exceed the former cap.
The current `token_cutoff_4587_summary.json` records 3,915 retained examples:
2,644 `call`, 1,094 `finish`, 177 `ask`. It drops 133 `call`, 62 `finish`, 12 `ask`.

`schema_example.ts` and `example_target.json` in that directory come from a
retained, real Caller example. Longer examples were not truncated or silently
changed. No model weights or GPU training were used in this preflight.

Run CPU tests with the project's torch dependency installed:

```bash
PYTHONPATH=src python -m unittest discover -s src/tests -v
```

Set `LIFEMATE_TEST_TOKENIZER` to a local Qwen3.5 tokenizer directory to also run
the real-tokenizer test. Without PyTorch, gradient tests explicitly skip rather
than claiming to verify numerical behavior.

## Kaggle notebook and private dataset

- Dataset: `lhgbao/lifemate-caller-ts-swce-val200`.
- Notebook: `lhgbao/lifemate-caller-ts-swce-val200-sft`.
- Owner: `lhgbao`; execution versions are submitted by collaborator `solitudeshu`.
- Both resources remain private. `solitudeshu` has Editor access; Viewer access
  allowed listing dataset files but the first submitted execution could not mount it.
- Build with `PYTHONPATH=src python scripts/build_caller_dataset.py`.
  The ignored `kaggle/caller_bundle/` contains only the upload archive and metadata.
- The archive includes current Python source, audited Caller JSONL examples,
  original train rows/catalog, tool simulator, `split.txt`, and exactly 200 held-out
  environment states. It contains no credentials or audio.
- Notebook checks every packaged file checksum, runs the Caller SW-CE tests,
  trains one epoch on T4 x2, and evaluates 100 validation samples per rank.
  Real-tokenizer tests remain part of local preflight; the notebook's optional
  local-tokenizer test skips unless `LIFEMATE_TEST_TOKENIZER` is supplied.
- Evaluation uses the Caller adapter only for Caller; Planner uses the same
  backend with its adapter disabled through the existing `AdapterView`.
- Adapter ZIP and `sft_report.json` / `dev_report.json` remain notebook outputs.

### All-linear Caller run

Caller now uses `target_modules="all-linear"`, r=16, alpha=32, dropout=0.05,
bias="none". The pinned Qwen3.5 config with PEFT 0.21.2 / Transformers 5.22.1
has 248 adapted modules and 32,464,896 trainable parameters. This includes all
five linear projections in each of the 24 Gated DeltaNet layers, all three MLP
projections in each of 32 layers, and all four attention projections in each of
eight full-attention layers. Embeddings, lm_head, norms, and conv1d are excluded.
The actual GPU model logs every attached module and its trainable count before
training; the report preserves this list. The notebook asserts 248 modules,
32,464,896 trainable parameters, 1,957 microsteps and 245 optimizer updates.

### Version6: microbatch 2, accumulation 4

Version5 is cancelled and Version6 starts fresh from the pinned base model,
with no resume adapter. Each GPU processes two examples per forward pass and
accumulates four microbatches; two-GPU effective batch size remains 16 examples.
Left padding uses pad token IDs, attention mask 0, labels -100 and loss weights 0.
A shared target tail keeps every target in the batch; SW-CE remains normalized
per example, then averaged. Loss is scaled by actual batch size so the final
singleton is not overweighted. Each rank has 1,957 examples, 979 microsteps,
and 245 optimizer updates. The final window contains batches of 2, 2 and 1
examples per GPU; it synchronizes and averages over five examples per rank.
The notebook checks the actual microbatch and accumulation settings in its report.

### AMP update accounting

With one optimizer and one GradScaler, the trainer compares get_scale() before
step/update and after update. There are no custom update(new_scale) calls.
The scheduler advances only when the scale stays constant or grows. A lower
scale records a skipped update; gradients are cleared in either case.
Each log/report records optimizer_attempts, successful_updates, skipped_updates,
grad_scale and learning_rate. Update logs also include pre-clipping grad_norm,
grad_norm_finite, loss_finite and nonfinite_loss_microsteps. Every skipped
attempt is logged immediately. Non-finite loss/norm values are emitted as null,
with explicit finite flags, rather than NaN/Infinity JSON values.
The existing step/steps fields remain attempt counts. Epoch length, checkpoint
cadence and stop conditions are unchanged; 245 attempts may contain fewer than
245 successful updates. The final report exposes the actual counts.
A scheduler warning alone does not prove an AMP skip. Historical runs did not
record scale changes, so their skipped-update counts remain unknown.
CPU tests execute the trainer's actual update block using real GradScaler,
optimizer and scheduler: finite update, injected overflow, finite recovery,
scale growth, disabled scaling, and final partial accumulation are verified.

### Version7

Version7 returns to microbatch 1/GPU and accumulation 8 on T4 x2, with effective
batch size 16. It starts fresh from the pinned base model, keeps all-linear
LoRA and TypeScript/SW-CE inputs, and includes the AMP update-accounting fix.
The one-epoch plan is 1,957 microsteps per rank and 245 optimizer attempts;
successful and skipped updates are reported separately. Validation remains 200
held-out samples across two ranks. Live-log defaults now select Version7.
