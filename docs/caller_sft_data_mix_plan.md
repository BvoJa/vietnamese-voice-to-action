# Plan: expand Caller SFT to 55/15/10/10/10 without dropping existing examples

## Objective and preserved baseline

Keep every one of the **3,915 existing examples after the approved 4,587-token
cutoff**, with messages and targets unchanged. Include train_1753/step2/finish,
which the earlier odd-sized DDP partition omitted; do not use 3,914 as the base.
Keep the existing 1,345 training source samples and exclude all 200 split.txt
validation IDs and their derived states from generation and training.

Final proportions are by **step-level decision example**, not by trajectory,
action name alone, tokens, or number of source requests:

| Group | Exact proportion |
|---|---:|
| Standard Calls | 55% |
| Finish Terminal | 15% |
| Negative / Out-of-Scope | 10% |
| Missing Arguments | 10% |
| Edge Cases & Recovery | 10% |

No downsampling or replacement of old examples. New examples must pass checks
before counting toward quotas. No GPU training or publication is part of this plan.

## 1. Label existing examples before fixing generation quotas

Add group/subtype metadata outside the model messages; do not change old inputs
or targets. Every example receives exactly one main group. Secondary tags may
overlap. Use these definitions and decision order:

1. **Edge Cases & Recovery:** the target decision specifically responds to a
   relevant empty result, a failed tool, a condition branch, or inadequate focus
   requiring recovery. The mere presence of an empty list or rain:false somewhere
   in history does not qualify. A routine successful request with a condition in
   its wording remains standard unless that decision is the edge/recovery branch.
2. **Negative / Out-of-Scope:** current execution trace is empty and finish is
   appropriate because the request is chitchat, explicitly cancelled, unsupported,
   or outside available installed tools. An actionable command such as "hủy báo
   thức" is not a cancellation negative. Condition-false examples go to Edge.
3. **Missing Arguments:** ask targets a field genuinely required for the intended
   operation, including one-of alternatives and context-dependent requirements;
   the missing information cannot be uniquely recovered from request/history or
   available read/search tools. An ask after an empty-result recovery may instead
   belong to Edge under rule1.
4. **Finish Terminal:** finish is correct because the requested work is complete,
   including completion evidenced by history. Do not infer completion only from
   being the final record of a gold trajectory. Unfulfilled multi-intent tasks
   must not get terminal labels.
5. **Standard Calls:** normal read/write next-action decisions outside the above
   categories, with arguments grounded in the request, context or earlier results.

Ambiguous labels require review. Do not force the wrong group to meet a quota.
If an existing target appears incorrect, retain it, flag the issue in the audit,
and do not silently change it. The promise to retain all data does not establish
that all labels are semantically correct.

Outputs: existing_group_labels.csv, label_review.json, group_counts.json and
an immutable manifest of (example ID, prompt hash, target hash, original order).
Current early-finish97 is only an upper bound on negatives. Some may be Edge or
Terminal. Current call2644 and terminal997 also include possible Edge decisions.

## 2. Compute the minimum exact expanded size

Let C, F, N, A, E be the final labeled counts of existing Standard, Terminal,
Negative, Ask and Edge examples. Set:

```text
# H is the Hard Argument Grounding subset of existing Standard count C.
k = max(ceil((C-H)/9), ceil(H/2), ceil(F/3), ceil(N/2), ceil(A/2), ceil(E/2))
final_total = 20 * k
final_counts = (11*k, 3*k, 2*k, 2*k, 2*k)
standard_split = (ordinary=9*k, hard_grounding=2*k)
new_counts = final_counts - existing_counts
```

This is the smallest exact dataset satisfying all five proportions while keeping
every existing example. All new_counts are nonnegative. Increase k if quality
review reassigns categories or any existing category exceeds its proposed quota;
never solve that problem by deleting or relabeling examples incorrectly.

### Provisional budget, not final semantic counts

A useful planning target is **6,660 examples**, requiring **2,745 new examples**:

| Group | Final count at N=6,660 | New examples after labeling |
|---|---:|---:|
| Standard | 3,663 | 3,663 − C |
| Terminal | 999 | 999 − F |
| Negative | 666 | 666 − N |
| Ask | 666 | 666 − A |
| Edge | 666 | 666 − E |

The action/step proxy (2644,997,97,177,0) would produce additions
(1019,2,569,489,666), totaling2745. **This is a budget illustration, not an
assertion that all97 early finishes are negative or that existing Edge coverage
is zero.** Semantic classification can move examples between these counts and
can change the minimum total. For example, already-complete Step1 samples may
increase F, and many validated Edge examples may increase E. Freeze exact counts
only after phase1. If using6,660, verify C-H<=2997, H<=666, F<=999 and N,A,E<=666 first.
The hard subgroup can increase the minimum size;6,660 is not a committed final total.

## 3. Generate only the missing decision snapshots

Use training-split contexts and reviewed training trajectories as seeds. Change
entities, dates, amounts, installed-app sets and requests with coherent simulator
state. Do not copy validation requests, entity mappings or outcomes into new data.
Preserve the runtime TypeScript renderer, exact tool/parameter names and JSON
action contract. No legacy DSL/JSON Schema fallback.

Generate a complete, replayable scenario for provenance, then export only the
new decision snapshots needed by the quotas. Do not automatically export every
new trajectory step: that would create excess terminal examples. Keep the full
synthetic trajectory in an audit record even when some steps are not selected
for training. This selection applies only to new data; all old examples remain.

### Standard Calls: fill 3,663 − C in the provisional budget

- Read before write; distinguish the entity types contact/account/beneficiary/chat.
- Bill payment versus bank transfer; automatic rule versus immediate device action.
- Complete multiple requested actions, including cross-app dependencies.
- Read/history-grounded dates, units and values; copy real result IDs exactly.
- Fields and one-of alternatives must match the runtime schema.

Produce varied simulator-consistent states, not only paraphrases with fixed IDs.
The provisional proxy suggests about1,019 new standard snapshots, but the final
number grows if existing call snapshots are assigned to Edge.

### Finish Terminal: fill 999 − F only

- All requested actions are already complete; the next action is finish.
- Read-only requests have received the requested data and need no extra writes.
- After several intents, confirm none is left before creating a terminal target.

Do not generate a large standalone terminal batch; this group is already large.
Use only the required terminal snapshots from generated scenarios.

### Negative / Out-of-Scope: fill 666 − N

Suggested final subtype mix for the provisional666 negative records:

| Subtype | Target count including existing |
|---|---:|
| Explicit cancellation, including corrections in the same utterance/history | 266 |
| Required app or operation unavailable in the installed tool set | 200 |
| Chitchat/thanks/greetings requiring no tool | 133 |
| Other out-of-scope or invalid requests with no valid executable action | 67 |

Subtract verified existing subtype counts before generating. Preserve earlier
completed history state; cancel only pending work. Include confusing positives
in Standard so "hủy lịch" does not become a blanket finish trigger.
If existing subtype counts exceed this suggested subdivision, revise the
subdivision while preserving the negative group total and all old examples.

### Missing Arguments: fill 666 − A

Create a coverage matrix over time/date, amount/quantity, recipient/destination,
ambiguous entities and multiple missing fields. Balance ask-at-Step1 with
ask-after-lookup. Prefer augmenting undercovered cells rather than duplicating
existing phone/contact ambiguity.

For each proposed ask, record:

- Which intended tool and exact parameter names are missing.
- Whether required directly, through one-of, or by the specific intended action.
- Which request/context/history values and available lookup tools were checked.
- Why a lookup cannot uniquely supply the missing value.

Generate contrastive scenarios with observable evidence changed: if a phone
number is already present, call rather than asking for contact_id; if a unique
lookup exists, supervise the lookup first. Do not use different targets for the
same rendered prompt without a principled, recorded distinction.

### Edge Cases & Recovery: fill 666 − E

Suggested final subdivision of provisional666 Edge records:

| Subtype | Target count including existing |
|---|---:|
| Empty-result handling: reformulate lookup, ask when truly unresolved, or finish | 200 |
| Tool failure: repair arguments/references, bounded retry or safe stop | 166 |
| Relevant false/alternative condition branch: avoid writes on unmet conditions | 166 |
| Missing/wrong focus: load the required app or use a valid fallback read | 134 |

Existing structural candidates are not automatically included:122 examples have
an empty array in current trace and48 rain:false, but relevance needs review.
Training currently has no ok:false/error gold trajectories, so that subtype
requires new scenarios.

Prefer errors produced by the actual simulator. If a transient failure is not
implemented by that simulator, use a clearly marked diagnostic fault-injection
fixture with documented result format and provenance; do not claim it is a
native runtime outcome. Never paste an error into a prompt while keeping a gold
target that assumes success. A previously failed call belongs in prompt/trace;
the supervised target must be the valid next repair/retry/ask/finish decision.

Focus variants must use caller_messages with runtime TypeScript schemas. Produce
need_app targets only where inspecting the unavailable focused schema is needed;
use a direct fallback tool when runtime policy already permits selecting it.
After need_app, replay the app-load transition and render the next snapshot with
its actual updated focus. Do not invent unsupported actions or error fields.

## 4. Validation gates for every new example

1. Exactly one assistant JSON action; valid call/ask/need_app/finish fields.
2. Prompt generated by the actual runtime TS renderer; no renderer failure fallback.
3. Trace contains only prior observations; no future/gold-state leakage.
4. Entity IDs have field-level provenance, including history where appropriate;
   string appearance alone is insufficient.
5. Replay read/write outcomes in the appropriate simulator/marked fault fixture.
   Check postconditions and that no unintended state change is introduced.
6. Semantic review for negative scope, terminal completeness, ask necessity and
   the intended recovery branch. Simulator success alone is insufficient.
7. Exact target token IDs; prompt labels=-100/weights0; EOS weighting preserved.
8. Total length<=4,587 with the pinned Qwen tokenizer; regenerate new oversized
   examples rather than dropping old examples or silently truncating context.
9. Deduplicate new examples against old and other new examples. Preserve all old
   records even if they contain duplicates; report them separately.
10. No validation ID/derived-state leakage. Save source IDs, generator/template
    provenance, reviewer decision, seed, content hashes and group/subtype.

Pilot generation: validate50 new records per underfilled nonterminal group before
bulk production; include these accepted pilot records in the quota, not on top.
Failed pilots do not count. Adjust the generator before producing the rest.

## 5. Assemble and accept the dataset

### Make the trainer consume the expanded dataset

The current trainer rebuilds examples from raw train trajectories; merely adding
rows to caller_train.jsonl will not train on them. Plan a narrow explicit input
for the compiled expanded Caller examples, with a manifest and source hashes.
When that input is selected, validate it and fail closed rather than silently
rebuilding the old examples. Preserve the legacy builder path for existing runs.
Synthetic scenario snapshots must be rendered through caller_messages before
compilation, and the manifest must identify the renderer/source revision.
Reuse the existing tokenization, SW-CE, masks and batching after loading.
Test that each old and new compiled example reaches encoding and that the actual
post-cutoff/DDP group counts match the manifest. Attach this compiled dataset to
the new notebook; update its checks from fixed245/1957 to the derived counts.

- Recount groups after all quality and length gates; generate until each exact
  deficit is zero. Never rebalance by deleting existing examples.
- Verify all3,915 old prompt/target hashes are present unchanged.
- Assert (Standard,Terminal,Negative,Ask,Edge) == (11*k,3*k,2*k,2*k,2*k).
- Shuffle once per epoch without a second oversampling sampler that would change
  the intended effective distribution. Preserve existing per-example SW-CE.
- Since20*k is divisible by2, interleaved two-GPU DDP retains every example.
  Keep microbatch1, accumulation8; final partial-window updates remain enabled.
- Recompute optimizer attempts/checkpoint budget for the new dataset. At6,660
  examples and two GPUs, one epoch has3,330 microsteps/rank and417 optimizer
  attempts, not245. Successful updates are still counted separately by GradScaler.
- Run the fixed val200 with both learned focus and gold focus to distinguish
  routing gains from Caller improvements. Never add these evaluation examples
  to training. Report each error group alongside aggregate scores.

Final artifacts: existing_group_labels.csv, synthetic_examples.jsonl,
expanded_caller_train.jsonl, mix_summary.json, provenance_manifest.json,
quality_review.json and the unchanged validation split checksum.

## Stop condition

The plan is ready now; generating datasets and starting a new training run are
separate work. Completion of generation means all old examples retained, exact
ratios met, every added example passed the gates, and all lineage/split checks
are reproducible. The ratios are the requested sampling policy, not a proven
optimal mixture; performance gains require controlled evaluation.

## Added requirement: Hard Argument Grounding is 10% of the entire dataset

This is a subgroup INSIDE Standard Calls, not a sixth additive group:

| Mutually exclusive training quota | Percent | At provisional6,660 |
|---|---:|---:|
| Ordinary Standard Calls | 45% | 2,997 |
| Hard Argument Grounding (Standard) | 10% | 666 |
| Finish Terminal | 15% | 999 |
| Negative / Out-of-Scope | 10% | 666 |
| Missing Arguments | 10% | 666 |
| Edge Cases & Recovery | 10% | 666 |

Hard is18.18% of the55% Standard group. Classify Standard/Edge first, then review
Hard versus ordinary inside Standard. Maintain secondary grounding tags for Edge
if useful, but do not count those examples toward Standard Hard quota.

Hard qualification requires meaningful grounding difficulty: competing/confusable
entities or values, cross-source/typed-ID joins, contextual references across turns,
or derived amounts/times using observed facts. A simple copy from a one-item result
is not Hard. A multi-item list by itself is only a candidate signal. Verify the
selected entity/value against the user's constraints, the schema reference and the
visible observations; do not count an incorrect target as verified grounding.

Audit artifacts: reports/caller_v7_hard_grounding_audit/.
The reproducible proxy found838 candidate call examples among3,914 V7-used records
(21.41%). Each target x-ref ID is present in the correct app/collection within
complete tool-result text visible in the rendered prompt; candidate sources contain
multiple entities or span multiple reference collections. There are77 candidates
with two or more reference collections. After excluding all structural Edge/history
flags conservatively,711 remain (18.17% of the dataset). Neither count is a verified
Hard-Standard label. Non-ID numerical/time reasoning is not included by this proxy.

Review the candidates before computing H. If H=711, the subgroup constraint alone
requires total>=7,120; if H=838, total>=8,380, under exact ratios and no deletions.
Do not remove old Hard records or falsely label them ordinary to force10%.
Recompute the formula in phase2 using verified H and other final group counts.
For each new Standard deficit, generate the Hard and ordinary portions separately
and record hard-subtype, competing candidates, source fields and the correct join
or calculation. Preserve correct runtime TS rendering and the existing quality gates.
