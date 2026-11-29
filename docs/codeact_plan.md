# Plan: áp dụng CodeAct (paper 2402.01030 + repo xingyaoww/code-act) vào LifeMate

Mục tiêu: đổi action space của caller từ JSON sang **Python code thực thi được**, rồi huấn luyện
theo CodeActInstruct, từng bước từ "chỉ đổi định dạng" đến "đủ như paper".

## 0. Bất biến không được phá

Submission của BTC chỉ có `tool_calls` (name + arguments) và `state_hash`.

- Mọi code action phải đi qua `ToolEnv.call()`. Không được tự sửa state.
- Một `ToolEnv` cho mỗi sample, tạo một lần (`runtime.make_tool_env`).
- `scoring.score_prediction` so khớp name/arguments + hash. CodeAct chỉ đổi cách model *biểu diễn*
  action, không đổi output cuối.
- Thứ tự call trong một block code phải giữ nguyên thứ tự thực thi.

Hệ quả: CodeAct là thay đổi **tầng caller/prompts/sft**, không phải tầng scoring/submission.

## 1. Bảng ánh xạ paper → repo hiện tại

| Paper / repo code-act | LifeMate hiện tại | Việc phải làm |
|---|---|---|
| `<execute> code </execute>` (scripts/chat/demo.py) | `caller_messages` yêu cầu JSON | thêm format code |
| `Action: ... End Action` + `Answer:` (m3tooleval/tasks/base.py) | `finish` / `sys.ask_missing_info` | map `finish()` / `ask()` |
| Tool là Python function trong namespace REPL | `zaic_tools.ToolEnv.call(name, args)` | wrapper function gọi `env.call` |
| `PythonREPL`: timeout 30s, cắt output 2000 ký tự (tasks/repl.py) | chưa có sandbox | `sandbox.py` |
| Multi-turn, model sửa code sau observation | `LifeMateAgent.run` đã multi-turn | thêm observation từ code |
| CodeActInstruct 7k trajectory, ChatML `conversations` | `sft.build_examples` (teacher forcing, JSON target) | target = code, thêm observation thật |
| Megatron full-FT 7B | Qwen3-4B + `TransformersBackend` | LoRA SFT (TRL) |
| Không có planner, tool đưa hết vào prompt | `Planner` chọn top-k app | Phase 4 mới bỏ |

## Giai đoạn 1 — CodeAct-lite: 1 block = 1 call (≈1 ngày)

Chưa exec code. Chỉ parse cú pháp code thành call, dùng `ast` (an toàn, không chạy).

Việc làm:

1. `src/lifemate/codeact.py` (mới, ~80 dòng):
   - `parse_code_block(text) -> str | None`: nhận `<execute>...</execute>` **hoặc** `Action: ... End Action`
     (đúng 2 cú pháp repo dùng).
   - `code_to_call(block) -> CallerAction`: `ast.parse`, chấp nhận đúng 1 `ast.Call` dạng
     `tool_name(k=v, ...)`; positional args map theo `required` của catalog.
   - `call_to_code(action) -> str`: sinh ngược lại, dùng cho SFT.
2. `prompts.py:caller_messages(..., action_format="json"|"code")`:
   - code: liệt kê tool dạng `name(signature)` + docstring 1 dòng lấy từ catalog, ví dụ,
     "mỗi block một call", "output chỉ là code".
3. `caller.py:next_action`: nếu response có block code → parse; lỗi parse → trả `CallerAction` invalid
   để runtime reprompt (đã có `max_reprompts`).
4. Test: `src/tests/test_codeact.py`
   - round-trip `gold_calls → call_to_code → code_to_call` khớp 100% trên 1545 mẫu train.
   - parse `<execute>` và `Action:`/`End Action`.

Cổng nghiệm thu: dev100 `planner_call_coverage` và score không giảm; parse-fail < 2%;
không sửa `runtime.py`, `scoring.py`.

## Giai đoạn 2 — Code action thực thi, nhiều call/block, self-debug (≈2–3 ngày)

Đây là phần lõi của CodeAct.

1. `src/lifemate/sandbox.py` (mới, ~120 dòng):
   - `CodeInterpreter(env, catalog, tool_names, timeout=15)`.
   - Namespace: mỗi tool → function `def name(**kwargs): return env.call("app.tool", kwargs)`.
     Thêm `finish()`, `ask(tool_name, missing)`, `print`.
   - `exec(compile(code), ns)`; bắt stdout + exception; cắt 2000 ký tự như `tasks/repl.py`.
   - Timeout bằng `signal.alarm`; chặn `import`, `open`, `eval`, `exec`, `__builtins__` còn whitelist
     (`len`, `str`, `int`, `float`, `range`, `sum`, `min`, `max`, `sorted`, `enumerate`, `zip`, `dict`,
     `list`, `json` read-only, `datetime`).
   - Trả `Observation(text, calls_added, error)`.
2. `runtime.py`: nhánh `action.code` → `CodeInterpreter.run(block)`, append observation vào history
   như turn user (giống `Execution Output:` của repo), cho model sửa ở lượt sau.
   Nếu block gọi nhiều tool, mỗi call đã được `env.call` ghi lại theo thứ tự.
3. `AgentConfig`: thêm `code_mode: bool`, `code_timeout_s: int`, `max_code_turns: int`.
4. Prompt: nói rõ tool đã import sẵn, được dùng for/if, phải `print()` kết quả cần thấy,
   không cần `import`.
5. Test:
   - block 2 call → `env.get_tool_calls()` đúng thứ tự, `state_hash` khớp khi replay gold.
   - lỗi cú pháp → observation lỗi, không crash, không thêm call rác.
   - `import os` bị chặn; vòng lặp vô hạn bị timeout.

Cổng nghiệm thu: `unittest` 34+ test pass; dev100 score ≥ baseline JSON; errors = 0;
verify `python -m lifemate verify` vẫn 1.0.

## Giai đoạn 3 — SFT kiểu CodeActInstruct (≈3–5 ngày)

Paper train trên 7k multi-turn trajectory; ta có 1545 mẫu có gold + `final_state` và replay được
observation thật.

1. `sft.py`:
   - `code_target(calls)`: 1 call → `app.tool(k=v)`; nhiều call → block nhiều dòng.
     `finish` → `finish()`; `ask` → `ask("<tool>", ["field"])`.
   - `caller_steps`: assistant = code block; turn user kế tiếp = `Execution Output:` **lấy từ
     `env.call` thật khi replay gold**, không bịa. Đây là điểm khác repo (repo sinh bằng MINT).
   - Giữ `target` dạng text để train, thêm `conversations` ChatML để xuất JSONL giống
     `scripts/data/interaction/collection/process_trajectories.ipynb`.
2. CLI (đang thiếu): `lifemate sft --root train+public_test --split train --tasks planner,caller
   --action-format code --out data/codeact_sft.jsonl`.
3. Export: 1 dòng `{"id","conversations"}`; kèm `--format trl` cho `messages`.
4. Train: Qwen3-4B-Instruct, LoRA r=32/alpha=64, lr 1e-4, 2–3 epoch, max_len 8k,
   completion-only loss (chỉ tính loss trên assistant code, không trên observation).
5. Data mix: bắt buộc thêm ~10–20% mẫu `finish`/`ask`/no-call, vì 111 empty + 217 ask trong train
   nếu không model sẽ gọi tool vô tội vạ.

Cổng nghiệm thu: SFT > base trên dev100 ở cả score và call-exact; parse-fail không tăng;
không quá 1.5× token/lượt.

## Giai đoạn 4 — Đủ như paper (≈1–2 tuần)

1. **Bỏ planner**: đưa toàn bộ tool của `installed_apps` (≈5–10 app/mẫu) vào namespace, model tự chọn.
   Chạy A/B với pipeline planner+caller. Paper không có planner; đây là khác biệt kiến trúc lớn nhất.
2. **Sandbox cách ly thật**: subprocess `python -I` hoặc Jupyter kernel gateway như repo
   (`scripts/chat/code_execution/`), một kernel/sample, timeout cứng. Chỉ cần nếu chạy model lạ
   hoặc môi trường không tin cậy.
3. **Self-generated data (MINT-style)**: model sinh trajectory trên train, lọc bằng
   `state_hash == gold final_state` (đã có `scoring.replay_gold`), thêm vào SFT.
4. **Ablation action space** như `m3tooleval/main.py`: chạy text / json / code trên cùng dev100,
   báo cáo success rate, số turn, token. Đây là bảng chứng minh "code > json" trên data cuộc thi.
5. **Full FT** (nếu có ≥4×A100): bỏ LoRA, theo `docs/MODEL_TRAINING.md`; nếu không, giữ LoRA và
   ghi rõ khác paper.

Cổng nghiệm thu: báo cáo ablation + bảng so sánh 4 cấu hình (json, code-lite, code-exec, code+SFT)
trên dev100 và public_test; submission vẫn validate `0 schema errors`.

## Thứ tự file chạm

| Phase | File mới | File sửa |
|---|---|---|
| 1 | `src/lifemate/codeact.py`, `tests/test_codeact.py` | `prompts.py`, `caller.py`, `cli.py` (flag `--action-format`) |
| 2 | `src/lifemate/sandbox.py` | `runtime.py`, `prompts.py`, `cli.py` |
| 3 | — | `sft.py`, `cli.py`, `docs/` |
| 4 | `scripts/ablation_action_space.py`, `scripts/gen_self_trajectories.py` | `runtime.py`, `prompts.py` |

## Rủi ro đã biết

- **Exec code tuỳ ý**: bắt buộc whitelist builtins + timeout. Nếu bỏ, rủi ro bảo mật, không ảnh hưởng điểm.
- **Nhiều call/block vs gold 1 call**: score so khớp có thứ tự; call thừa bị tính sai. Prompt phải
  ép "chỉ gọi khi cần".
- **Observation dài**: token tăng; cắt 2000 ký tự và chỉ in field cần.
- **`ask_missing_info`**: schema `sys` khác app thường; map `ask()` phải sinh đúng `tool_name` +
  danh sách field thiếu, nếu không mất điểm toàn bộ mẫu ask (217/1545).
- **Không tái lập được full paper**: paper dùng Megatron full-FT + 7k data sinh bởi GPT-4; ta có
  1545 mẫu. Ghi rõ trong báo cáo, đừng claim "tái lập".

## Ước lượng

| Mốc | Thời gian | Kết quả |
|---|---|---|
| Phase 1 | 1 ngày | code action parse được, chưa exec |
| Phase 2 | 2–3 ngày | code exec + self-debug, tương đương demo repo |
| Phase 3 | 3–5 ngày | SFT CodeAct, có model riêng |
| Phase 4 | 1–2 tuần | ablation + sandbox + self-training, gần paper |
