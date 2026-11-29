"""Chat-model backends. Only the transformer backend is used by the offline solution."""
from __future__ import annotations

import inspect
import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Protocol


class ContextOverflow(RuntimeError):
    pass


@dataclass
class GenerationSettings:
    max_new_tokens: int = 320
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 13


class ChatBackend(Protocol):
    def complete(self, messages: list[dict[str, str]], settings: GenerationSettings) -> str: ...


class AdapterView:
    """Share one backend while selecting whether its LoRA adapter is enabled."""

    def __init__(self, backend: ChatBackend, enabled: bool = True):
        self.backend = backend
        self.enabled = bool(enabled)

    def complete(self, messages: list[dict[str, str]], settings: GenerationSettings) -> str:
        complete_with_adapter = getattr(self.backend, "complete_with_adapter", None)
        if complete_with_adapter is not None:
            return complete_with_adapter(messages, settings, enabled=self.enabled)
        return self.backend.complete(messages, settings)

    def count_prompt_tokens(self, messages: list[dict[str, str]]) -> int:
        counter = getattr(self.backend, "count_prompt_tokens", None)
        return counter(messages) if counter is not None else 0


class ScriptedBackend:
    """Deterministic backend for tests and manual walkthroughs."""

    def __init__(self, responses: list[str] | Callable[[list[dict[str, str]], GenerationSettings], str]):
        self.responses = responses
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]], settings: GenerationSettings) -> str:
        self.calls.append(messages)
        if callable(self.responses):
            return self.responses(messages, settings)
        if not self.responses:
            return json.dumps({"action": "finish"})
        return self.responses.pop(0)


class MockBackend:
    """A model that always emits one fixed response (smoke tests only)."""

    def __init__(self, response: str = '{"action":"finish"}'):
        self.response = response
        self.calls: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]], settings: GenerationSettings) -> str:
        self.calls.append(messages)
        return self.response


def load_pretrained_model(model_name_or_path: str, **kwargs: Any):
    """AutoModelForCausalLM, falling back to the multimodal class (Qwen3.5)."""
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)
    except ValueError as exc:
        # transformers raises this before loading weights when the config is
        # registered only for *ForConditionalGeneration.
        if "AutoModelForCausalLM" not in str(exc):
            raise
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError:
            raise exc
        return AutoModelForImageTextToText.from_pretrained(model_name_or_path, **kwargs)


class TransformersBackend:
    """Greedy Hugging Face generation with the tokenizer's chat template.

    The model must fit the competition's parameter budget. The default is the
    non-thinking Qwen3-4B-Instruct-2507. Loading/importing ``transformers`` is
    deferred until this class is instantiated, so the runtime and scorer stay
    usable in a standard-library-only environment.
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-4B-Instruct-2507",
        *,
        tokenizer_name_or_path: str | None = None,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_input_tokens: int = 15200,
        attn_implementation: str | None = "sdpa",
        load_in_4bit: bool = False,
        bnb_4bit_quant_type: str = "nf4",
        adapter_path: str | None = None,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
    ):
        try:
            import torch
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on optional env
            raise RuntimeError(
                "The transformers backend needs `transformers` and `torch` installed. "
                "Install them in the GPU environment or use a supplied backend."
            ) from exc
        self.torch = torch
        self.model_name = model_name_or_path
        self.max_input_tokens = int(max_input_tokens)
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(str(dtype).lower(), torch.bfloat16)
        tokenizer_path = tokenizer_name_or_path or model_name_or_path
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        if attn_implementation:
            kwargs["attn_implementation"] = attn_implementation
        try:
            from transformers import __version__ as transformers_version

            major = int(str(transformers_version).split(".", 1)[0])
        except Exception:  # pragma: no cover
            major = 4
        if load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("4-bit loading needs transformers with BitsAndBytesConfig") from exc
            try:
                import bitsandbytes  # noqa: F401
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("Install `bitsandbytes` to use load_in_4bit=True") from exc
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=str(bnb_4bit_quant_type),
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            if device == "auto":
                kwargs["device_map"] = "auto"
            elif torch.cuda.is_available():
                kwargs["device_map"] = {"": torch.device(device).index or 0}
            self.model = load_pretrained_model(model_name_or_path, **kwargs)
            self.device = next(self.model.parameters()).device
        else:
            if major >= 5:
                kwargs["dtype"] = torch_dtype
            else:
                kwargs["torch_dtype"] = torch_dtype
            if device == "auto":
                kwargs["device_map"] = "auto"
                self.model = load_pretrained_model(model_name_or_path, **kwargs)
                self.device = next(self.model.parameters()).device
            else:
                self.model = load_pretrained_model(model_name_or_path, **kwargs)
                self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
                self.model.to(self.device)
        self._peft_model = None
        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("Install `peft` to load a LoRA adapter") from exc
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            self._peft_model = self.model
            self.model.eval()
        self.model.eval()
        self.attn_implementation = str(getattr(self.model.config, "_attn_implementation", "unknown"))
        try:
            self.supports_logits_to_keep = "logits_to_keep" in inspect.signature(self.model.forward).parameters
        except (TypeError, ValueError):  # pragma: no cover
            self.supports_logits_to_keep = False
        self.last_prompt_tokens = 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._thinking_kwarg: bool | None = None

    def _render(self, messages: list[dict[str, str]]) -> str:
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if self._thinking_kwarg is not False:
            try:
                rendered = self.tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
                self._thinking_kwarg = True
                return rendered
            except (TypeError, ValueError):
                self._thinking_kwarg = False
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def count_prompt_tokens(self, messages: list[dict[str, str]]) -> int:
        prompt = self._render(messages)
        return len(self.tokenizer.encode(prompt, add_special_tokens=False))

    def complete(self, messages: list[dict[str, str]], settings: GenerationSettings) -> str:
        return self.complete_with_adapter(messages, settings, enabled=True)

    def complete_with_adapter(
        self, messages: list[dict[str, str]], settings: GenerationSettings, enabled: bool = True,
    ) -> str:
        if self._peft_model is not None and not enabled:
            with self._peft_model.disable_adapter():
                return self._complete(messages, settings)
        return self._complete(messages, settings)

    def _complete(self, messages: list[dict[str, str]], settings: GenerationSettings) -> str:
        prompt = self._render(messages)
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        self.last_prompt_tokens = len(prompt_ids)
        if len(prompt_ids) > self.max_input_tokens:
            raise ContextOverflow(
                f"prompt is {len(prompt_ids)} tokens, over the configured limit {self.max_input_tokens}"
            )
        torch = self.torch
        torch.manual_seed(settings.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(settings.seed)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": int(settings.max_new_tokens),
            "do_sample": settings.temperature > 0,
            "temperature": max(1e-5, settings.temperature),
            "top_p": settings.top_p,
            "num_beams": 1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        # Qwen3 otherwise materialises logits for every prompt position, which
        # costs several GB at 4-8K tokens on a T4.
        if self.supports_logits_to_keep:
            generate_kwargs["logits_to_keep"] = 1
        try:
            with torch.inference_mode():
                output = self.model.generate(**inputs, **generate_kwargs)
            new_tokens = output[0, inputs["input_ids"].shape[-1] :]
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        finally:
            # Release per-call KV/activation blocks; T4-class cards fragment quickly.
            inputs.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return text


def load_transformers_backend_from_env() -> TransformersBackend:
    """Convenience for Docker: model path can be injected without changing code."""
    model = os.environ.get("LIFEMATE_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
    device = os.environ.get("LIFEMATE_DEVICE", "cuda")
    dtype = os.environ.get("LIFEMATE_DTYPE", "bfloat16")
    max_tokens = int(os.environ.get("LIFEMATE_MAX_INPUT_TOKENS", "15200"))
    load_in_4bit = os.environ.get("LIFEMATE_LOAD_IN_4BIT", "0") in {"1", "true", "True", "yes"}
    return TransformersBackend(
        model,
        device=device,
        dtype=dtype,
        max_input_tokens=max_tokens,
        load_in_4bit=load_in_4bit,
        adapter_path=os.environ.get("LIFEMATE_ADAPTER") or None,
    )
