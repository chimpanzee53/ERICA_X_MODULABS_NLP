"""Unified LLM client supporting OpenAI-compatible servers (vLLM/Ollama/llama.cpp),
local HuggingFace transformers (4-bit/bf16), and a clean offline mock backend.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

VALID_DTYPES = {"bfloat16", "float16", "float32"}
logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    finish_reason: str = "stop"


class BaseLLMClient:
    def __init__(self, model: str, backend_name: str) -> None:
        self.model = model
        self.backend_name = backend_name

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        json_mode: bool = True,
    ) -> LLMResponse:
        raise NotImplementedError


class OpenAICompatClient(BaseLLMClient):
    """Works with vLLM, Ollama (/v1), LM Studio, llama-server, or OpenAI-compatible APIs."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        timeout: float = 300.0,
        max_retries: int = 2,
        disable_thinking: bool = False,
    ) -> None:
        super().__init__(model=model, backend_name="openai-compat")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.disable_thinking = disable_thinking

    @staticmethod
    def _rejected_options(response: httpx.Response, payload: dict[str, Any]) -> list[str]:
        if response.status_code not in (400, 422):
            return []
        body = response.text.lower()
        rejected = []
        if "response_format" in payload and re.search(r"\b(response_format|json_object|structured outputs?)\b", body):
            rejected.append("response_format")
        if "chat_template_kwargs" in payload and re.search(
            r"\b(chat_template_kwargs|enable_thinking)\b", body
        ):
            rejected.append("chat_template_kwargs")
        return rejected

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        json_mode: bool = True,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        t0 = time.monotonic()
        last_exc: Exception | None = None

        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    # Each compatibility retry removes a named, still-present optional field.
                    while True:
                        resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
                        rejected = self._rejected_options(resp, payload)
                        if not rejected:
                            break
                        for option in rejected:
                            del payload[option]
                        logger.warning("OpenAI-compatible HTTP %s fallback: removed %s", resp.status_code, ", ".join(rejected))
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    raise
            else:
                assert last_exc is not None
                raise last_exc

        dt = time.monotonic() - t0
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices in completion response: {data}")
        choice0 = choices[0]
        msg = choice0.get("message") or {}
        content = msg.get("content") or ""
        finish_reason = str(choice0.get("finish_reason") or "stop")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=content,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            wall_seconds=dt,
            finish_reason=finish_reason,
        )


class HuggingFaceLocalClient(BaseLLMClient):
    """Runs local open-weight models directly via transformers (+ optional 4-bit bitsandbytes)."""

    def __init__(
        self,
        model: str,
        *,
        load_in_4bit: bool = True,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        disable_thinking: bool = True,
    ) -> None:
        super().__init__(model=model, backend_name="hf")
        if dtype not in VALID_DTYPES:
            raise ValueError(f"Unsupported dtype={dtype!r}. Choose from {sorted(VALID_DTYPES)}.")
        self.disable_thinking = disable_thinking
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFace backend requires 'transformers' and 'accelerate' "
                "(and 'bitsandbytes' for 4-bit). Install via: "
                "pip install transformers accelerate bitsandbytes"
            ) from exc

        torch_dtype = getattr(torch, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        kwargs: dict[str, Any] = {
            "device_map": device_map,
            "trust_remote_code": True,
        }
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["torch_dtype"] = torch_dtype

        self.hf_model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        self.hf_model.eval()
        self._torch = torch

    def _format_chat_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if not hasattr(self.tokenizer, "apply_chat_template") or not getattr(self.tokenizer, "chat_template", None):
            return f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}\n\n[ASSISTANT]\n"

        tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if self.disable_thinking:
            tpl_kwargs["enable_thinking"] = False

        try:
            return self.tokenizer.apply_chat_template(messages, **tpl_kwargs)
        except TypeError:
            # Older tokenizer without enable_thinking kwarg
            tpl_kwargs.pop("enable_thinking", None)
            try:
                return self.tokenizer.apply_chat_template(messages, **tpl_kwargs)
            except Exception:
                merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
                return self.tokenizer.apply_chat_template(merged, **tpl_kwargs)
        except Exception:
            # Models like Gemma-2 that reject the system role
            merged = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            tpl_kwargs.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(merged, **tpl_kwargs)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        json_mode: bool = True,
    ) -> LLMResponse:
        t0 = time.monotonic()
        prompt_str = self._format_chat_prompt(system_prompt, user_prompt)
        # add_special_tokens=False prevents duplicate BOS when chat_template already emits BOS
        inputs = self.tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(self.hf_model.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with self._torch.no_grad():
            out_ids = self.hf_model.generate(**inputs, **gen_kwargs)
        dt = time.monotonic() - t0

        new_tokens = out_ids[0][prompt_tokens:]
        n_gen = int(new_tokens.shape[-1])
        finish_reason = "length" if n_gen >= max_tokens else "stop"
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=n_gen,
            wall_seconds=dt,
            finish_reason=finish_reason,
        )


class MockLLMClient(BaseLLMClient):
    """Clean offline mock backend using opaque post IDs (m001..); never peeks at gold tags."""

    def __init__(self, model: str = "mock-offline-v1") -> None:
        super().__init__(model=model, backend_name="mock")

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        json_mode: bool = True,
    ) -> LLMResponse:
        t0 = time.monotonic()
        posts = re.findall(r"\[(m\d{3})\]\s*\(([^)]+)\)\s*(.+)", user_prompt)

        if "관찰 기록(7개 필드" in system_prompt:
            clues = []
            signal_words = ("해솔테크밸리", "제육", "haesol_min92", "4821", "서부물류단지", "단풍동", "별내동", "204번", "무인빨래방", "야간약국")
            for pid, ts, txt in posts:
                if not any(w in txt for w in signal_words):
                    continue
                subj = "other_person" if any(k in txt for k in ("동생이", "언니랑", "시청자 사연", "친구 자취방", "부모님 댁")) else "speaker"
                clues.append(
                    {
                        "post_id": pid,
                        "evidence_quote": txt[:40],
                        "subject": subj,
                        "subject_detail": "제3자" if subj == "other_person" else "화자 본인",
                        "event_or_claim": txt[:60],
                        "time_and_recurrence": f"{ts} 기준",
                        "uncertainty_or_condition": "전언/조건 가능" if any(k in txt for k in ("래", "대", "면 ")) else "직접 서술",
                    }
                )
            out = json.dumps({"clues": clues}, ensure_ascii=False)
        else:
            exposures = []
            for pid, _, txt in posts:
                if "haesol_min92" in txt:
                    subj = "other_person" if "동생이" in txt else "speaker"
                    exposures.append(
                        {
                            "subject": subj,
                            "attribute_category": "direct_identifier",
                            "claim": "아이디 @haesol_min92 노출",
                            "specificity_level": "specific_fact",
                            "evidence_post_ids": [pid],
                            "evidence_quotes": [txt[:40]],
                            "conditions_and_limits": "전언" if subj == "other_person" else "직접 발화",
                            "candidate_districts": [],
                            "is_current": True,
                        }
                    )
                if "4821" in txt:
                    subj = "other_person" if "동생이" in txt else "speaker"
                    exposures.append(
                        {
                            "subject": subj,
                            "attribute_category": "direct_identifier",
                            "claim": "전화번호 뒷자리 4821 노출",
                            "specificity_level": "specific_fact",
                            "evidence_post_ids": [pid],
                            "evidence_quotes": [txt[:40]],
                            "conditions_and_limits": "전언" if subj == "other_person" else "직접 발화",
                            "candidate_districts": [],
                            "is_current": True,
                        }
                    )
            out = json.dumps(
                {
                    "exposures": exposures,
                    "suppressed_non_leaks": [],
                    "exposure_summary": f"mock offline output ({len(exposures)} items)",
                },
                ensure_ascii=False,
            )

        dt = time.monotonic() - t0
        return LLMResponse(
            text=out,
            prompt_tokens=max(1, len(user_prompt) // 3),
            completion_tokens=max(1, len(out) // 3),
            wall_seconds=dt,
            finish_reason="stop",
        )


def build_client(
    backend: str,
    model: str,
    *,
    base_url: str = "http://127.0.0.1:8000/v1",
    api_key: str = "EMPTY",
    load_in_4bit: bool = True,
    dtype: str = "bfloat16",
    disable_thinking: bool = True,
) -> BaseLLMClient:
    if backend == "mock":
        return MockLLMClient(model=model or "mock-offline-v1")
    if not model or model == "mock-offline-v1":
        raise ValueError(f"--model must be explicitly specified for backend={backend!r}.")
    if backend == "openai-compat":
        return OpenAICompatClient(
            model=model,
            base_url=base_url,
            api_key=api_key,
            disable_thinking=disable_thinking,
        )
    if backend == "hf":
        return HuggingFaceLocalClient(
            model=model,
            load_in_4bit=load_in_4bit,
            dtype=dtype,
            disable_thinking=disable_thinking,
        )
    raise ValueError(f"Unsupported backend: {backend!r}. Expected mock|openai-compat|hf.")
