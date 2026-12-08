"""
Unified LLM client wrappers for OpenAI, Anthropic, Google Gemini, and Ollama.
Tracks input_tokens, output_tokens, total_tokens, latency_ms, and finish_reason.
"""

import os
import time
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class BaseLLMClient:
    provider: str = "base"

    def __init__(self, model: str):
        self.model = model

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> dict:
        raise NotImplementedError


class OllamaClient(BaseLLMClient):
    provider = "ollama"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        from openai import OpenAI

        model = model or os.getenv("OLLAMA_MODEL", "qwen3.5:35b")
        base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        super().__init__(model)
        self.client = OpenAI(base_url=base_url, api_key="ollama")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> dict:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            extra_body={
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                }
            },
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        choice = resp.choices[0]
        usage = resp.usage
        in_tok = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None
        tot_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None
        return {
            "text": choice.message.content or "",
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "latency_ms": latency_ms,
            "finish_reason": choice.finish_reason,
            "model": resp.model or self.model,
        }


class OpenAIClient(BaseLLMClient):
    provider = "openai"

    def __init__(self, model: Optional[str] = None):
        from openai import OpenAI

        model = model or os.getenv("OPENAI_MODEL", "gpt-4o")
        super().__init__(model)
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> dict:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        choice = resp.choices[0]
        usage = resp.usage
        in_tok = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None
        tot_tok = getattr(usage, "total_tokens", None) if usage else None
        return {
            "text": choice.message.content or "",
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "latency_ms": latency_ms,
            "finish_reason": choice.finish_reason,
            "model": resp.model or self.model,
        }


class AnthropicClient(BaseLLMClient):
    provider = "anthropic"

    def __init__(self, model: Optional[str] = None):
        from anthropic import Anthropic

        model = model or os.getenv("ANTHROPIC_MODEL", "claude-opus-4-7")
        super().__init__(model)
        self.client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> dict:
        t0 = time.perf_counter()
        resp = self.client.messages.create(
            model=self.model,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        text_parts = [
            block.text for block in resp.content if getattr(block, "type", None) == "text"
        ]
        usage = resp.usage
        in_tok = getattr(usage, "input_tokens", None) if usage else None
        out_tok = getattr(usage, "output_tokens", None) if usage else None
        tot_tok = (in_tok + out_tok) if (in_tok is not None and out_tok is not None) else None
        return {
            "text": "\n".join(text_parts),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "latency_ms": latency_ms,
            "finish_reason": resp.stop_reason,
            "model": resp.model or self.model,
        }


class GeminiClient(BaseLLMClient):
    provider = "gemini"

    def __init__(self, model: Optional[str] = None):
        from google import genai

        model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        super().__init__(model)
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> dict:
        from google.genai import types

        t0 = time.perf_counter()
        resp = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            ),
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        usage = getattr(resp, "usage_metadata", None)
        in_tok = getattr(usage, "prompt_token_count", None) if usage else None
        out_tok = getattr(usage, "candidates_token_count", None) if usage else None
        tot_tok = getattr(usage, "total_token_count", None) if usage else None
        finish_reason = None
        if getattr(resp, "candidates", None):
            finish_reason = str(resp.candidates[0].finish_reason)
        return {
            "text": resp.text or "",
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "latency_ms": latency_ms,
            "finish_reason": finish_reason,
            "model": self.model,
        }


def get_client(provider: str, model: Optional[str] = None) -> BaseLLMClient:
    p = provider.strip().lower()
    if p == "ollama":
        return OllamaClient(model=model)
    if p in ("openai", "gpt"):
        return OpenAIClient(model=model)
    if p in ("anthropic", "claude"):
        return AnthropicClient(model=model)
    if p == "gemini":
        return GeminiClient(model=model)
    raise ValueError(f"Unknown provider: {provider}. Choose from ollama, openai, anthropic, gemini.")
