from __future__ import annotations

import os
from typing import Optional

import httpx
from openai import OpenAI

from .prompts import SYSTEM_PROMPT

class LLMClient:
    async def generate(self, user_prompt: str) -> str:
        raise NotImplementedError

class NoneLLM(LLMClient):
    async def generate(self, user_prompt: str) -> str:
        # Useful for testing retrieval without LLM cost.
        return "LLM is disabled (LLM_PROVIDER=none). I can only return retrieved context/citations."

class OpenAIChatLLM(LLMClient):
    def __init__(self, api_key: str, model: str):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    async def generate(self, user_prompt: str) -> str:
        # OpenAI SDK is sync; keep simple here.
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content or ""

class OllamaLLM(LLMClient):
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def generate(self, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        }
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
            return (data.get("message") or {}).get("content", "")