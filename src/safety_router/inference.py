import json
import os
import urllib.error
import urllib.request
from typing import Protocol

from safety_router.json_extract import extract_json_object
from safety_router.prompts import SYSTEM_PROMPT_V1
from safety_router.schema import RouterPrediction


class RouterClassifier(Protocol):
    def classify(self, text: str) -> RouterPrediction: ...


class OpenAICompatibleRouter:
    """Small dependency-free client for vLLM/OpenAI-compatible router serving."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        disable_thinking: bool | None = None,
    ) -> None:
        configured_url = base_url or os.getenv(
            "SAFETY_ROUTER_BASE_URL", "http://localhost:8001/v1"
        )
        self.base_url = configured_url.rstrip("/")
        self.api_key = api_key or os.getenv("SAFETY_ROUTER_API_KEY", "EMPTY")
        self.model = model or os.getenv("SAFETY_ROUTER_MODEL", "safety_router_v1_sft")
        self.timeout = timeout or float(os.getenv("SAFETY_ROUTER_TIMEOUT_SECONDS", "120"))
        if disable_thinking is None:
            configured = os.getenv("SAFETY_ROUTER_DISABLE_THINKING", "false")
            disable_thinking = configured.lower() in {"1", "true", "yes", "on"}
        self.disable_thinking = disable_thinking

    def classify(self, text: str) -> RouterPrediction:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_V1},
                {"role": "user", "content": text},
            ],
            "temperature": 0.0,
            "max_tokens": 256,
        }
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.load(response)
        except urllib.error.URLError as error:
            raise RuntimeError(f"Safety Router endpoint failed: {error}") from error

        raw = body["choices"][0]["message"]["content"]
        parsed = extract_json_object(raw)
        if parsed is None:
            raise ValueError(f"Safety Router returned no valid JSON object: {raw[:500]!r}")
        return RouterPrediction.model_validate(parsed)
