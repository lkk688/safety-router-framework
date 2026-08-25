import json
import os
import urllib.error
import urllib.request
from typing import Protocol

from safety_router.data_v2.schema import RouterContextV2, RouterPredictionV2
from safety_router.json_extract import extract_json_object
from safety_router.prompts_v2 import SYSTEM_PROMPT_V2


class ContextRouterClassifier(Protocol):
    def classify_context(self, context: RouterContextV2) -> RouterPredictionV2: ...


class OpenAICompatibleContextRouter:
    """Option A router-mode client for an OpenAI-compatible model server."""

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
        self.model = model or os.getenv("SAFETY_ROUTER_MODEL", "safety_router_v2")
        self.timeout = timeout or float(os.getenv("SAFETY_ROUTER_TIMEOUT_SECONDS", "120"))
        if disable_thinking is None:
            configured = os.getenv("SAFETY_ROUTER_DISABLE_THINKING", "false")
            disable_thinking = configured.lower() in {"1", "true", "yes", "on"}
        self.disable_thinking = disable_thinking

    def classify_context(self, context: RouterContextV2) -> RouterPredictionV2:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_V2},
                {"role": "user", "content": context.model_dump_json(indent=2)},
            ],
            "temperature": 0.0,
            "max_tokens": 768,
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
            raise RuntimeError(f"Safety Router v2 endpoint failed: {error}") from error
        raw = body["choices"][0]["message"]["content"]
        parsed = extract_json_object(raw)
        if parsed is None:
            raise ValueError(f"Safety Router v2 returned no valid JSON: {raw[:500]!r}")
        return RouterPredictionV2.model_validate(parsed)

