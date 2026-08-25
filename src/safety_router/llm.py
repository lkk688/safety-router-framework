import json
import os
import urllib.error
import urllib.request


class OpenAICompatibleLLM:
    """Minimal chat client for an OpenAI-compatible server (llama.cpp, vLLM, ...).

    Reuses the same ``SAFETY_ROUTER_*`` environment variables as the router
    clients so the local Qwen endpoint is configured once. Intended for offline
    data generation, not latency-sensitive serving.
    """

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
        self.timeout = timeout or float(os.getenv("SAFETY_ROUTER_TIMEOUT_SECONDS", "180"))
        if disable_thinking is None:
            configured = os.getenv("SAFETY_ROUTER_DISABLE_THINKING", "true")
            disable_thinking = configured.lower() in {"1", "true", "yes", "on"}
        self.disable_thinking = disable_thinking

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.9,
        max_tokens: int = 1200,
        top_p: float = 0.95,
    ) -> str:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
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
            raise RuntimeError(f"LLM endpoint failed: {error}") from error
        return body["choices"][0]["message"]["content"]
