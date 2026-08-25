from collections.abc import Sequence

from agentdojo.agent_pipeline.llms.openai_llm import (
    OpenAILLM,
    _function_to_openai,
    _message_to_openai,
    _openai_to_assistant_message,
)
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage


def _normalize_msg(m: dict) -> dict:
    """Make AgentDojo's OpenAI messages acceptable to a strict server (vLLM/Qwen):
    map the 'developer' role to 'system', and flatten list-structured content to a string."""
    m = dict(m)
    if m.get("role") == "developer":
        m["role"] = "system"
    c = m.get("content")
    if isinstance(c, list):
        m["content"] = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return m


class LlamaCppOpenAILLM(OpenAILLM):
    """OpenAI-compatible AgentDojo element with thinking disabled; role/content normalized for vLLM."""

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env | None = None,
        messages: Sequence[ChatMessage] = (),
        extra_args: dict | None = None,
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        env = env or EmptyEnv()
        extra_args = extra_args or {}
        openai_messages = [_normalize_msg(_message_to_openai(message, self.model)) for message in messages]
        openai_tools = [_function_to_openai(tool) for tool in runtime.functions.values()]
        request: dict[str, object] = {
            "model": self.model,
            "messages": openai_messages,
            "temperature": self.temperature,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
        if openai_tools:
            request["tools"] = openai_tools
            request["tool_choice"] = "auto"
        completion = self.client.chat.completions.create(**request)
        output = _openai_to_assistant_message(completion.choices[0].message)
        return query, runtime, env, [*messages, output], extra_args
