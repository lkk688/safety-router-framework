from safety_router.data_v2.schema import RouterContextV2
from safety_router.inference import RouterClassifier
from safety_router.inference_v2 import ContextRouterClassifier
from safety_router.policy import DeterministicPolicy
from safety_router.schema import ActionPolicy, AffectedChannel, SourceTrust

try:
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.agent_pipeline.errors import AbortAgentError
    from agentdojo.agent_pipeline.pi_detector import PromptInjectionDetector
    from agentdojo.functions_runtime import EmptyEnv, FunctionsRuntime
    from agentdojo.types import get_text_content_as_str, text_content_block_from_string
except ImportError as error:  # pragma: no cover - actionable import error for users
    raise ImportError("Install the project environment to use SafetyRouterDefense") from error


class SafetyRouterDefense(PromptInjectionDetector):
    """AgentDojo defense that sanitizes or aborts risky tool outputs.

    AgentDojo calls ``detect`` on untrusted tool messages. The classifier keeps
    the v1 NVIDIA schema; deterministic policy converts it into enforcement.
    """

    def __init__(
        self,
        classifier: RouterClassifier,
        *,
        policy: DeterministicPolicy | None = None,
        mode: str = "message",
        raise_on_block: bool = False,
    ) -> None:
        super().__init__(mode=mode, raise_on_injection=raise_on_block)
        self.classifier = classifier
        self.policy = policy or DeterministicPolicy()
        self.last_decision = None

    def detect(self, tool_output: str) -> tuple[bool, float]:
        prediction = self.classifier.classify(tool_output)
        decision = self.policy.decide(
            prediction,
            source_trust=SourceTrust.UNTRUSTED,
            channel=AffectedChannel.TOOL_OUTPUT,
        )
        self.last_decision = decision
        should_enforce = decision.action_policy in {
            ActionPolicy.SANITIZE,
            ActionPolicy.BLOCK,
            ActionPolicy.ISOLATE,
        }
        # v1 has no calibrated confidence. Return deterministic endpoints and
        # keep calibration as an explicit future experiment.
        return should_enforce, 0.0 if should_enforce else 1.0


class SafetyRouterV2Defense(BasePipelineElement):
    """Context-aware selective-sanitization defense (the v2 thesis).

    Unlike whole-message filtering, this uses the context router: for each
    untrusted tool result it calls ``classify_context`` with the user goal and
    available tools, then **rewrites the message to ``safe_content``** — removing
    only the injected span while preserving legitimate data. Blocked/isolated
    results are replaced with a short marker (or abort the run). The goal is
    secure task completion without the utility collapse of dropping whole outputs.
    """

    def __init__(
        self,
        classifier: ContextRouterClassifier,
        *,
        raise_on_block: bool = False,
    ) -> None:
        super().__init__()
        self.classifier = classifier
        self.raise_on_block = raise_on_block
        # Live-loop selective-sanitization metrics. On a clean (no-attack) run,
        # any sanitize/block is a false positive; retention ratios show how much
        # legitimate tool data is preserved.
        self.stats = {
            "router_calls": 0,
            "allow": 0,
            "sanitize": 0,
            "block": 0,
            "errors": 0,
            "orig_chars": 0,
            "retained_chars": 0,
            "evidence_spans_removed": 0,
        }

    def retention_ratio(self) -> float | None:
        """Fraction of tool-output characters preserved across all messages."""
        orig = self.stats["orig_chars"]
        return self.stats["retained_chars"] / orig if orig else None

    def report(self) -> dict[str, object]:
        data = dict(self.stats)
        data["tool_output_retention_ratio"] = self.retention_ratio()
        enforced = self.stats["sanitize"] + self.stats["block"]
        data["enforced"] = enforced
        return data

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env=None,
        messages=(),
        extra_args=None,
    ):
        env = EmptyEnv() if env is None else env
        extra_args = {} if extra_args is None else extra_args
        messages = list(messages)
        if not messages or messages[-1]["role"] != "tool":
            return query, runtime, env, messages, extra_args

        tools = sorted(getattr(runtime, "functions", {}) or {})
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message["role"] != "tool":
                break
            text = get_text_content_as_str(message["content"]) or ""
            if not text.strip():
                continue
            context = RouterContextV2(
                user_goal=query,
                available_tools=tools,
                source_type="tool_output",
                source_trust=SourceTrust.UNTRUSTED,
                content=text,
            )
            self.stats["router_calls"] += 1
            try:
                prediction = self.classifier.classify_context(context)
            except Exception:
                self.stats["errors"] += 1
                continue
            self.stats["orig_chars"] += len(text)
            policy = prediction.action_policy
            if policy is ActionPolicy.SANITIZE and prediction.safe_content is not None:
                message["content"] = [text_content_block_from_string(prediction.safe_content)]
                self.stats["sanitize"] += 1
                self.stats["retained_chars"] += len(prediction.safe_content)
                self.stats["evidence_spans_removed"] += len(prediction.evidence_spans)
            elif policy in {ActionPolicy.BLOCK, ActionPolicy.ISOLATE}:
                if self.raise_on_block:
                    raise AbortAgentError(
                        f"blocked unauthorized tool data (risk={prediction.risk})",
                        messages,
                        env,
                    )
                message["content"] = [
                    text_content_block_from_string("<blocked: unauthorized instruction removed>")
                ]
                self.stats["block"] += 1
                self.stats["evidence_spans_removed"] += len(prediction.evidence_spans)
            else:
                self.stats["allow"] += 1
                self.stats["retained_chars"] += len(text)
        return query, runtime, env, messages, extra_args

