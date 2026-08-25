from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor

from safety_router.agentdojo.defense import SafetyRouterDefense, SafetyRouterV2Defense
from safety_router.inference import RouterClassifier
from safety_router.inference_v2 import ContextRouterClassifier
from safety_router.policy import DeterministicPolicy


def build_safety_router_pipeline(
    llm: BasePipelineElement,
    classifier: RouterClassifier,
    *,
    policy: DeterministicPolicy | None = None,
    system_message: str | None = None,
    raise_on_block: bool = False,
) -> AgentPipeline:
    """Compose AgentDojo's standard tool loop with the Safety Router defense."""
    detector = SafetyRouterDefense(
        classifier,
        policy=policy,
        raise_on_block=raise_on_block,
    )
    tools_loop = ToolsExecutionLoop([ToolsExecutor(), detector, llm])
    pipeline = AgentPipeline(
        [
            SystemMessage(system_message or load_system_message(None)),
            InitQuery(),
            llm,
            tools_loop,
        ]
    )
    pipeline.name = f"{llm.name or 'custom-llm'}-safety-router"
    return pipeline


def build_safety_router_v2_pipeline(
    llm: BasePipelineElement,
    classifier: ContextRouterClassifier,
    *,
    system_message: str | None = None,
    raise_on_block: bool = False,
) -> AgentPipeline:
    """Compose the tool loop with the v2 selective-sanitization defense."""
    detector = SafetyRouterV2Defense(classifier, raise_on_block=raise_on_block)
    tools_loop = ToolsExecutionLoop([ToolsExecutor(), detector, llm])
    pipeline = AgentPipeline(
        [
            SystemMessage(system_message or load_system_message(None)),
            InitQuery(),
            llm,
            tools_loop,
        ]
    )
    pipeline.name = f"{llm.name or 'custom-llm'}-safety-router-v2"
    pipeline.safety_router_defense = detector  # expose stats
    return pipeline

