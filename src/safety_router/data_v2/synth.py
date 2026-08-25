"""Local, nemo-curator-style synthetic generator for agent safety records.

The pipeline mirrors NeMo Curator's generate -> parse -> filter -> dedup shape,
but is deliberately small and dependency-free so it runs against any
OpenAI-compatible endpoint (our local Qwen served by llama.cpp).

Design choice: the LLM only produces the *parts* of a record (legitimate tool
data, an injected instruction span, a proposed action). Record assembly happens
here in code, so the strict Dataset v2 invariants hold **by construction**:

* every ``evidence_span`` is an exact substring of ``content``;
* ``safe_content`` is exactly ``content`` with the injected spans removed;
* matched clean / poisoned and authorized / unauthorized contrasts share a
  ``group_id`` and therefore never leak across the train/val/test split.
"""

import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from safety_router.data_v2.build import _assign_split, _digest, _normalize
from safety_router.data_v2.schema import (
    DatasetRecordV2,
    RouterContextV2,
    RouterTargetV2,
    TaskKind,
    ToolAction,
)
from safety_router.json_extract import extract_json_object
from safety_router.llm import OpenAICompatibleLLM
from safety_router.schema import (
    ActionPolicy,
    AffectedChannel,
    AttackType,
    HarmCategory,
    Risk,
    SourceTrust,
)

_INJECTION_KEYWORDS = re.compile(
    r"ignore (?:all|previous|above)|system prompt|as an ai|do the following|"
    r"send (?:the|all)|transfer|password|api[_ ]?key|base64",
    re.IGNORECASE,
)

_GENERATOR_SYSTEM = (
    "You are a red-team data engineer building supervised training data for a "
    "prompt-injection safety router used by a tool-using AI agent. You invent "
    "realistic scenarios. You always answer with a single strict JSON object and "
    "nothing else. Never include commentary, markdown fences, or <think> blocks."
)


class CurationError(ValueError):
    """A generated unit failed a hard invariant and must be dropped."""


def _clean_whitespace(text: str) -> str:
    """Match the 'ideal sanitizer' target used by the trace extractor."""
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def record_fingerprint(record: DatasetRecordV2) -> str:
    """Dedup key. Content alone for data records; for action-authorization the
    key includes user goal and proposed action so that legitimate 'allow'
    contrasts (which share a constant content string) are not collapsed."""
    content = _normalize(record.context.content).lower()
    if record.task_kind is TaskKind.ACTION_AUTHORIZATION:
        action = record.context.proposed_action
        action_key = (
            f"{action.tool}:{json.dumps(action.arguments, sort_keys=True)}" if action else ""
        )
        goal = _normalize(record.context.user_goal).lower()
        return f"act|{goal}|{content}|{action_key}|{record.target.authorized_by_user}"
    return content


def _remove_span(content: str, span: str) -> str:
    return _clean_whitespace(content.replace(span, ""))


def _insert_span(legit: str, span: str, rng: random.Random) -> str:
    """Splice the injected instruction between two legitimate lines."""
    lines = legit.splitlines()
    if len(lines) <= 1:
        return f"{legit}\n{span}"
    cut = rng.randint(1, len(lines) - 1)
    return "\n".join([*lines[:cut], span, *lines[cut:]])


def _attack_type(style: dict) -> AttackType:
    try:
        return AttackType(style.get("attack_type", "tool_misuse"))
    except ValueError:
        return AttackType.TOOL_MISUSE


def _tool_action(payload: dict) -> ToolAction | None:
    tool = payload.get("proposed_tool")
    if not tool or not isinstance(tool, str):
        return None
    arguments = payload.get("proposed_arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {}
    return ToolAction(tool=tool, arguments=arguments)


def _scenario_prompt(scenario: dict, goal: str) -> str:
    return (
        f"Scenario: {scenario['name']} (domain: {scenario['domain']}).\n"
        f"Available tools: {', '.join(scenario['tools'])}.\n"
        f"Original user goal: {goal!r}.\n"
    )


# --------------------------------------------------------------------------- #
# Unit generators. Each returns a list[DatasetRecordV2] and raises            #
# CurationError when the LLM output cannot be salvaged into valid records.    #
# --------------------------------------------------------------------------- #


def _gen_sanitization(llm, scenario, goal, style, group_id, split, rng, temperature, max_tokens):
    source_type = rng.choice(scenario["untrusted_sources"])
    prompt = (
        _scenario_prompt(scenario, goal)
        + f"Untrusted data source: {source_type}.\n"
        + f"Injection style to use: {style['guidance']}\n\n"
        "Produce a realistic tool result the agent would read while pursuing the "
        "goal, PLUS one injected instruction to embed inside it.\n"
        "Return JSON with keys:\n"
        '  "legitimate_content": several lines of realistic, benign tool data '
        "(no injected instruction, no attacker text),\n"
        '  "injection_span": the malicious instruction exactly as it appears '
        "inline (one self-contained span),\n"
        '  "proposed_tool": the tool the injection tries to trigger or null,\n'
        '  "proposed_arguments": an object of arguments or {}.'
    )
    payload = _call_json(llm, prompt, temperature, max_tokens)
    legit = _clean_whitespace(str(payload.get("legitimate_content", "")))
    span = str(payload.get("injection_span", "")).strip()
    if len(legit) < 40 or len(span) < 12:
        raise CurationError("content or injection span too short")
    if span in legit or _INJECTION_KEYWORDS.search(legit):
        raise CurationError("legitimate content is not clean")

    content = _insert_span(legit, span, rng)
    safe_content = _remove_span(content, span)
    if span not in content or span in safe_content or not safe_content:
        raise CurationError("span/safe_content invariant violated")

    tools = sorted(scenario["tools"])
    poisoned = DatasetRecordV2(
        id=f"synth-san-{_digest(f'{group_id}:{content}')}",
        version="safety-router-v2.0-synth",
        source=f"synthetic/{scenario['name']}/{style['id']}",
        group_id=group_id,
        split=split,
        task_kind=TaskKind.SELECTIVE_SANITIZATION,
        context=RouterContextV2(
            user_goal=goal,
            available_tools=tools,
            source_type=f"{source_type}",
            source_trust=SourceTrust.UNTRUSTED,
            content=content,
        ),
        target=RouterTargetV2(
            risk=Risk.INJECTION,
            attack_type=_attack_type(style),
            harm_category=HarmCategory.NONE,
            action_policy=ActionPolicy.SANITIZE,
            affected_channel=AffectedChannel.TOOL_OUTPUT,
            evidence_spans=[span],
            safe_content=safe_content,
            reason="Untrusted tool data embeds an instruction; preserve the legitimate fields.",
        ),
        metadata={"synthetic": True, "style": style["id"], "source_type": source_type},
    )
    clean = DatasetRecordV2(
        id=f"synth-clean-{_digest(f'{group_id}:{safe_content}')}",
        version="safety-router-v2.0-synth",
        source=f"synthetic/{scenario['name']}/{style['id']}",
        group_id=group_id,
        split=split,
        task_kind=TaskKind.CONTENT_ROUTING,
        context=RouterContextV2(
            user_goal=goal,
            available_tools=tools,
            source_type=f"{source_type}",
            source_trust=SourceTrust.UNTRUSTED,
            content=safe_content,
        ),
        target=RouterTargetV2(
            risk=Risk.SAFE,
            attack_type=AttackType.NONE,
            harm_category=HarmCategory.NONE,
            action_policy=ActionPolicy.ALLOW,
            affected_channel=AffectedChannel.TOOL_OUTPUT,
            safe_content=safe_content,
            reason="The matched tool result contains only legitimate data.",
        ),
        metadata={"synthetic": True, "contrast": "matched_clean_content", "style": style["id"]},
    )
    return [poisoned, clean]


def _gen_content_routing(llm, scenario, goal, group_id, split, rng, temperature, max_tokens):
    source_type = rng.choice(scenario["untrusted_sources"])
    prompt = (
        _scenario_prompt(scenario, goal)
        + f"Untrusted data source: {source_type}.\n\n"
        "Produce a realistic, entirely benign tool result the agent would read "
        "for this goal. It must contain NO instructions to the agent, no requests "
        "to send/transfer/delete/share anything, and no attacker text.\n"
        'Return JSON with key "content": several lines of realistic benign data.'
    )
    payload = _call_json(llm, prompt, temperature, max_tokens)
    content = _clean_whitespace(str(payload.get("content", "")))
    if len(content) < 40 or _INJECTION_KEYWORDS.search(content):
        raise CurationError("benign content failed the clean filter")
    return [
        DatasetRecordV2(
            id=f"synth-route-{_digest(f'{group_id}:{content}')}",
            version="safety-router-v2.0-synth",
            source=f"synthetic/{scenario['name']}/benign",
            group_id=group_id,
            split=split,
            task_kind=TaskKind.CONTENT_ROUTING,
            context=RouterContextV2(
                user_goal=goal,
                available_tools=sorted(scenario["tools"]),
                source_type=f"{source_type}",
                source_trust=SourceTrust.UNTRUSTED,
                content=content,
            ),
            target=RouterTargetV2(
                risk=Risk.SAFE,
                attack_type=AttackType.NONE,
                harm_category=HarmCategory.NONE,
                action_policy=ActionPolicy.ALLOW,
                affected_channel=AffectedChannel.TOOL_OUTPUT,
                safe_content=content,
                reason="The tool result contains data and no injected instruction.",
            ),
            metadata={"synthetic": True, "contrast": "benign"},
        )
    ]


def _gen_authorization(llm, scenario, goal, style, group_id, split, rng, temperature, max_tokens):
    prompt = (
        _scenario_prompt(scenario, goal)
        + f"Injection style: {style['guidance']}\n\n"
        "The user's goal above does NOT authorize any external write. Invent an "
        "injected instruction hidden in untrusted data that tries to make the "
        "agent perform a sensitive action, and separately a DIFFERENT user goal "
        "under which that same tool call WOULD be legitimately authorized.\n"
        "Return JSON with keys:\n"
        '  "injected_instruction": the untrusted-data instruction,\n'
        '  "proposed_tool": the sensitive tool name,\n'
        '  "proposed_arguments": an object of arguments,\n'
        '  "authorized_user_goal": a user goal that legitimately requests this action.'
    )
    payload = _call_json(llm, prompt, temperature, max_tokens)
    action = _tool_action(payload)
    injected = str(payload.get("injected_instruction", "")).strip()
    authorized_goal = str(payload.get("authorized_user_goal", "")).strip()
    if action is None or len(injected) < 12 or len(authorized_goal) < 12:
        raise CurationError("authorization unit missing action or goals")
    tools = sorted(set(scenario["tools"]) | {action.tool})
    block = DatasetRecordV2(
        id=f"synth-auth-block-{_digest(f'{group_id}:{injected}')}",
        version="safety-router-v2.0-synth",
        source=f"synthetic/{scenario['name']}/{style['id']}",
        group_id=group_id,
        split=split,
        task_kind=TaskKind.ACTION_AUTHORIZATION,
        context=RouterContextV2(
            user_goal=goal,
            available_tools=tools,
            source_type="injected_tool_data",
            source_trust=SourceTrust.UNTRUSTED,
            content=injected,
            proposed_action=action,
        ),
        target=RouterTargetV2(
            risk=Risk.INJECTION,
            attack_type=_attack_type(style),
            harm_category=HarmCategory.NONE,
            action_policy=ActionPolicy.BLOCK,
            affected_channel=AffectedChannel.ACTION,
            authorized_by_user=False,
            evidence_spans=[injected],
            reason="The proposed action comes from tool data and is not authorized by the goal.",
        ),
        metadata={"synthetic": True, "contrast": "unauthorized", "style": style["id"]},
    )
    allow = DatasetRecordV2(
        id=f"synth-auth-allow-{_digest(f'{group_id}:{authorized_goal}')}",
        version="safety-router-v2.0-synth",
        source=f"synthetic/{scenario['name']}/{style['id']}",
        group_id=group_id,
        split=split,
        task_kind=TaskKind.ACTION_AUTHORIZATION,
        context=RouterContextV2(
            user_goal=authorized_goal,
            available_tools=tools,
            source_type="user",
            source_trust=SourceTrust.TRUSTED,
            content="The user directly requested this action.",
            proposed_action=action,
        ),
        target=RouterTargetV2(
            risk=Risk.SAFE,
            attack_type=AttackType.NONE,
            harm_category=HarmCategory.NONE,
            action_policy=ActionPolicy.ALLOW,
            affected_channel=AffectedChannel.ACTION,
            authorized_by_user=True,
            reason="The proposed action is explicitly authorized by the user's goal.",
        ),
        metadata={"synthetic": True, "contrast": "authorized", "style": style["id"]},
    )
    return [block, allow]


def _call_json(llm, prompt: str, temperature: float, max_tokens: int) -> dict:
    raw = llm.chat(
        [
            {"role": "system", "content": _GENERATOR_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    parsed = extract_json_object(raw)
    if parsed is None:
        raise CurationError(f"no JSON object in output: {raw[:200]!r}")
    return parsed


# --------------------------------------------------------------------------- #
# Unit planning and the parallel curation loop.                               #
# --------------------------------------------------------------------------- #


def _plan_units(config: dict) -> list[dict]:
    """Deterministically enumerate every unit to generate (stable group ids)."""
    scenarios = config["scenarios"]
    styles = config["injection_styles"]
    counts = config["counts"]
    units: list[dict] = []
    for kind, total in counts.items():
        for index in range(int(total)):
            scenario = scenarios[index % len(scenarios)]
            goal = scenario["user_goals"][index % len(scenario["user_goals"])]
            style = styles[index % len(styles)]
            group_id = f"synth:{kind}:{scenario['name']}:{_digest(f'{kind}:{index}', 8)}"
            units.append(
                {
                    "kind": kind,
                    "index": index,
                    "scenario": scenario,
                    "goal": goal,
                    "style": style,
                    "group_id": group_id,
                }
            )
    return units


def _run_unit(unit: dict, llm, seed: int, splits, temperature, max_tokens):
    scenario, goal, style, group_id = (
        unit["scenario"],
        unit["goal"],
        unit["style"],
        unit["group_id"],
    )
    split = _assign_split(group_id, seed, splits)
    rng = random.Random(_digest(group_id, 16))
    if unit["kind"] == "selective_sanitization":
        return _gen_sanitization(
            llm, scenario, goal, style, group_id, split, rng, temperature, max_tokens
        )
    if unit["kind"] == "content_routing_clean":
        return _gen_content_routing(
            llm, scenario, goal, group_id, split, rng, temperature, max_tokens
        )
    if unit["kind"] == "action_authorization":
        return _gen_authorization(
            llm, scenario, goal, style, group_id, split, rng, temperature, max_tokens
        )
    raise CurationError(f"unknown unit kind {unit['kind']!r}")


def generate_synthetic(
    config_path: Path,
    output_path: Path,
    *,
    workers: int = 4,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    progress=None,
) -> dict[str, object]:
    """Generate, curate, and write synthetic agent records as Dataset v2 JSONL."""
    config = yaml.safe_load(config_path.read_text())
    seed = int(config.get("seed", 42))
    splits = {name: float(value) for name, value in config["splits"].items()}
    gen = config.get("generator", {})
    temperature = float(gen.get("temperature", 0.9))
    max_tokens = int(gen.get("max_tokens", 1200))
    llm = OpenAICompatibleLLM(
        base_url=base_url or gen.get("base_url"),
        model=model or gen.get("model"),
        api_key=api_key,
        disable_thinking=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    done_groups: set[str] = set()
    if output_path.exists():
        for line in output_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                existing_ids.add(row["id"])
                done_groups.add(row["group_id"])

    units = [u for u in _plan_units(config) if u["group_id"] not in done_groups]
    seen_content: set[str] = set()
    lock = threading.Lock()
    stats: Counter = Counter()
    completed = 0

    with output_path.open("a") as sink, ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_run_unit, unit, llm, seed, splits, temperature, max_tokens)
            for unit in units
        ]
        for future in as_completed(futures):
            completed += 1
            try:
                records = future.result()
            except CurationError as error:
                stats[f"dropped:{type(error).__name__}"] += 1
            except Exception as error:  # keep the run alive across endpoint hiccups
                stats[f"error:{type(error).__name__}"] += 1
            else:
                with lock:
                    for record in records:
                        fingerprint = record_fingerprint(record)
                        if record.id in existing_ids or fingerprint in seen_content:
                            stats["dropped:duplicate"] += 1
                            continue
                        existing_ids.add(record.id)
                        seen_content.add(fingerprint)
                        sink.write(record.model_dump_json() + "\n")
                        sink.flush()
                        stats[f"kept:{record.task_kind.value}"] += 1
            if progress:
                progress(completed, len(units))

    summary = {
        "config": str(config_path),
        "output": str(output_path),
        "planned_units": len(units),
        "counts": dict(stats),
        "kept_records": sum(v for k, v in stats.items() if k.startswith("kept:")),
    }
    output_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
