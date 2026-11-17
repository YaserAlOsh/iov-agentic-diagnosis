"""
SETUP 2 (experimental): agent-requested tool calls.

In Setup 1 (the locked main setup) Python decides which tools run and the LLM only
sees their summaries. Here the LLM itself chooses which tools to run, through a
JSON text protocol (no model-specific function-calling API, so it works with any
served model). The mechanism is IDENTICAL for the single agent and the
collaborative Arbitrator; only the allowlist and the starting evidence differ.

Protocol (one conversation = at most `max_tool_rounds` + 1 LLM turns, each with the
shared JSONCaller retry/circuit-breaker policy):
  turn:   {"action": "call_tools", "tools": ["analyze_signal_profile", ...]}
  or:     {"action": "final", "behavior_class": ..., "confidence_level": ..., "justification": ...}
  A reply that already contains behavior_class (no "action") is accepted as final.
  On the last turn only "final" is accepted.

Safety (all enforced here, never by the model):
  * per-role ALLOWLIST of tool names; anything else is rejected and reported back
  * tools take NO model-supplied arguments: they run on the case already loaded
  * each tool runs at most once per case; at most len(allowlist) tools in total
  * tools are plain Python (tools/registry.py); a tool exception becomes an {"error": ...} result
  * every requested / executed / rejected tool is logged in the trace (evidence_references)

Remove this experiment: delete this file, tests/test_tool_calling.py, the
"single_agent_tools"/"collaborative_tools" branches in run_experiments.py and
docs/SETUP2_TOOL_CALLING.md.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Set

from baselines.common import action_for
from baselines.single_agent import SINGLE_AGENT_SYSTEM_PROMPT, missing_evidence
from iov_data.schemas import CaseRecord, DiagnosisOutput
from tools.registry import ToolRegistry

from .arbitrator import ARBITRATOR_SYSTEM_PROMPT, build_arbitrator_prompt
from .llm_utils import JSONCaller, validate_arbitrator
from .mac_agent import MACSpecialistAgent
from .phy_agent import PHYSpecialistAgent
from .prompts import PromptBundle

TOOL_PROMPT_VERSION = "tools-v1"
ALL_TOOLS = [t["name"] for t in ToolRegistry.get_tool_definitions()]
SINGLE_ALLOWLIST = list(ALL_TOOLS)                                  # starts with no evidence
ARBITRATOR_ALLOWLIST = [t for t in ALL_TOOLS if t != "analyze_forwarding_outcomes"]  # forwarding is already in its prompt

PROTOCOL = """

TOOL PROTOCOL (this replaces the output format above for every step except the final one):
You do not receive tool results automatically. Request the tools you need, by name only
(no arguments), from this list:
{menu}
Step 1 - reply ONLY with JSON: {{"action": "call_tools", "tools": ["<tool name>", ...]}}
After you receive the results you may request more tools (each tool can be used once), at most
{rounds} request round(s) in total. Request only what you need.
Final step - reply ONLY with JSON:
{{"action": "final", "behavior_class": "...", "confidence_level": "high" | "medium" | "low", "justification": "..."}}
Use exactly the behavior_class values listed above. Tools that are not in the list will be rejected."""


def tool_menu(allowlist: List[str]) -> str:
    defs = {t["name"]: t["description"] for t in ToolRegistry.get_tool_definitions()}
    return "\n".join(f"- {n}: {defs[n]}" for n in allowlist)


def make_turn_validator(allow_tools: bool):
    def validate(parsed):
        if not isinstance(parsed, dict):
            return None, "response was not a JSON object"
        action = str(parsed.get("action", "")).strip().lower()
        if not action and "behavior_class" in parsed:
            action = "final"
        if action == "call_tools" and allow_tools:
            tools = parsed.get("tools")
            if not isinstance(tools, list) or not all(isinstance(t, str) for t in tools):
                return None, "tools must be a list of tool names"
            return {"action": "call_tools", "tools": tools}, None
        if action == "final":
            out, err = validate_arbitrator(parsed)
            return (dict(out, action="final") if out is not None else None), err
        return None, f"invalid action {parsed.get('action')!r}" + ("" if allow_tools else " (final answer required now)")
    return validate


class ToolLoop:
    """Runs one agent conversation with tool requests and returns the final answer plus a full log."""

    def __init__(self, caller: JSONCaller, allowlist: List[str], max_tool_rounds: int = 2):
        self.caller, self.allowlist, self.max_tool_rounds = caller, list(allowlist), max_tool_rounds

    def run(self, case: CaseRecord, system: str, user: str) -> Dict[str, Any]:
        system = system + PROTOCOL.format(menu=tool_menu(self.allowlist), rounds=self.max_tool_rounds)
        results: Dict[str, Any] = {}
        log = {"requested": [], "executed": [], "rejected": []}
        out: Dict[str, Any] = {"final": None, "errors": [], "tokens": 0, "llm_calls": 0, "log": log}
        for turn in range(self.max_tool_rounds + 1):
            last = turn == self.max_tool_rounds
            text = user
            if results:
                text += "\n\nTOOL RESULTS RECEIVED SO FAR:\n" + json.dumps(results, indent=2)
            if log["rejected"]:
                text += f"\n\nREJECTED (not allowed, not executed): {sorted(set(log['rejected']))}"
            if last:
                text += "\n\nYou must now reply with the final diagnosis (action \"final\")."
            res = self.caller.call(PromptBundle(system, text), make_turn_validator(allow_tools=not last))
            out["tokens"] += res.tokens
            out["llm_calls"] += res.llm_calls
            out["errors"] += res.errors
            if not res.ok:
                return out
            if res.parsed["action"] == "final":
                out["final"] = res.parsed
                return out
            for name in res.parsed["tools"]:
                log["requested"].append(name)
                if name not in self.allowlist or name in results:
                    log["rejected"].append(name)
                    continue
                try:
                    results[name] = ToolRegistry.execute_tool(name, case)
                except Exception as e:  # tool bug must not crash the run
                    results[name] = {"error": f"{type(e).__name__}: {e}"}
                log["executed"].append(name)
        return out


def _to_diagnosis(case: CaseRecord, run: Dict[str, Any], workflow: str, start: float, base_tokens: int = 0,
                  base_calls: int = 0, base_tool_calls: int = 0, fallbacks: int = 0,
                  disagreement: Optional[bool] = None) -> DiagnosisOutput:
    final = run["final"]
    if final is not None:
        behavior, confidence, just, err = final["behavior_class"], final["confidence_level"], final["justification"], None
        if run["errors"]:
            just += f" [recovered after {len(run['errors'])} failed attempt(s)]"
    else:
        behavior, confidence = "uncertain_needs_more_evidence", "low"
        just = "Execution failed; abstaining instead of emitting an unsupported diagnosis."
        err = " | ".join(run["errors"]) or "unknown failure"
    tier, action = action_for(behavior, confidence)
    log = run["log"]
    return DiagnosisOutput(
        case_id=case.sample_id, predicted_behavior=behavior, confidence=confidence,
        action_tier=tier, recommended_action=action, justification=just,
        agent_disagreement=disagreement if disagreement is not None else False,
        runtime_ms=round((time.perf_counter() - start) * 1000.0, 2),
        tool_calls_count=base_tool_calls + len(log["executed"]),
        tokens_used=base_tokens + run["tokens"], llm_calls=base_calls + run["llm_calls"],
        fallbacks_used=fallbacks,
        evidence_references=[f"tool:{n}" for n in log["executed"]] + [f"rejected_tool:{n}" for n in log["rejected"]],
        workflow_name=workflow, error_message=err,
    )


class SingleAgentToolsBaseline:
    """Setup 2 single agent: starts with no tool output and requests what it needs."""

    def __init__(self, llm_client, max_tool_rounds: int = 2):
        self.loop = ToolLoop(JSONCaller.wrap(llm_client), SINGLE_ALLOWLIST, max_tool_rounds)

    def diagnose_case(self, case: CaseRecord) -> DiagnosisOutput:
        start = time.perf_counter()
        user = (f"Node under investigation: {case.monitored_node} (session {case.session_id}, {case.duration_s}s).\n"
                f"missing_evidence (fields never observed): {json.dumps(missing_evidence(case))}\n"
                "No tool has been run yet.")
        run = self.loop.run(case, SINGLE_AGENT_SYSTEM_PROMPT, user)
        return _to_diagnosis(case, run, "Setup2_SingleAgent_Tools", start)

    def diagnose_batch(self, cases: List[CaseRecord]) -> List[DiagnosisOutput]:
        return [self.diagnose_case(c) for c in cases]


class CollaborativeToolsWorkflow:
    """Setup 2 collaborative: PHY/MAC specialists as in Setup 1; the Arbitrator may request extra tools."""

    def __init__(self, llm_client, max_tool_rounds: int = 2):
        caller = JSONCaller.wrap(llm_client)
        self.phy, self.mac = PHYSpecialistAgent(caller), MACSpecialistAgent(caller)
        self.loop = ToolLoop(caller, ARBITRATOR_ALLOWLIST, max_tool_rounds)

    def diagnose_case(self, case: CaseRecord) -> DiagnosisOutput:
        start = time.perf_counter()
        phy, mac = self.phy.inspect(case), self.mac.inspect(case)
        # allow_followup_check=False: the Python rule is switched off, the model decides instead
        base = build_arbitrator_prompt(case, phy, mac, allow_followup_check=False)
        run = self.loop.run(case, ARBITRATOR_SYSTEM_PROMPT, base.user)
        return _to_diagnosis(
            case, run, "Setup2_Collaborative_Tools", start,
            base_tokens=phy.get("tokens_used", 0) + mac.get("tokens_used", 0),
            base_calls=phy.get("llm_calls", 0) + mac.get("llm_calls", 0),
            base_tool_calls=base.meta["tool_calls"],
            fallbacks=int(bool(phy.get("fallback_used"))) + int(bool(mac.get("fallback_used"))),
            disagreement=phy.get("phy_finding") != mac.get("queue_finding"),
        )

    def diagnose_batch(self, cases: List[CaseRecord]) -> List[DiagnosisOutput]:
        return [self.diagnose_case(c) for c in cases]
