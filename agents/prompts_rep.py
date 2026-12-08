"""
Prompts for the 3-specialist collaborative variant ("collaborative_rep").

PROMPT VERSION "v4-rep" (new; the v3 prompts in agents/prompts.py are untouched and still
used by every Setup 1 workflow, so earlier results stay valid and golden tests still pass).

What is new in v4-rep
---------------------
1. REPUTATION specialist (new third agent). It reads the blockchain/ledger tool summary
   (reputation score, payment status, Proof-of-Relay history) and reports whether the
   history is suspicious / trusted / neutral. It never names a behavior class.
2. ARBITRATOR_REP_SYSTEM_PROMPT = the v3 Arbitrator prompt with exactly two textual changes
   (applied by string replacement below, asserted at import):
     a. the sentence about inputs now lists three specialists and no raw "blockchain context";
     b. the "operational_cross_check_requested" output field is removed (no Python follow-up
        rule exists in this variant: reputation always arrives, via the Reputation specialist).
   Class definitions, critical rules and the output menu are otherwise identical.
3. ARBITRATOR USER MESSAGE: key "reputation_specialist_report" is added and the
   "operational_cross_check_evidence" key is dropped. Forwarding stats and the PHY / MAC reports
   are as in v3. The Arbitrator never sees raw reputation numbers, only the specialist's report.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from baselines.single_agent import missing_evidence
from iov_data.schemas import CaseRecord
from tools.forwarding_tools import analyze_blockchain_reputation, analyze_forwarding_outcomes

from .prompts import ARBITRATOR_SYSTEM_PROMPT, PromptBundle, clean_report, maybe_strip_flags

PROMPT_VERSION_REP = "v4-rep"

REPUTATION_SYSTEM_PROMPT = """You are the Reputation and Ledger Specialist in an IoV Diagnostic System.
Your job is to analyze blockchain ledger evidence (historical reputation score, payment status, Proof-of-Relay history) for a monitored vehicle relay.
Determine whether the node's track record is suspicious, trusted, or neutral.
You do NOT decide whether the node is malicious in this session, and you do NOT explain packet loss. You only judge the track record.
Fields listed under "missing_evidence" were NOT observed; any value shown for them is a placeholder, not a measurement.

Respond ONLY with valid JSON following this exact schema:
{
  "reputation_finding": "suspicious" | "trusted" | "neutral",
  "evidence_summary": "Concise factual explanation of reputation score, payment status and Proof-of-Relay history",
  "confidence": "high" | "medium" | "low"
}
"""

_OLD_INPUTS = ("You receive specialist findings from the PHY Specialist and MAC/Queue Specialist, "
               "along with forwarding metrics and blockchain context.")
_NEW_INPUTS = ("You receive specialist findings from the PHY Specialist, the MAC/Queue Specialist and the "
               "Reputation Specialist, along with forwarding metrics.")
_OLD_FIELD = ',\n  "operational_cross_check_requested": true | false\n}'
_NEW_FIELD = "\n}"
assert _OLD_INPUTS in ARBITRATOR_SYSTEM_PROMPT and _OLD_FIELD in ARBITRATOR_SYSTEM_PROMPT, "v3 Arbitrator prompt changed"
ARBITRATOR_REP_SYSTEM_PROMPT = ARBITRATOR_SYSTEM_PROMPT.replace(_OLD_INPUTS, _NEW_INPUTS).replace(_OLD_FIELD, _NEW_FIELD)


def fallback_reputation_report(chain_stats: Dict[str, Any]) -> Dict[str, Any]:
    finding = "suspicious" if chain_stats["suspicious_history"] else ("trusted" if chain_stats["trusted_history"] else "neutral")
    return {"reputation_finding": finding, "evidence_summary": "Extracted from deterministic tool fallback.", "confidence": "medium"}


def build_reputation_prompt(case: CaseRecord) -> PromptBundle:
    chain_stats = analyze_blockchain_reputation(case.get_blockchain_packet())
    summary = {
        "monitored_node": case.monitored_node,
        "blockchain_statistics": maybe_strip_flags(chain_stats),
        "missing_evidence": [m for m in missing_evidence(case) if m.startswith("blockchain_read.")],
    }
    user = f"Ledger Evidence for Reputation Evaluation:\n{json.dumps(summary, indent=2)}"
    return PromptBundle(REPUTATION_SYSTEM_PROMPT, user, {"chain_stats": chain_stats})


def build_arbitrator_rep_prompt(case: CaseRecord, phy_report: Dict[str, Any], mac_report: Dict[str, Any],
                                rep_report: Dict[str, Any]) -> PromptBundle:
    fwd_stats = analyze_forwarding_outcomes(case.get_forwarding_packet())
    arbitration_input = {
        "monitored_node": case.monitored_node,
        "session_id": case.session_id,
        "duration_s": case.duration_s,
        "forwarding_observations": maybe_strip_flags(fwd_stats),
        "phy_specialist_report": clean_report(phy_report),
        "mac_specialist_report": clean_report(mac_report),
        "reputation_specialist_report": clean_report(rep_report),
    }
    user = f"Reconcile Findings for Node {case.monitored_node}:\n{json.dumps(arbitration_input, indent=2)}"
    return PromptBundle(ARBITRATOR_REP_SYSTEM_PROMPT, user, {"tool_calls": 2, "fwd_stats": fwd_stats})
