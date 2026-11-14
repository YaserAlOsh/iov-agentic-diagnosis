"""
Shared helpers for the baselines: mapping a predicted class and confidence to the
dataset's action tier and recommended MeshChain action.

The mapping mirrors the label scheme used in the supplied dataset annotations
(observed on the training split): benign classes always map to a no-penalty
mitigation tier; malicious classes map to ``high_confidence_block`` only at high
confidence and otherwise to ``suspicious_hold_and_validate``; abstention maps to
``uncertain_monitor``.
"""

from __future__ import annotations

from typing import Dict, Tuple

from iov_data.schemas import BEHAVIOR_CLASSES, MALICIOUS_CLASSES

ACTION_TIERS: Dict[str, str] = {
    "honest_normal": "benign_no_penalty",
    "honest_link_degradation": "benign_link_mitigation",
    "honest_congestion_full_queue": "benign_congestion_mitigation",
    "uncertain_needs_more_evidence": "uncertain_monitor",
}

RECOMMENDED_ACTIONS: Dict[str, Dict[str, str]] = {
    "benign_no_penalty": {
        "network_action": "continue_monitoring",
        "payment_action": "payment_based_on_verified_contribution",
        "validation_action": "normal_post_session_PoR",
        "penalty_action": "no_penalty",
    },
    "benign_link_mitigation": {
        "network_action": "reduce_link_priority",
        "payment_action": "payment_based_on_verified_contribution",
        "validation_action": "normal_post_session_PoR",
        "penalty_action": "no_penalty",
    },
    "benign_congestion_mitigation": {
        "network_action": "load_balance_away_from_node",
        "payment_action": "payment_based_on_verified_contribution",
        "validation_action": "normal_post_session_PoR",
        "penalty_action": "no_penalty",
    },
    "high_confidence_block": {
        "network_action": "block_node",
        "payment_action": "deny_or_freeze_payment",
        "validation_action": "post_session_validation_required",
        "penalty_action": "mark_malicious",
    },
    "suspicious_hold_and_validate": {
        "network_action": "reroute_around_suspected_node",
        "payment_action": "temporary_payment_hold",
        "validation_action": "escalate_to_post_session_PoR",
        "penalty_action": "penalty_pending_validation",
    },
    "uncertain_monitor": {
        "network_action": "continue_monitoring",
        "payment_action": "no_payment_change_yet",
        "validation_action": "no_validator_escalation_yet",
        "penalty_action": "no_penalty",
    },
}


def action_for(behavior: str, confidence: str) -> Tuple[str, Dict[str, str]]:
    """Return (action_tier, recommended_action) for a predicted class and confidence level."""
    if behavior not in BEHAVIOR_CLASSES:
        behavior = "uncertain_needs_more_evidence"
    if behavior in MALICIOUS_CLASSES:
        tier = "high_confidence_block" if confidence == "high" else "suspicious_hold_and_validate"
    else:
        tier = ACTION_TIERS[behavior]
    return tier, dict(RECOMMENDED_ACTIONS[tier])
