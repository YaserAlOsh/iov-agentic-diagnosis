"""
Non-Agentic Baseline 1: PDR Threshold Rule.
Implements a fast, deterministic baseline for packet loss attribution.
Thresholds can be tuned on the validation set.
"""

from __future__ import annotations
import time
from typing import Dict, List, Optional
from iov_data.schemas import CaseRecord, DiagnosisOutput
from tools.wireless_tools import analyze_signal_profile
from tools.queue_tools import analyze_queue_congestion
from tools.forwarding_tools import analyze_forwarding_outcomes


class PDRRuleBaseline:
    def __init__(
        self,
        normal_pdr_thresh: float = 0.90,
        blackhole_pdr_thresh: float = 0.20,
        selective_pdr_thresh: float = 0.75,
    ):
        self.normal_pdr_thresh = normal_pdr_thresh
        self.blackhole_pdr_thresh = blackhole_pdr_thresh
        self.selective_pdr_thresh = selective_pdr_thresh

    def diagnose_case(self, case: CaseRecord) -> DiagnosisOutput:
        start_time = time.perf_counter()

        fwd_stats = analyze_forwarding_outcomes(case.get_forwarding_packet())
        pdr = fwd_stats["local_pdr"]

        phy_stats = analyze_signal_profile(case.get_phy_packet())
        queue_stats = analyze_queue_congestion(case.get_mac_queue_packet())

        # Heuristic decision tree
        if pdr >= self.normal_pdr_thresh:
            pred_behavior = "honest_normal"
            confidence = "high"
            action_tier = "benign_no_penalty"
            reason = f"High delivery ratio ({pdr:.2f} >= {self.normal_pdr_thresh})."
        elif phy_stats["link_degradation_indicated"]:
            pred_behavior = "honest_link_degradation"
            confidence = "medium"
            action_tier = "benign_link_mitigation"
            reason = f"Loss accompanied by severe wireless link degradation (mean up/down RSSI < -72 dBm)."
        elif queue_stats["congestion_indicated"]:
            pred_behavior = "honest_congestion_full_queue"
            confidence = "medium"
            action_tier = "benign_congestion_mitigation"
            reason = f"Loss accompanied by queue congestion (drop={queue_stats['queue_drop_percent']}%, occ={queue_stats['queue_occupancy_stats']['mean']}%)."
        elif pdr <= self.blackhole_pdr_thresh:
            pred_behavior = "malicious_blackhole"
            confidence = "high"
            action_tier = "high_confidence_block"
            reason = f"Extreme packet drop ({pdr:.2f} <= {self.blackhole_pdr_thresh}) with healthy link and queue."
        elif pdr <= self.selective_pdr_thresh:
            pred_behavior = "malicious_selective_forwarding"
            confidence = "medium"
            action_tier = "suspicious_hold_and_validate"
            reason = f"Unexplained moderate packet loss ({pdr:.2f}) without benign physical or queue justification."
        else:
            pred_behavior = "uncertain_needs_more_evidence"
            confidence = "low"
            action_tier = "uncertain_monitor"
            reason = f"Ambiguous delivery ratio ({pdr:.2f}) with borderline conditions."

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return DiagnosisOutput(
            case_id=case.sample_id,
            predicted_behavior=pred_behavior,
            confidence=confidence,
            action_tier=action_tier,
            justification=reason,
            runtime_ms=round(elapsed_ms, 2),
            tool_calls_count=3,
            tokens_used=0,
            workflow_name="Baseline_PDR_Rule",
        )

    def diagnose_batch(self, cases: List[CaseRecord]) -> List[DiagnosisOutput]:
        return [self.diagnose_case(c) for c in cases]
