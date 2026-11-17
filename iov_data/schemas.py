"""
Data models and typed schemas for the IoV Telemetry Diagnosis System.
Strictly ensures ground truth separation and standard contracts between agents.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# Canonical 6 behavior classes in the dataset
BEHAVIOR_CLASSES = [
    "honest_normal",
    "honest_link_degradation",
    "honest_congestion_full_queue",
    "malicious_blackhole",
    "malicious_selective_forwarding",
    "uncertain_needs_more_evidence",
]

# Binary classification partition
BENIGN_CLASSES = {
    "honest_normal",
    "honest_link_degradation",
    "honest_congestion_full_queue",
}
MALICIOUS_CLASSES = {
    "malicious_blackhole",
    "malicious_selective_forwarding",
}
UNCERTAIN_CLASSES = {
    "uncertain_needs_more_evidence",
}


@dataclass
class GroundTruth:
    true_behavior: str
    generation_case: str
    difficulty: str
    actual_packets_received: int
    actual_packets_forwarded: int
    rx_observation_probability: float = 0.0
    tx_observation_probability: float = 0.0
    node_self_report_truthful: bool = True
    actual_current_availability: str = "available"

    @property
    def is_malicious(self) -> bool:
        return self.true_behavior in MALICIOUS_CLASSES

    @property
    def is_benign(self) -> bool:
        return self.true_behavior in BENIGN_CLASSES

    @property
    def is_uncertain(self) -> bool:
        return self.true_behavior in UNCERTAIN_CLASSES


def _num(value: Any, default: float = 0.0) -> float:
    """float() that tolerates None / missing values (e.g. null delay in raw data)."""
    try:
        return default if value is None else float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class PHYEvidencePacket:
    sample_id: str
    session_id: str
    monitored_node: str
    duration_s: float
    # Wireless samples
    watchdog_measured_rssi: List[Dict[str, float]]
    upstream_to_monitored_rssi: List[Dict[str, float]]
    monitored_to_downstream_rssi: List[Dict[str, float]]
    # Mobility
    speed_samples_mps: List[Dict[str, float]]
    heading_samples_deg: List[Dict[str, float]]
    # Protocol willingness
    willingness_samples: List[Dict[str, Any]]


@dataclass
class MACQueueEvidencePacket:
    sample_id: str
    session_id: str
    monitored_node: str
    duration_s: float
    # Buffer and queue counters
    queue_occupancy_percent_samples: List[Dict[str, float]]
    queue_drop_percent: float
    avg_forwarding_delay_ms: float
    observed_route_change_count: int


@dataclass
class ForwardingSummaryPacket:
    sample_id: str
    session_id: str
    monitored_node: str
    duration_s: float
    # Directly observed
    packets_overheard_received: int
    packets_overheard_forwarded: int
    # Upstream / downstream counters
    upstream_sent_counter: int
    downstream_received_counter: int
    # Multi-watchdog reports
    other_watchdog_reports: List[Dict[str, Any]]


@dataclass
class BlockchainContextPacket:
    sample_id: str
    monitored_node: str
    historical_reputation_score: float
    payment_status: str
    historical_por_summary: str


@dataclass
class CaseRecord:
    sample_id: str
    session_id: str
    monitored_node: str
    difficulty: str
    duration_s: float
    raw_sources: Dict[str, Any]
    ground_truth: GroundTruth  # For evaluation ONLY, never passed to diagnosing agents!

    def get_phy_packet(self) -> PHYEvidencePacket:
        sources = self.raw_sources
        direct = sources.get("watchdog_direct_observation", {})
        proto = sources.get("protocol_message", {})
        mobility = proto.get("advertised_mobility_window", {})
        query = sources.get("node_or_neighbor_query", {})
        links = query.get("reported_link_quality_window", {})

        return PHYEvidencePacket(
            sample_id=self.sample_id,
            session_id=self.session_id,
            monitored_node=self.monitored_node,
            duration_s=self.duration_s,
            watchdog_measured_rssi=direct.get("watchdog_measured_rssi_from_node_dbm_samples", []),
            upstream_to_monitored_rssi=links.get("upstream_to_monitored_rssi_dbm_samples", []),
            monitored_to_downstream_rssi=links.get("monitored_to_downstream_rssi_dbm_samples", []),
            speed_samples_mps=mobility.get("speed_samples_mps", []),
            heading_samples_deg=mobility.get("heading_samples_deg", []),
            willingness_samples=proto.get("willingness_samples", []),
        )

    def get_mac_queue_packet(self) -> MACQueueEvidencePacket:
        sources = self.raw_sources
        direct = sources.get("watchdog_direct_observation", {})
        query = sources.get("node_or_neighbor_query", {})
        report = query.get("monitored_node_report", {})

        return MACQueueEvidencePacket(
            sample_id=self.sample_id,
            session_id=self.session_id,
            monitored_node=self.monitored_node,
            duration_s=self.duration_s,
            queue_occupancy_percent_samples=report.get("queue_occupancy_percent_samples", []),
            queue_drop_percent=_num(report.get("queue_drop_percent")),
            avg_forwarding_delay_ms=_num(direct.get("avg_forwarding_delay_ms")),
            observed_route_change_count=int(_num(direct.get("observed_route_change_count"))),
        )

    def get_forwarding_packet(self) -> ForwardingSummaryPacket:
        sources = self.raw_sources
        direct = sources.get("watchdog_direct_observation", {})
        other = sources.get("other_watchdog_query", {})

        return ForwardingSummaryPacket(
            sample_id=self.sample_id,
            session_id=self.session_id,
            monitored_node=self.monitored_node,
            duration_s=self.duration_s,
            packets_overheard_received=int(_num(direct.get("packets_overheard_received"))),
            packets_overheard_forwarded=int(_num(direct.get("packets_overheard_forwarded"))),
            upstream_sent_counter=int(_num(other.get("upstream_sent_counter"))),
            downstream_received_counter=int(_num(other.get("downstream_received_counter"))),
            other_watchdog_reports=other.get("watchdog_reports", []),
        )

    def get_blockchain_packet(self) -> BlockchainContextPacket:
        sources = self.raw_sources
        chain = sources.get("blockchain_read", {})
        return BlockchainContextPacket(
            sample_id=self.sample_id,
            monitored_node=self.monitored_node,
            historical_reputation_score=_num(chain.get("historical_reputation_score"), 0.5),
            payment_status=str(chain.get("payment_status", "pending")),
            historical_por_summary=str(chain.get("historical_por_summary", "insufficient_history")),
        )


@dataclass
class DiagnosisOutput:
    case_id: str
    predicted_behavior: str
    confidence: str = "medium"  # "low", "medium", "high"
    action_tier: str = "suspicious_hold_and_validate"
    recommended_action: Dict[str, str] = field(default_factory=dict)
    justification: str = ""
    evidence_references: List[str] = field(default_factory=list)
    agent_disagreement: bool = False
    runtime_ms: float = 0.0
    tool_calls_count: int = 0
    tokens_used: int = 0
    llm_calls: int = 0
    fallbacks_used: int = 0  # specialist steps that fell back to the deterministic report
    workflow_name: str = ""
    error_message: Optional[str] = None
