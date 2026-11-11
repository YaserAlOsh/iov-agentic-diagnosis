"""
Deterministic MAC and Queue analysis tools.
Evaluates buffer congestion, queue drops, and delay metrics.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List
from iov_data.schemas import MACQueueEvidencePacket
from .wireless_tools import _compute_stats


def analyze_queue_congestion(packet: MACQueueEvidencePacket) -> Dict[str, Any]:
    """
    Evaluates queue occupancy samples, drop percentage, and transit delay.
    """
    occupancies = [s["value"] for s in packet.queue_occupancy_percent_samples if "value" in s]
    occ_stats = _compute_stats(occupancies)

    # Count samples where buffer is critically loaded (> 75%)
    saturated_samples = sum(1 for x in occupancies if x >= 75.0)
    saturation_ratio = round(saturated_samples / len(occupancies), 2) if occupancies else 0.0

    # Congestion criteria
    congestion_indicated = (
        occ_stats["mean"] >= 65.0
        or packet.queue_drop_percent >= 10.0
        or saturation_ratio >= 0.3
    )

    return {
        "queue_occupancy_stats": occ_stats,
        "queue_drop_percent": round(packet.queue_drop_percent, 2),
        "saturation_ratio": saturation_ratio,
        "avg_forwarding_delay_ms": round(packet.avg_forwarding_delay_ms, 2),
        "observed_route_change_count": packet.observed_route_change_count,
        "congestion_indicated": congestion_indicated,
        "high_delay_flag": packet.avg_forwarding_delay_ms > 60.0,
    }
