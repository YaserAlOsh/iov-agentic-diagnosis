"""
Deterministic Physical Layer (PHY) wireless analysis tools.
Extracts empirical signal statistics without hallucination.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List
from iov_data.schemas import PHYEvidencePacket


def _compute_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    n = len(values)
    mean_val = sum(values) / n
    variance = sum((x - mean_val) ** 2 for x in values) / n if n > 1 else 0.0
    return {
        "count": n,
        "mean": round(mean_val, 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "std": round(math.sqrt(variance), 2),
    }


def analyze_signal_profile(packet: PHYEvidencePacket) -> Dict[str, Any]:
    """
    Computes summary signal statistics for all available radio links.
    """
    wd_rssi = [s["value"] for s in packet.watchdog_measured_rssi if "value" in s]
    up_rssi = [s["value"] for s in packet.upstream_to_monitored_rssi if "value" in s]
    down_rssi = [s["value"] for s in packet.monitored_to_downstream_rssi if "value" in s]

    wd_stats = _compute_stats(wd_rssi)
    up_stats = _compute_stats(up_rssi)
    down_stats = _compute_stats(down_rssi)

    # Threshold for weak link in IoV DSRC/C-V2X (typically < -75 dBm is degraded, < -82 dBm is severe)
    is_upstream_severely_degraded = up_stats["mean"] < -72.0 or up_stats["min"] < -80.0
    is_downstream_severely_degraded = down_stats["mean"] < -72.0 or down_stats["min"] < -80.0
    is_watchdog_link_weak = wd_stats["mean"] < -72.0

    return {
        "watchdog_rssi_stats": wd_stats,
        "upstream_rssi_stats": up_stats,
        "downstream_rssi_stats": down_stats,
        "is_upstream_severely_degraded": is_upstream_severely_degraded,
        "is_downstream_severely_degraded": is_downstream_severely_degraded,
        "is_watchdog_link_weak": is_watchdog_link_weak,
        "link_degradation_indicated": is_upstream_severely_degraded or is_downstream_severely_degraded,
    }


def analyze_mobility_profile(packet: PHYEvidencePacket) -> Dict[str, Any]:
    """
    Computes speed and heading dynamics that could cause Doppler shift or NLOS shadowing.
    """
    speeds = [s["value"] for s in packet.speed_samples_mps if "value" in s]
    headings = [s["value"] for s in packet.heading_samples_deg if "value" in s]

    speed_stats = _compute_stats(speeds)

    # Compute heading displacement
    heading_change = 0.0
    if len(headings) >= 2:
        # Smallest angular difference, so a 359 -> 1 crossing counts as 2 degrees, not 358.
        diffs = [abs((headings[i] - headings[i - 1] + 180.0) % 360.0 - 180.0) for i in range(1, len(headings))]
        heading_change = round(sum(diffs), 2)

    return {
        "speed_mps_stats": speed_stats,
        "total_heading_turn_deg": heading_change,
        "high_mobility_detected": speed_stats["mean"] > 15.0 or heading_change > 45.0,
    }
