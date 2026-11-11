"""
Deterministic Forwarding Observation and Cross-Watchdog Analysis Tools.
"""

from __future__ import annotations
from typing import Any, Dict, List
from iov_data.schemas import ForwardingSummaryPacket, BlockchainContextPacket


def analyze_forwarding_outcomes(packet: ForwardingSummaryPacket) -> Dict[str, Any]:
    """
    Computes packet delivery ratios, drop deficits, and cross-watchdog consistency.
    """
    rx = packet.packets_overheard_received
    tx = packet.packets_overheard_forwarded

    pdr = round(tx / rx, 4) if rx > 0 else 1.0
    packet_deficit = max(0, rx - tx)

    # Check external counters
    upstream_sent = packet.upstream_sent_counter
    downstream_recv = packet.downstream_received_counter
    network_pdr = round(downstream_recv / upstream_sent, 4) if upstream_sent > 0 else 1.0

    # Cross-watchdog comparison
    other_reports = packet.other_watchdog_reports
    other_pdrs = []
    for r in other_reports:
        o_rx = r.get("packets_overheard_received", 0)
        o_tx = r.get("packets_overheard_forwarded", 0)
        if o_rx > 0:
            other_pdrs.append(round(o_tx / o_rx, 4))

    avg_other_pdr = round(sum(other_pdrs) / len(other_pdrs), 4) if other_pdrs else None

    # Discrepancy check between local and peer watchdogs
    watchdog_discrepancy = False
    if avg_other_pdr is not None:
        watchdog_discrepancy = abs(pdr - avg_other_pdr) > 0.25

    return {
        "local_rx": rx,
        "local_tx": tx,
        "local_pdr": pdr,
        "packet_deficit": packet_deficit,
        "upstream_sent": upstream_sent,
        "downstream_received": downstream_recv,
        "network_level_pdr": network_pdr,
        "peer_watchdogs_count": len(other_reports),
        "peer_average_pdr": avg_other_pdr,
        "watchdog_discrepancy": watchdog_discrepancy,
        "severe_loss_indicated": pdr < 0.60 or network_pdr < 0.60,
    }


def analyze_blockchain_reputation(packet: BlockchainContextPacket) -> Dict[str, Any]:
    """
    Summarizes ledger reputation history and payment/dispute flags.
    """
    rep = packet.historical_reputation_score
    status = packet.payment_status
    por = packet.historical_por_summary

    suspicious_history = (
        rep < 0.40
        or por in ("previous_dispute", "unreliable")
        or status == "frozen"
    )

    trusted_history = (
        rep >= 0.70
        and por in ("mostly_clean", "clean")
        and status == "active"
    )

    return {
        "historical_reputation_score": rep,
        "payment_status": status,
        "historical_por_summary": por,
        "suspicious_history": suspicious_history,
        "trusted_history": trusted_history,
    }
