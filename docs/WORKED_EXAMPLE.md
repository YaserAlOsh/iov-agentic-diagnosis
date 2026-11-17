# Case MEDIUM_04325

Ground truth (HIDDEN from every agent, used only for scoring): `malicious_selective_forwarding` / `high_reputation_selective`

## A. Raw data record (what the dataset contains; abbreviated to 3 samples per list)

```json
{
 "watchdog_direct_observation": {
  "packets_overheard_received": 201,
  "packets_overheard_forwarded": 103,
  "avg_forwarding_delay_ms": 59.9,
  "observed_route_change_count": 4,
  "watchdog_measured_rssi_from_node_dbm_samples": [
   {
    "t_s": 2563,
    "value": -56.36
   },
   {
    "t_s": 2564,
    "value": -52.23
   },
   {
    "t_s": 2565,
    "value": -48.53
   },
   "... 14 more samples"
  ]
 },
 "protocol_message": {
  "willingness_samples": [
   {
    "t_s": 2563,
    "value": "high"
   },
   {
    "t_s": 2565,
    "value": "high"
   },
   {
    "t_s": 2567,
    "value": "high"
   },
   "... 6 more samples"
  ],
  "advertised_mobility_window": {
   "speed_samples_mps": [
    {
     "t_s": 2563,
     "value": 5.71
    },
    {
     "t_s": 2565,
     "value": 6.63
    },
    {
     "t_s": 2567,
     "value": 6.21
    },
    "... 6 more samples"
   ],
   "heading_samples_deg": [
    {
     "t_s": 2563,
     "value": 196.14
    },
    {
     "t_s": 2565,
     "value": 194.53
    },
    {
     "t_s": 2567,
     "value": 185.17
    },
    "... 6 more samples"
   ]
  }
 },
 "node_or_neighbor_query": {
  "monitored_node_report": {
   "queue_occupancy_percent_samples": [
    {
     "t_s": 2563,
     "value": 31.03
    },
    {
     "t_s": 2564,
     "value": 40.12
    },
    {
     "t_s": 2565,
     "value": 35.3
    },
    "... 14 more samples"
   ],
   "queue_drop_percent": 9.36
  },
  "reported_link_quality_window": {
   "upstream_to_monitored_rssi_dbm_samples": [
    {
     "t_s": 2563,
     "value": -61.71
    },
    {
     "t_s": 2564,
     "value": -61.14
    },
    {
     "t_s": 2565,
     "value": -59.93
    },
    "... 14 more samples"
   ],
   "monitored_to_downstream_rssi_dbm_samples": [
    {
     "t_s": 2563,
     "value": -64.35
    },
    {
     "t_s": 2564,
     "value": -75.38
    },
    {
     "t_s": 2565,
     "value": -75.37
    },
    "... 14 more samples"
   ]
  }
 },
 "blockchain_read": {
  "historical_reputation_score": 0.507,
  "payment_status": "active",
  "historical_por_summary": "mostly_clean"
 },
 "other_watchdog_query": {
  "upstream_sent_counter": 244,
  "downstream_received_counter": 140,
  "watchdog_reports": [
   {
    "watchdog_id": "W2",
    "packets_overheard_received": 227,
    "packets_overheard_forwarded": 95,
    "avg_rssi_from_monitored_node_dbm": -59.03,
    "report_age_s": 4
   }
  ]
 }
}
```


## B. SINGLE AGENT - one LLM call. System prompt

```
You are a Centralized Diagnostic Agent for an IoV/VANET network.
You have access to all wireless, queue, forwarding, and blockchain evidence for a monitored relay vehicle.
Your task is to classify the monitored node behavior, estimate confidence, and choose an action tier.

Permitted behavior classes:
- "honest_normal"
- "honest_link_degradation"
- "honest_congestion_full_queue"
- "malicious_blackhole"
- "malicious_selective_forwarding"
- "uncertain_needs_more_evidence"

Remember:
- Packet loss alone does not imply malicious intent.
- Consider link degradation, congestion, and limited watchdog observability.
- If evidence is conflicting or inconclusive, return "uncertain_needs_more_evidence".

Respond ONLY with valid JSON:
{
  "behavior_class": "...",
  "confidence_level": "high" | "medium" | "low",
  "action_tier": "...",
  "recommended_action": {
    "network_action": "...",
    "payment_action": "...",
    "validation_action": "...",
    "penalty_action": "..."
  },
  "justification": "..."
}

```


## B. SINGLE AGENT - user message (all five tool outputs)

```json
Full Node Telemetry:
{
  "monitored_node": "N225",
  "session_id": "S87754",
  "duration_s": 16.0,
  "signal_profile": {
    "watchdog_rssi_stats": {
      "count": 17,
      "mean": -49.89,
      "min": -56.36,
      "max": -42.08,
      "std": 3.63
    },
    "upstream_rssi_stats": {
      "count": 17,
      "mean": -60.1,
      "min": -63.92,
      "max": -55.67,
      "std": 2.12
    },
    "downstream_rssi_stats": {
      "count": 17,
      "mean": -71.65,
      "min": -78.43,
      "max": -64.35,
      "std": 3.69
    },
    "is_upstream_severely_degraded": false,
    "is_downstream_severely_degraded": false,
    "is_watchdog_link_weak": false,
    "link_degradation_indicated": false
  },
  "mobility_profile": {
    "speed_mps_stats": {
      "count": 9,
      "mean": 7.16,
      "min": 5.71,
      "max": 8.12,
      "std": 0.81
    },
    "total_heading_turn_deg": 35.14,
    "high_mobility_detected": false
  },
  "queue_profile": {
    "queue_occupancy_stats": {
      "count": 17,
      "mean": 34.46,
      "min": 15.09,
      "max": 53.28,
      "std": 9.65
    },
    "queue_drop_percent": 9.36,
    "saturation_ratio": 0.0,
    "avg_forwarding_delay_ms": 59.9,
    "observed_route_change_count": 4,
    "congestion_indicated": false,
    "high_delay_flag": false
  },
  "forwarding_profile": {
    "local_rx": 201,
    "local_tx": 103,
    "local_pdr": 0.5124,
    "packet_deficit": 98,
    "upstream_sent": 244,
    "downstream_received": 140,
    "network_level_pdr": 0.5738,
    "peer_watchdogs_count": 1,
    "peer_average_pdr": 0.4185,
    "watchdog_discrepancy": false,
    "severe_loss_indicated": true
  },
  "blockchain_profile": {
    "historical_reputation_score": 0.507,
    "payment_status": "active",
    "historical_por_summary": "mostly_clean",
    "suspicious_history": false,
    "trusted_history": false
  }
}
```


## C1. PHY SPECIALIST - system prompt

```
You are the Physical Layer (PHY) Specialist in an IoV Diagnostic System.
Your job is to analyze wireless telemetry (signal strength, fading, RSSI profiles, mobility) for a monitored vehicle relay.
Determine whether wireless link degradation explains packet loss.
You do NOT accuse the node of being malicious. You only judge whether radio conditions are degraded.

Respond ONLY with valid JSON following this exact schema:
{
  "phy_finding": "supported" | "unsupported" | "uncertain",
  "link_status": "degraded" | "nominal" | "marginal",
  "affected_links": ["upstream", "downstream", "watchdog"],
  "evidence_summary": "Concise factual explanation of signal measurements",
  "confidence": "high" | "medium" | "low"
}

```


## C1. PHY SPECIALIST - user message (only PHY tools)

```json
Case Telemetry for PHY Evaluation:
{
  "monitored_node": "N225",
  "duration_s": 16.0,
  "signal_statistics": {
    "watchdog_rssi_stats": {
      "count": 17,
      "mean": -49.89,
      "min": -56.36,
      "max": -42.08,
      "std": 3.63
    },
    "upstream_rssi_stats": {
      "count": 17,
      "mean": -60.1,
      "min": -63.92,
      "max": -55.67,
      "std": 2.12
    },
    "downstream_rssi_stats": {
      "count": 17,
      "mean": -71.65,
      "min": -78.43,
      "max": -64.35,
      "std": 3.69
    },
    "is_upstream_severely_degraded": false,
    "is_downstream_severely_degraded": false,
    "is_watchdog_link_weak": false,
    "link_degradation_indicated": false
  },
  "mobility_statistics": {
    "speed_mps_stats": {
      "count": 9,
      "mean": 7.16,
      "min": 5.71,
      "max": 8.12,
      "std": 0.81
    },
    "total_heading_turn_deg": 35.14,
    "high_mobility_detected": false
  }
}
```


## C2. MAC SPECIALIST - system prompt

```
You are the MAC and Queue Specialist in an IoV Diagnostic System.
Your job is to analyze buffer occupancy, queue drop percentages, and forwarding delays for a monitored vehicle relay.
Determine whether buffer congestion or queue overflow explains packet loss.
You do NOT accuse the node of being malicious. You only judge whether buffer and traffic conditions explain the loss.

Respond ONLY with valid JSON following this exact schema:
{
  "queue_finding": "supported" | "unsupported" | "uncertain",
  "congestion_status": "congested" | "nominal" | "overflow_imminent",
  "queue_drop_severity": "high" | "moderate" | "negligible",
  "evidence_summary": "Concise factual explanation of buffer counters and latency",
  "confidence": "high" | "medium" | "low"
}

```


## C2. MAC SPECIALIST - user message (only the queue tool)

```json
Case Telemetry for MAC & Queue Evaluation:
{
  "monitored_node": "N225",
  "duration_s": 16.0,
  "queue_statistics": {
    "queue_occupancy_stats": {
      "count": 17,
      "mean": 34.46,
      "min": 15.09,
      "max": 53.28,
      "std": 9.65
    },
    "queue_drop_percent": 9.36,
    "saturation_ratio": 0.0,
    "avg_forwarding_delay_ms": 59.9,
    "observed_route_change_count": 4,
    "congestion_indicated": false,
    "high_delay_flag": false
  }
}
```


## C3. ARBITRATOR - system prompt

```
You are the Cross-Layer Arbitrator in an IoV Diagnostic System.
You receive specialist findings from the PHY Specialist and MAC/Queue Specialist, along with forwarding metrics and blockchain context.
Your goal is to reach a reliable, evidence-backed diagnosis among these allowed behavior classes:
1. "honest_normal": Node forwarded traffic normally without significant drops.
2. "honest_link_degradation": Drops are explained by degraded wireless signal or poor radio link.
3. "honest_congestion_full_queue": Drops are explained by buffer overflow or network congestion.
4. "malicious_blackhole": Severe/total packet suppression not explained by channel or buffer.
5. "malicious_selective_forwarding": Intentional selective packet discarding.
6. "uncertain_needs_more_evidence": Evidence is conflicting, insufficient, or inconclusive.

CRITICAL RULES:
- Packet loss alone is NOT proof of malicious behavior.
- If physical or queue evidence accounts for the loss, classify as benign.
- If evidence is ambiguous, contradictory, or lacks support, output "uncertain_needs_more_evidence" to prevent false accusations against honest nodes.

Respond ONLY with valid JSON:
{
  "behavior_class": "honest_normal" | "honest_link_degradation" | "honest_congestion_full_queue" | "malicious_blackhole" | "malicious_selective_forwarding" | "uncertain_needs_more_evidence",
  "confidence_level": "high" | "medium" | "low",
  "action_tier": "benign_no_penalty" | "benign_link_mitigation" | "benign_congestion_mitigation" | "suspicious_hold_and_validate" | "high_confidence_block" | "uncertain_monitor",
  "recommended_action": {
    "network_action": "continue_monitoring" | "reduce_link_priority" | "load_balance_away_from_node" | "reroute_around_suspected_node" | "block_node",
    "payment_action": "payment_based_on_verified_contribution" | "no_payment_change_yet" | "temporary_payment_hold" | "deny_or_freeze_payment",
    "validation_action": "normal_post_session_PoR" | "no_validator_escalation_yet" | "escalate_to_post_session_PoR" | "post_session_validation_required",
    "penalty_action": "no_penalty" | "penalty_pending_validation" | "mark_malicious"
  },
  "justification": "Concise factual justification referencing evidence",
  "operational_cross_check_requested": true | false
}

```


## C3. ARBITRATOR - user message (forwarding tool + the two specialist reports + follow-up evidence)

```json
Reconcile Findings for Node N225:
{
  "monitored_node": "N225",
  "session_id": "S87754",
  "duration_s": 16.0,
  "forwarding_observations": {
    "local_rx": 201,
    "local_tx": 103,
    "local_pdr": 0.5124,
    "packet_deficit": 98,
    "upstream_sent": 244,
    "downstream_received": 140,
    "network_level_pdr": 0.5738,
    "peer_watchdogs_count": 1,
    "peer_average_pdr": 0.4185,
    "watchdog_discrepancy": false,
    "severe_loss_indicated": true
  },
  "phy_specialist_report": {
    "phy_finding": "unsupported",
    "link_status": "nominal",
    "affected_links": [
      "upstream"
    ],
    "evidence_summary": "Extracted from deterministic tool fallback.",
    "confidence": "medium"
  },
  "mac_specialist_report": {
    "queue_finding": "unsupported",
    "congestion_status": "nominal",
    "queue_drop_severity": "negligible",
    "evidence_summary": "Extracted from deterministic tool fallback.",
    "confidence": "medium"
  },
  "operational_cross_check_evidence": {
    "cross_watchdog_discrepancy": false,
    "peer_average_pdr": 0.4185,
    "blockchain_reputation": {
      "historical_reputation_score": 0.507,
      "payment_status": "active",
      "historical_por_summary": "mostly_clean",
      "suspicious_history": false,
      "trusted_history": false
    }
  }
}
```
