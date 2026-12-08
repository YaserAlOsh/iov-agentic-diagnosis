"""
Feature extraction for the non-LLM baselines (PDR rule and tabular classifier).

Inputs are ONLY agent-visible evidence: ``CaseRecord.raw_sources`` plus the
observation window length (``CaseRecord.duration_s``, from the user message's
``window``). Ground truth, sample/session/node identifiers and generation-case
metadata are never read.

Disclosure (see baselines/README.md): before these features were written, the
author printed the generation-case NAMES and counts of every split, including the
test splits. Three derived features echo test-only scenario names; they are listed
in ``TEST_INFORMED_FEATURES`` and are EXCLUDED from the default ("clean") feature
set. The "full" set keeps them and is reported only as a disclosed sensitivity run.

Missing evidence is handled explicitly: a missing scalar becomes ``NaN`` and a
``*_missing`` indicator is set to 1. Nothing is silently imputed here; the
consumer decides how to treat ``NaN`` (scikit-learn's RandomForest supports
``NaN`` natively; the rule baseline treats a missing signal as "no support").
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from iov_data.schemas import CaseRecord

NAN = float("nan")

# Categorical vocabularies observed in the development splits (train/validation).
# Unseen values map to the "other" bucket rather than raising.
POR_SUMMARY_VALUES = [
    "clean_history",
    "mostly_clean",
    "mixed_history",
    "insufficient_history",
    "previous_warning",
    "previous_dispute",
]
PAYMENT_STATUS_VALUES = ["active", "pending"]

# dBm level below which an RSSI sample is counted as weak.
WEAK_RSSI_DBM = -75.0

# Derived features whose design may have been influenced by seeing test-only
# scenario names (local_forwarding_but_downstream_missing, contradictory_watchdogs,
# limited_local_observability_external_confirmation). Excluded from the clean set.
TEST_INFORMED_FEATURES = ("downstream_over_local_tx", "local_minus_peer_pdr", "local_observability")
FEATURE_SETS = ("clean", "full")


def _num(value: Any) -> float:
    """Return a float, or NaN when the value is missing or not numeric."""
    if value is None or isinstance(value, bool):
        return NAN
    try:
        out = float(value)
    except (TypeError, ValueError):
        return NAN
    return out if math.isfinite(out) else NAN


def _series(samples: Any) -> List[float]:
    """Extract finite numeric ``value`` fields from a list of {t_s, value} samples."""
    if not isinstance(samples, list):
        return []
    out = []
    for s in samples:
        if isinstance(s, dict):
            v = _num(s.get("value"))
            if not math.isnan(v):
                out.append(v)
    return out


def _stats(prefix: str, values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {
            f"{prefix}_mean": NAN,
            f"{prefix}_min": NAN,
            f"{prefix}_max": NAN,
            f"{prefix}_std": NAN,
            f"{prefix}_count": 0.0,
        }
    arr = np.asarray(values, dtype=float)
    return {
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_min": float(arr.min()),
        f"{prefix}_max": float(arr.max()),
        f"{prefix}_std": float(arr.std()),
        f"{prefix}_count": float(arr.size),
    }


def _ratio(num: float, den: float) -> float:
    if math.isnan(num) or math.isnan(den) or den <= 0:
        return NAN
    return num / den


def extract_features(case: CaseRecord) -> Dict[str, float]:
    """Build a flat numeric feature dict for one case (agent-visible evidence only)."""
    src = case.raw_sources if isinstance(case.raw_sources, dict) else {}
    direct = src.get("watchdog_direct_observation") or {}
    proto = src.get("protocol_message") or {}
    mobility = proto.get("advertised_mobility_window") or {}
    query = src.get("node_or_neighbor_query") or {}
    report = query.get("monitored_node_report") or {}
    links = query.get("reported_link_quality_window") or {}
    chain = src.get("blockchain_read") or {}
    other = src.get("other_watchdog_query") or {}

    f: Dict[str, float] = {}
    f["window_duration_s"] = _num(case.duration_s)

    # ---- Forwarding (local watchdog) ----
    rx = _num(direct.get("packets_overheard_received"))
    tx = _num(direct.get("packets_overheard_forwarded"))
    f["local_rx"] = rx
    f["local_tx"] = tx
    f["local_pdr"] = _ratio(tx, rx)
    f["local_deficit"] = rx - tx if not (math.isnan(rx) or math.isnan(tx)) else NAN
    f["local_counts_missing"] = float(math.isnan(rx) or math.isnan(tx))

    # ---- Forwarding (upstream/downstream counters) ----
    up_sent = _num(other.get("upstream_sent_counter"))
    down_recv = _num(other.get("downstream_received_counter"))
    f["upstream_sent"] = up_sent
    f["downstream_received"] = down_recv
    f["network_pdr"] = _ratio(down_recv, up_sent)
    f["counters_missing"] = float(math.isnan(up_sent) or math.isnan(down_recv))
    # How much of the upstream traffic the local watchdog actually overheard.
    f["local_observability"] = _ratio(rx, up_sent)
    # Downstream delivery relative to what the watchdog saw forwarded
    # (low values: forwarded locally but missing downstream).
    f["downstream_over_local_tx"] = _ratio(down_recv, tx)

    # ---- Peer watchdog reports ----
    reports = other.get("watchdog_reports")
    reports = reports if isinstance(reports, list) else []
    peer_pdrs, peer_rssi, peer_age, peer_rx = [], [], [], []
    for r in reports:
        if not isinstance(r, dict):
            continue
        p_rx = _num(r.get("packets_overheard_received"))
        p_tx = _num(r.get("packets_overheard_forwarded"))
        pdr = _ratio(p_tx, p_rx)
        if not math.isnan(pdr):
            peer_pdrs.append(pdr)
            peer_rx.append(p_rx)
        rssi = _num(r.get("avg_rssi_from_monitored_node_dbm"))
        if not math.isnan(rssi):
            peer_rssi.append(rssi)
        age = _num(r.get("report_age_s"))
        if not math.isnan(age):
            peer_age.append(age)
    f["peer_report_count"] = float(len(reports))
    f["peer_reports_missing"] = float(len(peer_pdrs) == 0)
    f["peer_pdr_mean"] = float(np.mean(peer_pdrs)) if peer_pdrs else NAN
    f["peer_pdr_min"] = float(np.min(peer_pdrs)) if peer_pdrs else NAN
    f["peer_pdr_max"] = float(np.max(peer_pdrs)) if peer_pdrs else NAN
    f["peer_pdr_spread"] = float(np.max(peer_pdrs) - np.min(peer_pdrs)) if len(peer_pdrs) > 1 else NAN
    f["peer_rx_total"] = float(np.sum(peer_rx)) if peer_rx else NAN
    f["peer_rssi_mean"] = float(np.mean(peer_rssi)) if peer_rssi else NAN
    f["peer_report_age_mean"] = float(np.mean(peer_age)) if peer_age else NAN
    f["local_minus_peer_pdr"] = (
        f["local_pdr"] - f["peer_pdr_mean"]
        if not (math.isnan(f["local_pdr"]) or math.isnan(f["peer_pdr_mean"]))
        else NAN
    )

    # ---- PHY: radio links ----
    wd = _series(direct.get("watchdog_measured_rssi_from_node_dbm_samples"))
    up = _series(links.get("upstream_to_monitored_rssi_dbm_samples"))
    dn = _series(links.get("monitored_to_downstream_rssi_dbm_samples"))
    f.update(_stats("wd_rssi", wd))
    f.update(_stats("up_rssi", up))
    f.update(_stats("down_rssi", dn))
    f["up_rssi_weak_frac"] = float(np.mean(np.asarray(up) < WEAK_RSSI_DBM)) if up else NAN
    f["down_rssi_weak_frac"] = float(np.mean(np.asarray(dn) < WEAK_RSSI_DBM)) if dn else NAN
    f["wd_rssi_weak_frac"] = float(np.mean(np.asarray(wd) < WEAK_RSSI_DBM)) if wd else NAN
    link_means = [v for v in (f["up_rssi_mean"], f["down_rssi_mean"]) if not math.isnan(v)]
    f["worst_link_rssi_mean"] = min(link_means) if link_means else NAN

    # ---- PHY: mobility ----
    speeds = _series(mobility.get("speed_samples_mps"))
    headings = _series(mobility.get("heading_samples_deg"))
    f.update(_stats("speed", speeds))
    if len(headings) >= 2:
        # Smallest angular difference between consecutive headings (handles 359 -> 1 wrap).
        diffs = [abs((b - a + 180.0) % 360.0 - 180.0) for a, b in zip(headings, headings[1:])]
        f["heading_turn_total_deg"] = float(sum(diffs))
    else:
        f["heading_turn_total_deg"] = NAN

    # ---- MAC / queue ----
    occ = _series(report.get("queue_occupancy_percent_samples"))
    f.update(_stats("queue_occ", occ))
    f["queue_occ_saturated_frac"] = float(np.mean(np.asarray(occ) >= 75.0)) if occ else NAN
    f["queue_drop_percent"] = _num(report.get("queue_drop_percent"))
    f["queue_drop_missing"] = float(math.isnan(f["queue_drop_percent"]))
    f["forwarding_delay_ms"] = _num(direct.get("avg_forwarding_delay_ms"))
    f["forwarding_delay_missing"] = float(math.isnan(f["forwarding_delay_ms"]))
    f["route_change_count"] = _num(direct.get("observed_route_change_count"))
    # Self-reported queue drop vs. loss actually observed by the watchdog.
    # Large positive gap: node claims more queue drops than the observed loss supports (or vice versa).
    observed_loss_pct = (1.0 - f["local_pdr"]) * 100.0 if not math.isnan(f["local_pdr"]) else NAN
    f["claimed_drop_minus_observed_loss"] = (
        f["queue_drop_percent"] - observed_loss_pct
        if not (math.isnan(f["queue_drop_percent"]) or math.isnan(observed_loss_pct))
        else NAN
    )

    # ---- Blockchain context ----
    f["reputation"] = _num(chain.get("historical_reputation_score"))
    f["reputation_missing"] = float(math.isnan(f["reputation"]))
    por = chain.get("historical_por_summary")
    f["por_missing"] = float(por is None)
    for v in POR_SUMMARY_VALUES:
        f[f"por_{v}"] = float(por == v)
    f["por_other"] = float(por is not None and por not in POR_SUMMARY_VALUES)
    pay = chain.get("payment_status")
    f["payment_missing"] = float(pay is None)
    for v in PAYMENT_STATUS_VALUES:
        f[f"payment_{v}"] = float(pay == v)
    f["payment_other"] = float(pay is not None and pay not in PAYMENT_STATUS_VALUES)

    return f


def feature_names(feature_set: str = "clean") -> List[str]:
    """Stable, ordered feature names for a feature set ("clean" excludes TEST_INFORMED_FEATURES)."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {feature_set!r}")
    dummy = CaseRecord(
        sample_id="_",
        session_id="_",
        monitored_node="_",
        difficulty="_",
        duration_s=0.0,
        raw_sources={},
        ground_truth=None,  # type: ignore[arg-type]  # never read by extract_features
    )
    names = list(extract_features(dummy).keys())
    if feature_set == "clean":
        names = [n for n in names if n not in TEST_INFORMED_FEATURES]
    return names


def build_matrix(cases: Sequence[CaseRecord], names: Optional[List[str]] = None) -> np.ndarray:
    """Stack feature dicts into an (n_cases, n_features) float matrix in a fixed column order."""
    names = names or feature_names()
    return np.asarray([feature_row(c, names) for c in cases], dtype=float).reshape(len(cases), len(names))


def feature_row(case: CaseRecord, names: List[str]) -> List[float]:
    feats = extract_features(case)
    return [feats.get(n, NAN) for n in names]


def missing_core_evidence(feats: Dict[str, float]) -> List[str]:
    """Evidence groups whose absence makes any substantive diagnosis unsupported.

    - forwarding: no local delivery ratio (cannot measure loss at all)
    - queue: neither occupancy samples nor a drop counter (cannot test congestion)
    - link: no upstream/downstream RSSI (cannot test link degradation)
    """
    missing = []
    if math.isnan(feats.get("local_pdr", NAN)):
        missing.append("forwarding")
    if math.isnan(feats.get("queue_occ_mean", NAN)) and math.isnan(feats.get("queue_drop_percent", NAN)):
        missing.append("queue")
    if math.isnan(feats.get("worst_link_rssi_mean", NAN)):
        missing.append("link")
    return missing
