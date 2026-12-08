#!/usr/bin/env python3
"""Interactive & CLI Demo Runner for IoV Forwarding Diagnosis.

Run from the login node (or GPU node) — manages the GPU vLLM server automatically!

Usage:
    python demo.py            # Interactive mode (start, status, show, run, cases, scores, stop, quit)
    python demo.py start      # Submit GPU Slurm job & start 27B vLLM in background
    python demo.py status     # Check Slurm job + vLLM readiness
    python demo.py show       # 1. Show isolated evidence input (no raw JSON dump)
    python demo.py run        # 2. Run live 3-case diagnosis on 27B vLLM
    python demo.py cases      # 3. Evaluate 3 audited 27B cases with plain-English takeaways
    python demo.py scores     # 4. Show clean Accuracy, Macro-F1, FAR, Recall, Coverage & Scaling
    python demo.py custom     # 5. Enter custom parameter values & run all 4 agents (add --mock for offline)
    python demo.py stop       # Cancel the GPU Slurm job & clean up
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
IOV_ROOT = ROOT.parent
RESULTS_DIR = ROOT / "experiment_results"
LOGS_DIR = ROOT / "logs"
STATE_FILE = LOGS_DIR / "demo_server.json"
SBATCH_FILE = LOGS_DIR / "demo_serve.sbatch"
EVAL_27B_HELDOUT = RESULTS_DIR / "eval_case_heldout_test_sft_collaborative_rep_openai_27b_lora_rep.json"

# ANSI styling (automatically disabled if not a TTY)
USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if USE_COLOR else text


BOLD = lambda s: c(s, "1")
DIM = lambda s: c(s, "2")
GREEN = lambda s: c(s, "32")
RED = lambda s: c(s, "31")
YELLOW = lambda s: c(s, "33")
CYAN = lambda s: c(s, "36")
BLUE = lambda s: c(s, "34")


def pct(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def banner(title: str) -> None:
    width = 78
    print()
    print(CYAN("═" * width))
    print(BOLD(CYAN(f"  {title}")))
    print(CYAN("═" * width))


def box(title: str, lines: List[str], color_fn=BLUE) -> None:
    width = 78
    print(color_fn("┌─ " + title + " " + "─" * max(1, width - len(title) - 3)))
    for line in lines:
        print(color_fn("│ ") + line)
    print(color_fn("└" + "─" * (width - 1)))


def _read_state() -> Dict[str, Any]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {}


def _write_state(state: Dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))


def _squeue_state(job_id: str) -> Optional[str]:
    """Return Slurm job state (e.g., PENDING, RUNNING) or None if not in queue."""
    try:
        proc = subprocess.run(
            ["squeue", "-j", str(job_id), "-h", "-o", "%T %N"],
            capture_output=True, text=True, timeout=5,
        )
        out = proc.stdout.strip()
        return out if out else None
    except Exception:
        return None


def _ping_vllm(base_url: str) -> bool:
    url = base_url.rstrip("/") + "/models"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def get_active_endpoint() -> Tuple[Optional[str], str]:
    """Return (api_base_url, human_status). Checks state file first, then localhost:8000."""
    st = _read_state()
    if st.get("url") and _ping_vllm(st["url"]):
        return st["url"], f"READY ({st.get('host', 'gpu')}:{st.get('port', '')}, job {st.get('job_id', '?')})"
    if _ping_vllm("http://localhost:8000/v1"):
        return "http://localhost:8000/v1", "READY (localhost:8000)"
    if st.get("job_id"):
        sq = _squeue_state(str(st["job_id"]))
        if sq:
            return None, f"STARTING (job {st['job_id']}: {sq})"
    return None, "NOT RUNNING"


def cmd_start(wait: bool = True) -> None:
    banner("Starting 27B vLLM Demo Server on GPU (Slurm)")
    url, status = get_active_endpoint()
    if url:
        print(f"  {GREEN('● Already running:')} {status}")
        return
    st = _read_state()
    if st.get("job_id") and _squeue_state(str(st["job_id"])):
        print(f"  {YELLOW('● Already queued/loading:')} {status}")
        if not wait:
            return
        job_id = str(st["job_id"])
    else:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        sbatch_script = f"""#!/bin/bash
#SBATCH -A kuex0079
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH -J iov-demo
#SBATCH -o {LOGS_DIR}/demo_slurm_%j.out

set -uo pipefail
IOV={IOV_ROOT}
export HF_HOME=$IOV/hf_cache
export TMPDIR=${{SLURM_TMPDIR:-/tmp}}
PORT=$((8000 + SLURM_JOB_ID % 1000))
HOST=$(hostname -s)

cat > {STATE_FILE} <<EOF
{{"job_id": "$SLURM_JOB_ID", "host": "$HOST", "port": $PORT, "url": "http://$HOST:$PORT/v1"}}
EOF

trap 'rm -f {STATE_FILE}' EXIT

source $IOV/envs/iov-serve/bin/activate
cd $IOV/iov-agentic-diagnosis
exec vllm serve $IOV/outputs/qwen35-27b-iov-lora-rep-merged \\
  --served-model-name qwen-iov --host 0.0.0.0 --port $PORT --dtype bfloat16 \\
  --max-model-len 8192 --gpu-memory-utilization 0.90
"""
        SBATCH_FILE.write_text(sbatch_script)
        proc = subprocess.run(["sbatch", str(SBATCH_FILE)], cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            print(RED("  Failed to submit Slurm job:"))
            print(proc.stderr or proc.stdout)
            return
        m = re.search(r"(\d+)", proc.stdout)
        if not m:
            print(RED(f"  Unexpected sbatch output: {proc.stdout}"))
            return
        job_id = m.group(1)
        _write_state({"job_id": job_id})
        print(f"  {GREEN('✔')} Submitted Slurm GPU job {BOLD(job_id)}")

    if not wait:
        print(DIM("  Run `status` to check readiness, or `stop` when finished."))
        return

    print(DIM("  Waiting for GPU allocation & 27B model load (usually ~2-3 min)..."))
    print(DIM("  (Press Ctrl+C anytime to stop waiting; the GPU job keeps running in background.)"))
    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    t0 = time.time()
    i = 0
    try:
        while True:
            url, status = get_active_endpoint()
            if url:
                sys.stdout.write(f"\r  {GREEN('✔')} {BOLD(status)} in {time.time() - t0:.0f}s!{' ' * 35}\n")
                return
            sq = _squeue_state(job_id)
            if not sq:
                sys.stdout.write("\n")
                print(RED(f"  Slurm job {job_id} exited. Check logs/demo_slurm_{job_id}.out"))
                return
            elapsed = time.time() - t0
            sys.stdout.write(f"\r  {CYAN(frames[i % len(frames)])} Job {job_id} [{sq}] — {elapsed:.0f}s elapsed...{' ' * 15}")
            sys.stdout.flush()
            i += 1
            time.sleep(1.0)
    except KeyboardInterrupt:
        print(f"\n  {YELLOW('Stopped waiting.')} Job {job_id} is still running in the background.")


def cmd_stop() -> None:
    banner("Stopping Demo GPU Server")
    st = _read_state()
    job_id = st.get("job_id")
    if not job_id:
        print(YELLOW("  No active demo Slurm job recorded in logs/demo_server.json."))
        print(DIM("  Tip: Check `squeue -u $USER` if you started a job manually."))
        return
    proc = subprocess.run(["scancel", str(job_id)], capture_output=True, text=True)
    if STATE_FILE.exists():
        STATE_FILE.unlink()
    if proc.returncode == 0:
        print(f"  {GREEN('✔')} Cancelled Slurm job {BOLD(str(job_id))} and freed GPU.")
    else:
        print(RED(f"  scancel {job_id} returned: {proc.stderr.strip()}"))


def cmd_status() -> None:
    banner("System Status")
    url, status = get_active_endpoint()
    if url:
        print(f"  27B vLLM Server:  {GREEN('● ' + status)}")
    elif "STARTING" in status:
        print(f"  27B vLLM Server:  {YELLOW('◐ ' + status)}")
    else:
        print(f"  27B vLLM Server:  {RED('○ NOT RUNNING')}")
        print(DIM("  Tip: Type `start` to launch the GPU server automatically, or `run mock` for offline."))


def _load_truth(split: str = "case_heldout_test_sft") -> Dict[str, str]:
    sys.path.insert(0, str(ROOT))
    from iov_data.adapter import DatasetAdapter
    return {c.sample_id: c.ground_truth.true_behavior for c in DatasetAdapter().load_split(split)}


def cmd_show(sample_id: str = "CASEHELDOUT_00001", split: str = "case_heldout_test_sft") -> None:
    banner(f"1. Evidence Isolation View — {sample_id}")
    sys.path.insert(0, str(ROOT))
    from iov_data.adapter import DatasetAdapter
    from tools.forwarding_tools import analyze_forwarding_outcomes, analyze_blockchain_reputation
    from tools.wireless_tools import analyze_signal_profile
    from tools.queue_tools import analyze_queue_congestion

    cases = {c.sample_id: c for c in DatasetAdapter().load_split(split)}
    case = cases.get(sample_id)
    if case is None:
        print(RED(f"  Case {sample_id} not found."))
        return

    fwd = analyze_forwarding_outcomes(case.get_forwarding_packet())
    sig = analyze_signal_profile(case.get_phy_packet())
    queue = analyze_queue_congestion(case.get_mac_queue_packet())
    rep = analyze_blockchain_reputation(case.get_blockchain_packet())

    print(f"  {BOLD('Hidden Ground Truth')} (stripped before any agent sees it): {YELLOW(case.ground_truth.true_behavior)}")
    print()

    up_rssi = sig["upstream_rssi_stats"]["mean"]
    down_rssi = sig["downstream_rssi_stats"]["mean"]
    q_occ = queue["queue_occupancy_stats"]["mean"]

    box("What the 3 Specialists See (Summary Only — No Labels)", [
        f"{BOLD('PHY Specialist:')}   Upstream RSSI {up_rssi} dBm | Downstream RSSI {down_rssi} dBm | "
        f"Link degradation: {sig['link_degradation_indicated']}",
        f"{BOLD('MAC Specialist:')}   Queue occ {q_occ}% | "
        f"Queue drops {queue['queue_drop_percent']}% | Congestion: {queue['congestion_indicated']}",
        f"{BOLD('Rep Specialist:')}   Historical reputation {rep['historical_reputation_score']:.2f} | "
        f"Suspicious history: {rep['suspicious_history']}",
    ], BLUE)

    box("What the Cross-Layer Arbitrator Sees", [
        f"{BOLD('Watchdog PDR:')}     Local PDR {fwd['local_pdr']:.2f} "
        f"({fwd['local_tx']}/{fwd['local_rx']} forwarded) | Network PDR {fwd['network_level_pdr']:.2f}",
        f"{BOLD('Peer Watchdogs:')}   {fwd['peer_watchdogs_count']} peer(s), avg PDR {fwd.get('peer_average_pdr', 'N/A')} | "
        f"Discrepancy: {fwd.get('watchdog_discrepancy')}",
        f"{BOLD('Inputs Combined:')}  PHY report + MAC report + Reputation report + Watchdog stats",
    ], CYAN)


def _format_case_card(cid: str, true_lbl: str, trace: Dict[str, Any], note: str = "") -> None:
    pred = trace.get("predicted", "—")
    tier = trace.get("action_tier", "—")
    conf = trace.get("confidence", "—")
    rt = trace.get("runtime_ms")
    rt_str = f"{rt / 1000:.1f}s" if isinstance(rt, (int, float)) else "—"

    is_correct = pred == true_lbl
    status = GREEN("✔ CORRECT") if is_correct else RED("✘ MISCLASSIFIED")

    print(f"  {BOLD(cid)}   {status}   {DIM(f'(latency: {rt_str}, confidence: {conf})')}")
    print(f"    True Label : {BOLD(true_lbl)}")
    print(f"    Predicted  : {BOLD(pred)}   │  Action Tier: {CYAN(tier)}")
    if trace.get("justification"):
        wrapped = textwrap.fill(trace["justification"], width=76, initial_indent="    Evidence   : ", subsequent_indent="                 ")
        print(DIM(wrapped))
    if note:
        wrapped_n = textwrap.fill(note, width=76, initial_indent="    Takeaway   : ", subsequent_indent="                 ")
        print(YELLOW(wrapped_n))
    print()


def cmd_run(max_samples: int = 3, mock: bool = False) -> None:
    demo_ids = ["CASEHELDOUT_00001", "CASEHELDOUT_00007", "CASEHELDOUT_00011"]
    mode_label = "Offline Mock" if mock else "Live 27B vLLM (collaborative_rep)"
    banner(f"2. Live Diagnosis Run — {mode_label} (3 Held-Out Hard Cases)")

    endpoint_url = None
    if not mock:
        endpoint_url, status = get_active_endpoint()
        if not endpoint_url:
            print(RED(f"  27B vLLM server is {status}."))
            print("  Type `start` to launch the GPU server automatically, or `run mock` for offline.")
            return

    done = threading.Event()
    result_holder: Dict[str, Any] = {}
    t0 = time.time()

    def _worker():
        try:
            sys.path.insert(0, str(ROOT))
            from iov_data.adapter import DatasetAdapter
            from iov_llm.client import LLMClient
            from agents.collaborative_rep import CollaborativeRepWorkflow

            all_cases = {c.sample_id: c for c in DatasetAdapter().load_split("case_heldout_test_sft")}
            selected = [all_cases[cid] for cid in demo_ids if cid in all_cases]
            llm_client = LLMClient(
                backend="mock" if mock else "openai",
                endpoint_url=endpoint_url,
                model_name="qwen-iov",
                max_tokens=1024,
                disable_thinking=True,
            )
            diagnoses = CollaborativeRepWorkflow(llm_client).diagnose_batch(selected)
            result_holder["selected"] = selected
            result_holder["diagnoses"] = diagnoses
        except Exception as exc:
            result_holder["error"] = str(exc)
        finally:
            done.set()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()

    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    i = 0
    while not done.is_set():
        elapsed = time.time() - t0
        sys.stdout.write(f"\r  {CYAN(frames[i % len(frames)])} Running 3-specialist + arbitrator pipeline in background... ({elapsed:.1f}s)")
        sys.stdout.flush()
        i += 1
        time.sleep(0.15)
    total_s = time.time() - t0
    sys.stdout.write(f"\r  {GREEN('✔')} Completed {len(demo_ids)} held-out cases in {total_s:.1f}s!{' ' * 40}\n\n")

    if "error" in result_holder:
        print(RED("  Error running workflow:"))
        print("  " + result_holder["error"])
        return

    selected = result_holder["selected"]
    diagnoses = result_holder["diagnoses"]
    correct = sum(1 for c, d in zip(selected, diagnoses) if d.predicted_behavior == c.ground_truth.true_behavior)
    acc = correct / len(selected) if selected else 0.0
    avg_rt_s = sum((d.runtime_ms or 0.0) for d in diagnoses) / max(1, len(diagnoses)) / 1000.0

    print(f"  {BOLD('Live Batch Summary:')}  "
          f"Accuracy {BOLD(pct(acc))} ({correct}/{len(selected)})  │  "
          f"Split {BOLD('case_heldout_test_sft')}  │  "
          f"Avg Latency {BOLD(f'{avg_rt_s:.1f}s/case')}")
    print()

    for c, d in zip(selected, diagnoses):
        trace = {
            "predicted": d.predicted_behavior,
            "action_tier": d.action_tier,
            "confidence": d.confidence,
            "justification": d.justification,
            "runtime_ms": d.runtime_ms,
        }
        _format_case_card(c.sample_id, c.ground_truth.true_behavior, trace)


def _ask_str(label: str, default: str, choices: Optional[Tuple[str, ...]] = None) -> str:
    hint = f"{'/'.join(choices)} | " if choices else ""
    while True:
        raw = input(f"    {label:<32} [{hint}default: {CYAN(default)}]: ").strip()
        val = raw if raw else default
        if choices is None or val in choices:
            return val
        print(RED(f"      Invalid choice '{val}'. Allowed: {', '.join(choices)}"))


def _ask_float(
    label: str,
    default: float,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> float:
    while True:
        raw = input(f"    {label:<32} [default: {CYAN(str(default))}]: ").strip()
        if not raw:
            return default
        try:
            val = float(raw)
        except ValueError:
            print(RED("      Please enter a valid number."))
            continue
        if min_val is not None and val < min_val:
            print(RED(f"      Must be >= {min_val}."))
            continue
        if max_val is not None and val > max_val:
            print(RED(f"      Must be <= {max_val}."))
            continue
        return val


def _ask_int(label: str, default: int, min_val: int = 0) -> int:
    while True:
        raw = input(f"    {label:<32} [default: {CYAN(str(default))}]: ").strip()
        if not raw:
            return default
        try:
            val = int(raw)
        except ValueError:
            print(RED("      Please enter a valid integer."))
            continue
        if val < min_val:
            print(RED(f"      Must be >= {min_val}."))
            continue
        return val


def _build_heading_samples(total_turn_deg: float, duration_s: float) -> List[Dict[str, float]]:
    turn = max(0.0, total_turn_deg)
    steps = max(1, int(turn // 90.0) + (1 if turn % 90.0 > 0 else 0))
    dt = duration_s / steps if steps else duration_s
    return [
        {"t_s": round(i * dt, 3), "value": round((i * turn / steps) % 360.0, 4)}
        for i in range(steps + 1)
    ]


def _const_samples(value: float, duration_s: float, count: int = 5) -> List[Dict[str, float]]:
    dt = duration_s / max(1, count - 1)
    return [{"t_s": round(i * dt, 3), "value": round(value, 4)} for i in range(count)]


def _build_custom_case() -> Optional[Any]:
    sys.path.insert(0, str(ROOT))
    from iov_data.schemas import CaseRecord, GroundTruth

    print(DIM("  Press Enter at any prompt to keep its default value (Ctrl+C to cancel).\n"))
    try:
        print(BOLD("  [Session]"))
        monitored_node = _ask_str("Monitored node ID", "VEH_DEMO_01")
        duration_s = _ask_float("Window duration (s)", 10.0, min_val=0.1)

        print(BOLD("\n  [PHY Specialist Inputs]"))
        up_rssi = _ask_float("Upstream RSSI mean (dBm)", -62.0, max_val=0.0)
        down_rssi = _ask_float("Downstream RSSI mean (dBm)", -64.0, max_val=0.0)
        wd_rssi = _ask_float("Watchdog RSSI mean (dBm)", -60.0, max_val=0.0)
        speed_mps = _ask_float("Speed mean (m/s)", 12.0, min_val=0.0)
        heading_turn = _ask_float("Total heading turn (deg)", 5.0, min_val=0.0)

        print(BOLD("\n  [MAC & Queue Specialist Inputs]"))
        queue_occ = _ask_float("Queue occupancy mean (%)", 18.0, min_val=0.0, max_val=100.0)
        queue_drop = _ask_float("Queue drop (%)", 1.0, min_val=0.0, max_val=100.0)
        fwd_delay = _ask_float("Avg forwarding delay (ms)", 15.0, min_val=0.0)
        route_changes = _ask_int("Observed route changes", 0, min_val=0)

        print(BOLD("\n  [Reputation & Ledger Specialist Inputs]"))
        rep_score = _ask_float("Historical reputation (0..1)", 0.85, min_val=0.0, max_val=1.0)
        pay_status = _ask_str("Payment status", "active", choices=("active", "pending", "frozen"))
        por_summary = _ask_str(
            "Historical PoR summary",
            "clean_history",
            choices=(
                "clean_history",
                "mostly_clean",
                "mixed_history",
                "insufficient_history",
                "previous_warning",
                "previous_dispute",
                "unreliable",
            ),
        )

        print(BOLD("\n  [Forwarding / Watchdog Inputs (Arbitrator)]"))
        local_rx = _ask_int("Packets overheard received", 100, min_val=0)
        local_tx = _ask_int("Packets overheard forwarded", 5, min_val=0)
        up_sent = _ask_int("Upstream sent counter", 100, min_val=0)
        down_recv = _ask_int("Downstream received counter", 5, min_val=0)
        peer_cnt = _ask_int("Peer watchdogs count", 2, min_val=0)
        peer_reports: List[Dict[str, Any]] = []
        if peer_cnt > 0:
            peer_pdr = _ask_float("Peer average PDR (0..1)", 0.05, min_val=0.0, max_val=1.0)
            o_rx = 10000
            o_tx = int(round(peer_pdr * o_rx))
            peer_reports = [
                {
                    "watchdog_id": f"WD_PEER_{i + 1}",
                    "packets_overheard_received": o_rx,
                    "packets_overheard_forwarded": o_tx,
                    "avg_rssi_from_monitored_node_dbm": wd_rssi,
                    "report_age_s": 0.5,
                }
                for i in range(peer_cnt)
            ]
    except (EOFError, KeyboardInterrupt):
        print(YELLOW("\n  Cancelled custom case entry."))
        return None

    raw_sources: Dict[str, Any] = {
        "watchdog_direct_observation": {
            "watchdog_measured_rssi_from_node_dbm_samples": _const_samples(wd_rssi, duration_s),
            "packets_overheard_received": local_rx,
            "packets_overheard_forwarded": local_tx,
            "avg_forwarding_delay_ms": fwd_delay,
            "observed_route_change_count": route_changes,
        },
        "protocol_message": {
            "advertised_mobility_window": {
                "speed_samples_mps": _const_samples(speed_mps, duration_s),
                "heading_samples_deg": _build_heading_samples(heading_turn, duration_s),
            },
            "willingness_samples": [],
        },
        "node_or_neighbor_query": {
            "reported_link_quality_window": {
                "upstream_to_monitored_rssi_dbm_samples": _const_samples(up_rssi, duration_s),
                "monitored_to_downstream_rssi_dbm_samples": _const_samples(down_rssi, duration_s),
            },
            "monitored_node_report": {
                "queue_occupancy_percent_samples": _const_samples(queue_occ, duration_s),
                "queue_drop_percent": queue_drop,
            },
        },
        "other_watchdog_query": {
            "upstream_sent_counter": up_sent,
            "downstream_received_counter": down_recv,
            "watchdog_reports": peer_reports,
        },
        "blockchain_read": {
            "historical_reputation_score": rep_score,
            "payment_status": pay_status,
            "historical_por_summary": por_summary,
        },
    }

    gt = GroundTruth(
        true_behavior="custom_unknown",
        generation_case="interactive_custom",
        difficulty="custom",
        actual_packets_received=local_rx,
        actual_packets_forwarded=local_tx,
    )
    return CaseRecord(
        sample_id="CUSTOM_DEMO_001",
        session_id="SESS_CUSTOM_001",
        monitored_node=monitored_node,
        difficulty="custom",
        duration_s=duration_s,
        raw_sources=raw_sources,
        ground_truth=gt,
    )


def cmd_custom(mock: bool = False) -> None:
    banner("5. Custom Parameter Diagnosis (Interactive 3-Specialist + Arbitrator)")
    case = _build_custom_case()
    if case is None:
        return

    endpoint_url = None
    if not mock:
        endpoint_url, status = get_active_endpoint()
        if not endpoint_url:
            print()
            print(RED(f"  27B vLLM server is {status}."))
            choice = input("  Run with offline mock backend instead? [y/N]: ").strip().lower()
            if choice in ("y", "yes"):
                mock = True
            else:
                print(DIM("  Type `start` to launch the GPU server, or `custom mock` for offline."))
                return

    sys.path.insert(0, str(ROOT))
    from tools.forwarding_tools import analyze_blockchain_reputation, analyze_forwarding_outcomes
    from tools.queue_tools import analyze_queue_congestion
    from tools.wireless_tools import analyze_mobility_profile, analyze_signal_profile

    sig = analyze_signal_profile(case.get_phy_packet())
    mob = analyze_mobility_profile(case.get_phy_packet())
    queue = analyze_queue_congestion(case.get_mac_queue_packet())
    rep_stats = analyze_blockchain_reputation(case.get_blockchain_packet())
    fwd = analyze_forwarding_outcomes(case.get_forwarding_packet())

    print()
    box("Isolated Inputs Sent to Each Agent", [
        f"{BOLD('PHY Specialist:')}   Up {sig['upstream_rssi_stats']['mean']} dBm | "
        f"Down {sig['downstream_rssi_stats']['mean']} dBm | "
        f"Speed {mob['speed_mps_stats']['mean']} m/s | Turn {mob['total_heading_turn_deg']}° | "
        f"Degraded: {sig['link_degradation_indicated']}",
        f"{BOLD('MAC Specialist:')}   Queue occ {queue['queue_occupancy_stats']['mean']}% | "
        f"Drops {queue['queue_drop_percent']}% | Delay {queue['avg_forwarding_delay_ms']} ms | "
        f"Congestion: {queue['congestion_indicated']}",
        f"{BOLD('Rep Specialist:')}   Score {rep_stats['historical_reputation_score']:.2f} | "
        f"Pay {rep_stats['payment_status']} | PoR {rep_stats['historical_por_summary']} | "
        f"Suspicious: {rep_stats['suspicious_history']}",
        f"{BOLD('Arbitrator:')}       Local PDR {fwd['local_pdr']:.2f} ({fwd['local_tx']}/{fwd['local_rx']}) | "
        f"Net PDR {fwd['network_level_pdr']:.2f} | Peer PDR {fwd.get('peer_average_pdr', 'N/A')} | "
        f"Severe loss: {fwd['severe_loss_indicated']}",
    ], BLUE)

    done = threading.Event()
    result_holder: Dict[str, Any] = {}
    t0 = time.time()

    def _worker():
        try:
            from agents.collaborative_rep import ArbitratorRepAgent, ReputationSpecialistAgent
            from agents.llm_utils import JSONCaller
            from agents.mac_agent import MACSpecialistAgent
            from agents.phy_agent import PHYSpecialistAgent
            from iov_llm.client import LLMClient

            llm_client = LLMClient(
                backend="mock" if mock else "openai",
                endpoint_url=endpoint_url,
                model_name="qwen-iov",
                max_tokens=1024,
                disable_thinking=True,
            )
            caller = JSONCaller.wrap(llm_client)
            phy_agent = PHYSpecialistAgent(caller)
            mac_agent = MACSpecialistAgent(caller)
            rep_agent = ReputationSpecialistAgent(caller)
            arb_agent = ArbitratorRepAgent(caller, allow_followup_check=False)

            phy_rep = phy_agent.inspect(case)
            mac_rep = mac_agent.inspect(case)
            rep_rep = rep_agent.inspect(case)
            diag = arb_agent.arbitrate(case, phy_rep, mac_rep, extra_reports=[rep_rep])
            diag.runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            result_holder["phy"] = phy_rep
            result_holder["mac"] = mac_rep
            result_holder["rep"] = rep_rep
            result_holder["diag"] = diag
        except Exception as exc:
            result_holder["error"] = str(exc)
        finally:
            done.set()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()

    mode_lbl = "Offline Mock" if mock else "Live 27B vLLM"
    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    i = 0
    while not done.is_set():
        elapsed = time.time() - t0
        sys.stdout.write(f"\r  {CYAN(frames[i % len(frames)])} Running 3 specialists + Arbitrator ({mode_lbl})... ({elapsed:.1f}s)")
        sys.stdout.flush()
        i += 1
        time.sleep(0.15)
    total_s = time.time() - t0
    sys.stdout.write(f"\r  {GREEN('✔')} Completed custom diagnosis ({mode_lbl}) in {total_s:.1f}s!{' ' * 35}\n\n")

    if "error" in result_holder:
        print(RED("  Error running custom diagnosis:"))
        print("  " + result_holder["error"])
        return

    phy_r = result_holder["phy"]
    mac_r = result_holder["mac"]
    rep_r = result_holder["rep"]
    diag = result_holder["diag"]

    box("Specialist Reports Sent to Arbitrator", [
        f"{BOLD('PHY Specialist:')}   finding={CYAN(phy_r.get('phy_finding', '?'))} | "
        f"link={phy_r.get('link_status', '?')} | conf={phy_r.get('confidence', '?')}"
        + (YELLOW(" [fallback]") if phy_r.get("fallback_used") else ""),
        f"                  {DIM(str(phy_r.get('evidence_summary', '')))}",
        f"{BOLD('MAC Specialist:')}   finding={CYAN(mac_r.get('queue_finding', '?'))} | "
        f"status={mac_r.get('congestion_status', '?')} | conf={mac_r.get('confidence', '?')}"
        + (YELLOW(" [fallback]") if mac_r.get("fallback_used") else ""),
        f"                  {DIM(str(mac_r.get('evidence_summary', '')))}",
        f"{BOLD('Rep Specialist:')}   finding={CYAN(rep_r.get('reputation_finding', '?'))} | "
        f"conf={rep_r.get('confidence', '?')}"
        + (YELLOW(" [fallback]") if rep_r.get("fallback_used") else ""),
        f"                  {DIM(str(rep_r.get('evidence_summary', '')))}",
    ], CYAN)

    print()
    print(f"  {BOLD('ARBITRATOR FINAL DIAGNOSIS')}  {DIM(f'(latency: {total_s:.1f}s, LLM calls: {diag.llm_calls}, tokens: {diag.tokens_used})')}")
    print(f"    Behavior Class : {BOLD(GREEN(diag.predicted_behavior))}   │  Confidence: {BOLD(diag.confidence)}")
    print(f"    Action Tier    : {CYAN(diag.action_tier)}")
    if diag.recommended_action:
        acts = ", ".join(f"{k}={v}" for k, v in diag.recommended_action.items())
        print(textwrap.fill(acts, width=76, initial_indent="    Actions        : ", subsequent_indent="                     "))
    if diag.justification:
        print(DIM(textwrap.fill(diag.justification, width=76, initial_indent="    Justification  : ", subsequent_indent="                     ")))
    if diag.error_message:
        print(RED(f"    Error          : {diag.error_message}"))
    print()


def cmd_cases() -> None:
    banner("3. Audited 27B Held-Out Cases (Correct + Reputation-Flip + False Accusation)")
    if not EVAL_27B_HELDOUT.exists():
        print(RED(f"  Missing saved results file: {EVAL_27B_HELDOUT}"))
        return

    truth = _load_truth("case_heldout_test_sft")
    res = json.loads(EVAL_27B_HELDOUT.read_text())
    by_id = {t["case_id"]: t for t in res["collaborative_rep"]["traces"]}

    audited = [
        ("CASEHELDOUT_00001", "Clean blackhole detection: 0.02 PDR with clean radio & queue -> high_confidence_block."),
        ("CASEHELDOUT_00016", "Reputation-flip: PHY & MAC saw degradation, but 0.33 historical reputation flipped verdict -> held for validation."),
        ("CASEHELDOUT_00004", "False accusation: 0.23 PDR with no link-degradation flag -> held as suspicious rather than auto-blocked."),
    ]
    for cid, note in audited:
        if cid in by_id:
            _format_case_card(cid, truth.get(cid, "?"), by_id[cid], note=note)


def _overall_accuracy(wf_metrics: Dict[str, Any]) -> float:
    per_class = wf_metrics.get("per_class", {})
    total = wf_metrics.get("summary", {}).get("total_cases", 0)
    if not per_class or not total:
        return 0.0
    tp_sum = sum(v.get("tp", 0) for v in per_class.values())
    return tp_sum / total


def cmd_scores() -> None:
    banner("4. Model Performance & Scaling Summary (All Scores in %)")

    rows_spec = [
        ("Medium (1,000)", "4B Single-Agent",  "eval_medium_test_sft_single_agent_openai_4b_lora_rep.json", "single_agent"),
        ("Medium (1,000)", "9B Single-Agent",  "eval_medium_test_sft_single_agent_openai_lora_rep.json", "single_agent"),
        ("Medium (1,000)", "27B Single-Agent", "eval_medium_test_sft_single_agent_openai_27b_lora_rep.json", "single_agent"),
        ("Medium (1,000)", "4B Collaborative", "eval_medium_test_sft_collaborative_rep_openai_4b_lora_rep.json", "collaborative_rep"),
        ("Medium (1,000)", "9B Collaborative", "eval_medium_test_sft_collaborative_rep_openai_lora_rep.json", "collaborative_rep"),
        ("Medium (1,000)", "27B Collaborative","eval_medium_test_sft_collaborative_rep_openai_27b_lora_rep.json", "collaborative_rep"),
        ("Hard Stress (1,000)", "4B Single-Agent",  "eval_hard_stress_test_sft_single_agent_openai_4b_lora_rep.json", "single_agent"),
        ("Hard Stress (1,000)", "9B Single-Agent",  "eval_hard_stress_test_sft_single_agent_openai_lora_rep.json", "single_agent"),
        ("Hard Stress (1,000)", "27B Single-Agent", "eval_hard_stress_test_sft_single_agent_openai_27b_lora_rep.json", "single_agent"),
        ("Hard Stress (1,000)", "27B Collaborative","eval_hard_stress_test_sft_collaborative_rep_openai_27b_lora_rep.json", "collaborative_rep"),
        ("Held-Out (500)", "4B Single-Agent",  "eval_case_heldout_test_sft_single_agent_openai_4b_lora_rep.json", "single_agent"),
        ("Held-Out (500)", "9B Single-Agent",  "eval_case_heldout_test_sft_single_agent_openai_lora_rep.json", "single_agent"),
        ("Held-Out (500)", "27B Single-Agent", "eval_case_heldout_test_sft_single_agent_openai_27b_lora_rep.json", "single_agent"),
        ("Held-Out (500)", "4B Collaborative", "eval_case_heldout_test_sft_collaborative_rep_openai_4b_lora_rep.json", "collaborative_rep"),
        ("Held-Out (500)", "9B Collaborative", "eval_case_heldout_test_sft_collaborative_rep_openai_lora_rep.json", "collaborative_rep"),
        ("Held-Out (500)", "27B Collaborative","eval_case_heldout_test_sft_collaborative_rep_openai_27b_lora_rep.json", "collaborative_rep"),
    ]

    header = f"  {'Split':<19} │ {'Model & Workflow':<18} │ {'Accuracy':>8} │ {'Macro-F1':>8} │ {'Atk Rec':>8} │ {'FAR ↓':>7} │ {'Coverage':>8}"
    print(BOLD(header))
    print("  " + "─" * 19 + "─┼─" + "─" * 18 + "─┼─" + "─" * 8 + "─┼─" + "─" * 8 + "─┼─" + "─" * 8 + "─┼─" + "─" * 7 + "─┼─" + "─" * 8)

    prev_split = None
    for split_lbl, model_lbl, fname, wf_key in rows_spec:
        fpath = RESULTS_DIR / fname
        if not fpath.exists():
            continue
        if prev_split and prev_split != split_lbl:
            print("  " + "─" * 19 + "─┼─" + "─" * 18 + "─┼─" + "─" * 8 + "─┼─" + "─" * 8 + "─┼─" + "─" * 8 + "─┼─" + "─" * 7 + "─┼─" + "─" * 8)
        prev_split = split_lbl

        d = json.loads(fpath.read_text())[wf_key]["metrics"]
        s = d["summary"]
        acc = _overall_accuracy(d)
        line = (
            f"  {split_lbl:<19} │ {model_lbl:<18} │ "
            f"{pct(acc):>8} │ {pct(s['macro_f1']):>8} │ "
            f"{pct(s['attack_recall']):>8} │ {pct(s['false_accusation_rate']):>7} │ {pct(s['coverage']):>8}"
        )
        if "27B" in model_lbl:
            print(BOLD(line))
        else:
            print(line)

    print()
    print(DIM("  Metric Guide: Accuracy = exact match across all cases | Macro-F1 = balanced class score |"))
    print(DIM("                Atk Rec = % of attacks caught | FAR ↓ = honest nodes falsely accused (lower is better) | Coverage = non-abstained %"))

    if EVAL_27B_HELDOUT.exists():
        print()
        print(BOLD("  27B Collaborative — Per-Class Accuracy on Held-Out Split (N = 500)"))
        m = json.loads(EVAL_27B_HELDOUT.read_text())["collaborative_rep"]["metrics"]
        pc = m["per_class"]
        print(f"  {'True Class':<32} │ {'Correct / Total':>15} │ {'Class Acc':>9} │ {'F1':>7}")
        print("  " + "─" * 32 + "─┼─" + "─" * 15 + "─┼─" + "─" * 9 + "─┼─" + "─" * 7)
        for cls_name, stats in pc.items():
            tp, sup = stats["tp"], stats["support"]
            cls_acc = tp / sup if sup else 0.0
            print(f"  {cls_name:<32} │ {f'{tp} / {sup}':>15} │ {pct(cls_acc):>9} │ {pct(stats['f1']):>7}")
        print()
        print(f"  {YELLOW('Key Insight:')} Blackholes (91.8%) and Queue Congestion (96.0%) separate cleanly;")
        print(f"  most false accusations come from mistaking link degradation for selective forwarding (36/80).")


def print_help() -> None:
    print()
    print(BOLD("  IoV Demo Runner — Simple Commands:"))
    print(f"    {CYAN('start')}           Auto-submit GPU Slurm job & start 27B vLLM")
    print(f"    {CYAN('show')}    (or 1)  Show isolated evidence view for CASEHELDOUT_00001")
    print(f"    {CYAN('run')}     (or 2)  Run live 3-case diagnosis on 27B vLLM")
    print(f"    {CYAN('cases')}   (or 3)  Show 3 audited 27B cases (correct + flip + false accusation)")
    print(f"    {CYAN('scores')}  (or 4)  Show clean Accuracy, Macro-F1, FAR, Recall & 4B/9B/27B scaling")
    print(f"    {CYAN('custom')}  (or 5)  Input custom parameter values & run all 4 agents (or `custom mock`)")
    print(f"    {CYAN('status')}          Check Slurm GPU job & vLLM readiness")
    print(f"    {CYAN('stop')}            Cancel the GPU Slurm job & free resources")
    print(f"    {CYAN('quit')}            Exit demo console")
    print()


def interactive_loop() -> None:
    banner("IoV Forwarding Diagnosis — Live Demo Console")
    cmd_status()
    print_help()
    while True:
        try:
            raw = input(BOLD(CYAN("demo> "))).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting demo.")
            break
        if not raw:
            continue
        if raw in ("q", "quit", "exit"):
            print("Exiting demo.")
            break
        elif raw == "start":
            cmd_start(wait=True)
        elif raw == "stop":
            cmd_stop()
        elif raw in ("1", "show"):
            cmd_show()
        elif raw in ("2", "run"):
            cmd_run(max_samples=3, mock=False)
        elif raw in ("mock", "run mock"):
            cmd_run(max_samples=3, mock=True)
        elif raw in ("3", "cases", "eval", "evaluate"):
            cmd_cases()
        elif raw in ("4", "scores", "score", "table"):
            cmd_scores()
        elif raw in ("5", "custom"):
            cmd_custom(mock=False)
        elif raw == "custom mock":
            cmd_custom(mock=True)
        elif raw == "status":
            cmd_status()
        elif raw in ("h", "help", "?"):
            print_help()
        else:
            print(YELLOW(f"  Unknown command '{raw}'. Type 'help' for options."))


def main() -> None:
    args = sys.argv[1:]
    if not args:
        interactive_loop()
        return
    sub = args[0].lower()
    if sub == "start":
        cmd_start(wait="--no-wait" not in args)
    elif sub == "stop":
        cmd_stop()
    elif sub == "show":
        cmd_show(args[1] if len(args) > 1 else "CASEHELDOUT_00001")
    elif sub == "run":
        mock = "--mock" in args
        cmd_run(max_samples=3, mock=mock)
    elif sub in ("cases", "eval", "evaluate"):
        cmd_cases()
    elif sub in ("scores", "score"):
        cmd_scores()
    elif sub == "custom":
        cmd_custom(mock="--mock" in args)
    elif sub == "status":
        cmd_status()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
