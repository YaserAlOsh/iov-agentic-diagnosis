"""Build SFT data whose INPUTS are exactly the prompts the agents send at inference.

Replaces scripts/prepare_sft_data.py for the multi-agent project. The old script
trained on raw telemetry samples; no workflow ever shows raw samples to the LLM
(Python tools summarize them first), so that data did not match any inference
prompt. Here, every example is built with agents/prompts.py builders:

  task "single"      system = single-agent prompt, user = 5 tool summaries
  task "arbitrator"  system = arbitrator prompt,   user = forwarding stats
                     + PHY/MAC reports + (rule-triggered) follow-up evidence

Targets
-------
The instructor's assistant answer (behavior_class, confidence_level, action_tier,
recommended_action) is kept as-is: those are the clean labels.
Two fields the prompts ask for are absent from the instructor targets and are
added DETERMINISTICALLY FROM THE TOOL OUTPUTS ONLY (never from the label):
  justification                      templated evidence summary (facts, no verdict)
  operational_cross_check_requested  True iff the Python follow-up rule fired
Ground truth only ever appears in targets, never in inputs.

Specialist reports in arbitrator inputs come from the deterministic fallback
(agents.prompts.fallback_*_report), i.e. the tool flags. At inference these
reports are written by the base LLM from the same flags, so they are very close
but not identical: a small, documented train/inference shift.

Usage:  python scripts/build_toolsummary_sft.py            # writes artifacts/sft_toolsummary/
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.prompts import (  # noqa: E402
    PROMPT_VERSION,
    build_arbitrator_prompt,
    build_single_agent_prompt,
    fallback_mac_report,
    fallback_phy_report,
)
from iov_data.adapter import DatasetAdapter  # noqa: E402
from tools.queue_tools import analyze_queue_congestion  # noqa: E402
from tools.wireless_tools import analyze_signal_profile  # noqa: E402

BEHAVIOR_CLASSES = {
    "honest_normal",
    "honest_link_degradation",
    "honest_congestion_full_queue",
    "malicious_blackhole",
    "malicious_selective_forwarding",
    "uncertain_needs_more_evidence",
}
LEAK_STRINGS = ["true_behavior", "ground_truth", "generation_case", *BEHAVIOR_CLASSES]


def evidence_justification(fwd: Dict[str, Any], phy: Dict[str, Any] | None, mac: Dict[str, Any] | None,
                           sig: Dict[str, Any], queue: Dict[str, Any], chain: Dict[str, Any] | None) -> str:
    """Facts only, computed from tool outputs. Never mentions the verdict."""
    parts = [
        f"Local PDR {fwd['local_pdr']:.2f} ({fwd['local_tx']}/{fwd['local_rx']} forwarded, "
        f"network-level PDR {fwd['network_level_pdr']:.2f}).",
        f"Link degradation {'indicated' if sig['link_degradation_indicated'] else 'not indicated'}; "
        f"queue congestion {'indicated' if queue['congestion_indicated'] else 'not indicated'}.",
    ]
    if fwd["peer_watchdogs_count"]:
        parts.append(
            f"{fwd['peer_watchdogs_count']} peer watchdog(s), peer PDR {fwd['peer_average_pdr']}; "
            f"discrepancy {'yes' if fwd['watchdog_discrepancy'] else 'no'}."
        )
    else:
        parts.append("No peer watchdog reports.")
    if chain is not None:
        hist = "suspicious" if chain["suspicious_history"] else ("trusted" if chain["trusted_history"] else "neutral")
        parts.append(f"Reputation {chain['historical_reputation_score']:.2f}, history {hist}.")
    return " ".join(parts)


def make_targets(raw_target: Dict[str, Any], justification: str, cross_check: bool | None) -> str:
    t = {
        "behavior_class": raw_target["behavior_class"],
        "confidence_level": raw_target["confidence_level"],
        "action_tier": raw_target["action_tier"],
        "recommended_action": raw_target["recommended_action"],
        "justification": justification,
    }
    if cross_check is not None:
        t["operational_cross_check_requested"] = cross_check
    return json.dumps(t, separators=(",", ":"))


def build_split(split: str, out_path: Path, adapter: DatasetAdapter, dataset_dir: Path, variant: str = "base") -> Counter:
    stats: Counter = Counter()
    src = adapter.get_file_path(split)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(src, encoding="utf-8") as f, open(out_path, "w", encoding="utf-8") as out:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            case = adapter._parse_record(rec, default_split=split)
            raw_target = json.loads(next(m["content"] for m in rec["messages"] if m["role"] == "assistant"))
            assert raw_target["behavior_class"] == case.ground_truth.true_behavior

            sig = analyze_signal_profile(case.get_phy_packet())
            queue = analyze_queue_congestion(case.get_mac_queue_packet())
            phy_report, mac_report = fallback_phy_report(sig), fallback_mac_report(queue)

            # ---- task: single agent
            sp = build_single_agent_prompt(case)
            from tools.forwarding_tools import analyze_blockchain_reputation, analyze_forwarding_outcomes
            fwd = analyze_forwarding_outcomes(case.get_forwarding_packet())
            chain = analyze_blockchain_reputation(case.get_blockchain_packet())
            just_single = evidence_justification(fwd, None, None, sig, queue, chain)
            examples = [("single", sp, make_targets(raw_target, just_single, None))]

            # ---- task: arbitrator
            if variant == "rep":
                # 3-specialist variant (prompts v4-rep): reputation always arrives via the Reputation specialist
                from agents.prompts_rep import build_arbitrator_rep_prompt, fallback_reputation_report
                ap = build_arbitrator_rep_prompt(case, phy_report, mac_report, fallback_reputation_report(chain))
                fu = False
                just_arb = evidence_justification(fwd, phy_report, mac_report, sig, queue, chain)
                examples.append(("arbitrator", ap, make_targets(raw_target, just_arb, None)))
            else:
                ap = build_arbitrator_prompt(case, phy_report, mac_report, allow_followup_check=True)
                fu = ap.meta["operational_decision_taken"]
                just_arb = evidence_justification(fwd, phy_report, mac_report, sig, queue, chain if fu else None)
                examples.append(("arbitrator", ap, make_targets(raw_target, just_arb, fu)))

            for task, prompt, target in examples:
                low = prompt.user.lower()
                for leak in LEAK_STRINGS:
                    if leak in low:
                        raise ValueError(f"{split} {case.sample_id}: input contains '{leak}'")
                out.write(json.dumps({
                    "task": task,
                    "messages": [
                        {"role": "system", "content": prompt.system},
                        {"role": "user", "content": prompt.user},
                        {"role": "assistant", "content": target},
                    ],
                }, ensure_ascii=True) + "\n")
                stats[task] += 1
                stats[f"{task}:{raw_target['behavior_class']}"] += 1
                stats["chars_" + task] += len(prompt.user) + len(prompt.system) + len(target)
            stats["followup_rule_fired"] += fu
    return stats


def shuffle_file(path: Path, seed: int) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    random.Random(seed).shuffle(lines)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=ROOT / "Monitoring-Dataset")
    ap.add_argument("--variant", choices=["base", "rep"], default="base",
                    help="base = v3 prompts (Setup 1); rep = 3-specialist Arbitrator prompts (v4-rep)")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--train-split", default="medium_train_sft")
    ap.add_argument("--validation-split", default="medium_validation_sft")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.output_dir is None:
        args.output_dir = ROOT / "artifacts" / ("sft_toolsummary" if args.variant == "base" else "sft_toolsummary_rep")
    adapter = DatasetAdapter(args.dataset_dir)
    print(f"Prompt version: {PROMPT_VERSION}")
    for name, split in (("train", args.train_split), ("validation", args.validation_split)):
        out = args.output_dir / f"{name}.jsonl"
        st = build_split(split, out, adapter, args.dataset_dir, args.variant)
        shuffle_file(out, args.seed)
        n = st["single"]
        print(f"{split}: {n} cases -> {st['single'] + st['arbitrator']} examples in {out}")
        print(f"   avg chars/example  single {st['chars_single'] // n}  arbitrator {st['chars_arbitrator'] // n}"
              f"   (tokens ~ chars/3)   follow-up rule fired on {st['followup_rule_fired']} cases")


if __name__ == "__main__":
    main()
