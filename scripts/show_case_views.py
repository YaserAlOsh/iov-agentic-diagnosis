"""Print what the data holds for ONE case and exactly what each agent's LLM sees.

Usage:  python scripts/show_case_views.py [--split medium_validation_sft] [--sample-id ID] [--md out.md]
Without --sample-id it picks a case where the Python follow-up rule fires.
Ground truth is shown ONLY in the header, labelled as hidden from every agent.
"""
import argparse, copy, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from agents.prompts import (build_arbitrator_prompt, build_mac_prompt, build_phy_prompt,
                            build_single_agent_prompt, fallback_mac_report, fallback_phy_report)
from iov_data.adapter import DatasetAdapter


def shorten(o, n=3):
    """Abbreviate long sample lists for readability (display only)."""
    if isinstance(o, dict): return {k: shorten(v, n) for k, v in o.items()}
    if isinstance(o, list):
        return [shorten(x, n) for x in o[:n]] + ([f"... {len(o) - n} more samples"] if len(o) > n else [])
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="medium_validation_sft")
    ap.add_argument("--sample-id"); ap.add_argument("--md")
    a = ap.parse_args()
    cases = DatasetAdapter().load_split(a.split)
    case = next((c for c in cases if c.sample_id == a.sample_id), None) if a.sample_id else None
    if case is None:
        for c in cases:
            p, m = build_phy_prompt(c), build_mac_prompt(c)
            ar = build_arbitrator_prompt(c, fallback_phy_report(p.meta["sig_stats"]), fallback_mac_report(m.meta["queue_stats"]))
            if ar.meta["operational_decision_taken"] and c.ground_truth.is_malicious: case = c; break
    phy, mac = build_phy_prompt(case), build_mac_prompt(case)
    pr, mr = fallback_phy_report(phy.meta["sig_stats"]), fallback_mac_report(mac.meta["queue_stats"])
    arb, single = build_arbitrator_prompt(case, pr, mr), build_single_agent_prompt(case)
    out = []
    def sec(t, body, lang=""): out.append(f"\n## {t}\n\n```{lang}\n{body}\n```\n")
    out.append(f"# Case {case.sample_id}\n\nGround truth (HIDDEN from every agent, used only for scoring): "
               f"`{case.ground_truth.true_behavior}` / `{case.ground_truth.generation_case}`")
    sec("A. Raw data record (what the dataset contains; abbreviated to 3 samples per list)",
        json.dumps(shorten(case.raw_sources), indent=1), "json")
    sec("B. SINGLE AGENT - one LLM call. System prompt", single.system)
    sec("B. SINGLE AGENT - user message (all five tool outputs)", single.user, "json")
    sec("C1. PHY SPECIALIST - system prompt", phy.system)
    sec("C1. PHY SPECIALIST - user message (only PHY tools)", phy.user, "json")
    sec("C2. MAC SPECIALIST - system prompt", mac.system)
    sec("C2. MAC SPECIALIST - user message (only the queue tool)", mac.user, "json")
    sec("C3. ARBITRATOR - system prompt", arb.system)
    sec("C3. ARBITRATOR - user message (forwarding tool + the two specialist reports"
        + (" + follow-up evidence" if arb.meta["operational_decision_taken"] else "") + ")", arb.user, "json")
    text = "\n".join(out)
    if a.md: Path(a.md).write_text(text, encoding="utf-8"); print("wrote", a.md, "case", case.sample_id)
    else: print(text)

main()
