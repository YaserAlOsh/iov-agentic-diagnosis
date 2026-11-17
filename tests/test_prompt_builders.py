"""Regression test: prompt builders must reproduce what the agents send, byte for byte.

Golden data (tests/golden_prompts.json) was captured from the ORIGINAL agent code
before the refactor. The only deliberate difference allowed is the documented
Arbitrator v2 change (see agents/prompts.py change log); GOLDEN_ARBITRATOR_V2 handles it.
Run:  python -m pytest tests/test_prompt_builders.py   (or: python tests/test_prompt_builders.py)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from _capture import capture  # noqa: E402
from iov_data.adapter import DatasetAdapter  # noqa: E402


V2_EDITS = [  # the ONLY deliberate prompt change since the golden capture (see agents/prompts.py)
    ('"reduce_link_priority" | "reroute_around_suspected_node"', '"reduce_link_priority" | "load_balance_away_from_node" | "reroute_around_suspected_node"'),
    ('"payment_based_on_verified_contribution" | "temporary_payment_hold"', '"payment_based_on_verified_contribution" | "no_payment_change_yet" | "temporary_payment_hold"'),
    ('"normal_post_session_PoR" | "escalate_to_post_session_PoR"', '"normal_post_session_PoR" | "no_validator_escalation_yet" | "escalate_to_post_session_PoR"'),
]


def _golden(path):
    g = json.loads(path.read_text(encoding="utf-8"))
    for rec in g.values():
        for key in ("arbitrator_followup", "arbitrator_nofollowup"):
            sysp = rec[key]["system"]
            for a, b in V2_EDITS:
                assert a in sysp
                sysp = sysp.replace(a, b)
            rec[key]["system"] = sysp
    return g


def _cases(ids):
    cases = DatasetAdapter().load_split("medium_validation_sft")
    return [c for c in cases if c.sample_id in ids]


def test_prompts_match_golden():
    golden = _golden(ROOT / "tests" / "golden_prompts.json")
    now = capture(_cases(set(golden)))
    assert set(now) == set(golden)
    bad = []
    for sid, rec in golden.items():
        for key, expected in rec.items():
            if now[sid][key] != expected:
                bad.append((sid, key))
    assert not bad, f"{len(bad)} prompt mismatches, e.g. {bad[:3]}"


def test_builders_match_agents_directly():
    from agents.prompts import (build_phy_prompt, build_mac_prompt, build_arbitrator_prompt,
                                build_single_agent_prompt, fallback_phy_report, fallback_mac_report)
    golden = _golden(ROOT / "tests" / "golden_prompts.json")
    for c in _cases(set(golden)):
        g = golden[c.sample_id]
        phy = dict(g["fallback_phy"], tokens_used=0, latency_ms=0.0)  # as real agents append
        mac = dict(g["fallback_mac"], tokens_used=0, latency_ms=0.0)
        for key, b in (("phy", build_phy_prompt(c)), ("mac", build_mac_prompt(c)),
                       ("single", build_single_agent_prompt(c)),
                       ("arbitrator_followup", build_arbitrator_prompt(c, dict(phy), dict(mac), True)),
                       ("arbitrator_nofollowup", build_arbitrator_prompt(c, dict(phy), dict(mac), False))):
            assert (b.system, b.user) == (g[key]["system"], g[key]["user"]), (c.sample_id, key)


if __name__ == "__main__":
    test_builders_match_agents_directly()
    test_prompts_match_golden()
    print("OK: prompt builders reproduce golden prompts")
