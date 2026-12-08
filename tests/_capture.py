"""Records every (system, user) message pair the agents send, using a stub LLM.
Used to prove prompt builders reproduce the agents' prompts byte-for-byte."""
from iov_llm.client import LLMResponse


class RecordingLLM:
    """Stub LLM client: records calls and returns unparseable output so every
    agent takes its deterministic-fallback path."""
    def __init__(self):
        self.calls = []

    def chat(self, messages, system_prompt=None, schema=None, json_mode=True):
        self.calls.append({"system": system_prompt, "user": messages[0]["content"]})
        return LLMResponse(content="", parsed_json=None)


def capture(cases):
    from agents.phy_agent import PHYSpecialistAgent
    from agents.mac_agent import MACSpecialistAgent
    from agents.arbitrator import ArbitratorAgent
    from baselines.single_agent import SingleAgentBaseline
    out = {}
    for c in cases:
        rec = {}
        llm = RecordingLLM()
        phy = PHYSpecialistAgent(llm).inspect(c); rec["phy"] = llm.calls[-1]
        llm = RecordingLLM()
        mac = MACSpecialistAgent(llm).inspect(c); rec["mac"] = llm.calls[-1]
        for follow in (True, False):
            llm = RecordingLLM()
            ArbitratorAgent(llm, allow_followup_check=follow).arbitrate(c, dict(phy), dict(mac))
            rec["arbitrator_followup" if follow else "arbitrator_nofollowup"] = llm.calls[-1]
        llm = RecordingLLM()
        SingleAgentBaseline(llm).diagnose_case(c); rec["single"] = llm.calls[-1]
        from agents.prompts import BOOKKEEPING_KEYS
        rec["fallback_phy"] = {k: v for k, v in phy.items() if k not in BOOKKEEPING_KEYS}
        rec["fallback_mac"] = {k: v for k, v in mac.items() if k not in BOOKKEEPING_KEYS}
        out[c.sample_id] = rec
    return out
