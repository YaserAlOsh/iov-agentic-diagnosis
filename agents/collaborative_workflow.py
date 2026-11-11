"""
Track 1 Collaborative Multi-Agent Workflow.
Coordinates parallel specialist inspection and cross-layer arbitration.
"""

from __future__ import annotations
import time
from typing import List, Optional
from iov_llm.client import LLMClient
from iov_data.schemas import CaseRecord, DiagnosisOutput
from .phy_agent import PHYSpecialistAgent
from .mac_agent import MACSpecialistAgent
from .arbitrator import ArbitratorAgent


class CollaborativeDiagnosisWorkflow:
    def __init__(self, llm_client: LLMClient, allow_followup_check: bool = True):
        self.llm = llm_client
        self.phy_agent = PHYSpecialistAgent(llm_client)
        self.mac_agent = MACSpecialistAgent(llm_client)
        self.arbitrator = ArbitratorAgent(llm_client, allow_followup_check=allow_followup_check)
        self.allow_followup = allow_followup_check

    def diagnose_case(self, case: CaseRecord) -> DiagnosisOutput:
        start_time = time.perf_counter()

        # Step 1: Specialist evaluations (can execute concurrently in production)
        phy_report = self.phy_agent.inspect(case)
        mac_report = self.mac_agent.inspect(case)

        # Step 2: Arbitration and operational cross-checking
        diagnosis = self.arbitrator.arbitrate(case, phy_report, mac_report)

        total_elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        diagnosis.runtime_ms = round(total_elapsed_ms, 2)
        return diagnosis

    def diagnose_batch(self, cases: List[CaseRecord]) -> List[DiagnosisOutput]:
        results = []
        for i, c in enumerate(cases):
            diag = self.diagnose_case(c)
            results.append(diag)
        return results
