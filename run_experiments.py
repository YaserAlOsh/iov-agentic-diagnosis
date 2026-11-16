"""
Unified Experiment Runner for IoV Forwarding Degradation Diagnosis.
Executes baselines, collaborative workflows, and ablations on specified splits,
and outputs complete specification-compliant metrics and case traces.
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

from iov_llm.client import LLMClient
from iov_data.adapter import DatasetAdapter
from iov_data.schemas import DiagnosisOutput
from tools.registry import ToolRegistry
from baselines.pdr_rule import PDRRuleBaseline
from baselines.single_agent import SingleAgentBaseline
from agents.collaborative_workflow import CollaborativeDiagnosisWorkflow
from evaluation.metrics import compute_evaluation_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="IoV Diagnosis Experiment Runner")
    parser.add_argument(
        "--workflow",
        choices=["rule", "single_agent", "collaborative", "ablation_no_followup", "all"],
        default="rule",
        help="Workflow to evaluate",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="easy_test_sft",
        help="Dataset split name (e.g. easy_test_sft, medium_test_sft, hard_stress_test_sft)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=50,
        help="Number of samples to evaluate (default: 50 for quick run; set to 0 for all)",
    )
    parser.add_argument(
        "--backend",
        choices=["mock", "ollama", "openai", "strata", "remote_http"],
        default="mock",
        help="LLM backend to use",
    )
    parser.add_argument(
        "--endpoint_url",
        type=str,
        default=None,
        help="Endpoint URL for Ollama / OpenAI / zrok tunnel",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Model name",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=4096,
        help="Maximum completion tokens, including Qwen reasoning tokens",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="LLM request timeout in seconds",
    )
    parser.add_argument(
        "--disable_thinking",
        action="store_true",
        help="Disable Qwen thinking for faster structured JSON responses",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="experiment_results",
        help="Directory to save metric reports and traces",
    )
    return parser.parse_args()


def run_single_workflow(
    workflow_name: str,
    records,
    llm_client: LLMClient,
) -> tuple[list[DiagnosisOutput], dict]:
    print(f"\n--- Running Workflow: {workflow_name} on {len(records)} cases ---")
    start_time = time.time()

    if workflow_name == "rule":
        baseline = PDRRuleBaseline()
        diagnoses = baseline.diagnose_batch(records)
    elif workflow_name == "single_agent":
        baseline = SingleAgentBaseline(llm_client)
        diagnoses = baseline.diagnose_batch(records)
    elif workflow_name == "collaborative":
        workflow = CollaborativeDiagnosisWorkflow(llm_client, allow_followup_check=True)
        diagnoses = workflow.diagnose_batch(records)
    elif workflow_name == "ablation_no_followup":
        workflow = CollaborativeDiagnosisWorkflow(llm_client, allow_followup_check=False)
        diagnoses = workflow.diagnose_batch(records)
    else:
        raise ValueError(f"Unknown workflow: {workflow_name}")

    elapsed_s = time.time() - start_time
    print(f"Completed in {elapsed_s:.2f}s ({elapsed_s/len(records):.3f}s/case)")

    metrics = compute_evaluation_metrics(records, diagnoses)
    return diagnoses, metrics


def main():
    args = parse_args()
    output_dir = Path(__file__).resolve().parent / args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    adapter = DatasetAdapter(dataset_dir=Path(__file__).resolve().parent / "Monitoring-Dataset")
    max_s = None if args.max_samples <= 0 else args.max_samples
    records = adapter.load_split(args.split, max_samples=max_s)
    print(f"Loaded {len(records)} records from split: {args.split}")

    backend_model_defaults = {
        "strata": "swift-1.5-iq2_xs",
        "ollama": "llama3.1:8b",
    }
    model_name = args.model_name or backend_model_defaults.get(args.backend, "llama3.1:8b")

    llm_client = LLMClient(
        backend=args.backend,
        endpoint_url=args.endpoint_url,
        model_name=model_name,
        api_key=os.getenv("STRATA_API_KEY") or os.getenv("OPENAI_API_KEY"),
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        disable_thinking=args.disable_thinking,
    )

    workflows = (
        ["rule", "single_agent", "collaborative", "ablation_no_followup"]
        if args.workflow == "all"
        else [args.workflow]
    )

    all_results = {}

    for wf in workflows:
        diagnoses, metrics = run_single_workflow(wf, records, llm_client)
        all_results[wf] = {
            "metrics": metrics,
            "traces": [
                {
                    "case_id": d.case_id,
                    "predicted": d.predicted_behavior,
                    "confidence": d.confidence,
                    "action_tier": d.action_tier,
                    "justification": d.justification,
                    "runtime_ms": d.runtime_ms,
                    "tool_calls": d.tool_calls_count,
                    "tokens": d.tokens_used,
                }
                for d in diagnoses
            ],
        }

        # Pretty print key summary metrics
        summary = metrics["summary"]
        print(f"\nResults for {wf}:")
        print(f"  Macro-F1: {summary['macro_f1']}")
        print(f"  False Accusation Rate (FAR): {summary['false_accusation_rate']} ({summary['false_accusations_count']})")
        print(f"  Attack Recall: {summary['attack_recall']} ({summary['attack_detected_count']})")
        print(f"  Coverage: {summary['coverage']}")
        print(f"  Abstention Rate: {summary['abstention_rate']}")
        cost = metrics["execution_cost"]
        print(f"  Avg Runtime: {cost['avg_runtime_ms']} ms/case | Avg Tool Calls: {cost['avg_tool_calls']}")

    # Save to disk
    result_file = output_dir / f"eval_{args.split}_{args.workflow}_{args.backend}.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFull evaluation report saved to: {result_file}")


if __name__ == "__main__":
    main()
