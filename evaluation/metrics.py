"""
Evaluation Metrics Framework for IoV Forwarding Degradation Diagnosis.
Computes Confusion Matrices, Macro-F1, False Accusation Rate (FAR), Attack Recall,
Coverage, and Execution Costs according to the course project specifications.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from iov_data.schemas import (
    BEHAVIOR_CLASSES,
    BENIGN_CLASSES,
    MALICIOUS_CLASSES,
    UNCERTAIN_CLASSES,
    CaseRecord,
    DiagnosisOutput,
)


def compute_evaluation_metrics(
    records: List[CaseRecord],
    diagnoses: List[DiagnosisOutput],
) -> Dict[str, Any]:
    """
    Computes complete specification-compliant metrics comparing ground truth to predictions.
    """
    assert len(records) == len(diagnoses), "Mismatch in count between ground truth records and diagnoses."

    n_total = len(records)
    if n_total == 0:
        return {"error": "Empty evaluation set."}

    # Map sample_id to diagnosis
    diag_map = {d.case_id: d for d in diagnoses}

    # 1. 6x6 Confusion Matrix
    class_indices = {c: i for i, c in enumerate(BEHAVIOR_CLASSES)}
    n_classes = len(BEHAVIOR_CLASSES)
    matrix = [[0 for _ in range(n_classes)] for _ in range(n_classes)]

    # Counters for binary metrics
    total_benign = 0
    benign_accused_malicious = 0  # False Accusations Numerator

    total_malicious = 0
    malicious_detected = 0        # Attack Recall Numerator

    substantive_decisions = 0
    abstained_cases = 0
    failed_executions = 0  # diagnoses carrying an error_message (scored as abstentions, reported separately)
    missing_diagnoses = 0  # records with no diagnosis at all
    # Quality on decided (non-abstained) cases, reported alongside coverage (spec section 6)
    decided_correct = 0
    predicted_malicious = 0
    predicted_malicious_correct = 0  # predicted malicious AND ground truth malicious (either attack type)
    total_llm_calls = 0
    total_fallbacks = 0
    genuine_abstentions = 0  # abstentions that were NOT failed executions

    total_runtime_ms = 0.0
    total_tool_calls = 0
    total_tokens = 0

    for rec in records:
        gt_cls = rec.ground_truth.true_behavior
        diag = diag_map.get(rec.sample_id)
        pred_cls = diag.predicted_behavior if diag else "uncertain_needs_more_evidence"
        failed = diag is None or bool(diag.error_message)
        if diag is None:
            missing_diagnoses += 1
        elif diag.error_message:
            failed_executions += 1

        # Update confusion matrix
        gt_idx = class_indices.get(gt_cls)
        pred_idx = class_indices.get(pred_cls)
        if gt_idx is not None and pred_idx is not None:
            matrix[gt_idx][pred_idx] += 1

        # Track costs
        if diag:
            total_runtime_ms += diag.runtime_ms
            total_tool_calls += diag.tool_calls_count
            total_tokens += diag.tokens_used
            total_llm_calls += getattr(diag, "llm_calls", 0)
            total_fallbacks += getattr(diag, "fallbacks_used", 0)

        # Check abstention
        if pred_cls in UNCERTAIN_CLASSES:
            abstained_cases += 1
            if not failed:
                genuine_abstentions += 1
        else:
            substantive_decisions += 1
            decided_correct += int(pred_cls == gt_cls)
        if pred_cls in MALICIOUS_CLASSES:
            predicted_malicious += 1
            predicted_malicious_correct += int(gt_cls in MALICIOUS_CLASSES)

        # False Accusation Rate (FAR) accounting
        if rec.ground_truth.is_benign:
            total_benign += 1
            if pred_cls in MALICIOUS_CLASSES:
                benign_accused_malicious += 1

        # Attack Recall accounting
        if rec.ground_truth.is_malicious:
            total_malicious += 1
            if pred_cls in MALICIOUS_CLASSES:
                malicious_detected += 1

    # Per-class Precision, Recall, F1
    per_class_metrics = {}
    f1_sum = 0.0

    for i, c in enumerate(BEHAVIOR_CLASSES):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(n_classes)) - tp
        fn = sum(matrix[i][c_idx] for c_idx in range(n_classes)) - tp

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class_metrics[c] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": sum(matrix[i][c_idx] for c_idx in range(n_classes)),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        f1_sum += f1

    macro_f1 = round(f1_sum / n_classes, 4)

    # Core required ratios
    far = (
        round(benign_accused_malicious / total_benign, 4)
        if total_benign > 0
        else 0.0
    )
    attack_recall = (
        round(malicious_detected / total_malicious, 4)
        if total_malicious > 0
        else 0.0
    )
    coverage = round(substantive_decisions / n_total, 4)
    abstention_rate = round(abstained_cases / n_total, 4)

    return {
        "summary": {
            "total_cases": n_total,
            "macro_f1": macro_f1,
            "false_accusation_rate": far,
            "false_accusations_count": f"{benign_accused_malicious} / {total_benign}",
            "attack_recall": attack_recall,
            "attack_detected_count": f"{malicious_detected} / {total_malicious}",
            "coverage": coverage,
            "abstention_rate": abstention_rate,
            # Failed executions are scored as abstentions above (all cases retained);
            # these fields separate them from genuine "insufficient evidence" answers.
            "failed_executions": failed_executions,
            "missing_diagnoses": missing_diagnoses,
            "failure_rate": round((failed_executions + missing_diagnoses) / n_total, 4),
            "genuine_abstention_rate": round(genuine_abstentions / n_total, 4),
            # Quality on decided cases (non-abstained), alongside coverage.
            "decided_cases": substantive_decisions,
            "accuracy_on_decided": round(decided_correct / substantive_decisions, 4) if substantive_decisions else None,
            "malicious_precision": round(predicted_malicious_correct / predicted_malicious, 4) if predicted_malicious else None,
            "malicious_precision_count": f"{predicted_malicious_correct} / {predicted_malicious}",
        },
        "per_class": per_class_metrics,
        "confusion_matrix": {
            "classes": BEHAVIOR_CLASSES,
            "matrix": matrix,
        },
        "execution_cost": {
            "avg_runtime_ms": round(total_runtime_ms / n_total, 2),
            "avg_tool_calls": round(total_tool_calls / n_total, 2),
            "avg_tokens": round(total_tokens / n_total, 2),
            "total_tokens": total_tokens,
            "avg_llm_calls": round(total_llm_calls / n_total, 2),
            "specialist_fallbacks": total_fallbacks,
        },
    }
