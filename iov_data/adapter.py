"""
Dataset Adapter for the IoV Telemetry Benchmark.
Parses, validates, and provides clean CaseRecord objects with complete
isolation between ground truth and agent inputs.
"""

from __future__ import annotations
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Union

from .schemas import CaseRecord, GroundTruth


class DatasetAdapter:
    """
    Loads and provides streaming or batch access to the IoV telemetry dataset.
    """

    AVAILABLE_SPLITS = [
        "case_heldout_test_sft",
        "easy_test_sft",
        "hard_stress_test_sft",
        "medium_test_sft",
        "medium_train_sft",
        "medium_validation_sft",
    ]

    def __init__(self, dataset_dir: Union[str, Path] = "Monitoring-Dataset"):
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")

    def get_file_path(self, split_name: str) -> Path:
        clean_name = split_name.replace(".jsonl", "")
        file_path = self.dataset_dir / f"{clean_name}.jsonl"
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file does not exist: {file_path}")
        return file_path

    def load_split(
        self,
        split_name: str,
        max_samples: Optional[int] = None,
        seed: Optional[int] = 42,
        shuffle: bool = False,
    ) -> List[CaseRecord]:
        """
        Load records from a specified split.

        Args:
            split_name: Name of the split (e.g. 'easy_test_sft' or 'medium_test_sft').
            max_samples: Optional maximum number of records to return.
            seed: Random seed for sampling/shuffling.
            shuffle: Whether to shuffle before truncating.
        """
        file_path = self.get_file_path(split_name)
        records: List[CaseRecord] = []

        with open(file_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    record_dict = json.loads(line)
                    case = self._parse_record(record_dict, default_split=split_name)
                    records.append(case)
                except Exception as e:
                    print(f"Warning: skipped corrupt row {line_idx} in {file_path.name}: {e}")

        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(records)

        if max_samples is not None and max_samples < len(records):
            records = records[:max_samples]

        return records

    @staticmethod
    def _parse_record(record_dict: Dict[str, Any], default_split: str = "") -> CaseRecord:
        sample_id = record_dict.get("sample_id", "UNKNOWN")
        metadata = record_dict.get("metadata", {})
        gt_raw = record_dict.get("ground_truth", {})

        ground_truth = GroundTruth(
            true_behavior=gt_raw.get("true_behavior", "unknown"),
            generation_case=gt_raw.get("generation_case", metadata.get("generation_case", "")),
            difficulty=gt_raw.get("difficulty", metadata.get("difficulty", "")),
            actual_packets_received=int(gt_raw.get("actual_packets_received", 0)),
            actual_packets_forwarded=int(gt_raw.get("actual_packets_forwarded", 0)),
            rx_observation_probability=float(gt_raw.get("local_watchdog_rx_observation_probability", 0.0)),
            tx_observation_probability=float(gt_raw.get("local_watchdog_tx_observation_probability", 0.0)),
            node_self_report_truthful=bool(gt_raw.get("node_self_report_truthful", True)),
            actual_current_availability=str(gt_raw.get("actual_current_availability", "available")),
        )

        # Parse messages[user] to extract raw_sources
        raw_sources: Dict[str, Any] = {}
        session_id = "UNKNOWN"
        monitored_node = "UNKNOWN"
        duration_s = 10.0

        messages = record_dict.get("messages", [])
        for msg in messages:
            if msg.get("role") == "user":
                try:
                    user_data = json.loads(msg.get("content", "{}"))
                    raw_sources = user_data.get("raw_sources", {})
                    session_id = user_data.get("session_id", "UNKNOWN")
                    monitored_node = user_data.get("monitored_node", "UNKNOWN")
                    duration_s = float(user_data.get("window", {}).get("duration_s", 10.0))
                except Exception:
                    pass
                break

        return CaseRecord(
            sample_id=sample_id,
            session_id=session_id,
            monitored_node=monitored_node,
            difficulty=metadata.get("difficulty", default_split),
            duration_s=duration_s,
            raw_sources=raw_sources,
            ground_truth=ground_truth,
        )
