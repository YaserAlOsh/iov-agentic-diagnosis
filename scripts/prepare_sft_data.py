"""Prepare leakage-safe chat JSONL files for Qwen/Unsloth SFT.

The source records contain evaluator-only ground truth at the top level. This
script rebuilds each example from the observable window and raw telemetry, then
keeps the existing diagnosis response as the supervised target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_KEYS = {
    "ground_truth",
    "true_behavior",
    "generation_case",
    "difficulty",
    "actual_packets_received",
    "actual_packets_forwarded",
    "local_watchdog_rx_observation_probability",
    "local_watchdog_tx_observation_probability",
    "node_self_report_truthful",
    "actual_current_availability",
}
IDENTIFIER_KEYS = {"sample_id", "session_id", "monitored_node"}

SYSTEM_PROMPT = (
    "You are the reasoning module of an Agentic AI Watchdog in an IoV/VANET "
    "network. Classify the monitored relay using only the supplied observable "
    "telemetry. Do not infer labels from identifiers. Return valid JSON only."
)


def sanitize(value: Any, key: str = "") -> Any:
    if key in FORBIDDEN_KEYS:
        raise ValueError(f"Forbidden evaluator field in model input: {key}")
    if key in IDENTIFIER_KEYS:
        return f"<{key.upper()}>"
    if isinstance(value, dict):
        return {k: sanitize(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    return value


def build_example(record: dict[str, Any], line_number: int) -> dict[str, Any]:
    messages = record.get("messages", [])
    user_message = next(
        (message for message in messages if message.get("role") == "user"), None
    )
    assistant_message = next(
        (message for message in messages if message.get("role") == "assistant"), None
    )
    if not user_message or not assistant_message:
        raise ValueError(f"line {line_number}: expected user and assistant messages")

    payload = json.loads(user_message["content"])
    observable = {
        "window": payload.get("window", {}),
        "raw_sources": payload.get("raw_sources", {}),
        "task_instruction": payload.get(
            "task_instruction", "Classify the monitored node behavior."
        ),
    }
    cleaned = sanitize(observable)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(cleaned, separators=(",", ":")),
            },
            {"role": "assistant", "content": assistant_message["content"]},
        ]
    }


def prepare_split(input_path: Path, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with input_path.open("r", encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8"
    ) as target:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            example = build_example(record, line_number)
            target.write(json.dumps(example, ensure_ascii=True) + "\n")
            count += 1
    return count


def iter_json_values(value: Any) -> Iterable[Any]:
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from iter_json_values(child)
    elif isinstance(value, list):
        for child in value:
            yield from iter_json_values(child)


def validate_output(path: Path) -> None:
    forbidden_text = {key.lower() for key in FORBIDDEN_KEYS}
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            example = json.loads(line)
            for value in iter_json_values(example["messages"][:2]):
                if isinstance(value, str):
                    lowered = value.lower()
                    for forbidden in forbidden_text:
                        if f'"{forbidden}"' in lowered:
                            raise ValueError(
                                f"{path}:{line_number}: forbidden field in input"
                            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "Monitoring-Dataset")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "artifacts" / "sft_data"
    )
    parser.add_argument("--train-split", default="medium_train_sft")
    parser.add_argument("--validation-split", default="medium_validation_sft")
    args = parser.parse_args()

    for split in (args.train_split, args.validation_split):
        input_path = args.dataset_dir / f"{split}.jsonl"
        output_path = args.output_dir / f"{split}.jsonl"
        count = prepare_split(input_path, output_path)
        validate_output(output_path)
        print(f"{split}: wrote and validated {count} examples -> {output_path}")


if __name__ == "__main__":
    main()
