"""Re-capture tests/golden_prompts.json from the CURRENT agents.
Only run this after a deliberate, documented prompt change (log it in agents/prompts.py)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from _capture import capture  # noqa: E402
from iov_data.adapter import DatasetAdapter  # noqa: E402

cases = DatasetAdapter().load_split("medium_validation_sft", max_samples=120, shuffle=True, seed=7)
golden = capture(cases)
(ROOT / "tests" / "golden_prompts.json").write_text(json.dumps(golden, indent=1), encoding="utf-8")
print(f"re-captured {len(golden)} cases")
