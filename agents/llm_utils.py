"""
Shared, failure-aware LLM calling for the collaborative agents.

Mirrors the policy of the single-agent baseline (baselines/single_agent.py) so that
every workflow handles bad model output the same way:

  * at most `max_attempts` LLM calls per agent step (default 2 = one retry);
  * a retry happens only on a transport error/timeout or an INVALID output
    (not JSON / enum value outside the allowed set);
  * every failure is recorded (CallResult.errors) and never silently turned
    into an answer;
  * circuit breaker: after `breaker_threshold` consecutive steps whose every
    attempt was a transport error, further steps fail fast ("circuit_open").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from iov_data.schemas import BEHAVIOR_CLASSES
from .prompts import PromptBundle

RETRY_NOTE = (
    "Your previous reply was not valid. Reply again with ONLY the JSON object, using exactly the "
    "permitted values from the schema."
)
CONFIDENCE = {"high", "medium", "low"}
Validator = Callable[[Optional[Dict[str, Any]]], Tuple[Optional[Dict[str, Any]], Optional[str]]]


@dataclass
class CallResult:
    parsed: Optional[Dict[str, Any]]
    tokens: int = 0
    llm_calls: int = 0
    latency_ms: float = 0.0
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.parsed is not None


class JSONCaller:
    """Wraps an LLMClient with validation, one bounded retry, and a circuit breaker.
    One instance is shared by all agents of a workflow so the breaker sees every call."""

    def __init__(self, llm: Any, max_attempts: int = 2, breaker_threshold: int = 3):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.llm = llm
        self.max_attempts = max_attempts
        self.breaker_threshold = breaker_threshold
        self._consecutive_down = 0

    @classmethod
    def wrap(cls, llm_or_caller: Any) -> "JSONCaller":
        return llm_or_caller if isinstance(llm_or_caller, JSONCaller) else cls(llm_or_caller)

    def call(self, prompt: PromptBundle, validate: Validator) -> CallResult:
        res = CallResult(parsed=None)
        if self.breaker_threshold > 0 and self._consecutive_down >= self.breaker_threshold:
            res.errors.append(f"circuit_open: LLM failed on {self._consecutive_down} consecutive steps; not called")
            return res
        messages = [{"role": "user", "content": prompt.user}]
        transport_failures = 0
        for attempt in range(1, self.max_attempts + 1):
            res.llm_calls += 1
            try:
                response = self.llm.chat(messages=messages, system_prompt=prompt.system, json_mode=True)
            except Exception as e:  # ConnectionError, TimeoutError, HTTP errors, ...
                res.errors.append(f"attempt {attempt}: llm_error: {type(e).__name__}: {e}")
                transport_failures += 1
                continue
            res.tokens += getattr(response, "total_tokens", 0)
            res.latency_ms += getattr(response, "latency_ms", 0.0)
            parsed, reason = validate(response.parsed_json)
            if parsed is not None:
                res.parsed = parsed
                break
            res.errors.append(f"attempt {attempt}: invalid_output: {reason}")
            messages = messages[:1] + [
                {"role": "assistant", "content": (response.content or "")[:2000]},
                {"role": "user", "content": RETRY_NOTE},
            ]
        self._consecutive_down = self._consecutive_down + 1 if transport_failures == res.llm_calls else 0
        return res


# ---------------------------------------------------------------- validators
def _enum(parsed: Dict[str, Any], key: str, allowed: set) -> Tuple[Optional[str], Optional[str]]:
    v = str(parsed.get(key, "")).strip().lower()
    return (v, None) if v in allowed else (None, f"invalid {key} {parsed.get(key)!r}")


def _validate(parsed, enums: Dict[str, set], defaults: Dict[str, Any]):
    if not isinstance(parsed, dict):
        return None, "response was not a JSON object"
    out = dict(parsed)
    for key, allowed in enums.items():
        v, err = _enum(parsed, key, allowed)
        if err:
            return None, err
        out[key] = v
    for k, d in defaults.items():
        out.setdefault(k, d)
    return out, None


def validate_phy(parsed):
    return _validate(
        parsed,
        {"phy_finding": {"supported", "unsupported", "uncertain"},
         "link_status": {"degraded", "nominal", "marginal"},
         "confidence": CONFIDENCE},
        {"affected_links": [], "evidence_summary": ""},
    )


def validate_mac(parsed):
    return _validate(
        parsed,
        {"queue_finding": {"supported", "unsupported", "uncertain"},
         "congestion_status": {"congested", "nominal", "overflow_imminent"},
         "queue_drop_severity": {"high", "moderate", "negligible"},
         "confidence": CONFIDENCE},
        {"evidence_summary": ""},
    )


def validate_arbitrator(parsed):
    out, err = _validate(
        parsed,
        {"behavior_class": set(BEHAVIOR_CLASSES), "confidence_level": CONFIDENCE},
        {"justification": "(no justification given)"},
    )
    if out is not None:
        out["justification"] = str(out["justification"]).strip()[:1000] or "(no justification given)"
    return out, err
