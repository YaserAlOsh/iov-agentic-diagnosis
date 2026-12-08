"""
Modular LLM Client Package for IoV Forwarding Degradation Diagnosis.
Completely decoupled from project domain code.
Supports:
1. Ollama (local or remote via zrok / tunnel)
2. OpenAI-compatible endpoints (vLLM, LM Studio, Ollama /v1, APIs)
3. Remote HTTP tunnels (zrok, ngrok, custom proxy)
4. Offline Mock backend for deterministic testing and development without a running model.
"""

from __future__ import annotations
import json
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


@dataclass
class LLMResponse:
    content: str
    parsed_json: Optional[Dict[str, Any]] = None
    raw_response: Dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    model: str = ""
    backend: str = ""


class LLMClient:
    """
    Unified LLM Client supporting local Ollama, remote zrok tunnels,
    OpenAI-compatible endpoints, and offline mock generation.
    """

    def __init__(
        self,
        backend: str = "ollama",
        endpoint_url: Optional[str] = None,
        model_name: str = "llama3.1:8b",
        api_key: Optional[str] = None,
        timeout: float = 180.0,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        disable_thinking: bool = False,
    ):
        """
        Args:
            backend: 'ollama', 'openai', 'strata', 'remote_http', or 'mock'.
            endpoint_url: Base URL (e.g., 'http://localhost:11434', 'https://your-tunnel.zrok.io', 'https://api.openai.com/v1').
            model_name: Model identifier (e.g. 'llama3.1:8b', 'qwen2.5:7b').
            api_key: Optional API key or bearer token.
            timeout: Request timeout in seconds.
            temperature: Sampling temperature (0.0 for deterministic evaluation).
            max_tokens: Maximum tokens in completion.
        """
        self.backend = backend.lower()
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.disable_thinking = disable_thinking

        # Set default endpoints based on backend
        if endpoint_url:
            self.endpoint_url = endpoint_url.rstrip("/")
        else:
            if self.backend == "ollama":
                self.endpoint_url = "http://localhost:11434"
            elif self.backend in ("openai", "strata"):
                self.endpoint_url = "http://localhost:11434/v1"
                if self.backend == "strata":
                    self.endpoint_url = "http://127.0.0.1:8080/v1"
            elif self.backend == "remote_http":
                self.endpoint_url = "http://localhost:8000"
            else:
                self.endpoint_url = "mock://local"

    def chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        schema: Optional[Dict[str, Any]] = None,
        json_mode: bool = True,
    ) -> LLMResponse:
        """
        Send a chat completion request to the configured backend.
        """
        start_time = time.perf_counter()

        formatted_messages = list(messages)
        if system_prompt:
            # Prepend system prompt if not already present
            if not formatted_messages or formatted_messages[0].get("role") != "system":
                formatted_messages.insert(0, {"role": "system", "content": system_prompt})
            else:
                formatted_messages[0] = {"role": "system", "content": system_prompt}

        if self.backend == "mock":
            response = self._chat_mock(formatted_messages, schema)
        elif self.backend == "ollama":
            response = self._chat_ollama(formatted_messages, json_mode)
        elif self.backend in ("openai", "strata", "remote_http"):
            response = self._chat_openai_compatible(formatted_messages, json_mode)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}. Choose 'ollama', 'openai', 'strata', 'remote_http', or 'mock'.")

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        response.latency_ms = round(latency_ms, 2)
        response.model = self.model_name
        response.backend = self.backend

        # Attempt to parse JSON content if requested or detected
        if json_mode:
            response.parsed_json = self._extract_json(response.content)
            if response.parsed_json is None:
                reasoning_content = response.raw_response.get("reasoning_content", "")
                if reasoning_content:
                    response.parsed_json = self._extract_json(reasoning_content)

        return response

    def _chat_ollama(self, messages: List[Dict[str, str]], json_mode: bool) -> LLMResponse:
        url = f"{self.endpoint_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"

        data_bytes = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise ConnectionError(f"Failed to connect to Ollama at {url}: {e}")

        content = resp_data.get("message", {}).get("content", "")
        prompt_tokens = resp_data.get("prompt_eval_count", 0)
        completion_tokens = resp_data.get("eval_count", 0)

        return LLMResponse(
            content=content,
            raw_response=resp_data,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    def _chat_openai_compatible(self, messages: List[Dict[str, str]], json_mode: bool) -> LLMResponse:
        # Works with vLLM, LM Studio, remote zrok tunnel, or OpenAI API
        url = f"{self.endpoint_url}/chat/completions" if not self.endpoint_url.endswith("/chat/completions") else self.endpoint_url
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        data_bytes = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise ConnectionError(f"Failed to connect to OpenAI-compatible endpoint at {url}: {e}")

        choice = resp_data.get("choices", [{}])[0]
        message = choice.get("message", {})
        content = message.get("content", "")
        reasoning_content = message.get("reasoning_content", "")
        usage = resp_data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

        return LLMResponse(
            content=content,
            raw_response={
                **resp_data,
                "reasoning_content": reasoning_content,
            },
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    def _chat_mock(self, messages: List[Dict[str, str]], schema: Optional[Dict[str, Any]]) -> LLMResponse:
        """
        Deterministic mock generator for testing without an active LLM.
        Inspects message content to return plausible diagnostic JSON.
        """
        user_msg = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        system_msg = next((m.get("content", "") for m in messages if m.get("role") == "system"), "")

        # Default mock output
        behavior = "honest_normal"
        confidence = "medium"
        action_tier = "benign_no_penalty"
        justification = "Mock diagnostic response: telemetry indicators within nominal bounds."

        # Rule-based heuristics for mock generation
        if "PHY" in system_msg or "wireless" in user_msg.lower():
            if "weak" in user_msg.lower() or "fading" in user_msg.lower() or "-8" in user_msg:
                behavior = "honest_link_degradation"
                action_tier = "benign_link_mitigation"
                justification = "Observed degraded RSSI profile aligns with delivery loss."
        elif "MAC" in system_msg or "queue" in user_msg.lower():
            if "congestion" in user_msg.lower() or "overflow" in user_msg.lower() or "drop_percent" in user_msg:
                behavior = "honest_congestion_full_queue"
                action_tier = "benign_congestion_mitigation"
                justification = "Elevated queue occupancy and buffer drop counter explain loss."
        elif "Arbitrator" in system_msg:
            if "blackhole" in user_msg.lower():
                behavior = "malicious_blackhole"
                confidence = "high"
                action_tier = "high_confidence_block"
                justification = "Complete packet suppression without radio or queue impairment."
            elif "selective" in user_msg.lower():
                behavior = "malicious_selective_forwarding"
                confidence = "medium"
                action_tier = "suspicious_hold_and_validate"
                justification = "Persistent unexplained drops with healthy link and queue."

        mock_dict = {
            "behavior_class": behavior,
            "confidence_level": confidence,
            "action_tier": action_tier,
            "recommended_action": {
                "network_action": "continue_monitoring" if "normal" in behavior else "reroute_around_suspected_node",
                "payment_action": "payment_based_on_verified_contribution" if "honest" in behavior else "temporary_payment_hold",
                "validation_action": "normal_post_session_PoR",
                "penalty_action": "no_penalty" if "honest" in behavior else "mark_malicious",
            },
            "justification": justification,
        }

        content_str = json.dumps(mock_dict, indent=2)
        return LLMResponse(
            content=content_str,
            parsed_json=mock_dict,
            raw_response={"mock": True},
            prompt_tokens=150,
            completion_tokens=60,
            total_tokens=210,
        )

    @staticmethod
    def _extract_json(text: str) -> Optional[Dict[str, Any]]:
        text = text.strip()
        # Direct parse attempt
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Markdown fenced code block extraction
        if "```" in text:
            blocks = text.split("```")
            for b in blocks:
                clean_b = b.strip()
                if clean_b.startswith("json"):
                    clean_b = clean_b[4:].strip()
                try:
                    return json.loads(clean_b)
                except json.JSONDecodeError:
                    continue

        # Substring extraction between outer braces
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            try:
                return json.loads(text[first_brace : last_brace + 1])
            except json.JSONDecodeError:
                pass

        return None
