

import os
from dataclasses import dataclass
import re

import requests


@dataclass(frozen=True)
class ContextBudget:
    num_ctx: int = 16384
    num_predict: int = 2048
    safety_margin_tokens: int = 1024

    def __post_init__(self):
        if (type(self.num_ctx) is not int or type(self.num_predict) is not int
                or type(self.safety_margin_tokens) is not int or self.num_predict <= 0
                or self.safety_margin_tokens < 0 or self.input_token_budget <= 0):
            raise ValueError("Invalid Ollama context budget")

    @property
    def input_token_budget(self):
        return self.num_ctx - self.num_predict - self.safety_margin_tokens

    @staticmethod
    def estimate_tokens(prompt_bytes):
        # Deliberately estimate two UTF-8 bytes per token for mixed Korean/JSON prompts.
        # This is a heuristic, not an upper bound or a model-specific tokenizer.
        return (prompt_bytes + 1) // 2

    def measure(self, prompt):
        size = len(prompt.encode("utf-8"))
        return {"prompt_utf8_bytes": size, "estimated_prompt_tokens": self.estimate_tokens(size),
                "input_token_budget": self.input_token_budget, "num_ctx": self.num_ctx,
                "num_predict": self.num_predict, "safety_margin_tokens": self.safety_margin_tokens,
                "token_estimator": "utf8_bytes_div_2_ceil"}

    def fits(self, prompt):
        return self.measure(prompt)["estimated_prompt_tokens"] <= self.input_token_budget


DEFAULT_CONTEXT_BUDGET = ContextBudget()


def normalize_model_digest(value):
    if not isinstance(value, str):
        return None
    raw = value.removeprefix("sha256:")
    return "sha256:" + raw if re.fullmatch(r"[0-9a-f]{64}", raw) else None


@dataclass(frozen=True)
class OllamaGeneration:
    text: str
    metrics: dict


class OllamaGenerationError(RuntimeError):
    def __init__(self, reason, metrics=None, *, raw_text=None):
        super().__init__(reason)
        self.reason = reason
        self.metrics = metrics or {}
        self.raw_text = raw_text


def _count(result, name):
    value = result.get(name)
    return value if type(value) is int and value >= 0 else None


def _milliseconds(result, name):
    duration = _count(result, name)
    return duration / 1_000_000 if duration is not None else None


class OllamaClient:
    def __init__(
        self,
        model="gemma4:12b",
        base_url=None,
        *,
        context_budget=DEFAULT_CONTEXT_BUDGET,
    ):
        self.model = model
        self.base_url = (
            base_url if base_url is not None else os.environ.get(
                "HEARTLINK_OLLAMA_BASE_URL",
                "http://127.0.0.1:11434"
            )
        ).rstrip("/")
        self.context_budget = context_budget

    def get_model_digest(self):
        """Resolve this tag from Ollama metadata without loading or generating a model."""
        tag = self.model
        if not isinstance(tag, str) or not tag:
            return None
        if ":" not in tag.rsplit("/", 1)[-1]:
            tag += ":latest"
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if not response.ok:
                return None
            payload = response.json()
            rows = payload.get("models") if isinstance(payload, dict) else None
            if not isinstance(rows, list):
                return None
            matches = [row for row in rows if isinstance(row, dict)
                       and row.get("name", row.get("model")) == tag]
            return normalize_model_digest(matches[0].get("digest")) if len(matches) == 1 else None
        except (requests.RequestException, ValueError, TypeError):
            return None

    def generate(self, prompt, *, json_schema=None, context_budget=None):
        if json_schema is None and context_budget is None:
            return self.generate_with_metrics(prompt).text
        return self.generate_with_metrics(prompt, json_schema=json_schema, context_budget=context_budget).text

    def generate_with_metrics(self, prompt, *, json_schema=None, context_budget=None):
        if json_schema is not None and (not isinstance(json_schema, dict) or not json_schema):
            raise ValueError("Expected a JSON Schema object")
        budget = self.context_budget if context_budget is None else context_budget
        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False,
                "think": False,
                "format": json_schema if json_schema is not None else "json",
                "keep_alive": "1m",
                "options": {
                    "num_ctx": budget.num_ctx,
                    "num_predict": budget.num_predict,
                    "temperature": 0
                }
            },
            timeout=300
        )

        # Ollama 서버 오류 확인
        if not response.ok:
            detail = response.text.casefold()
            exceeded = ("context" in detail and any(fragment in detail for fragment in
                        ("exceed", "too long", "too many", "limit", "maximum")))
            raise OllamaGenerationError("llm_context_limit_exceeded" if exceeded else "llm_call_failed")

        result = response.json()
        actual_input = _count(result, "prompt_eval_count")
        actual_output = _count(result, "eval_count")
        metrics = {
            "actual_input_tokens": actual_input,
            "actual_output_tokens": actual_output,
            "llm_server_total_ms": _milliseconds(result, "total_duration"),
            "llm_prompt_eval_ms": _milliseconds(result, "prompt_eval_duration"),
            "llm_eval_ms": _milliseconds(result, "eval_duration"),
            "done_reason": result.get("done_reason") if result.get("done_reason") in {"stop", "length"} else None,
        }
        content = result.get("message", {}).get("content", "")
        raw_text = content if isinstance(content, str) else None
        if (actual_input is not None and actual_input > budget.input_token_budget
                or actual_input is not None and actual_output is not None
                and actual_input + actual_output > budget.num_ctx):
            raise OllamaGenerationError("llm_context_limit_exceeded", metrics, raw_text=raw_text)

        # 응답이 정상적으로 끝났는지 확인
        if result.get("done_reason") == "length":
            raise OllamaGenerationError("llm_response_truncated", metrics, raw_text=raw_text)
        if result.get("done_reason") != "stop":
            raise OllamaGenerationError("llm_response_incomplete", metrics, raw_text=raw_text)

        if not isinstance(content, str) or not content.strip():
            raise OllamaGenerationError("llm_empty_response", metrics, raw_text=raw_text)

        return OllamaGeneration(content, metrics)


if __name__ == "__main__":
    client = OllamaClient()

    answer = client.generate(
        """
        한국어로 답하세요.
        심부전 퇴원교육의 목적을 JSON으로 작성하세요.

        출력 형식:
        {
          "purpose": "한 문장으로 설명"
        }
        """
    )

    print("\n===== LLM 응답 =====")
    print(answer)
