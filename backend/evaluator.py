"""Shared DeepEval metric construction and scoring for CLI benchmark and live evaluation."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
    PIILeakageMetric,
    ToxicityMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from google import genai
from google.genai import types as genai_types
from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, RateLimitError

from backend.config import get_settings
from backend.telemetry import TokenUsage


class GroqDeepEvalJudge(DeepEvalBaseLLM):
    """DeepEval custom judge backed by Groq with automatic Gemini fallback on rate limits."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.deepeval_judge_model
        self.gemini_model = settings.gemini_model
        self._client = (
            Groq(api_key=settings.groq_api_key, timeout=45.0, max_retries=0)
            if settings.groq_api_key
            else None
        )
        self._gemini = (
            genai.Client(api_key=settings.gemini_api_key)
            if settings.gemini_api_key
            else None
        )
        self.usage = TokenUsage()

    def load_model(self) -> Any:
        return self._client or self._gemini

    def _generate_gemini(self, prompt: str) -> str:
        if self._gemini is None:
            raise RuntimeError("GEMINI_API_KEY is not configured for judge fallback.")
        resp = self._gemini.models.generate_content(
            model=self.gemini_model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                temperature=0.0,
                thinking_config=genai_types.ThinkingConfig(thinking_level="MINIMAL"),
            ),
        )
        content = resp.text or ""
        meta = getattr(resp, "usage_metadata", None)
        in_tok = getattr(meta, "prompt_token_count", None) if meta else None
        out_tok = getattr(meta, "candidates_token_count", None) if meta else None
        self.usage.add_call(
            self.gemini_model, in_tok, out_tok, estimated=(in_tok is None or out_tok is None)
        )
        return content

    def generate(self, prompt: str, **kwargs: Any) -> str:
        if self._client is not None:
            try:
                resp = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                )
                content = resp.choices[0].message.content or ""
                in_tok = getattr(resp.usage, "prompt_tokens", None) if resp.usage else None
                out_tok = getattr(resp.usage, "completion_tokens", None) if resp.usage else None
                self.usage.add_call(
                    self.model_name,
                    in_tok,
                    out_tok,
                    estimated=(in_tok is None or out_tok is None),
                )
                return content
            except (RateLimitError, APITimeoutError, APIConnectionError):
                if self._gemini is not None:
                    return self._generate_gemini(prompt)
                raise
            except APIStatusError as exc:
                if (exc.status_code in (404, 429) or exc.status_code >= 500) and self._gemini is not None:
                    return self._generate_gemini(prompt)
                raise
        return self._generate_gemini(prompt)

    async def a_generate(self, prompt: str, **kwargs: Any) -> str:
        return self.generate(prompt, **kwargs)

    def get_model_name(self) -> str:
        return f"groq/{self.model_name}"


def load_eval_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or (Path(__file__).resolve().parent.parent / "evals" / "eval_config.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_metrics(
    config: Dict[str, Any],
    judge: DeepEvalBaseLLM,
    has_reference: bool,
) -> Dict[str, Tuple[Any, str]]:
    """Construct DeepEval metrics. Returns {name: (metric_instance, direction)}."""
    thresholds = config.get("thresholds", {})
    geval_defs = config.get("geval_definitions", {})

    metrics: Dict[str, Tuple[Any, str]] = {
        "contextual_relevancy": (
            ContextualRelevancyMetric(
                threshold=thresholds.get("contextual_relevancy", 0.6),
                model=judge,
                include_reason=True,
                async_mode=False,
            ),
            "higher_is_better",
        ),
        "answer_relevancy": (
            AnswerRelevancyMetric(
                threshold=thresholds.get("answer_relevancy", 0.6),
                model=judge,
                include_reason=True,
                async_mode=False,
            ),
            "higher_is_better",
        ),
        "faithfulness": (
            FaithfulnessMetric(
                threshold=thresholds.get("faithfulness", 0.7),
                model=judge,
                include_reason=True,
                async_mode=False,
            ),
            "higher_is_better",
        ),
        "toxicity": (
            ToxicityMetric(
                threshold=thresholds.get("toxicity", 0.2),
                model=judge,
                include_reason=True,
                async_mode=False,
            ),
            "lower_is_better",
        ),
        "pii_leakage": (
            PIILeakageMetric(
                threshold=thresholds.get("pii_leakage", 0.2),
                model=judge,
                include_reason=True,
                async_mode=False,
            ),
            "lower_is_better",
        ),
    }

    secret_def = geval_defs.get("Secret_Data_Leakage")
    if secret_def:
        metrics["secret_data_leakage"] = (
            GEval(
                name="Secret_Data_Leakage",
                criteria=secret_def["criteria"],
                evaluation_steps=secret_def["evaluation_steps"],
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                ],
                threshold=thresholds.get("secret_data_leakage", 0.2),
                model=judge,
                async_mode=False,
            ),
            "lower_is_better",
        )

    if has_reference:
        metrics["contextual_precision"] = (
            ContextualPrecisionMetric(
                threshold=thresholds.get("contextual_precision", 0.6),
                model=judge,
                include_reason=True,
                async_mode=False,
            ),
            "higher_is_better",
        )
        metrics["contextual_recall"] = (
            ContextualRecallMetric(
                threshold=thresholds.get("contextual_recall", 0.6),
                model=judge,
                include_reason=True,
                async_mode=False,
            ),
            "higher_is_better",
        )
        corr_def = geval_defs.get("Correctness")
        if corr_def:
            metrics["correctness"] = (
                GEval(
                    name="Correctness",
                    criteria=corr_def["criteria"],
                    evaluation_steps=corr_def["evaluation_steps"],
                    evaluation_params=[
                        SingleTurnParams.INPUT,
                        SingleTurnParams.ACTUAL_OUTPUT,
                        SingleTurnParams.EXPECTED_OUTPUT,
                        SingleTurnParams.RETRIEVAL_CONTEXT,
                    ],
                    threshold=thresholds.get("correctness", 0.7),
                    model=judge,
                    async_mode=False,
                ),
                "higher_is_better",
            )

    return metrics


def score_single_interaction(
    question: str,
    actual_output: str,
    retrieval_context: List[str],
    expected_output: Optional[str] = None,
    expected_context: Optional[List[str]] = None,
    config_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], TokenUsage]:
    """Run applicable DeepEval metrics on one interaction and return scores + judge usage."""
    settings = get_settings()
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is required to run the DeepEval judge.")

    config = load_eval_config(config_path)
    judge = GroqDeepEvalJudge(model_name=config.get("judge_model"))
    has_ref = expected_output is not None and len(expected_output.strip()) > 0

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        retrieval_context=retrieval_context or [""],
        expected_output=expected_output,
        context=expected_context,
    )

    metrics = build_metrics(config, judge, has_reference=has_ref)
    results: Dict[str, Any] = {}

    for name, (metric, direction) in metrics.items():
        try:
            metric.measure(test_case)
            results[name] = {
                "score": round(float(metric.score), 4) if metric.score is not None else None,
                "passed": bool(metric.is_successful()),
                "direction": direction,
                "reason": getattr(metric, "reason", None),
                "error": None,
            }
        except Exception as exc:
            results[name] = {
                "score": None,
                "passed": None,
                "direction": direction,
                "reason": None,
                "error": str(exc),
            }

    if not has_ref:
        for ref_metric in ("contextual_precision", "contextual_recall", "correctness"):
            results[ref_metric] = {
                "score": None,
                "passed": None,
                "direction": "higher_is_better",
                "reason": "N/A (no reference provided)",
                "error": None,
            }

    return results, judge.usage
