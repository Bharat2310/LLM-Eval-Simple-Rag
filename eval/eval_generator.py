"""
Faithfulness / answer-relevancy evaluation for src/generator.py using DeepEval,
with a Groq-hosted judge model.

Rate-limit strategy (Groq free tier is ~8,000 tokens/minute per model):
  1. Judge and generator both use ChatGroq(max_retries=...) for 429 backoff.
  2. Judge calls are throttled (MIN_SECONDS_BETWEEN_JUDGE_CALLS).
  3. Metrics and evaluate() run sequentially (no async fan-out).
  4. Generated answers are cached to disk, so re-running the eval doesn't
     re-spend generator tokens.
  5. ignore_errors=True so one failed test case doesn't crash the whole run.
"""

import json
import os
import time

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase


# pyrefly: ignore [missing-import]
from src.generator import generate

load_dotenv()

# ----------------------------- config ---------------------------------------
GOLDEN_PATH = "golden/faithfullness.json"
CACHE_PATH = "golden/generated_answers_cache.json"
THRESHOLD = 0.7

# Pause between generator calls / judge calls to stay under the TPM cap.
# Raise these if you still see 429s; lower them once you're on a paid tier.
SECONDS_BETWEEN_GENERATIONS = 3
MIN_SECONDS_BETWEEN_JUDGE_CALLS = 1.5

# Set to False to cut judge token usage roughly in half
INCLUDE_REASON = True   


# ----------------------------- judge model ----------------------------------
class GroqJudgeModel(DeepEvalBaseLLM):
    def __init__(self, model_name: str = "openai/gpt-oss-120b"):
        self.model_name = model_name
        self.model = ChatGroq(
            model=model_name,
            temperature=0,       # deterministic judging
            max_retries=8,       # SDK-level backoff on 429
            timeout=90,
        )
        self._last_call = 0.0

    def load_model(self):
        return self.model

    def _throttle(self):
        """Ensure a minimum gap between judge calls."""
        wait = MIN_SECONDS_BETWEEN_JUDGE_CALLS - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def generate(self, prompt: str) -> str:
        self._throttle()
        return self.load_model().invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        # Kept for DeepEval's interface; we run sequentially so this is rarely used.
        self._throttle()
        res = await self.load_model().ainvoke(prompt)
        return res.content

    def get_model_name(self) -> str:
        return self.model_name


JUDGE_MODEL = GroqJudgeModel(model_name="openai/gpt-oss-120b")


# ----------------------------- load goldens ---------------------------------
with open(GOLDEN_PATH, encoding="utf-8") as f:
    goldens = json.load(f)

# cache of {query: answer}, so reruns don't regenerate (and re-spend tokens)
cache: dict[str, str] = {}
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, encoding="utf-8") as f:
        cache = json.load(f)


# ----------------------------- build test cases -----------------------------
test_cases = []
for i, g in enumerate(goldens, start=1):
    query = g["query"]
    context = g["ideal_context"]          # must be a list[str]

    if query in cache:
        answer = cache[query]
        print(f"[{i}/{len(goldens)}] cached answer")
    else:
        print(f"[{i}/{len(goldens)}] generating answer...")
        answer = generate(query, context)
        cache[query] = answer
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        time.sleep(SECONDS_BETWEEN_GENERATIONS)   # spread requests over the minute

    test_cases.append(
        LLMTestCase(
            input=query,
            actual_output=answer,
            retrieval_context=context,
        )
    )


# ----------------------------- metrics --------------------------------------
# async_mode=False -> each metric makes its judge calls one at a time
metrics = [
    AnswerRelevancyMetric(
        model=JUDGE_MODEL,
        threshold=THRESHOLD,
        include_reason=INCLUDE_REASON,
        async_mode=False,
    ),
    FaithfulnessMetric(
        model=JUDGE_MODEL,
        threshold=THRESHOLD,
        include_reason=INCLUDE_REASON,
        async_mode=False,
    ),
]


# ----------------------------- run evaluation -------------------------------
# DeepEval changed its evaluate() signature across versions; support both.
try:
    from deepeval.evaluate.configs import AsyncConfig, ErrorConfig

    eval_kwargs = dict(
        async_config=AsyncConfig(run_async=False),     # sequential test cases
        error_config=ErrorConfig(ignore_errors=True),  # don't crash on one failure
    )
except ImportError:  # older DeepEval
    eval_kwargs = dict(run_async=False, ignore_errors=True)

evaluate(test_cases=test_cases, metrics=metrics, **eval_kwargs)