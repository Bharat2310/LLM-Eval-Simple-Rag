# eval_rag_pipeline.py
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
)
import asyncio
from deepeval.evaluate import AsyncConfig

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from src.rag_pipeline import RagPipeline
from eval.harness import load_goldens, summarize_by_metric, print_summary
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
load_dotenv()
GOLDEN_PATH = "golden/faithfullness.json"
CACHE_PATH = "golden/generated_answers_cache.json"
THRESHOLD = 0.7

# Pause between generator calls / judge calls to stay under the TPM cap.
# Raise these if you still see 429s; lower them once you're on a paid tier.
SECONDS_BETWEEN_GENERATIONS = 3
MIN_SECONDS_BETWEEN_JUDGE_CALLS = 1.5

# Set to False to cut judge token usage roughly in half
INCLUDE_REASON = True


class GroqJudgeModel(DeepEvalBaseLLM):
    def __init__(self, model_name: str = "openai/gpt-oss-120b"):
        self.model_name = model_name
        self.model = ChatGroq(
            model=model_name,
            temperature=0,       # deterministic judging
            max_retries=8,       # SDK-level backoff on 429
            timeout=120,         # seconds; raised to avoid DeepEval's wait_for race
            request_timeout=120,
        )
        self._last_call = 0.0
        self._executor = ThreadPoolExecutor(max_workers=1)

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
        # Run the blocking sync call in a thread so we never race against
        # DeepEval's own asyncio.wait_for deadline on the async path.
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self._executor, self.generate, prompt)

    def get_model_name(self) -> str:
        return self.model_name


JUDGE_MODEL = GroqJudgeModel(model_name="openai/gpt-oss-120b")

def run(rag):
    # 1. LOAD queries (we only need the queries --- context comes from the pipeline now)
    goldens = load_goldens(GOLDEN_PATH)

    # 2. RUN THE INJECTED PIPELINE per query, build a test case from LIVE output
    test_cases = []
    for g in goldens:
        result = rag.invoke(g["query"])          # retrieve -> rerank -> generate

        test_cases.append(
            LLMTestCase(
                input=g["query"],
                actual_output=result["answer"],       # what the generator produced
                retrieval_context=result["context"],  # what the RETRIEVER returned
            )
        )

    # 3. THE THREE TRIAD METRICS
    metrics = [
        ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    # 4. EVALUATE
    # max_concurrent=1 avoids burst parallelism that causes Groq timeouts.
    result = evaluate(test_cases=test_cases, metrics=metrics, async_config=AsyncConfig(max_concurrent=1))
    return summarize_by_metric(result)


def run_local():
    """Standalone convenience: build the pipeline, then run."""
    return run(RagPipeline())


if __name__ == "__main__":
    print_summary("rag_pipeline", run_local())