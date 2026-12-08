import os
import json
from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval import evaluate
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from deepeval.evaluate.configs import AsyncConfig


# pyrefly: ignore [missing-import]
from src.retriever import build_retriever

load_dotenv()

# 1. Create a custom DeepEval wrapper for the Groq API
class GroqJudgeModel(DeepEvalBaseLLM):
    def __init__(self, model_name="openai/gpt-oss-120b"):
        # Initialize the LangChain ChatGroq model
        self.model = ChatGroq(model=model_name)
        self.model_name = model_name

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        chat_model = self.load_model()
        return chat_model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        chat_model = self.load_model()
        res = await chat_model.ainvoke(prompt)
        return res.content

    def get_model_name(self):
        return self.model_name

# Initialize the Groq judge
JUDGE_MODEL = GroqJudgeModel(model_name="openai/gpt-oss-120b")
THRESHOLD = 0.7
GOLDEN_PATH = "golden/llm_golden.json"

with open(GOLDEN_PATH) as f:
    goldens = json.load(f)

# Note: Your retriever still needs to function. If it uses Gemini embeddings, 
# ensure GOOGLE_API_KEY is still in your .env file.
retriever = build_retriever()
test_cases = []

# 2. Build ALL test cases
for g in goldens:
    retrieved = retriever.invoke(g["query"])
    retriever_context = [doc.page_content for doc in retrieved]

    test_cases.append(
        LLMTestCase(
            input=g["query"],
            retrieval_context=retriever_context,
            expected_output=g["ideal_answer"],
            actual_output="(generator not evaluated in this run)"
        )
    )

# 3. Define metrics using the Groq judge
metrics = [
    ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True)
]

# 4. Run the evaluation
evaluate(
    test_cases=test_cases,
    metrics=metrics,
    # Groq is very fast, but to respect the 30 requests/minute limit on the free tier,
    # we enforce sequential execution by turning off async execution.
    # max_concurrent=1,         
    # run_async=False,     
    async_config=AsyncConfig(run_async=False),     
    hyperparameters={
        "retriever": "base_5k",
        "embedding_model": "gemini-embedding-2",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": 5,
        "judge_model": JUDGE_MODEL.get_model_name(),  # Extracts string name for hyperparameter tracking
        "golden_set": GOLDEN_PATH
    }
)