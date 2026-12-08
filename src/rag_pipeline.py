# pyright: ignore [missing-import]
from src.retriever import build_retriever
# pyright: ignore [missing-import]
from src.generator import generate
from langsmith import traceable


class RagPipeline:
    def __init__(self):
        # Initializes the Chroma vector store retriever (defaults to k=3 as defined in src.retriever)
        self.retriever = build_retriever()

    @traceable(run_type="chain", name="RagPipeline")
    def invoke(self, query: str) -> dict:
        # 1. RETRIEVE: Fetch top k Documents using Google GenAI embeddings
        docs = self.retriever.invoke(query)

        # 2. UNPACK: Extract the page content strings for the generator
        context = [doc.page_content for doc in docs]

        # 3. GENERATE: grounded answer from the retrieved context
        answer = generate(query, context)

        # Return all three elements so the evaluation harness can score them
        return {
            "query": query,
            "context": context,
            "answer": answer,
        }


# quick manual smoke test: python -m src.rag_pipeline
if __name__ == "__main__":
    rag = RagPipeline()
    result = rag.invoke("what is drift and why does it matter after deployement?")
    
    print("QUERY:  ", result["query"])
    print("ANSWER: ", result["answer"])
    print("\nCONTEXT CHUNKS:")
    for i, chunk in enumerate(result["context"]):
        print(f"  [{i}] {chunk[:120]}...")