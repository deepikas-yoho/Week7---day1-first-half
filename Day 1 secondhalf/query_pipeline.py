"""Week 7 Day 1 (second half) - Task 1: RAG query pipeline.

answer(question, k=4): embed -> retrieve top-k -> build prompt -> call LLM.
Falls back to "I don't have information on that." (no LLM call) when no chunk
is found or the best score is below SCORE_THRESHOLD.

IMPORTANT: QDRANT_PATH, COLLECTION, EMBED_MODEL and the payload key holding the
chunk text must match what your first-half index_documents() pipeline used.
"""
import os

from openai import OpenAI
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# ---------- config (match your indexing pipeline) ----------
QDRANT_PATH = "./qdrant_data"          # or use QdrantClient(url="http://localhost:6333")
COLLECTION = "documents"
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gpt-4o-mini"
SCORE_THRESHOLD = 0.35                  # tune using your own scores
TEXT_KEY = "text"                       # payload field that stores the chunk text
FALLBACK = "I don't have information on that."

SYSTEM_PROMPT = "You are a helpful assistant that answers strictly from the provided context."
PROMPT_TEMPLATE = (
    "Answer ONLY using the context below.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)

_embedder = SentenceTransformer(EMBED_MODEL)
_qdrant = QdrantClient(path=QDRANT_PATH)
_llm = OpenAI()  # reads OPENAI_API_KEY from the environment


def embed(text: str) -> list[float]:
    return _embedder.encode(text, normalize_embeddings=True).tolist()


def retrieve(question: str, k: int = 4) -> list[dict]:
    """Return top-k chunks, best first, each with text/source/page/score."""
    hits = _qdrant.query_points(
        collection_name=COLLECTION,
        query=embed(question),
        limit=k,
        with_payload=True,
    ).points
    return [
        {
            "text": h.payload.get(TEXT_KEY, ""),
            "source": h.payload.get("source"),
            "page": h.payload.get("page"),
            "score": float(h.score),
        }
        for h in hits
    ]


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(c["text"] for c in chunks)
    return PROMPT_TEMPLATE.format(context=context, question=question)


def ask_llm(prompt: str, max_tokens: int = 300) -> str:
    resp = _llm.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def answer(question: str, k: int = 4, threshold: float = SCORE_THRESHOLD) -> dict:
    chunks = retrieve(question, k)
    if not chunks or chunks[0]["score"] < threshold:
        return {"answer": FALLBACK, "chunks": chunks, "llm_called": False}
    return {
        "answer": ask_llm(build_prompt(question, chunks)),
        "chunks": chunks,
        "llm_called": True,
    }


def print_result(question: str, result: dict) -> None:
    print(f"\nQ: {question} -> {result['answer']}")
    print(f"   (LLM called: {result['llm_called']})")
    for i, c in enumerate(result["chunks"], 1):
        preview = c["text"][:90].replace("\n", " ")
        print(f"   [{i}] score={c['score']:.3f} {c['source']} p{c['page']}: {preview}...")


# ---------- edit these to match YOUR 5 documents ----------
ANSWERABLE = [
    "How many casual leaves per year?",
    "Question 2 about your docs",
    "Question 3 about your docs",
    "Question 4 about your docs",
    "Question 5 about your docs",
    "Question 6 about your docs",
]
UNANSWERABLE = [
    "Who won the world cup?",
    "What is the capital of Australia?",
    "How do I bake sourdough bread?",
    "What is the price of Bitcoin today?",
]

if __name__ == "__main__":
    print("=== ANSWERABLE ===")
    for q in ANSWERABLE:
        print_result(q, answer(q))
    print("\n=== UNANSWERABLE ===")
    for q in UNANSWERABLE:
        print_result(q, answer(q))
