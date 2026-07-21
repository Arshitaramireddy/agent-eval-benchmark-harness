"""
rag_retrieval.py

Embedding-based semantic retrieval over the policy knowledge base
(policy_docs.py). This is what powers the agent's `search_policy` tool.

WHY EMBEDDINGS OVER KEYWORD MATCHING:
A user might ask "can I get my money back" when the relevant doc says
"refund" and "reimbursement" — lexical/keyword matching (e.g. simple
substring or TF-IDF search) fails on this paraphrase gap. Embeddings
encode meaning, not exact words, so semantically similar questions and
policy text end up close together in vector space even with zero word
overlap.

HOW IT WORKS:
  1. Embed every policy doc once (cached in memory for the process
     lifetime — small dataset, no need for a real vector DB).
  2. When a query comes in, embed the query the same way.
  3. Compute cosine similarity between the query vector and every doc
     vector.
  4. Return the top-k most similar docs, above a minimum similarity
     threshold (to correctly return "no relevant policy found" rather
     than forcing a bad match when the question isn't policy-related).

NOTE: this file requires a real OpenAI API key (loaded via .env) to
actually call the embeddings API. The similarity-scoring logic itself
(cosine_similarity, rank_by_similarity) is pure math and is tested
below with synthetic vectors, independent of any API call.
"""

import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

from policy_docs import get_all_docs

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
MIN_SIMILARITY_THRESHOLD = 0.3  # below this, treat as "no relevant policy found"
TOP_K = 2  # how many policy docs to return per query

_client = None
_doc_embeddings_cache = None  # list of (doc_dict, embedding_vector) tuples


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not found. Make sure you have a .env file "
                "with OPENAI_API_KEY=sk-... in this project's root folder."
            )
        _client = OpenAI(api_key=api_key)
    return _client


def embed_text(text: str) -> np.ndarray:
    """Embed a single string using the OpenAI embeddings API."""
    client = _get_client()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return np.array(response.data[0].embedding)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Standard cosine similarity: measures the angle between two vectors,
    ignoring their magnitude. Returns a value from -1 (opposite) to 1
    (identical direction). For embeddings, values are typically 0-1,
    with higher meaning "more semantically similar."
    """
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot_product / (norm_a * norm_b))


def _build_doc_embeddings_cache():
    """Embed every policy doc once and cache the results in memory."""
    global _doc_embeddings_cache
    docs = get_all_docs()
    cache = []
    for doc in docs:
        vector = embed_text(doc["text"])
        cache.append((doc, vector))
    _doc_embeddings_cache = cache


def search_policy(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Given a user query, return the top_k most semantically similar
    policy documents, each annotated with its similarity score.

    Returns an empty list if nothing clears MIN_SIMILARITY_THRESHOLD —
    this is the "honest scoping" signal: the agent should say "I don't
    have policy info on that" rather than force an irrelevant match.
    """
    global _doc_embeddings_cache
    if _doc_embeddings_cache is None:
        _build_doc_embeddings_cache()

    query_vector = embed_text(query)

    scored = rank_by_similarity(query_vector, _doc_embeddings_cache)
    results = [
        {"id": doc["id"], "title": doc["title"], "text": doc["text"], "similarity": score}
        for doc, score in scored[:top_k]
        if score >= MIN_SIMILARITY_THRESHOLD
    ]
    return results


def rank_by_similarity(
    query_vector: np.ndarray, doc_embeddings: list[tuple[dict, np.ndarray]]
) -> list[tuple[dict, float]]:
    """
    Given a query vector and a list of (doc, doc_vector) pairs, return
    them sorted by cosine similarity to the query, highest first.
    Pulled out as its own function so it can be tested independently
    of any real embedding API call (see the self-test below).
    """
    scored = [(doc, cosine_similarity(query_vector, vec)) for doc, vec in doc_embeddings]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


# ---------------------------------------------------------------------------
# Self-test — pure math, no API calls needed
# ---------------------------------------------------------------------------
def _run_self_test():
    """
    Tests cosine_similarity and rank_by_similarity with synthetic vectors,
    completely independent of the real OpenAI API. This proves the
    ranking/scoring LOGIC is correct; it does not (and cannot, without a
    real API key) prove the actual semantic quality of real embeddings.
    """
    # Identical vectors -> similarity should be 1.0
    v1 = np.array([1.0, 2.0, 3.0])
    assert abs(cosine_similarity(v1, v1) - 1.0) < 1e-9, "FAILED: identical vectors should score 1.0"

    # Orthogonal vectors -> similarity should be 0.0
    v2 = np.array([1.0, 0.0])
    v3 = np.array([0.0, 1.0])
    assert abs(cosine_similarity(v2, v3) - 0.0) < 1e-9, "FAILED: orthogonal vectors should score 0.0"

    # Opposite vectors -> similarity should be -1.0
    v4 = np.array([1.0, 1.0])
    v5 = np.array([-1.0, -1.0])
    assert abs(cosine_similarity(v4, v5) - (-1.0)) < 1e-9, "FAILED: opposite vectors should score -1.0"

    # Ranking: build 3 fake "docs" with known vectors, confirm the closest
    # to the query comes back first.
    fake_docs = [
        ({"id": "refund_doc"}, np.array([1.0, 0.0, 0.0])),
        ({"id": "baggage_doc"}, np.array([0.0, 1.0, 0.0])),
        ({"id": "unrelated_doc"}, np.array([0.0, 0.0, 1.0])),
    ]
    query = np.array([0.9, 0.1, 0.0])  # should be closest to "refund_doc"
    ranked = rank_by_similarity(query, fake_docs)
    assert ranked[0][0]["id"] == "refund_doc", (
        f"FAILED: expected 'refund_doc' to rank first, got '{ranked[0][0]['id']}'"
    )
    assert ranked[0][1] > ranked[1][1] > ranked[2][1], "FAILED: ranking order is not descending"

    print("Self-test PASSED (cosine similarity + ranking logic verified with synthetic vectors).")
    print(f"Top match for test query: {ranked[0][0]['id']} (score {ranked[0][1]:.3f})")
    print("NOTE: this test does NOT call the real OpenAI API — run search_policy() "
          "manually with a real .env key to test actual semantic retrieval quality.")


if __name__ == "__main__":
    _run_self_test()