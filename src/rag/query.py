import faiss
import pickle
import requests
import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    FAISS_INDEX_PATH,
    CHUNKS_PATH,
    EMBEDDING_MODEL,
    OLLAMA_URL,
    OLLAMA_MODEL,
    TOP_K
)

model = SentenceTransformer(EMBEDDING_MODEL)

# Global variables for index and chunks
index = None
chunks = []


def _ensure_index_exists():
    """Ensure FAISS index exists, build it if it doesn't."""
    global index, chunks
    
    # Resolve paths relative to src directory
    src_dir = Path(__file__).parent.parent
    index_path = src_dir / FAISS_INDEX_PATH
    chunks_path = src_dir / CHUNKS_PATH
    
    # Check if index exists
    if index_path.exists() and chunks_path.exists():
        try:
            index = faiss.read_index(str(index_path))
            with open(chunks_path, "rb") as f:
                chunks = pickle.load(f)
            return True
        except Exception as e:
            print(f"⚠️  Warning: Error loading existing index: {e}")
            print("Rebuilding index...")
    
    # Index doesn't exist or failed to load, build it
    print("📦 Index not found. Building index from documents...")
    try:
        from rag.build_index import build_index
        build_index()
        
        # Load the newly created index
        if index_path.exists() and chunks_path.exists():
            index = faiss.read_index(str(index_path))
            with open(chunks_path, "rb") as f:
                chunks = pickle.load(f)
            print("✅ Index built and loaded successfully")
            return True
        else:
            print("❌ Failed to build index. No documents found or error occurred.")
            from config import DOCUMENTS_DIR
            docs_path = src_dir / DOCUMENTS_DIR
            print(f"   Check that documents exist in: {docs_path}")
            return False
    except Exception as e:
        print(f"❌ Error building index: {e}")
        import traceback
        traceback.print_exc()
        return False


# Initialize index on module load
_ensure_index_exists()


def retrieve(query: str):
    """Retrieve relevant chunks for a query."""
    # Ensure index exists before retrieving
    if index is None or len(chunks) == 0:
        if not _ensure_index_exists():
            return []
    
    if index is None or len(chunks) == 0:
        return []
    
    q_emb = model.encode([query])
    faiss.normalize_L2(q_emb)

    scores, ids = index.search(q_emb, TOP_K)
    
    retrieved_chunks = []
    print("\n[SEARCH DEBUG] --- Retrieval Results ---")
    
    for idx, (score, chunk_id) in enumerate(zip(scores[0], ids[0])):
        if chunk_id == -1: # FAISS returns -1 if not enough chunks are found
            continue
            
        chunk = chunks[chunk_id]
        preview = chunk['text'][:50].replace('\n', ' ')
        
        print(f"[SEARCH DEBUG] Rank: {idx+1}")
        print(f"Chunk ID: {chunk_id}")
        print(f"Score: {score:.4f}")
        print(f"Preview: {preview}...")
        
        retrieved_chunks.append(chunk)

    print("[SEARCH DEBUG] ---------------------------\n")
    return retrieved_chunks


def _bm25_search(query: str, top_k: int):
    """BM25 keyword search over all chunks. Returns list of (list_idx, score, rank)."""
    tokenized_corpus = [c['text'].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    ranked_ids = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [(chunk_id, float(scores[chunk_id]), rank + 1)
            for rank, chunk_id in enumerate(ranked_ids[:top_k])]


def retrieve_hybrid(query: str, top_k: int = TOP_K) -> list:
    """Hybrid BM25 + vector retrieval fused with Reciprocal Rank Fusion (RRF)."""
    if index is None or len(chunks) == 0:
        if not _ensure_index_exists():
            return []

    if index is None or len(chunks) == 0:
        return []

    candidate_k = max(top_k * 4, 20)
    RRF_K = 60

    # BM25 retrieval
    bm25_results = _bm25_search(query, candidate_k)
    bm25_rank = {chunk_id: rank for chunk_id, _, rank in bm25_results}
    bm25_score = {chunk_id: score for chunk_id, score, _ in bm25_results}

    # Vector retrieval
    q_emb = model.encode([query])
    faiss.normalize_L2(q_emb)
    vec_scores, vec_ids = index.search(q_emb, candidate_k)

    vec_rank = {}
    vec_score_map = {}
    for rank, (score, chunk_id) in enumerate(zip(vec_scores[0], vec_ids[0])):
        if chunk_id != -1:
            vec_rank[int(chunk_id)] = rank + 1
            vec_score_map[int(chunk_id)] = float(score)

    # RRF fusion
    all_ids = set(bm25_rank.keys()) | set(vec_rank.keys())
    rrf_scores = {}
    for chunk_id in all_ids:
        score = 0.0
        if chunk_id in bm25_rank:
            score += 1.0 / (RRF_K + bm25_rank[chunk_id])
        if chunk_id in vec_rank:
            score += 1.0 / (RRF_K + vec_rank[chunk_id])
        rrf_scores[chunk_id] = score

    ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    print("\n[HYBRID SEARCH DEBUG] --- BM25 + Vector + RRF ---")
    result_chunks = []
    for final_rank, (chunk_id, rrf_score) in enumerate(ranked[:top_k]):
        chunk = chunks[chunk_id]
        preview = chunk['text'][:50].replace('\n', ' ')

        print(f"[HYBRID SEARCH DEBUG] Rank: {final_rank + 1}")
        print(f"  Chunk ID: {chunk_id}")
        print(f"  BM25 score: {bm25_score[chunk_id]:.4f}" if chunk_id in bm25_score else "  BM25 score: N/A")
        print(f"  Vector score: {vec_score_map[chunk_id]:.4f}" if chunk_id in vec_score_map else "  Vector score: N/A")
        print(f"  RRF score: {rrf_score:.6f}")
        print(f"  Preview: {preview}...")

        result_chunks.append(chunk)

    print("[HYBRID SEARCH DEBUG] ---------------------------\n")
    return result_chunks


def build_prompt(query, contexts):
    """Build prompt with retrieved context."""
    if not contexts:
        return f"""
<role>You are a helpful assistant that answers questions about company information.</role>
<instructions>Answer the question based on your general knowledge. If you don't know, say so.</instructions>

<query>
{query}
</query>

<assistant>
"""

    context_text = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}"
        for c in contexts
    )

    return f"""
<role>You are a helpful assistant that answers questions about company information.</role>
<instructions>Answer the question ONLY based on the context provided below. If the answer is not in the context, say "I don't have that information in the knowledge base."</instructions>

<context>
{context_text}
</context>

<query>
{query}
</query>

<assistant>
"""


def ask_llm(prompt):
    """Query Ollama LLM."""
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"]


def ask(query: str):
    """Answer a question using RAG."""
    contexts = retrieve(query)
    prompt = build_prompt(query, contexts)
    return ask_llm(prompt), contexts


if __name__ == "__main__":
    while True:
        q = input("\n❓ Question: ")
        if q.lower() in {"exit", "quit"}:
            break
        print("\n🤖 Answer:\n")
        answer, sources = ask(q)
        print(answer)
        if sources:
            print("\n📚 Sources:")
            for src in sources:
                print(f"  - {src['source']}")
