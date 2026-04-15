# 🔍 RAG Dataflow Analysis

## 1. Step-by-Step Breakdown

1. **Input Request**  
   A raw text query (string) is captured from the user inside `assistant.py`.

2. **Preprocessing & Embedding**  
   Inside `rag/query.py`'s `retrieve()` method, the query is passed into `SentenceTransformer` which tokenizes and encodes the text into high-dimensional vector embeddings. The resulting vectors are immediately L2-normalized using `faiss.normalize_L2()`.

3. **Vector Similarity Search**  
   The FAISS index is queried using `index.search()`. The system uses `IndexFlatIP` (Inner Product). Because both the indexed chunks and query vectors are L2-normalized, the inner product equates exactly to Cosine Similarity.

4. **Selection / Ranking**  
   FAISS natively returns the top-K indices and scores sorted in descending order of similarity. The system extracts the raw payload text from an in-memory `chunks` list matching those IDs.

5. **Implicit MCP Step**  
   Concurrently, an LLM call assesses if the user requested to read or search filenames. If triggered, `assistant.py` retrieves filesystem metadata from the MCP server (`server.py`).

6. **Final Formatter**  
   `build_prompt()` processes the mapped chunks and constructs an enriched context block using XML-like wrappers (e.g. `<context>`, `<query>`). Any data retrieved from MCP tools is prepended.

7. **Output**  
   The compiled prompt is sent to the local Ollama LLM instance to generate the final response.

---

## 2. Flow Diagram

```text
User Request (String Query) 
   │
   ├─► MCP Tool Check (Optional Hidden Step)
   │   └─► `assistant.py` queries LLM if `mcp/server.py` tools are needed.
   │
   ├─► Embedding (`rag/query.py`)
   │   └─► SentenceTransformer (.encode) -> Dense Vector
   │   └─► Vector L2 Normalization (`faiss.normalize_L2`)
   │
   ├─► Vector Search
   │   └─► FAISS `IndexFlatIP` (.search)
   │   └─► Returns Top-K [Scores, Chunk IDs]
   │
   ├─► Ranking & Extraction
   │   └─► Map Chunk IDs to raw payload text from dictionary.
   │
   ├─► Response Formatting
   │   └─► `build_prompt` (Injects matched chunk text + XML tags)
   │
   └─► Generation
       └─► Ollama LLM Request -> Final Answer String
```
