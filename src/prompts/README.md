## Step 1 
Составь мне промпт для антигравити: Impact Analysis: Студент должен заставить ИИ проанализировать текущий метод search в server.py и составить схему: как данные попадают из запроса в выдачу.

Логирование: Обязательное условие — добавить вывод в консоль (или лог) текущего score (уверенности) для каждого найденного чанка.

```
You are a senior AI systems engineer performing a deep code and dataflow analysis.

## Task 1 — Impact Analysis (Data Flow)
Analyze the current implementation of the `search` method in `server.py`.

Your goal is to reconstruct the full pipeline of how data flows:
- from the incoming user request
- through preprocessing (if any)
- through embedding / retrieval / ranking steps
- to the final response returned to the user

### Output requirements:
1. Provide a step-by-step breakdown of the pipeline
2. Explicitly list:
   - input format (request schema)
   - transformations applied to the query
   - how embeddings are generated (if applicable)
   - how similarity search is performed
   - how chunks/documents are selected
   - how final answer is constructed
3. Produce a clear flow diagram in text form, for example:

   Request → Preprocessing → Embedding → Vector Search → Ranking → Response Formatting → Output

4. If there are implicit or hidden steps (e.g. defaults, middleware, wrappers), identify and explain them.

---

## Task 2 — Logging Scores for Retrieved Chunks

Modify the `search` method to log the relevance score (confidence score) for EACH retrieved chunk.

### Requirements:
- Log output must include:
  - chunk identifier (id or index)
  - score (similarity / relevance)
  - optionally preview of the chunk (first ~50 chars)
- Logging must happen BEFORE final filtering or truncation (so we see raw retrieval quality)
- Use clear structured logging format, e.g.:

  [SEARCH DEBUG]
  Chunk ID: <id>
  Score: <score>
  Preview: <text snippet>

### Output requirements:
1. Show the modified `search` method (full updated code)
2. Clearly highlight where logging was added
3. If multiple retrieval stages exist (e.g. reranker), log scores at EACH stage

---

## Task 3 — Diagnostics Insight

Briefly explain:
- What the score represents in this implementation
- Typical score range and how to interpret it
- How this logging can help debug retrieval quality

---

## Constraints:
- Do NOT rewrite the whole architecture
- Keep changes minimal and production-safe
- Preserve existing interfaces
- Use idiomatic Python logging (or print if logging not configured)

---

Be precise, explicit, and avoid generic explanations.
```

## Step 2

составить файл search-spec.md, который описывает три новых уровня обработки для RAG. все будет в последствии реализовывать в антигравити с помощью агента: 1. Hybrid Search (BM25 + Vector) Задача: Реализовать поиск по ключевым словам (BM25) параллельно с векторным. Спецификация: Описать алгоритм RRF (Reciprocal Rank Fusion) или Weighted Sum для объединения результатов. Зачем: Чтобы поиск по запросу 403 Forbidden находил именно этот код, а не просто «что-то про ошибки». 2. Reranking (Cross-Encoder) Задача: Внедрить второй этап фильтрации. Спецификация: 1. Получить Top-20 результатов из гибридного поиска. 2. Прогнать их через легковесный реранкер (например, BAAI/bge-reranker-base через локальную библиотеку или ту же Ollama/ONNX). 3. Отдать в LLM только Top-5 самых релевантных. Зачем: Убрать «шум» и оставить только те куски, которые реально отвечают на вопрос. 3. Query Expansion (LLM Rewrite) Задача: Добавить этап «умного» перефразирования. Спецификация: Если запрос слишком короткий или содержит аббревиатуры (например, sqli), агент должен сначала расширить его до SQL Injection vulnerability examples, а затем уже искать.

```
# Search Specification — Advanced RAG Pipeline

## Overview

This document defines three advanced processing layers for improving Retrieval-Augmented Generation (RAG):

1. Hybrid Search (BM25 + Vector)
2. Reranking (Cross-Encoder)
3. Query Expansion (LLM Rewrite)

The goal is to improve retrieval precision, reduce noise, and handle ambiguous or underspecified queries.

---

## 1. Hybrid Search (BM25 + Vector)

### Objective

Combine lexical search (BM25) with semantic vector search to improve recall and precision.

### Motivation

Vector search alone may miss exact keyword matches (e.g., "403 Forbidden"), while BM25 ensures precise term matching.

---

### Architecture

```
User Query
   ↓
Parallel Execution:
   → BM25 Search (keyword-based)
   → Vector Search (embedding-based)
   ↓
Fusion Layer (RRF or Weighted Sum)
   ↓
Top-K Results
```

---

### Retrieval Steps

1. Receive raw query
2. Execute:

   * BM25 search over indexed text
   * Vector similarity search over embeddings
3. Collect two ranked lists:

   * BM25 results: (doc_id, score_bm25, rank_bm25)
   * Vector results: (doc_id, score_vec, rank_vec)

---

### Fusion Algorithms

#### Option A — Reciprocal Rank Fusion (RRF)

Formula:

```
RRF_score(d) = Σ (1 / (k + rank_i(d)))
```

Where:

* `rank_i(d)` = rank of document `d` in list `i`
* `k` = constant (typically 60)

**Properties:**

* Robust to score scale differences
* Emphasizes top-ranked results

---

#### Option B — Weighted Sum

```
Final_score(d) = α * normalized(score_bm25) + (1 - α) * normalized(score_vec)
```

Where:

* `α` ∈ [0,1], typically 0.4–0.6
* Scores must be normalized (e.g., min-max)

---

### Output

* Unified ranked list of documents/chunks
* Top-N (e.g., Top-20) passed to reranking stage

---

## 2. Reranking (Cross-Encoder)

### Objective

Improve precision by re-evaluating retrieved candidates using a cross-encoder model.

---

### Motivation

Initial retrieval (BM25 + vector) optimizes recall but introduces noise. Cross-encoder provides deeper semantic matching.

---

### Pipeline

```
Top-20 Retrieved Chunks
   ↓
Cross-Encoder Scoring (query, chunk)
   ↓
Re-ranked Results
   ↓
Top-5 चयन
   ↓
LLM Input
```

---

### Algorithm

1. Take Top-20 results from Hybrid Search
2. For each (query, chunk) pair:

   * Compute relevance score using cross-encoder
3. Sort by score (descending)
4. Select Top-5 chunks

---

### Model Options

* `BAAI/bge-reranker-base`
* ONNX-optimized local model
* Ollama-hosted reranker

---

### Output Format

Each chunk should contain:

* `chunk_id`
* `text`
* `score_rerank`

---

### Notes

* This stage is latency-sensitive → keep model lightweight
* Batch inference recommended

---

## 3. Query Expansion (LLM Rewrite)

### Objective

Improve retrieval quality by expanding or clarifying ambiguous queries.

---

### Motivation

Short or ambiguous queries (e.g., "sqli", "auth error") reduce retrieval effectiveness.

---

### Decision Rule

Apply expansion IF:

* Query length < threshold (e.g., < 3 tokens)
* Contains abbreviations or technical shorthand
* Low retrieval confidence (optional future extension)

---

### Pipeline

```
User Query
   ↓
LLM Rewrite (Expansion)
   ↓
Expanded Query
   ↓
Hybrid Search
```

---

### Examples

| Original Query | Expanded Query                              |
| -------------- | ------------------------------------------- |
| sqli           | SQL Injection vulnerability examples        |
| 403            | HTTP 403 Forbidden error meaning and causes |
| auth bug       | authentication failure debugging examples   |

---

### Prompt Strategy (for agent)

```
Rewrite the query to be more explicit and semantically rich.
Preserve original intent.
Expand abbreviations and add context if needed.
Return a single improved query.
```

---

### Output

* Single rewritten query string
* Optional: keep original query for fallback or blending

---

## Full Pipeline

```
User Query
   ↓
[Query Expansion (optional)]
   ↓
Hybrid Search (BM25 + Vector)
   ↓
Fusion (RRF / Weighted Sum)
   ↓
Top-20 Results
   ↓
Reranking (Cross-Encoder)
   ↓
Top-5 Results
   ↓
LLM Response Generation
```

---

## Observability & Debugging (Recommended)

For each stage, log:

### Query Expansion

* original_query
* expanded_query

### Hybrid Search

* BM25 scores
* vector scores
* fused score

### Reranking

* rerank score per chunk

---

## Key Benefits

* **Hybrid Search** → better recall + exact match support
* **Reranking** → higher precision, less noise
* **Query Expansion** → better handling of vague queries

---

## Constraints

* Keep latency under acceptable threshold (target: < 500ms retrieval)
* Avoid over-expansion of queries
* Ensure deterministic ranking where possible

---

## Future Extensions

* Adaptive weighting (BM25 vs vector)
* Multi-query expansion (query diversification)
* Feedback-based reranking (user clicks / signals)
* Caching expanded queries

```
