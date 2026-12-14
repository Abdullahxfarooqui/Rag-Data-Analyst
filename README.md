# RAG Data Analyst

An analytics assistant for tabular business data that answers strictly from the uploaded dataset. It is built on one rule: deterministic first, AI second. Python computes the statistics, charts, trends and anomalies, and the LLM writes the narrative around numbers it did not produce.

The application lives in [`rag-app/`](rag-app/).

## Design principles

1. **Deterministic first, AI second.** Anything calculable is calculated in pandas. The model is never asked for a figure.
2. **Not every question needs vectors.** Pure aggregations and direct column lookups bypass vector search entirely.
3. **Progressive delivery.** Statistics and charts return immediately; the model's interpretation streams in afterwards.
4. **Structured outputs.** Model responses follow a schema with typed fields rather than free text.

## Architecture

```
query -> SmartRouter (classify, check cache, choose path)
            |
            +-- PANDAS_ONLY      aggregations, filters, top-N; no LLM
            +-- PANDAS_WITH_LLM  statistics and charts first, then interpretation
            +-- FAISS_WITH_LLM   hybrid retrieval, context injection, full RAG
            |
         AsyncPipeline -> deterministic results now, LLM insight streamed
```

| Layer | Package | Responsibility |
|---|---|---|
| Routing | `core/routing` | LLM-based semantic classifier with four query modes, mode handlers, and a `SmartRouter` that selects the processing path and skips vector search when it is not needed. |
| Ingestion | `core/ingestion` | Detects the document type, extracts tables and metrics, infers column types and units, and builds a schema for the dataset. |
| Retrieval | `core/retrieval` | Dense vector search, BM25 keyword search, reciprocal rank fusion and optional cross-encoder reranking. Includes a FAISS store with quantisation and IVF indexing for large corpora. |
| Analytics | `core/analytics` | pandas statistics, dataset overviews and visualisation configuration. |
| LLM | `core/llm` | OpenRouter client with streaming and retries, prompt templates, and a tool-based orchestrator in which each model capability is a typed, validated tool. |
| Pipeline | `core/pipeline` | Async staged pipeline that returns deterministic results before the model responds. |
| Queue | `core/queue` | Async task queue for model calls with priorities, batching, retries and a circuit breaker. |
| Caching | `core/cache`, `core/ttl_cache.py` | Tiered in-memory and disk caches for retrieval results, model responses and embeddings, plus a TTL cache for classifications. |
| Output schema | `core/schema` | Dynamic JSON output that adapts to the dataset: metrics, comparisons, rankings, trends and anomalies with confidence levels. |
| Observability | `core/observability` | Structured JSON logging, a metrics registry (counters, gauges, histograms), tracing spans and token-usage tracking. |
| Orchestration | `core/engine.py`, `core/integration` | A thin engine that wires the components together through dependency injection. |

## Status

The modular system under `rag-app/core/` is the Phase 1 refactor of a single 3,000-line engine. The Streamlit app in `rag-app/app.py` still runs on that first-generation engine (`core/rag_engine.py`), which is kept for backward compatibility. Moving the UI onto the modular engine is the remaining step. [`rag-app/PHASE1_MIGRATION_NOTES.md`](rag-app/PHASE1_MIGRATION_NOTES.md) describes the migration.

## Running it

```bash
cd rag-app
pip install -r requirements.txt
export OPENROUTER_API_KEY="<your key>"   # LLM calls
export OPENAI_API_KEY="<your key>"       # embeddings
streamlit run app.py
```

Both keys can also be set in `.streamlit/secrets.toml`, which is ignored by git. The app accepts `.xlsx`, `.xls` and `.csv` uploads.

## Tests

```bash
cd rag-app
python -m pytest tests
```

51 tests: 43 pass and 8 fail. Six of the failures are routing tests written for the earlier classifier, one asserts an outdated model default, and one is an async test that needs an async pytest plugin.

## Further reading

- [`rag-app/ARCHITECTURE_GUIDE.md`](rag-app/ARCHITECTURE_GUIDE.md)
- [`rag-app/PRODUCTION_RAG_SYSTEM.md`](rag-app/PRODUCTION_RAG_SYSTEM.md)
- [`rag-app/QUERY_ROUTING_GUIDE.md`](rag-app/QUERY_ROUTING_GUIDE.md)
