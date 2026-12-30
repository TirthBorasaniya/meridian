# Paper search

Returns the passages of research papers that answer a question. It compares four ways to search: by
keyword, by vector, by both combined, and by both combined and then reranked. An agent on top of it
writes answers that cite the passages. The numbers are in [results.md](results.md#paper-search).

## Run it

The comparison needs [uv](https://docs.astral.sh/uv/) and no Docker, no API key, and no GPU.

```bash
make setup          # Python 3.11 environment with the locked dependencies
make paper-search   # downloads QASPER (11 MB) and the models (1.2 GB), then compares the methods
```

Reranking takes nearly all of the time. For a trial on a few papers that writes no results file:

```bash
uv run --frozen meridian eval papers --max-papers 5
```

The repository also has a corpus of its own: 199 arXiv papers on reasoning and evaluation of
language models, listed in `configs/corpus_seed_ids.txt`. With an empty `QDRANT_URL` the index is a
local folder and needs no server.

```bash
make backfill   # fetches and parses the papers, one request every 3 seconds
make index      # builds the search index
```

## How it is built

```mermaid
flowchart LR
  P[paper] --> PA[parse to sections] --> CH[passages of 400 tokens<br/>with character positions]
  CH --> IX[(Qdrant: BM25 terms<br/>and vectors)]
  Q[question] --> K[keyword search] & V[vector search]
  IX --> K & V
  K & V --> F[combine by rank] --> T[top passages]
  F -.->|optional| R[rerank] -.-> T
  T --> A[agent: answer with citations]
```

| Component | Implementation | Code |
|---|---|---|
| Parse | `pymupdf4llm` with `pypdf` as fallback, references cut | `src/meridian/ingest/parse.py` |
| Passages | Windows of 400 tokens within a section, 60 shared | `src/meridian/ingest/chunk.py` |
| Index | One collection with BM25 and `bge-small-en-v1.5` vectors | `src/meridian/ingest/index.py` |
| Search | Two searches of 50 combined by reciprocal rank (k = 60). `bge-reranker-base` on the first 30 is optional | `src/meridian/retrieval/hybrid.py` |
| Comparison | QASPER, span relevance, intervals | `src/meridian/eval/paper_search.py`, `qasper.py` |
| Agent | Route, rewrite, retrieve, grade, generate, verify | `src/meridian/agent/` |
| API and page | Server-sent events, caches, rate limits | `src/meridian/serving/` |

## State of each part

| Part | State |
|---|---|
| Search within a paper | Measured on people's questions, see [results.md](results.md#paper-search) |
| Search across the 199 papers | Runs. 30 questions with marked passages are being prepared, and no result exists |
| Agent, API, page | Unit tests with stand-in models. No measured result |
| Serving measurements and semantic cache | Parked |
| Daily ingestion, gates, rebuilds, releases | Parked |
| Embedder training | Parked |
| Hosted demo | Parked |

Parked parts keep their code and tests. None has run at full size, and their commands say so
([D-013](../DECISIONS.md)).

Two faults of the agent are known. A citation shows the first two sentences of its passage, not the
sentence that supports the claim. And its answer test cannot fail, because the agent removes the
sentences that the same judge rejects ([D-014](../DECISIONS.md)).
