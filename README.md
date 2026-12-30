# Meridian

Meridian finds passages in long documents and shows exactly where they stand. It has two parts:

- **Paper search** returns the passages of research papers that answer a question. It compares four
  ways to search: by keyword, by vector, by both combined, and by both combined and then reranked.
  An agent on top of it writes answers that cite the passages.
- **Contract review** finds clauses in a Word or PDF contract, marks them in the text, compares them
  with a company's playbook, and suggests changes. A reviewer accepts, changes, or rejects each one,
  and what was accepted becomes tracked changes in the Word file. It runs on one computer, and the
  contract does not leave it.

No model wrote a question or judged a result in the numbers below. The agent has unit tests and no
measured result yet.

## Results

### Paper search

Questions that people asked about papers, against passages that other people marked.

<!-- results:paper_search_dev:start -->
QASPER v0.3, dev questions: 888 questions about 276 papers, with 21 passages in the median paper. Intervals are 95% and resample papers.

| Method | Recall@5 | nDCG@10 | MRR@10 | Median time |
|---|---|---|---|---|
| Combined, then reranked | 0.699 (0.668 to 0.728) | 0.528 (0.507 to 0.548) | 0.469 (0.444 to 0.494) | 1504 ms |
| Combined | 0.739 (0.711 to 0.766) | 0.587 (0.565 to 0.608) | 0.544 (0.517 to 0.571) | 100 ms |
| Vector | 0.716 (0.689 to 0.743) | 0.572 (0.548 to 0.594) | 0.533 (0.506 to 0.559) | 28 ms |
| Keyword (BM25) | 0.673 (0.640 to 0.703) | 0.514 (0.493 to 0.535) | 0.455 (0.430 to 0.480) | 70 ms |
| First passages of the paper | 0.297 (0.263 to 0.330) | 0.236 (0.219 to 0.253) | 0.140 (0.128 to 0.152) |  |
| Random order | 0.326 (0.310 to 0.342) | 0.283 (0.270 to 0.296) | 0.220 (0.208 to 0.231) |  |
| Best possible order | 0.999 (0.998 to 1.000) | 0.952 (0.943 to 0.962) | 1.000 (1.000 to 1.000) |  |

| Difference | Recall@5 | nDCG@10 |
|---|---|---|
| Vector minus keyword (BM25) | +0.044 (+0.013 to +0.076) | +0.057 (+0.037 to +0.078) |
| Combined minus keyword (BM25) | +0.067 (+0.043 to +0.091) | +0.072 (+0.058 to +0.086) |
| Combined minus vector | +0.023 (+0.000 to +0.046) | +0.015 (+0.001 to +0.029) |
| Combined, then reranked minus combined | -0.041 (-0.071 to -0.011) | -0.059 (-0.079 to -0.038) |

Run `2026-12-29T18-27-36Z_paper_search_dev`, commit `6b21fc2`, config `configs/eval/paper_search.yaml` (sha256 `a880ea494633`), Darwin arm64, arm.
<!-- results:paper_search_dev:end -->

Combining keyword and vector search finds the most marked passages. Its lead over vector search
alone is small, with an interval that touches zero. Reranking the combined list finds fewer and
takes far longer, so it is off by default ([D-015](DECISIONS.md)).

These are the development questions, on which choices are made. The test questions have not been
opened. They give the final number once.

<!-- results:paper_search_test:start -->
<!-- results:paper_search_test:end -->

### Contract review

For three of the eight checked clause types, code compares a value with the playbook. This is how
often it reads the value that people wrote down for a clause. A clause with no value or with several
is left to a person.

<!-- results:playbook_values:start -->
CUAD v1, 82 validation contracts from 77 companies. Intervals are 95% (Wilson).

| Clause type and value | Clauses | Right | Left to a person | Wrong |
|---|---|---|---|---|
| Governing law, the place | 68 | 67, 98.5% (92.1% to 99.7%) | 1, 1.5% (0.3% to 7.9%) | 0, 0.0% (0.0% to 5.3%) |
| Notice to stop a renewal, the length | 20 | 20, 100.0% (83.9% to 100.0%) | 0, 0.0% (0.0% to 16.1%) | 0, 0.0% (0.0% to 16.1%) |
| Renewal, the length | 30 | 27, 90.0% (74.4% to 96.5%) | 3, 10.0% (3.5% to 25.6%) | 0, 0.0% (0.0% to 11.4%) |
| All | 118 | 114, 96.6% (91.6% to 98.7%) | 4, 3.4% (1.3% to 8.4%) | 0, 0.0% (0.0% to 3.2%) |

Run `2026-12-30T03-29-59Z_playbook_values`, commit `2f2b4bb`, config `configs/eval/playbook.yaml` (sha256 `37b4ae319e66`), Darwin arm64, arm, MPS.
<!-- results:playbook_values:end -->

The passages are those that people marked, so the table measures the rules and not the model that
finds the clauses. That model has its results in the
[repository that trains it](https://github.com/TirthBorasaniya/llm-post-training-platform#clause-finder-1).
They are not repeated here, because the whole path from an upload to a verdict is not measured yet.

What a reviewer accepts is written into the Word file as tracked changes. Rejecting them has to give
the original, and nothing else in the file may change. This is measured with random edits in public
contracts.

<!-- results:word_changes:start -->
RedlineBench, 112 Word contracts, 105 of them with tracked changes of other people.

| Measure | Result |
|---|---|
| Random edits | 1344 |
| Written as tracked changes | 1171 |
| Written as comments | 173 |
| Contracts written | 112 of 112 |
| Rejecting the changes gives the original | 112 of 112 |
| Every other part of the file is unchanged | 112 of 112 |

Run `2026-12-30T03-30-49Z_word_changes`, commit `2f2b4bb`, config `configs/eval/word_changes.yaml` (sha256 `3aea5382dd34`), Darwin arm64, arm, MPS.
<!-- results:word_changes:end -->

Where a change would touch one of somebody else, a link, or a field, the file gets a comment with the
new words. The table measures how changes are written and not whether a suggestion is a good one.

## How the search comparison works

- **Questions.** [QASPER](https://huggingface.co/datasets/allenai/qasper) holds questions that
  people wrote after reading only the title and abstract of a paper. Other people answered them from
  the full text and marked the paragraphs they used.
- **Search.** Each question is searched within its own paper, through the code path of the service.
  The questions assume the paper ("Which datasets do they use?").
- **Relevance.** A passage counts when it covers at least half of a marked paragraph. With several
  annotators, each measure takes the best one, as the dataset's own evaluator does.
- **Measures.** Recall@5 is the share of the marked passages that are among the first five, and it
  decides. nDCG@10 and MRR@10 also count how high the passages stand.
- **Left out.** Questions for which no annotator found an answer, and questions whose evidence is
  only a figure, a table, or a section title. The results file counts both.
- **Comparison rows.** The first passages of the paper, a random order, and the best order that any
  method could return show what the scores mean.
- **Intervals.** They resample papers, because questions about one paper are not independent.

The comparisons and the rule for the default method were written down before the first run
([D-012](DECISIONS.md)).

## How the contract review works

1. **Upload.** A Word or PDF contract becomes one text in which every paragraph keeps its place. Word
   does not store its automatic section numbers, so they are counted from the rules in the file
   ([D-016](DECISIONS.md)). Tracked changes are shown as accepted. Hidden text, footnotes, and text
   boxes are left out, and the screen says so.
2. **Clauses.** A small language model reads the contract in parts and quotes the passages of eight
   clause types. It runs on the processor.
3. **Citations.** A quote counts only where the contract has the same words, and what the screen shows
   is cut from the contract. Text that the model made up has no place and is reported.
4. **Playbook.** Code compares places and lengths of time with the positions in
   `configs/playbook.yaml`. It decides only when a passage names exactly one value. Everything else
   says "You decide" ([D-018](DECISIONS.md)).
5. **Suggested changes.** Where code read a value outside of the standard, only the value changes:
   "ninety (90) days" becomes "sixty (60) days", in the style of the contract. For any other passage
   the screen offers the approved wording, with the names that the contract uses for the parties. A
   missing clause becomes a new paragraph where the playbook asks for one ([D-019](DECISIONS.md)).
6. **Review.** The screen shows the contract next to its clauses. The reviewer accepts a suggestion,
   writes other words, or keeps those of the contract. A decision names the version of the playbook it
   was made under.
7. **Word file.** The accepted changes are written into the uploaded file, each with a comment that
   names the rule. Notes and limits stay out of it, because the file can go to the other party
   ([D-020](DECISIONS.md)).

Each clause type is in one of four states. "Not found" is a question to the reviewer, because the
model misses clauses. The 33 types that nobody asks about are listed as "not checked"
([D-017](DECISIONS.md)).

The playbook is a sample for a company that buys software and services. Its positions are drafts that
no lawyer has reviewed. Meridian does not give legal advice.

## Quickstart

### Paper search

Requires [uv](https://docs.astral.sh/uv/). The comparison needs no Docker, no API key, and no GPU.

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

### Contract review

Requires uv, Node 22 or newer, and the clause model: a folder with `bundle.json` and a model file of
1 GB. The [training repository](https://github.com/TirthBorasaniya/llm-post-training-platform) builds
it with `make contracts-demo-build`. It is not published yet.

```bash
MERIDIAN_CLAUSE_MODEL=<folder> make contracts   # builds the screen and serves it on port 8010
```

Reading a contract takes minutes on a laptop, and clauses appear as they are found. Without the
model, a contract is shown and nothing is checked. Uploads, answers, and decisions are in
`data/contracts`, which only the current user of the computer can open.

## Architecture

### Paper search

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

### Contract review

```mermaid
flowchart LR
  U[Word or PDF] --> T[text with places<br/>and section numbers] --> M[clause model<br/>reads part by part]
  M --> Q[quotes found<br/>word for word] --> C[playbook check] --> E[suggested<br/>changes]
  E --> S[review screen] --> D[decision] --> W[Word file with<br/>tracked changes]
  T --> S
  M -.->|every answer| DB[(SQLite)]
  D -.-> DB
```

| Component | Implementation | Code |
|---|---|---|
| Upload | Word through its XML, PDF through PyMuPDF, limits on size | `document.py`, `word.py`, `word_numbers.py` |
| Clause model | 1.5B model in 4 bits, `llama.cpp`, its own prompt and threshold | `clause_model.py` |
| Findings | Exact places, sure and unsure passages | `findings.py` |
| Playbook | Lists of places and limits for lengths of time | `playbook.py`, `values.py`, `places.py` |
| Suggested changes | Another value or the approved wording, names of the parties | `suggestions.py`, `parties.py`, `edits.py` |
| Word file | Tracked changes and comments, undone as a check before a file is given | `word_changes.py`, `xml_tree.py` |
| Storage | Files, answers, decisions; everything else is derived | `store.py`, `reading.py` |
| API and screen | FastAPI, React and TypeScript | `app.py`, `service.py`, `review.py`, `web/` |

The code is in `src/meridian/contracts/`.

## State of each part

| Part | State |
|---|---|
| Search within a paper | Measured on people's questions, see [Results](#results) |
| Search across the 199 papers | Runs. 30 questions with marked passages are being prepared, and no result exists |
| Agent, API, page | Unit tests with stand-in models. No measured result |
| Contract review | Runs from an upload to a Word file with changes, tried on three Word contracts of a public negotiation benchmark. The values that the rules read and the tracked changes are measured. The whole path and the suggestions are not |
| Serving measurements and semantic cache | Parked |
| Daily ingestion, gates, rebuilds, releases | Parked |
| Embedder training | Parked |
| Hosted demo | Parked |

Parked parts keep their code and tests. None has run at full size, and their commands say so
([D-013](DECISIONS.md)).

Two faults of the agent are known. A citation shows the first two sentences of its passage, not the
sentence that supports the claim. And its answer test cannot fail, because the agent removes the
sentences that the same judge rejects ([D-014](DECISIONS.md)).

## Limitations

Paper search:

- The result describes search within one paper. Finding the right paper is not measured.
- Answers that stand only in a figure or a table are not covered.
- QASPER's papers are from natural language processing and have been public for years, so the search
  models may have seen them.
- Annotators do not always agree on the passages, and a passage that nobody marked counts as wrong
  even when it answers the question.
- The time per question is measured on one machine with an index in memory.

Contract review:

- Eight of 41 clause types are checked. Code decides three of them, and the reviewer the rest.
- The model was trained on contracts from public filings. How well it reads other contracts is not
  measured.
- Scans, old `.doc` files, and files with a password cannot be read.
- There is no login. The server answers only on the computer it runs on.
- A change covers one passage per clause type. The screen names other places of the clause, and those
  have to be changed in Word.
- The names of the parties are read from the words of the contract, and the reviewer has to check them.
- No test opens a file with changes in Microsoft Word. A PDF gets no file with changes.

## Design decisions

[DECISIONS.md](DECISIONS.md) holds each decision with its context, alternatives, and consequences.

- D-001: Keyword and vector search share one collection, so they always cover the same passages.
- D-002: Passages keep their character positions, so marked evidence stays valid when the passage
  size changes.
- D-011: A result names committed code and fixed model versions.
- D-012: Search is measured on questions and evidence from people.
- D-013: Parts without a result are parked.
- D-014: The answer scores of August 2026 are withdrawn.
- D-015: The combined search is the default, and reranking is off.
- D-016: The contract review runs alone and stores only what cannot be derived.
- D-017: A clause is found, unsure, not found, or not checked.
- D-018: Code decides lists and lengths, and a person decides the rest.
- D-019: A suggestion changes a value or offers the approved wording, and a person accepts it.
- D-020: The Word file keeps every byte that a change does not touch.

## Repository layout

```
src/meridian/
  ingest/      fetching, parsing, passages, index, manifest; parked: daily pipeline, gates, rebuilds
  retrieval/   the four search methods and the reranker
  eval/        paper search comparison, playbook values, tracked changes; parked: experiments E3 to E6
  agent/       graph, prompts, citations
  serving/     API, page, caches, rate limits
  contracts/   contract review: upload, clause model, playbook, suggested changes, Word file, API
  embedder/    parked: training pairs and fine-tuning
  release/     parked: index snapshots
  common/      settings, configs, model client, results files
configs/       one YAML file per concern
eval/          question sets of the agent, split of the CUAD contracts
results/       results files, written only by scripts
scripts/       README tables, review tools
web/           review screen in React and TypeScript
space/, slurm/ parked: hosted demo, training job
tests/         unit, integration, end-to-end
docs/          architecture and ingestion runbook
```

## License

The code is under the MIT license. QASPER is by the Allen Institute for AI under CC BY 4.0 and is
downloaded, not stored here. The arXiv papers keep the licenses of their authors, and their text is
never committed. The clause types and the written values are from CUAD by The Atticus Project under
CC BY 4.0. The repository holds only the split of its contracts. The Word contracts for the tracked
changes are from RedlineBench by `crosbylegal` on Hugging Face under CC BY 4.0. They are downloaded,
not stored here.
