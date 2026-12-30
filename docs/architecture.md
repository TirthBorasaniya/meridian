# Architecture

Search is measured ([results.md](results.md)). The answer agent and the API have unit tests only. Daily ingestion,
rebuild gates, releases, and the semantic cache are parked (DECISIONS.md D-013). The contract review
is a program of its own and shares none of the services below (last section).

## Data flow
1. **Ingestion** writes paper versions to `data/manifest.sqlite`, PDFs to `data/pdfs/`, and
   cleaned Markdown with section offsets to `data/parsed/`.
2. **Indexing** writes chunks to `meridian_v{N}`: one point per chunk, with the id
   `uuid5(NAMESPACE_URL, "{id}v{ver}:{section}:{chunk}")`, a `dense` vector, a `sparse`
   vector, and a payload with metadata and the character span.
3. **Serving** reads only through the alias `meridian_live`.
4. **Releases** snapshot the live collection with the manifest and the gate baseline to a
   private dataset repo, for CI and a demo to restore.

## Versioning
| Change | Mechanism |
|---|---|
| New papers (daily) | Upsert into the live collection under a new `ingest_batch_id`; R-fast gate; rollback deletes the batch |
| New paper version | Ingested in a batch; old version points deleted only after acceptance |
| Parser, chunker, dense or sparse model | Rebuild into `meridian_v{N+1}`; full gate; atomic alias switch; one previous version kept |
| Daily release | Snapshot of the same `meridian_v{N}`; restored into `meridian_v{N}_r{timestamp}` |

## Agent graph
`start_turn -> route -> {respond_without_search | rewrite} -> retrieve -> grade -> decide`
`decide -> {generate | rewrite (retry) | web_search | insufficient}`
`generate -> verify -> {generate (one regeneration) | finalize}`

## Caches
| Cache | Key | Store |
|---|---|---|
| LLM responses | SHA-256 of model, messages, parameters | SQLite (evaluation) or Redis (serving) |
| Query embeddings | model and SHA-256 of prefixed text | Redis or memory |
| Answers | normalized question, session-independence flag, index revision | Redis or memory |
| Semantic answers (off by default) | query embedding, filtered on index revision | Redis Stack via RedisVL |

## Metrics
`meridian_requests_total{route}`, `meridian_stage_latency_seconds{stage}`,
`meridian_retrieval_supporting_chunks`, `meridian_fallback_total{kind}`,
`meridian_cache_hits_total{cache}`, `meridian_cache_misses_total{cache}`,
`meridian_llm_tokens_total{model,direction}`, `meridian_ingest_batches_total{decision}`,
`meridian_index_points`.

## Contract review
`meridian contracts serve` runs it on the local computer. It needs no vector database, no cache, and
no API key (DECISIONS.md D-016).

1. **Upload** (`POST /v1/contracts`): the file becomes one text with the place, section, and page of
   every paragraph. The file goes to `data/contracts/files/`, the text to `contracts.sqlite`.
2. **Reading**: one background thread asks the clause model about every checked type in every window,
   oldest contract first. Each answer is stored before the next question. After a stop, only open
   questions are asked. A contract that ends three readings in a row without an answer is given up.
3. **Review** (`GET /v1/contracts/{id}`): findings, verdicts, suggested changes, and the marked text
   are derived from the answers and the playbook on every request, so a changed playbook applies at
   once.
4. **Names** (`PUT /v1/contracts/{id}/parties`): what the contract calls the parties, when the guess is
   wrong. An accepted wording keeps the place of a name open, so a corrected name reaches it. The names
   also tell whose right a passage states (DECISIONS.md D-021). An accepted suggestion that is not
   made under the new names counts as open again.
5. **Decision** (`POST /v1/contracts/{id}/decisions`): accept, change, or reject. It is stored with the
   new words, their place, and the model and the playbook that the reviewer saw. Earlier decisions
   stay as history. After a change of either, the screen asks again.
6. **Word file** (`GET /v1/contracts/{id}/word`): the uploaded file with the changes that count, made
   anew on every request. The same decisions give the same bytes (DECISIONS.md D-020).

The screen in `web/` is built into `src/meridian/contracts/ui/`. Its types are written from the models
of the API by `scripts/export_contract_types.py`, and a test compares them. It talks to the server
through one small interface (`web/src/api.ts`).

The demo page in `web/demo/` answers the same interface from a review in a file, without a server
(DECISIONS.md D-022). `.github/workflows/pages.yml` tests and builds it and publishes it on GitHub
Pages after a push to `main`.

| Protection | Mechanism |
|---|---|
| Other sites cannot reach the server | Only the names in `allowed_hosts` are answered; an upload needs a header that a form cannot send |
| Nothing leaves the computer | The security policy of the page forbids every other address |
| A hostile file does no harm | Limits on size, pages, and unpacked parts; no document types in XML; text is never run as markup |
| Text in a contract gives no orders | Only quotes that stand in the contract count, and verdicts come from code |
| No suggestion takes a right away from us | Whose right it is has to be clear first; a wording is added and strikes nothing |
| Nobody accepts words that they have not seen | An accepted suggestion comes back as it was shown, and the server compares it with the current one |
| The other party learns nothing from the file | A comment names the rule; notes, reasons, and limits stay in the database |
