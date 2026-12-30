# Design decisions

Each entry records the context, the decision, the alternatives considered, and the
consequences. Entries are appended as the system is built and are never rewritten after the
fact; a reversal is a new entry.

## D-001: BM25 moves from an in-process index into Qdrant
Status: accepted (2026-10-14)
Context: the previous system held dense vectors in Qdrant and a separate `rank_bm25` index in
process memory, rebuilt from a full scroll of the collection at startup. A versioned index
needs both retrieval sides to change together, and an alias switch must change both at once.
Decision: each index version `meridian_v{N}` has two named vectors, `dense` (the configured
Sentence Transformers model, cosine) and `sparse` (`Qdrant/bm25` term weights from FastEmbed
with Qdrant's IDF modifier). A query runs both as prefetches (`limit=50` each) inside one
`query_points` call, fused with RRF (`k=60`, the same constant as the previous Python fusion),
and the cross-encoder reranks the fused top 30 to the final `k`.
Alternatives: keep `rank_bm25` in process (rejected: the sparse index would not be versioned
with the collection, needs a full scroll and rebuild at every start, and cannot be switched
atomically); Qdrant's default RRF constant (rejected: a different `k` would confound the
comparison with the previous path in E1).
Consequences: one collection holds both sides, so a rebuild, an alias switch, a snapshot, and
a rollback all move them together. Adding sparse vectors to the old dense-only collection was
not possible, so the first native index is a full reindex into `meridian_v1`. The previous
path is kept in `src/meridian/retrieval/legacy.py` only as the E1 baseline.

## D-002: Chunk payloads carry character spans into the parsed text
Status: accepted (2026-10-14)
Context: labeled retrieval relevance is defined on character spans of the parsed paper, so that labels stay valid when the chunker changes.
Decision: the cleaned parser output is the coordinate system. Every chunk payload stores
`char_start`, `char_end`, `chunk_index`, `token_count`, and `parser_version` in addition to the
paper metadata. Chunk windows are cut from tokenizer offsets, so a chunk's text is exactly
`parsed_text[char_start:char_end]`.
Alternatives: label by chunk id (rejected: ids change with the chunker); fuzzy text matching
at evaluation time (rejected: ambiguous on repeated passages).
Consequences: any change to the parser's output must bump `parser.parser_version` in
`configs/index.yaml`, and labels must be rebuilt for that parser version.

## D-003: Increments advance an oldest-first watermark with a lookback and a version check
Status: accepted (2026-10-14)
Context: `meridian ingest --since last_success` runs daily. arXiv announces papers
a day or more after submission, the recorded topic query matches several hundred submissions
a day, and a newer version of a paper has to replace the older one's points.
Decision: an increment queries `submittedDate` from the last accepted watermark minus
`lookback_days` (3), sorted ascending, and processes at most `max_papers_per_run` new
versions. The watermark advances to the last processed submission, or to the window end when
the window was exhausted; it does not move on a rejected or aborted batch. Before new
submissions, the latest versions of corpus papers are read through `id_list`, and newer
versions are ingested first. Old-version points are deleted only after the gate accepts the
batch, so a rejected batch leaves the previous version intact. Papers referenced by R, A, or
O stay at the version their labels refer to.
Alternatives: watermark at the run time (rejected: loses papers announced late);
`lastUpdatedDate` queries for revisions (rejected: returns every revised paper in three
categories); re-versioning evaluation papers (rejected: their span labels would stop
matching and every gate would fail).
Consequences: re-reading the lookback window costs a few API pages per run, which the manifest
turns into skips. With an unnarrowed query, the capped increments fall behind real time; the
optional `increment.extra_clause` narrows the query, and choosing it is a scope decision.

## D-004: The backfill reproduces the recorded corpus by versioned id
Status: accepted (2026-10-14)
Context: arXiv relevance ranking drifts, so re-running the relevance query would not return
the 199 papers that the existing evaluation questions were written against.
Decision: `meridian backfill --source seed-ids` fetches the 199 versioned ids in
`configs/corpus_seed_ids.txt` and reuses previously downloaded PDFs when they are present. The
backfill batch's watermark is the run time, so the first increment starts at the backfill
date rather than at the 2024-12-31 query ceiling.
Alternatives: re-run the query (kept as `--source query`, not the default); start increments
at the ceiling (rejected: it would pull almost two years of papers into one run).
Consequences: papers submitted between the query ceiling and the backfill date are not in the
corpus. The README states this.

## D-005: Training pairs come from non-evaluation papers, topped up beyond the corpus
Status: accepted (2026-10-14)
Context: R samples chunks stratified by paper, so most of the 199 corpus papers are referenced
by R, and a paper used for evaluation must not contribute training text. The
remaining corpus papers may not yield 10,000 diverse pairs.
Decision: the training pool is every live chunk of a paper outside the R, A, and O exclusion
list. When it holds fewer than `min_pool_chunks`, relevance-ranked papers from the recorded
query beyond the corpus are downloaded, parsed, and chunked into `data/train_pool`, and they
are never indexed. The `pair_writer` role (`openai/gpt-oss-120b`) writes three queries per
chunk. The 500-pair dev split holds whole papers. Leakage is checked when pairs are written,
again before negatives are mined, and again before training; any evaluation paper aborts the
run. Hard negatives come from `mine_hard_negatives` (ranks 10 to 50, relative margin 0.05),
and a candidate from the positive's own section is skipped.
Alternatives: train on all corpus papers (rejected: leaks evaluation papers into training);
split dev by pair (rejected: dev queries would share papers with training queries).
Consequences: the adapted model is trained partly on papers that are not in the index. That
matches the corpus topic and keeps R a true held-out set. The model is promoted only through
the rebuild gate.

## D-006: Releases restore into a fresh copy, and answer caches key on the index revision
Status: accepted (2026-10-14)
Context: daily increments write into the live `meridian_v{N}`, so consecutive releases are
snapshots of the same version number. Restoring a snapshot over the live collection would
interrupt serving. An answer cache keyed only on `N` would also survive an increment that
deleted superseded chunks the cached answer cites.
Decision: a release is restored into `meridian_v{N}_r{YYYYMMDDHHMM}`; the alias then moves in
one request, and the previous copy of the same version is dropped. `parse_version` reads the
version through the suffix, and releases record the base name. Answer and semantic caches key
on `{N}:{snapshot or last ingest}`, so every accepted increment invalidates cached answers.
`latest.json` is uploaded after every other release file, and restore verifies each file's
SHA-256 before installing it.
Alternatives: restore in place with snapshot priority (rejected: the collection is
unavailable or inconsistent during recovery); a new version number per day (rejected: the
version number would stop meaning "built with this configuration").
Consequences: a restore briefly holds two copies. The answer cache restarts empty after every
daily release, which bounds its hit rate on the demo.

## D-007: The demo Space runs the Qdrant server binary next to the API
Status: accepted (2026-10-14)
Context: Qdrant local mode inside the Space would avoid a second process, if it supports
named sparse vectors and the RRF Query API. Releases, however, are
Qdrant server snapshots, and local mode cannot restore a server snapshot.
Decision: the image build runs `space/check_local_mode.py`, which records in the image whether
local mode supports the query pattern. The container then runs the Qdrant server binary,
copied from the pinned `qdrant/qdrant:v1.19.2` image, as a second process, and restores the
latest snapshot into it at startup and hourly. Model weights are baked into the image to
shorten cold starts. Uvicorn trusts `X-Forwarded-For` only from private proxy ranges, so the
per-IP limits see the rightmost public address and a client cannot spoof its own.
Alternatives: local mode with a portable export of points instead of snapshots (rejected: a
second release format beside the one CI already verifies); a managed Qdrant cluster (rejected:
an always-on service the project does not otherwise need).
Consequences: one container, two processes, and the same snapshot format end to end. The local
mode check result is recorded but does not change the runtime.

## D-008: Groq tiers after the Llama retirement, and a Preview judge
Status: accepted (2026-10-15)
Context: Groq shut down `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` on 2026-08-16,
which served the router, rewriter, grader, and generator roles.
Decision: the fast roles (router, rewriter, grader) use `openai/gpt-oss-20b`, and the strong
roles (generator, question writer, pair writer) use `openai/gpt-oss-120b`. The judge must differ
from the generator, so it uses `qwen/qwen3.6-27b`. That is a Groq Preview model: Preview models
are intended for evaluation, can change without notice, and can be withdrawn on short notice.
If it disappears, the judge needs another non-generator model, and judgments cached under the
old model are not reused because the cache key includes the model. The gpt-oss models are
reasoning models, so their roles set `reasoning_effort: low` and `max_tokens` leaves room for
reasoning tokens ahead of the short JSON answer. The client also strips inline
`<think>...</think>` blocks from completions, because some models return reasoning in the
content, and a block left in place would break JSON parsing. The rule that no Llama model
writes training pairs stays, now with its rationale stated as the Llama license in general.
Alternatives: gpt-oss-120b as both generator and judge (rejected: the generator
would assess its own faithfulness).
Consequences:
- The question writer and the reference-answer drafter are now the same model as the
  generator. R labels and references are produced before and independently of any answer, and
  the judge is a different model, but the shared model is a limitation to report.
- The README's note that the judge shares a provider with the generator still holds.
- Token prices in `configs/models.yaml` are unconfirmed. The `qwen/qwen3.6-27b` entry is
  carried over from `qwen/qwen3-32b`, and the 20b entry is from memory. Both must be checked
  before E3, and `prices_checked_on` stays null until then.
- No reference to `qwen/qwen3.8-27b` existed in the repository, so no replacement was needed.

Amendment, 2026-10-15: the judge is now `qwen/qwen3.8-27b` (D-010), and prices are no longer
estimated. The judge statements above describe the decision as first made.

## D-009: Daily additions are narrowed to LLM reasoning, calibration, and chain-of-thought
Status: accepted (2026-10-15)
Context: the recorded topic query matched about 305 submissions a day (9,165 over the 30 days
from 2026-09-15 to 2026-10-14, minimum 114, maximum 641). At 40 papers per run, increments
would fall further behind every day (D-003).
Decision: `arxiv.increment.extra_clause` is
`abs:"large language model" AND (abs:"reasoning" OR abs:"calibration" OR abs:"chain-of-thought")`,
ANDed into the recorded query for daily increments only. The backfill query is unchanged. Daily
arXiv counts for those 30 days: median 24.5, mean 26.3, minimum 8, maximum 61, and 4 days above
40 (09-28: 61, 09-29: 55, 09-30: 54, 10-08: 44). The cap and the three-day lookback carry the
excess to the next run, so a burst clears in about two days. The measurement was a one-off
count against arXiv's date filter with requests spaced 3.2 seconds apart.
Alternatives, measured over the same 30 days: titles only, `ti:reasoning OR
ti:"chain-of-thought" OR ti:calibration` (median 24, 3 days above 40; rejected because the
corpus is defined on abstracts); that clause plus `(ti:evaluation AND abs:"language model")`
(median 30.5, 8 days above 40; kept as the fallback if evaluation-methodology coverage matters
more); `abs:"chain-of-thought" OR abs:"calibration"` (30-day total 1,189, mean 40, too close to
the cap).
Consequences: papers that never say "large language model" in the abstract, and benchmark or
evaluation-methodology papers that mention none of the three terms, are no longer added. The
corpus started broader than it grows. Papers added before this decision stay, and the R-fast
gate measures only those, so it will not detect the shift.

## D-010: Groq prices come from the models page, and the judge is qwen/qwen3.8-27b
Status: accepted (2026-10-15)
Context: remembered and carried-over prices were not acceptable for E3's cost numbers.
`https://groq.com/pricing` loads but shows no prices. `https://console.groq.com/docs/models`,
retrieved 2026-10-15, lists them. That page does not list `qwen/qwen3.6-27b`, the judge chosen
in D-008. Its only Qwen entry is the Preview model `qwen/qwen3.8-27b`.
Decision: the judge is `qwen/qwen3.8-27b`, replacing `qwen/qwen3.6-27b` everywhere. It is a
Groq Preview model: Preview models are intended for evaluation and can be discontinued at
short notice. `configs/models.yaml` records the prices per million tokens as retrieved from
the page named in `prices_source_url` on 2026-10-15: `openai/gpt-oss-20b` $0.075 input and
$0.30 output, `openai/gpt-oss-120b` $0.15 input and $0.60 output, and `qwen/qwen3.8-27b`
$0.80 input and $4.00 output. The earlier remembered 120b output price of $0.75 was wrong. A
model without a published price is null, and cost conversion raises an error naming it
instead of estimating.
Alternatives: keep `qwen/qwen3.6-27b` (rejected: not listed on the models page, so its
availability and price were unverified); `openai/gpt-oss-120b` as judge (rejected: it is the
generator, which must not judge itself).
Consequences: judge calls are the most expensive per token of the three models, and the judge
runs on every cited sentence in evaluation, so E2 and E3 costs will be dominated by it. If the
judge is withdrawn, `configs/models.yaml` needs another non-generator model and its price.
Judgments cached under another model are not reused, because the cache key includes the model.

## D-011: A result names committed code and fixed model versions
Status: accepted (2026-12-29)
Context: results files recorded the current commit even when files had been changed since, so a
number could be credited to code that did not produce it. Model names without a revision follow
the default branch of the Hub, so the same config could load other weights later.
Decision: the recorded commit ends in `-dirty` when a tracked file was changed or a file under
`src`, `scripts`, `configs`, or `eval` was never committed. `meridian eval papers` does not start
in that state, and a test refuses such a file in `results/`. `configs/index.yaml` names the Hub
commit of the embedding model and the reranker, and the results repeat it.
Alternatives: a warning only (rejected: it is not in the results file); a copy of the weights in
the repository (rejected: 1.2 GB).
Consequences: code is committed before a run. New weights are a config change, and the build
fingerprint includes the revision.

## D-012: Search is measured on QASPER's human questions
Status: accepted (2026-12-29), replaces the retrieval set R for comparing methods
Context: R was planned as 150 questions that a model writes from single passages, each scored on
finding that passage. Such questions borrow words from their source, which favors keyword search,
and every other passage that answers them counts as a miss. R was never built.
Decision: the methods are compared on QASPER (CC BY 4.0). People wrote its questions after reading
only the title and abstract of a paper, and other people marked the paragraphs that answer them.
- Every choice is made on the development questions. The test questions are opened once, for the
  final number, and the command refuses a second use.
- A question is searched within its paper, because questions such as "Which datasets do they use?"
  assume it.
- Marked paragraphs become character spans, so relevance is the rule of D-002: a chunk counts when
  it covers at least half of one. With several annotators, each metric takes the best one, as the
  dataset's evaluator does.
- Questions without a marked paragraph are left out and counted. Either no annotator found an
  answer, or the evidence is only a figure, a table, or a section title.
- Recall@5 decides, because the agent reads six passages. Intervals resample papers. The paper from
  its start, a random order, and the best possible order show what the scores mean.

Fixed before the first run: the four comparisons in `configs/eval/paper_search.yaml`, and the rule
for the default. Reranking stays the default only if its recall@5 is above that of the combined
method with an interval above zero. Otherwise the combined method becomes the default, because
reranking takes nearly all of the time.
Expectation, written before the first run: reranking gains 3 to 8 points of recall@5 over the
combined method, the combined method gains 2 to 5 points over keyword search, and vector and
keyword search are within 5 points of each other.
Alternatives: R (rejected for the reasons above); only questions of our own (rejected as the main
test: 30 labeled questions cannot separate the methods, so they check search across the whole
corpus instead); one search over all papers (rejected: the questions do not name their paper); a
model that judges relevance (rejected: its mistakes would be part of the score).
Consequences: the result describes search within one paper. Answers in figures and tables are not
covered. The papers are from natural language processing, and the search models may have seen them
in training.

## D-013: Parts without a measured result are parked
Status: accepted (2026-12-29)
Context: the README described six experiments, and none had run on real data. E3 to E6 each need
something that does not exist: Redis Stack and an API key, a labeled set of the corpus for the
gate, 10,000 training pairs, and a paid Space. The daily gate also has two known faults. An error
during the gate leaves the new papers live without a check, and the baseline follows every accepted
loss, so small losses add up.
Decision: four parts are parked: serving measurements with the semantic cache, daily ingestion with
its gates, rebuilds, and releases, embedder training, and the hosted demo. Their code, configs, and
tests stay, and CI still runs the tests. Each file says that it is parked, the commands are labeled
`[parked]` and print a note, the workflow starts only by hand, and the scheduler container starts
only with `--profile parked`.
Alternatives: deleting them (rejected: the code is tested and can be taken up again); finishing them
first (rejected: search can be measured without them).
Consequences: the README describes what has a result or a test. A parked part returns with a
results file. Before daily ingestion returns, its gate has to stop the batch on any error and
compare with a fixed baseline.

## D-014: The answer scores of August 2026 are withdrawn
Status: accepted (2026-12-29)
Context: until October 2026 the README gave RAGAS scores of 0.9285 for faithfulness, 0.7864 for
context precision, and 0.9035 for answer relevancy. They belong to an earlier system that was
removed. The run had 20 questions, and nine calls to the judge failed, so the first two are means
over 14 and 17 questions. Over all 20, the faithfulness lies between 0.65 and 0.95, whatever the
six missing scores were. The answer test that followed (E2) has a fault of its own: the agent
removes the sentences that its judge rejects, and the test asks the same judge about the rest.
Decision: the scores are not quoted any more, and E2 is not run in its present form. Its successor
checks without a judge: every quote has to be in the passage word for word, and is compared with
the passages that people marked.
Alternatives: the scores with a caveat (rejected: they describe code that is gone).
Consequences: there is no number for the quality of answers until the new test exists.

## D-015: The combined search is the default, and reranking is off
Status: accepted (2026-12-29), replaces the reranking step of D-001
Context: the first run of D-012 (`results/paper_search_dev.json`) compared the methods on 888
development questions. Reranking lowered recall@5 from 0.739 to 0.699. The difference is -0.041 with
an interval from -0.071 to -0.011, and the median time per question rose from 0.1 to 1.5 seconds.
The expectation in D-012 was a gain of 3 to 8 points, so the reranker was checked for a fault first.
Its published weights and tokenizer load unchanged, a second implementation of the scoring returns
the same scores, and its length limit never hides more than half of a marked paragraph. Of the other
two expectations, one held: vector search was 4.4 points above keyword search, within the expected
5. The combined method was 6.7 points above keyword search, more than the expected 2 to 5.
Decision: by the rule of D-012, the combined search is the default of the agent, the API, and the
retriever. Reranking stays available as the mode `hybrid_rerank`. The thresholds with which the
agent keeps or drops a passage fit reranker scores, so they apply only in that mode. In every other
mode the language model grades each passage. The highest possible fused score is 0.033 and the lower
threshold is 0.2, so the agent would otherwise drop every passage.
Alternatives: vector search alone (faster, and its recall@5 is only 2.3 points lower with an interval
that touches zero; rejected because the combined search is ahead on recall@10 and nDCG@10 with
intervals above zero); another reranker, or a mix of reranker and fused scores (not tested: each
needs its own comparison, written down before it runs).
Consequences: each search costs the agent up to six short grading calls, where the thresholds had
decided some passages without one. The API still loads the reranker, because its search offers the
mode. The finding holds for this reranker, within one paper, on papers about natural language
processing.
The thresholds were never measured. In a check on 200 of the questions, more than half of the marked
passages among the first six scored below the lower threshold, so the agent would drop them. They
need new values before the agent uses `hybrid_rerank` again. The same check showed where the reranker
goes wrong: it put the opening of the paper first about three times as often as the combined search.

## D-016: The contract review runs alone and stores only what cannot be derived
Status: accepted (2026-12-29)
Context: a reviewer of contracts needs neither the paper index nor an API key, and contracts are
confidential. Reading one takes minutes, so a stop in the middle has to be harmless. Word stores the
rules for its section numbers and not the numbers, and a lawyer looks a clause up by its number.
Decision: the contract review has its own server, which answers only on the local computer. A folder
holds the uploaded files and one SQLite file with the text, every answer of the model, and every
decision. Findings, verdicts, and progress are computed from these. The reader counts the numbers of
Word from the list rules and keeps them next to the text, so a quote holds only characters of the
file. In a PDF it joins the lines of a paragraph, because the clause model has learned from whole
paragraphs and breaks off at a line end.
Alternatives: one server with the paper search (rejected: it loads three models and needs Qdrant);
Postgres and an object store (not needed for one user on one computer; the store is one class, so it
can be replaced); numbers inside of the text (rejected: a quote would then differ from the file);
`pypdf` instead of PyMuPDF for PDFs (rejected: it needed minutes for a contract of 154 pages and
broke words in two of the 82 validation contracts);
storing findings (rejected: they would be stale after a change of the playbook).
Consequences: a killed reading loses at most one answer, and a test kills one. There is no login, so
the server must not be opened to a network. A new rule in the reader needs a new `READER_VERSION`,
because stored places refer to the text it wrote. A file that is uploaded again then becomes a new
contract.

## D-017: A clause is found, unsure, not found, or not checked
Status: accepted (2026-12-29)
Context: the clause model comes with a threshold that gives the best F1. Dropping every quote below it
hides clauses that the contract has, and a reviewer would not learn that something was dropped. The
model also knows 41 types, of which the playbook has positions for eight.
Decision: the threshold sorts and never hides. A quote above it makes a type "found". Quotes below it,
and answers with text that is not in the contract, make it "unsure" and are shown as such. "Not found"
means that the model read the whole contract and answered none everywhere, and it is put to the
reviewer as a question. Types that nobody asked about are listed as "not checked".
Alternatives: the threshold as a filter (rejected for the reason above); asking about all 41 types
(rejected for now: it takes about five times as long, and the model is weak on the rare types).
Consequences: the reviewer sees some wrong passages marked as unsure. A better model replaces the
folder, and the four states stay.

## D-018: Code decides lists and lengths, and a person decides the rest
Status: accepted (2026-12-29)
Context: a verdict that is wrong is worse than none, because a reviewer may not look again. Some
positions are a list or a limit. Others, such as who may assign the contract, need judgment.
Decision: a position can have a rule for a list of places or for the longest length of time. The rule
reads the passages that the model is sure of, never the model's words. It decides only when they name
exactly one value. Two values, a value in business days, digits that differ from the words, or an
unsure passage go to the reviewer. The rules were written on the training contracts of CUAD. They are
measured on the validation contracts against the values that people wrote down
(`results/playbook_values.json`). One rule was made stricter after a validation contract that the
table leaves out: a country in the name of a statute does not count as the law that governs.
Alternatives: a language model that judges every position (rejected for now: its mistakes would look
like verdicts, and there is no test of them yet); the labels of ContractNLI (they are about
confidentiality clauses, for which this playbook has no position; they fit a later check of free
text).
Consequences: five of the eight types always say "You decide". The measurement uses passages that
people marked, so it leaves out the mistakes of the clause model.

## D-019: A suggestion changes a value or offers the approved wording, and a person accepts it
Status: accepted (2026-12-29). D-021 replaces what it says about passages that need judgment
Context: the other party reads every struck word, so an edit should strike no more than it has to. A
suggestion that is wrong and looks finished does more harm than none. For most positions nobody has
judged the passage when the suggestion is made (D-018).
Decision: where a rule read one value outside of the standard, only the value changes, to the limit
of the standard or to the first place on its list. It keeps the style of the contract, and the rule
reads the new words again: they have to meet the standard. A place changes only within one country.
Of several mentions, only those next to the word "law" change, because another one can be that of a
court. Every other passage is offered the approved wording in its place, and the screen calls that an
offer. A clause that was not found is suggested only where the playbook says so, behind the general
terms. A clause that meets the standard, or a passage that the model is not sure of, gets no
suggestion, and the reviewer can still write one. A wording says {we} and {they}. Both become the
names of the parties, which are the two names that have most of the duties in the contract. The
reviewer can correct them. Nothing is accepted by itself. An accepted suggestion comes back with the
words that the screen showed, and the server refuses it when those are not the current ones. Two
changes that touch the same words are refused.
Alternatives: a language model that writes the edits (rejected for now: there is no test of its edits
yet, and the text of a contract could steer it); the approved wording for every passage (rejected: it
strikes words that nobody objects to); several places per clause type (left out: in the training
contracts of CUAD, a value outside of the standard rarely stands in more than one passage).
Consequences: the old value can stay in another sentence, so the screen says when the paragraph names
it again and where else the clause stands. The wording of a judgment can be wrong for a contract, for
example when it gives us a right that the wording gives to the supplier. Decisions from before this
change that only asked for a change have no words and have to be made again.

## D-020: The Word file keeps every byte that a change does not touch
Status: accepted (2026-12-29)
Context: the file goes back to the other party, who compares it with theirs. Drafts in a negotiation
already hold tracked changes of both sides. Loading and saving a file with a library writes it anew.
Decision: the writer cuts the runs of the changed words out of the original bytes and marks the old
words as deleted and the new ones as inserted, down to single words. Everything else is copied. Words
in a change of somebody else, in a link, or in a field are left alone, and the file gets a comment
there with the new words. Each change has a comment with the name of its rule. The reason, the limits,
and the notes stay out of the file, because the other party can read it. Before a file is given out,
the writer rejects its own changes and compares the result with the original, and it compares the
accepted text with the intended one. If either differs, there is no file. A file with a digital
signature is refused.
Alternatives: `python-docx` (it has no tracked changes); an office program in the background (rejected:
it writes the whole file anew and is a large dependency); comments only (rejected: the other party
could not accept a change).
Consequences: rejecting all changes gives the original, which is measured on public contracts
(`results/word_changes.json`). No test opens the file in Microsoft Word. The changes carry the name of
the computer's user unless `configs/contracts.yaml` names another one, and the screen shows it.

## D-021: Whose right it is comes before the wording
Status: accepted (2026-12-29)
Context: a wording that protects us in one contract can take a right away from us in the next. The
wording about audits limited those of the other party. In a public contract where only the customer
may audit, it would have given that right to the supplier. The approved wording also took the place of
the whole passage, and with it of every protection that the wording does not know.
Decision: a position names whose right or duty it is about, and for whom a change is offered (`side`
in the playbook). Code reads the passage for that before anything is offered. It knows the usual forms
of a sentence ("X may", "X shall give Y access", "by X", "neither party") and every name that the
contract gives a party. Any other form counts as not clear. Then nothing is offered, and the screen
says why. The same goes for a right that is ours already. A wording helps one side only, is added
behind the sentence of the passage, and strikes nothing. It says that it adds to the rights we have,
so that nobody reads it as a complete list. A value changes only where that cannot cost us a right: a
renewal that only we can choose stays, and so does a notice that only the other party owes us. A value
that binds both follows the playbook, and the screen says that it changes for both. Only the law of
another country gives way to the approved wording as a whole, and only when the passage settles
nothing else. The names of the parties decide all of this, so an accepted suggestion that does not
hold under corrected names has to be decided again.
The forms were written on the training contracts of CUAD. Then every change that would be offered in
its validation contracts was read, with each party in turn as "we". The mistakes found there were
fixed, so these contracts are no test of the reader.
Alternatives: a language model that tells whose right it is (rejected for now: there is no test of it,
and a wrong answer would look like a right one); the wording with a warning (rejected: what is offered
gets accepted); wordings that bind both parties alike (rejected: they loosen what already binds the
other party).
Consequences: fewer passages get a suggestion. Most passages about liability get none, because they
exclude kinds of damages and cap no amount. A contract with several parties is read as if there were
two. How often the reader is right is not measured.

## D-022: The public demo is one finished review in a static page
Status: accepted (2026-12-29)
Context: the program needs a model of 1 GB, and few visitors will build it. A public server would cost
money, and people would upload contracts to it that are confidential.
Decision: the demo is a static page on GitHub Pages with the screen of the program and one finished
review. `scripts/export_demo.py` reads a public contract as an upload is read and writes the review to
`web/demo/review.json`. The contract is from the validation contracts of CUAD, so the model has not
learned from it. Nothing is corrected by hand, and the page names the commit. A small part of the
server, which applies a decision to the review, exists a second time in the browser
(`web/demo/decisions.ts`). Decisions stay in the storage of the browser. The security policy of the
page forbids every connection. The source and the license stand above the text.
Alternatives: the program on a hosted server (rejected for the reasons above); the Python code in the
browser (rejected: tens of megabytes before the first word appears); a video (rejected: nobody can try
anything).
Consequences: a visitor cannot get a Word file, because the contract is a PDF and the writer is not in
the page. After a change of the rules or the playbook, the review has to be written again. The rule
about two changes of the same words exists twice, and both have tests.
