# Meridian

Meridian reads a contract, marks the clauses that matter, and compares them with a playbook: the list
of what your company accepts and what it does not. Then it suggests changes. You accept, change, or
reject each one, and what you accept becomes tracked changes in the Word file.

**[Try it in the browser](https://tirthborasaniya.github.io/meridian/).** It is one finished review of
a public contract. There is no account and no upload, and nothing you do leaves the page.

[![A contract with accepted changes in the text, next to its clauses](docs/images/review.png)](https://tirthborasaniya.github.io/meridian/)

*Red words are struck, and green words are new. The contract is from
[CUAD](https://www.atticusprojectai.org/cuad) by The Atticus Project,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

The program itself runs on your own computer, and your contract does not leave it.

## What it does

1. **It reads.** A small language model quotes the passages of eight clause types from a Word or PDF
   contract. A quote counts only where the contract has the same words.
2. **It compares.** Code checks places and lengths of time against the playbook: "6 months is above
   the limit of 90 days". Where judgment is needed, it says "You decide".
3. **It suggests.** A wording that protects you in one contract can cost you a right in the next. So it
   first reads whose right a passage states. A right that is already yours is left alone. When that is
   not clear, it offers nothing and says why. A new wording is added behind the passage and strikes
   nothing.
4. **It writes.** The accepted changes go into the Word file as tracked changes, each with a comment.
   Rejecting them gives back the original.

<img src="docs/images/cards.png" width="640" alt="Two cards: a suggestion behind the cap of the other party, and an audit right that is left alone">

*Left: both parties have a cap, and the suggestion goes to the cap of the other party. Right: the audit
right is ours, so nothing is offered (contract from RedlineBench by `crosbylegal`, CC BY 4.0).*

## What is measured

<!-- results:summary:start -->
| Measured | Result |
|---|---|
| Reads the place or the length in a clause as people wrote it down (118 clauses, CUAD v1) | 114 right, 4 left to a person, 0 wrong |
| Rejecting the tracked changes gives back the original (112 Word contracts, RedlineBench) | 112 of 112 |
<!-- results:summary:end -->

People marked or wrote down what each number is compared with, except for the Word files, which are
compared with their originals. [docs/results.md](docs/results.md) has the intervals and the other
numbers. Three things are not measured: the whole path from a file to a verdict, how often it reads
right whose right a passage states, and whether a suggestion is a good one.

## Limits

- **It is not legal advice.** The playbook is a sample for a company that buys software and services,
  and no lawyer has reviewed it.
- **The model makes mistakes.** It misses clauses and marks wrong passages. "Not found" is a question
  to you, not an answer.
- **It checks 8 clause types** in English contracts. The 33 others that the model knows are listed as
  "not checked".
- **It expects two parties** and usual sentences, such as "Customer may audit Supplier". It guesses the
  names of the parties, and you have to check them.
- **Some files do not work.** Scans, old `.doc` files, and files with a password cannot be read. A PDF
  can be reviewed, but it gets no file with changes.
- **No test opens the result in Microsoft Word.** The tests read the file with their own reader.
- **It is for one person on one computer.** There is no login.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Node 22 or newer. The second command downloads the
[clause model](https://huggingface.co/tirbor/contract-clause-finder) from Hugging Face. It is 1 GB,
and you need no account.

```bash
make setup
uv run --frozen hf download tirbor/contract-clause-finder --local-dir models/clause-model
make contracts
```

Then open http://localhost:8010 and review a contract:

1. Upload a Word file or a PDF. Reading it can take minutes, and clauses appear as they are found.
2. Check the names after "We are" and "They are". The suggestions depend on them.
3. Accept, change, or reject each suggestion.
4. Download the Word file with your changes.

## How it is built

```mermaid
flowchart LR
  U[Word or PDF] --> T[text with places] --> M[clause model<br/>quotes passages]
  M --> C[playbook check] --> R[whose right<br/>is it?] --> S[suggestion<br/>or a reason]
  S --> D[you decide] --> W[Word file with<br/>tracked changes]
```

- [How the review works](docs/contract-review.md), step by step, with the parts of the code
- [Results](docs/results.md), with the way each number was measured
- [Decisions](DECISIONS.md), with context, alternatives, and consequences
- [Architecture](docs/architecture.md)

## The second part: paper search

Meridian also finds the passages of a research paper that answer a question. This part compares four
ways to search, on questions that people asked and passages that people marked.

<!-- results:search_summary:start -->
| Search (888 questions, QASPER v0.3, dev) | Marked passages among the first five |
|---|---|
| Keyword and vector combined | 74% |
| Vector | 72% |
| Combined, then reranked | 70% |
| Keyword | 67% |
<!-- results:search_summary:end -->

An agent on top of it writes answers with citations. It has no measured result yet. See
[docs/paper-search.md](docs/paper-search.md).

## Repository layout

```
src/meridian/contracts/   the contract review
src/meridian/             the paper search: ingest, retrieval, agent, serving, eval
web/                      the review screen (React, TypeScript) and the demo page
configs/                  one file per concern, with the playbook
results/                  results files, written only by scripts
docs/, DECISIONS.md       how it works and why
tests/                    unit, integration, end-to-end
```

## License and sources

The code is under the [MIT license](LICENSE). The demo contract, the clause types, and the written
values are from CUAD by The Atticus Project. The Word contracts for the tracked changes are from
RedlineBench by `crosbylegal` on Hugging Face. The questions about papers are from QASPER by the Allen
Institute for AI. All three are under CC BY 4.0. Only the demo contract is stored here, in
`web/demo/review.json`, and its text is unchanged. The arXiv papers keep the licenses of their authors
and are never committed.

The clause model was trained in
[llm-post-training-platform](https://github.com/TirthBorasaniya/llm-post-training-platform) from
Qwen2.5-1.5B-Instruct. It is under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) and is not stored here.
