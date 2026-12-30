# Results

Every number comes from a file in `results/`, which a script in this repository wrote. The line under
a table names the run, the commit, and the config. `scripts/render_results.py` writes the tables, and
CI fails when a page and the files differ. No model wrote a question or judged a result.

## Contract review

### Reading a value from a clause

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

### Tracked changes in a Word file

What a reviewer accepts is written into the Word file as tracked changes. Rejecting them has to give
the original, and nothing else in the file may change. This is measured with random edits in public
contracts, so it says nothing about whether a suggestion is a good one.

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
new words.

### Not measured

- The whole path from an upload to a verdict.
- The suggestions: whether a change is a good one, and whether the reader gets right whose right a
  passage states ([D-021](../DECISIONS.md)).

## Paper search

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
takes far longer, so it is off by default ([D-015](../DECISIONS.md)).

These are the development questions, on which choices are made. The test questions have not been
opened. They give the final number once.

<!-- results:paper_search_test:start -->
<!-- results:paper_search_test:end -->

### How the comparison works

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
([D-012](../DECISIONS.md)).

### Limits of the search result

- It describes search within one paper. Finding the right paper is not measured.
- Answers that stand only in a figure or a table are not covered.
- QASPER's papers are from natural language processing and have been public for years, so the search
  models may have seen them.
- Annotators do not always agree on the passages, and a passage that nobody marked counts as wrong
  even when it answers the question.
- The time per question is measured on one machine with an index in memory.
