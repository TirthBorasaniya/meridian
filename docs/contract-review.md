# Contract review

How the program gets from a file to tracked changes. The code is in `src/meridian/contracts/`, and the
screen is in `web/`.

## Step by step

1. **Upload.** A Word or PDF contract becomes one text in which every paragraph keeps its place. Word
   does not store its automatic section numbers, so they are counted from the rules in the file
   ([D-016](../DECISIONS.md)). Tracked changes are shown as accepted. Hidden text, footnotes, and
   text boxes are left out, and the screen says so. A PDF has no paragraphs, only printed lines. A
   line that runs to the edge and ends no sentence goes on in the next one.
2. **Clauses.** A small language model reads the contract in parts and quotes the passages of eight
   clause types. It runs on the processor.
3. **Citations.** A quote counts only where the contract has the same words, and what the screen
   shows is cut from the contract. Text that the model made up has no place and is reported.
4. **Playbook.** Code compares places and lengths of time with the positions in
   `configs/playbook.yaml`. It decides only when a passage names exactly one value. Everything else
   says "You decide" ([D-018](../DECISIONS.md)).
5. **Whose right it is.** Before anything is offered, the passage is read for whose right or duty it
   states: ours, that of the other party, or both. The reader knows the usual forms of a sentence and
   every name that the contract gives a party. Any other form counts as not clear
   ([D-021](../DECISIONS.md)).
6. **Suggested changes.** A suggestion must not weaken our side, so there are three kinds
   ([D-019](../DECISIONS.md), [D-021](../DECISIONS.md)):
   - A value outside of the standard changes in place and in the style of the contract: "ninety (90)
     days" becomes "sixty (60) days". A renewal that only we can choose stays as it is, and so does a
     notice that only the other party owes us.
   - A wording about a right is added behind the passage and strikes nothing. It is offered only for
     the sides that the playbook names. An audit right of our own gets no wording about audits of us.
   - The law of another country gives way to the approved wording, unless the passage settles more
     than the law.

   A missing clause becomes a new paragraph where the playbook asks for one. When nothing is offered,
   the screen says why.
7. **Review.** The screen shows the contract next to its clauses, and accepted changes appear in the
   text. The reviewer accepts a suggestion, writes other words, or keeps those of the contract. A
   decision names the version of the playbook it was made under. When the names of the parties are
   corrected, a suggestion that no longer holds has to be decided again.
8. **Word file.** The accepted changes are written into the uploaded file, each with a comment that
   names the rule. Notes and limits stay out of it, because the file can go to the other party
   ([D-020](../DECISIONS.md)).

Each clause type is in one of four states: found, unsure, not found, or not checked. "Not found" is a
question to the reviewer, because the model misses clauses. The 33 types that nobody asks about are
listed as "not checked" ([D-017](../DECISIONS.md)).

## The playbook

`configs/playbook.yaml` holds one position per clause type: what is standard, what is a fallback, what
is unacceptable, an approved wording, and for whose right it is meant. The file explains its fields.
It is a sample for a company that buys software and services. Its positions are drafts that no lawyer
has reviewed.

## Parts

| Part | Implementation | Code |
|---|---|---|
| Upload | Word through its XML, PDF through PyMuPDF, limits on size | `document.py`, `word.py`, `word_numbers.py` |
| Clause model | 1.5B model in 4 bits, `llama.cpp`, its own prompt and threshold | `clause_model.py` |
| Findings | Exact places, sure and unsure passages | `findings.py` |
| Playbook | Lists of places and limits for lengths of time | `playbook.py`, `values.py`, `places.py` |
| Whose right it is | Forms of a sentence, names of the parties | `rights.py`, `parties.py` |
| Suggested changes | Another value, or our wording behind the passage | `suggestions.py`, `edits.py` |
| Word file | Tracked changes and comments, undone as a check before a file is given | `word_changes.py`, `xml_tree.py` |
| Storage | Files, answers, decisions; everything else is derived | `store.py`, `reading.py` |
| API and screen | FastAPI, React and TypeScript | `app.py`, `service.py`, `review.py`, `web/` |

## Run it

It needs [uv](https://docs.astral.sh/uv/), Node 22 or newer, and the clause model: a folder with
`bundle.json` and a model file of 1 GB. It is on
[Hugging Face](https://huggingface.co/tirbor/contract-clause-finder). The
[training repository](https://github.com/TirthBorasaniya/llm-post-training-platform) builds it with
`make contracts-demo-build`.

```bash
make setup
uv run --frozen hf download tirbor/contract-clause-finder --local-dir models/clause-model
make contracts   # builds the screen and serves it on port 8010
```

The model is looked for in `models/clause-model`, or in the folder that `MERIDIAN_CLAUSE_MODEL`
names. It is used only when its checksum is the one in `bundle.json`.

Reading a contract takes minutes on a laptop, and clauses appear as they are found. Without the
model, a contract is shown and nothing is checked. Uploads, answers, and decisions are in
`data/contracts`, which only the current user of the computer can open. The other party sees the
name on a tracked change. It is the name of the computer's user, unless `configs/contracts.yaml` has
another one.

## The demo page

The [demo](https://tirthborasaniya.github.io/meridian/) is a static page with one finished review of a
public contract ([D-022](../DECISIONS.md)). It uses the screen of the program. The review is in
`web/demo/review.json`, and nothing in it was corrected by hand.

```bash
make demo-page                                  # builds the page and serves it on this computer
MERIDIAN_CLAUSE_MODEL=<folder> make demo-data   # reads the contract again and writes the review
```
