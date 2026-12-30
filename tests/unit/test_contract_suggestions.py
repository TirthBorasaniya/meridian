"""Unit tests for suggested edits: the names of the parties, the words and place of a suggestion,
and the way from a suggestion through a decision to the Word file."""

import sqlite3

import pytest

from meridian.common.config import load_config
from meridian.contracts.document import read_contract
from meridian.contracts.findings import Finding, Place, State
from meridian.contracts.parties import Parties, acting_names, fill_names, guess_parties, needs_names
from meridian.contracts.playbook import Playbook, Position, check
from meridian.contracts.review import Choice
from meridian.contracts.store import MIGRATION_LIST, ContractStore
from meridian.contracts.suggestions import Proposal, place_for_new_clause, propose
from meridian.contracts.word import open_word
from tests.contract_fakes import FakeClauseModel, clause_of, sentences_with, upload, wait_for
from tests.contract_files import numbered, paragraph, pdf_file, word_file

pytestmark = pytest.mark.unit


# ============= Names of the parties =============


@pytest.fixture
def side_names(repo_root):
    return load_config(Playbook, repo_root / "configs" / "playbook.yaml").names


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Customer shall pay. Acme will serve. Customer may ask. Acme shall answer.",
         Parties("Customer", "Acme")),
        ("The Licensee shall pay and the Licensee may ask. The Licensor will give and the "
         "Licensor shall help.", Parties("the Licensee", "the Licensor")),
        ("Receiving Party shall keep it. Receiving Party may not tell. This Agreement shall end. "
         "This Agreement will renew. Vendor shall work. Vendor will help. Bigco may stop. "
         "Bigco shall pay.", Parties("Bigco", "Vendor")),
        # two names that say nothing about a side
        ("Acme shall pay. Acme may ask. Bigco shall work. Bigco will help.", Parties()),
        ("Nothing is agreed.", Parties()),
    ],
)  # fmt: skip
def test_the_names_are_those_of_who_acts(side_names, text, expected):
    assert guess_parties(text, side_names) == expected


def test_names_fill_a_wording():
    wording = "{we} may end it. {they} will refund {we}'s fees."
    parties = Parties("the Customer", "Acme")
    assert fill_names(wording, parties) == (
        "The Customer may end it. Acme will refund the Customer's fees."
    )
    half = Parties("Customer", "")
    assert fill_names(wording, half) == (
        "Customer may end it. [the other party] will refund Customer's fees."
    )
    assert needs_names(wording, half) and not needs_names(wording, parties)
    assert needs_names(fill_names(wording, half), half)
    assert acting_names("Payment shall be due. Payment will be made.") == []


def test_a_wording_with_other_braces_is_refused(repo_root):
    position = load_config(Playbook, repo_root / "configs" / "playbook.yaml").positions[0]
    with pytest.raises(ValueError, match="no other braces"):
        Position.model_validate({**position.model_dump(), "wording": "{us} may end it."})


# ============= Proposals =============


def proposal_for(book: Playbook, clause: str, data: bytes, *quote_list: str, o_sure=True):
    """Return the text of a contract and the proposal for a clause with these passages."""
    document = read_contract(data, 100_000, 10)
    place_list = []
    for quote in quote_list:
        assert document.text.count(quote) == 1
        start = document.text.index(quote)
        place_list.append(Place(start, start + len(quote), o_sure))
    state = (State.FOUND if o_sure else State.UNSURE) if place_list else State.NOT_FOUND
    position, finding = book.position_for(clause), Finding(clause, state, tuple(place_list))
    proposal = propose(position, finding, check(position, finding, document.text), document)
    assert isinstance(proposal, Proposal)
    return document.text, proposal


def test_a_value_outside_the_standard_is_all_that_changes(playbook):
    quote = "Notice is due ninety (90) days before the end of the term."
    text, proposal = proposal_for(
        playbook,
        "Notice Period To Terminate Renewal",
        word_file(paragraph(f"Renewal. {quote} Thanks.")),
        quote,
    )
    assert proposal.o_suggested
    assert text[proposal.edit.start : proposal.edit.end] == quote
    assert proposal.edit.text == "Notice is due sixty (60) days before the end of the term."


def test_a_value_that_stays_in_the_same_paragraph_is_pointed_out(playbook):
    quote = "Either party may stop the renewal with three (3) months written notice."
    rest = "The contract ends 90 days after the notice."
    _, proposal = proposal_for(
        playbook,
        "Notice Period To Terminate Renewal",
        word_file(paragraph(f"{quote} {rest}")),
        quote,
    )
    assert "sixty (60) days" in proposal.edit.text
    assert proposal.hint_list == (
        "The paragraph also says 3 months in another place. Check whether that has to change too.",
    )
    quote = "The laws of Texas apply, and the courts of Austin, Texas have jurisdiction."
    _, proposal = proposal_for(playbook, "Governing Law", word_file(paragraph(quote)), quote)
    assert "also says Texas in another place" in proposal.hint_list[0]


def test_a_value_that_cannot_change_alone_gets_the_approved_wording(playbook):
    quote = "This contract is governed by the laws of England."
    _, proposal = proposal_for(playbook, "Governing Law", word_file(paragraph(quote)), quote)
    assert proposal.o_suggested
    assert proposal.edit.text == playbook.position_for("Governing Law").wording


def test_what_meets_the_standard_or_is_unsure_gets_no_suggestion(playbook):
    quote = "The laws of Delaware apply."
    data = word_file(paragraph(quote))
    for o_sure in (True, False):
        _, proposal = proposal_for(playbook, "Governing Law", data, quote, o_sure=o_sure)
        assert not proposal.o_suggested
        # a change of the reviewer starts from the words of the contract
        assert proposal.edit.text == quote


def test_a_wording_replaces_only_what_the_model_found(playbook):
    first, second, third = "No assignment.", "It would be void.", "Assignment needs consent."
    data = word_file(
        numbered(f"Heading. {first} {second} Other words. ", 0) + numbered(f"See: {third}", 0)
    )
    text, proposal = proposal_for(playbook, "Anti-Assignment", data, first, second, third)
    # neighbours are one passage, and the words around them stay
    assert text[proposal.edit.start : proposal.edit.end] == f"{first} {second}"
    assert proposal.hint_list == (
        "The clause also stands in Section 2. This change does not touch it there.",
    )


def test_a_passage_over_two_paragraphs_changes_in_one(playbook):
    data = word_file(paragraph("No assignment is allowed without consent:") + paragraph("ever."))
    whole = "No assignment is allowed without consent:\n\never."
    text, proposal = proposal_for(playbook, "Anti-Assignment", data, whole)
    assert text[proposal.edit.start : proposal.edit.end].startswith("No assignment")
    assert "\n" not in text[proposal.edit.start : proposal.edit.end]
    assert proposal.hint_list


def test_a_missing_clause_is_proposed_only_where_the_playbook_asks(playbook):
    data = word_file(numbered("Fees", 0) + numbered("General", 0) + numbered("Notices.", 1))
    text, law = proposal_for(playbook, "Governing Law", data)
    assert law.o_suggested and law.edit.o_paragraph
    assert law.edit.text.startswith("Governing law. This Agreement is governed by")
    assert text[: law.edit.end].endswith("Notices.")
    _, insurance = proposal_for(playbook, "Insurance", data)
    assert not insurance.o_suggested
    assert insurance.edit.text.startswith("Insurance. During the term, {they} will")


GENERAL = [numbered("General terms", 0), numbered("Notices are in writing.", 1)]
CLOSING = [paragraph("IN WITNESS WHEREOF, they signed."), paragraph("By: ____")]


@pytest.mark.parametrize(
    ("body_list", "like", "behind"),
    [
        ([*GENERAL, *CLOSING], "Notices", "Notices"),
        # the general terms come before a section about something else
        ([*GENERAL, numbered("Signature block", 0)], "Notices", "Notices"),
        ([*GENERAL, numbered("Data", 0), numbered("Data is safe.", 1)], "Notices", "Notices"),
        # items and text of the last section stay with it
        ([*GENERAL, numbered("by mail", 2), paragraph("They count from the day of their receipt.")],
         "Notices", "They count"),
        ([numbered("Fees", 0), numbered("Fees are due.", 1), paragraph("Exhibit A"),
          numbered("Details", 0)], "Fees are", "Fees are"),
        # a part of the last section is not the model for a new one
        ([*GENERAL, paragraph("1.1.1 A detail of it that follows.")], "Notices", "1.1.1"),
        # a draft can have the wrong numbers under a heading
        ([*GENERAL, paragraph("7.2 Changes are in writing.")], "7.2", "7.2"),
        # the end of a clause and the closing words can share a paragraph
        ([*GENERAL, paragraph("The other party confirms every notice without delay and in the same "
                              "way in which it was received. IN WITNESS WHEREOF, they signed."),
          paragraph("One, Inc.\tOther, Inc.")], "Notices", "The other"),
        ([*GENERAL, paragraph("The Parties have executed this contract on the dates below.")],
         "Notices", "Notices"),
        # a title looks different from the text under it
        ([numbered("Fees", 0), paragraph("The fees are due within thirty days of an invoice.")],
         "The fees", "The fees"),
        ([numbered("Fees are due within thirty days of an invoice.", 0),
          paragraph("They are paid in dollars and without any deduction.")], "Fees", "They"),
        # without numbers, a clause goes in front of the signatures or the first exhibit
        ([paragraph("Fees are due."), *CLOSING], "Fees", "Fees"),
        ([paragraph("Fees are due."), paragraph("Exhibit A"), paragraph("x")], "Fees", "Fees"),
        ([paragraph("Fees are due.")], "Fees", "Fees"),
    ],
)  # fmt: skip
def test_a_new_clause_goes_to_the_end_of_the_general_terms(body_list, like, behind):
    document = read_contract(word_file("".join(body_list)), 100_000, 10)
    found = place_for_new_clause(document)
    assert [document.text[item.start : item.end].startswith(words)
            for item, words in zip(found, (like, behind), strict=True)] == [True, True]  # fmt: skip


def test_a_contract_with_typed_numbers_is_pointed_out(playbook):
    typed = word_file(paragraph("11. General terms.") + paragraph("11.9. Notices. In writing."))
    _, proposal = proposal_for(playbook, "Governing Law", typed)
    assert "Add one with Change" in proposal.hint_list[0]
    automatic = word_file("".join(GENERAL))
    assert proposal_for(playbook, "Governing Law", automatic)[1].hint_list == ()


# ============= From the suggestion to the Word file =============

LAW = "This Agreement is governed by the laws of the State of Ohio."
RENEWAL = "It renews for two (2) year terms unless notice is given ninety (90) days before."
ACTS = "Customer shall pay. Acme shall work. Customer may ask. Acme will answer."
BODY = "".join(
    numbered(text, 1) for text in (LAW, RENEWAL, ACTS, "Audits. Acme may audit at any time.")
)
RULE_DICT = {
    "Governing Law": "governed by",
    "Renewal Term": "renews",
    "Notice Period To Terminate Renewal": "notice",
}


@pytest.fixture
def client(open_client):
    rules = {clause: sentences_with(word) for clause, word in RULE_DICT.items()}
    return open_client(FakeClauseModel(rules))


def decide(client, contract_id: str, clause: str, choice: Choice, text: str = "", note: str = ""):
    body = {"clause": clause, "choice": choice, "text": text, "note": note}
    return client.post(f"/v1/contracts/{contract_id}/decisions", json=body)


def uploaded(client, data: bytes = b"") -> dict:
    data = data or word_file(numbered("General", 0) + BODY)
    return wait_for(client, upload(client, data).json()["id"])


def test_only_accepted_words_reach_the_word_file(client):
    review = uploaded(client)
    url = f"/v1/contracts/{review['id']}/word"
    assert client.get(url).status_code == 409
    assert review["file"]["changes"] == 0
    law = clause_of(review, "Governing Law")
    assert law["change_where"] == "Section 1.1"
    assert [(item["kind"], item["text"]) for item in law["suggestion"]["segments"]][1:3] == [
        ("deleted", "Ohio"), ("inserted", "Delaware"),
    ]  # fmt: skip

    note = "They will not like this."
    decide(client, review["id"], "Governing Law", Choice.ACCEPT, law["suggestion"]["text"], note)
    text = "Insurance. Acme keeps its cover."
    decide(client, review["id"], "Insurance", Choice.CHANGE, f" {text}\r\n")
    after = decide(client, review["id"], "Renewal Term", Choice.REJECT).json()
    assert after["file"]["changes"] == 2
    assert after["open"] == 1

    answer = client.get(url)
    assert answer.status_code == 200
    assert "msa%20%28changes%29.docx" in answer.headers["Content-Disposition"]
    word = open_word(answer.content)
    assert LAW.replace("Ohio", "Delaware") in word.document.text
    assert RENEWAL in word.document.text
    assert word.document.text.endswith(text)
    # nothing in the file tells what we think
    comments = word.package.read("word/comments.xml").decode()
    assert "Governing law (playbook version 2)" in comments
    assert note not in comments and "fallback" not in comments
    # the same decisions give the same file
    assert client.get(url).content == answer.content
    # and rejecting them later takes them out again
    decide(client, review["id"], "Insurance", Choice.REJECT)
    assert text not in open_word(client.get(url).content).document.text


def test_words_that_nobody_saw_are_not_accepted(client):
    review = uploaded(client)
    answer = decide(client, review["id"], "Governing Law", Choice.ACCEPT, "Something else.")
    assert (answer.status_code, "has changed" in answer.json()["detail"]) == (409, True)
    answer = decide(client, review["id"], "Insurance", Choice.ACCEPT, "Anything.")
    assert "no suggested change" in answer.json()["detail"]
    assert client.get(f"/v1/contracts/{review['id']}").json()["file"]["changes"] == 0


@pytest.mark.parametrize(
    ("clause", "text", "reason"),
    [
        ("Governing Law", f"{LAW} ", "nothing would change"),
        ("Insurance", " ", "needs words"),
        ("Insurance", "[the other party] pays.", "names of the parties"),
    ],
)
def test_own_words_that_cannot_be_used_are_refused(client, clause, text, reason):
    review = uploaded(client)
    answer = decide(client, review["id"], clause, Choice.CHANGE, text)
    assert (answer.status_code, reason in answer.json()["detail"]) == (409, True)


def test_two_changes_of_the_same_words_are_refused(client):
    review = uploaded(client)
    assert decide(client, review["id"], "Renewal Term", Choice.CHANGE, "").status_code == 201
    notice = clause_of(review, "Notice Period To Terminate Renewal")
    assert "sixty (60) days" in notice["suggestion"]["text"]
    answer = decide(
        client, review["id"], notice["clause"], Choice.ACCEPT, notice["suggestion"]["text"]
    )
    assert answer.status_code == 409
    assert "the one for “Renewal”" in answer.json()["detail"]
    # after the other one is gone, it can be accepted
    decide(client, review["id"], "Renewal Term", Choice.REJECT)
    answer = decide(
        client, review["id"], notice["clause"], Choice.ACCEPT, notice["suggestion"]["text"]
    )
    assert answer.status_code == 201


def test_corrected_names_reach_the_wording(client, playbook):
    review = uploaded(client)
    assert (review["parties"]["we"], review["parties"]["they"]) == ("Customer", "Acme")
    assert "Acme will maintain" in clause_of(review, "Insurance")["wording"]
    url = f"/v1/contracts/{review['id']}/parties"
    answer = client.put(url, json={"we": " the Buyer ", "they": "Acme Inc."}).json()
    assert answer["parties"]["we"] == "the Buyer"
    assert "Acme Inc. will maintain" in clause_of(answer, "Insurance")["wording"]
    # an empty name is guessed again
    assert client.put(url, json={"we": "", "they": ""}).json()["parties"]["we"] == "Customer"
    for name in ("a\nb", "{we}", "[x]", "x" * 101):
        assert client.put(url, json={"we": name, "they": "b"}).status_code == 422


def test_a_pdf_can_be_reviewed_and_has_no_word_file(client):
    review = uploaded(client, pdf_file([[LAW]]))
    law = clause_of(review, "Governing Law")
    assert (
        decide(client, review["id"], "Governing Law", Choice.ACCEPT, law["suggestion"]["text"])
        .json()["file"]["problem"]
        .startswith("A PDF cannot hold tracked changes")
    )
    answer = client.get(f"/v1/contracts/{review['id']}/word")
    assert (answer.status_code, "PDF" in answer.json()["detail"]) == (409, True)


def test_a_review_survives_the_loss_of_its_file(client, tmp_path):
    review = uploaded(client)
    (path,) = (tmp_path / "contracts" / "files").iterdir()
    kept = path.read_bytes()
    for content in (word_file(paragraph("Another text.")), b"damaged", None):
        path.unlink() if content is None else path.write_bytes(content)
        after = client.get(f"/v1/contracts/{review['id']}").json()
        assert "Upload it again" in after["file"]["problem"]
        assert len(after["clauses"]) == 4
        assert upload(client, kept).json()["id"] == review["id"]
        assert client.get(f"/v1/contracts/{review['id']}").json()["file"]["problem"] == ""


def test_a_change_that_is_only_a_comment_is_announced(client):
    foreign = '<w:ins w:id="1" w:author="Other" w:date="2026-01-01T00:00:00Z">'
    law = LAW.replace("Ohio", f"</w:t></w:r>{foreign}<w:r><w:t>Ohio</w:t></w:r></w:ins><w:r><w:t>")
    review = uploaded(client, word_file(paragraph(law)))
    suggestion = clause_of(review, "Governing Law")["suggestion"]
    assert "gets a comment" in suggestion["hints"][0]


# ============= Store =============


def test_decisions_from_before_there_were_edits_stay(tmp_path):
    path = tmp_path / "contracts.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(MIGRATION_LIST[0])
        connection.execute("PRAGMA user_version = 1")
        document = read_contract(word_file(paragraph("Text")), 1_000, 1).model_dump_json()
        connection.execute(
            "INSERT INTO contracts (id, name, sha256, uploaded_utc, reader_version, document_json,"
            " model_sha256) VALUES ('c', 'a.docx', '1', 'x', 1, ?, 'm')",
            (document,),
        )
        for clause, choice in (("Law", "no_change"), ("Audit", "change")):
            connection.execute(
                "INSERT INTO decisions (contract_id, clause, choice, note, outcome, model_sha256,"
                " playbook_version, playbook_sha256, decided_utc)"
                " VALUES ('c', ?, ?, 'n', 'standard', 'm', 1, 'p', 'x')",
                (clause, choice),
            )
    connection.close()
    store = ContractStore(tmp_path)
    decision_dict = store.decisions("c")
    assert decision_dict["Law"].choice == Choice.REJECT
    assert decision_dict["Audit"].choice == Choice.CHANGE
    # a wish for a change without any words has to be decided again
    assert store.contracts(["Law", "Audit"], "p")[0].decided == 1
