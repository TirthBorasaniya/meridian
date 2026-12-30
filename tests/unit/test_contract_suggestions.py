"""Unit tests for suggested edits: the names of the parties, the words and place of a suggestion,
and the way from a suggestion through a decision to the Word file."""

import sqlite3

import pytest

from meridian.common.config import load_config
from meridian.contracts.document import read_contract
from meridian.contracts.edits import segments_of
from meridian.contracts.findings import Finding, Place, State
from meridian.contracts.parties import Parties, acting_names, fill_names, guess_parties, needs_names
from meridian.contracts.playbook import Playbook, Position, check
from meridian.contracts.review import Choice
from meridian.contracts.rights import PartyNames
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


NAMES = PartyNames(("Customer",), ("Supplier",))


def proposal_for(
    book: Playbook, clause: str, data: bytes, *quote_list: str, o_sure=True, names=NAMES
):
    """Return the text of a contract and the proposal for a clause with these passages."""
    document = read_contract(data, 100_000, 10)
    place_list = []
    for quote in quote_list:
        assert document.text.count(quote) == 1
        start = document.text.index(quote)
        place_list.append(Place(start, start + len(quote), o_sure))
    state = (State.FOUND if o_sure else State.UNSURE) if place_list else State.NOT_FOUND
    position, finding = book.position_for(clause), Finding(clause, state, tuple(place_list))
    verdict = check(position, finding, document.text)
    proposal = propose(position, finding, verdict, document, names)
    assert isinstance(proposal, Proposal)
    return document.text, proposal


def test_a_value_outside_the_standard_is_all_that_changes(playbook):
    quote = "Customer gives notice ninety (90) days before the end of the term."
    text, proposal = proposal_for(
        playbook,
        "Notice Period To Terminate Renewal",
        word_file(paragraph(f"Renewal. {quote} Thanks.")),
        quote,
    )
    assert proposal.o_suggested
    assert text[proposal.edit.start : proposal.edit.end] == quote
    assert proposal.edit.text == "Customer gives notice sixty (60) days before the end of the term."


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
        "The change applies to both parties.",
        "The paragraph also says 3 months in another place. Check whether that has to change too.",
    )
    quote = "The laws of Texas apply, and the courts of Austin, Texas have jurisdiction."
    _, proposal = proposal_for(playbook, "Governing Law", word_file(paragraph(quote)), quote)
    assert "also says Texas in another place" in proposal.hint_list[0]


def test_the_law_of_another_country_gives_way_to_the_approved_wording(playbook):
    quote = "This contract is governed by the laws of England."
    _, proposal = proposal_for(playbook, "Governing Law", word_file(paragraph(quote)), quote)
    assert proposal.o_suggested
    assert proposal.edit.text == playbook.position_for("Governing Law").wording
    # the wording would strike what else is settled there
    quote = "The laws of England apply, and Supplier accepts the courts of London."
    _, proposal = proposal_for(playbook, "Governing Law", word_file(paragraph(quote)), quote)
    assert not proposal.o_suggested
    assert "settles more than the law" in proposal.refusal


def test_what_meets_the_standard_or_is_unsure_gets_no_suggestion(playbook):
    quote = "The laws of Delaware apply."
    data = word_file(paragraph(quote))
    for o_sure in (True, False):
        _, proposal = proposal_for(playbook, "Governing Law", data, quote, o_sure=o_sure)
        assert (proposal.o_suggested, proposal.refusal) == (False, "")
        # a change of the reviewer starts from the words of the contract
        assert proposal.edit.text == quote


# ============= Whose right it is =============

# per clause type a passage for each side; our wording is offered where the last value is true
SIDE_LIST = [
    ("Termination For Convenience", "Supplier may terminate this Agreement at any time.", True),
    ("Termination For Convenience", "Either party may terminate it with 90 days' notice.", True),
    ("Termination For Convenience", "Customer may terminate it with six months' notice.", True),
    ("Termination For Convenience", "Customer may terminate it with ten days' notice.", False),
    ("Termination For Convenience", "Either party may terminate it with 30 days' notice.", False),
    ("Termination For Convenience", "Customer may terminate this Agreement at any time.", False),
    ("Anti-Assignment", "Customer may not assign it without Supplier's consent.", True),
    ("Anti-Assignment", "Neither party may assign it without consent.", True),
    ("Anti-Assignment", "Supplier may not assign it without Customer's consent.", False),
    ("Cap On Liability", "Supplier's liability will not exceed the fees of one year.", True),
    ("Cap On Liability", "Each party's liability will not exceed the fees of one year.", True),
    ("Cap On Liability", "Customer's liability will not exceed the fees of one year.", False),
    ("Cap On Liability", "Neither party is liable for lost profits.", False),
    ("Audit Rights", "Supplier may audit the records of Customer.", True),
    ("Audit Rights", "Each party may audit the other.", True),
    ("Audit Rights", "Customer may audit the records of Supplier.", False),
    ("Audit Rights", "An audit takes place once a year.", False),
    ("Insurance", "Customer shall maintain insurance.", True),
    ("Insurance", "Each party shall maintain insurance.", True),
    ("Insurance", "Supplier shall maintain insurance.", False),
]


@pytest.mark.parametrize(("clause", "quote", "o_offered"), SIDE_LIST)
def test_our_wording_is_offered_only_where_it_helps_us(playbook, clause, quote, o_offered):
    text, proposal = proposal_for(
        playbook, clause, word_file(paragraph(f"First. {quote} Last.")), quote
    )
    edit = proposal.edit
    assert proposal.o_suggested == o_offered
    if o_offered:
        # it stands behind the passage, and no word of the contract is struck
        assert edit.text == f"{quote} {playbook.position_for(clause).wording}"
        assert [item.kind for item in segments_of(quote, edit.text)] == ["kept", "inserted"]
    else:
        assert edit.text == text[edit.start : edit.end] == quote
        assert proposal.refusal


def test_the_reason_tells_what_is_not_clear(playbook):
    quote = "The records are audited once a year."
    data = word_file(paragraph(quote))
    _, proposal = proposal_for(playbook, "Audit Rights", data, quote)
    assert proposal.refusal == ("It is not clear who may audit here, so nothing is offered.")
    _, proposal = proposal_for(playbook, "Audit Rights", data, quote, names=PartyNames())
    assert proposal.refusal.startswith("Enter the names of the parties at the top.")


@pytest.mark.parametrize(
    ("clause", "quote", "reason"),
    [
        # a longer renewal and a longer notice can also be good for us
        ("Renewal Term", "Customer may renew it for an additional three (3) years.", "our choice"),
        ("Notice Period To Terminate Renewal",
         "Supplier may stop the renewal with 180 days' notice.", "worse for us"),
        ("Renewal Term", "It is extended by an additional three (3) years.", "who may renew"),
        ("Renewal Term", "It renews automatically.", "one clear length"),
        ("Renewal Term", "It renews for additional five (5) year terms, until one party gives "
         "notice before the end of such five-year term.", "says 5 years in another way"),
        # shorter, it would also shorten our own warning
        ("Notice Period To Terminate Renewal", "Either party may end it with 120 days' notice.",
         "who gives notice against a renewal"),
    ],
)  # fmt: skip
def test_a_value_changes_only_where_that_helps_us(playbook, clause, quote, reason):
    _, proposal = proposal_for(playbook, clause, word_file(paragraph(quote)), quote)
    assert not proposal.o_suggested
    assert proposal.edit.text == quote
    assert reason in proposal.refusal


def test_a_wording_goes_behind_the_sentence_that_a_passage_is_part_of(playbook):
    rest = "but Acme, Inc. can demand 60 days of notice."
    whole = f"General. Customer shall not assign it without consent, {rest} More follows."
    text, proposal = proposal_for(
        playbook, "Anti-Assignment", word_file(paragraph(whole)), "not assign it without consent"
    )
    # the passage alone does not say who is bound
    assert proposal.o_suggested
    old, added = proposal.edit.text.split(rest)
    assert text[proposal.edit.start : proposal.edit.end] == old + rest
    assert added == f" {playbook.position_for('Anti-Assignment').wording}"


def test_a_wording_goes_behind_the_last_item_of_a_list(playbook):
    item_list = ["Customer shall maintain:", "insurance for fire;", "insurance for theft."]
    data = word_file("".join(paragraph(item) for item in item_list) + paragraph("Other"))
    quote = "Customer shall maintain:\n\ninsurance for fire;"
    text, proposal = proposal_for(playbook, "Insurance", data, quote)
    assert text[proposal.edit.start : proposal.edit.end] == "insurance for theft."
    assert proposal.o_suggested
    data = word_file(paragraph("Customer shall maintain insurance for fire;") + paragraph("and."))
    quote = "Customer shall maintain insurance for fire;"
    text, proposal = proposal_for(playbook, "Insurance", data, quote)
    assert text[proposal.edit.start : proposal.edit.end] == "and."
    data = word_file(paragraph(quote) + paragraph("other;"))
    _, proposal = proposal_for(playbook, "Insurance", data, quote)
    assert "a list without an end" in proposal.refusal


def test_the_cap_of_the_other_party_is_found_behind_a_passage_that_ends_early(playbook):
    start = "Supplier is not liable for lost profits"
    theirs = f"{start}, and its liability to Customer will not exceed the fees of one year."
    ours = "The liability of Customer will not exceed the fees of one year."
    theirs = theirs.replace("its liability", "the liability of Supplier")
    data = word_file(paragraph(ours) + paragraph(f"{theirs} More follows."))
    text, proposal = proposal_for(playbook, "Cap On Liability", data, ours, start)
    assert text[proposal.edit.start : proposal.edit.end] == theirs
    assert "For {they}, this cap is at least" in proposal.edit.text
    # the next sentence is another matter
    data = word_file(paragraph(f"{start}. {ours}"))
    _, proposal = proposal_for(playbook, "Cap On Liability", data, start)
    assert "names no amount as a cap" in proposal.refusal


def test_our_right_elsewhere_keeps_our_wording_away(playbook):
    theirs, ours = (
        "Supplier may terminate it at any time.",
        "Customer may terminate it with five days' notice.",
    )
    data = word_file(paragraph(theirs) + paragraph(ours))
    _, proposal = proposal_for(playbook, "Termination For Convenience", data, theirs, ours)
    assert "already end the contract" in proposal.refusal
    # an audit of us is limited, also where we may audit them in another place
    theirs, ours = "Supplier may audit Customer.", "Customer may audit Supplier at any time."
    data = word_file(paragraph(theirs) + paragraph(ours))
    text, proposal = proposal_for(playbook, "Audit Rights", data, theirs, ours)
    assert proposal.o_suggested
    assert text[proposal.edit.start : proposal.edit.end] == theirs


# ============= Clauses that are missing =============


def test_a_missing_clause_is_proposed_only_where_the_playbook_asks(playbook):
    data = word_file(numbered("Fees", 0) + numbered("General", 0) + numbered("Notices.", 1))
    text, law = proposal_for(playbook, "Governing Law", data)
    assert law.o_suggested and law.edit.o_paragraph
    assert law.edit.text.startswith("Governing law. This Agreement is governed by")
    assert text[: law.edit.end].endswith("Notices.")
    _, insurance = proposal_for(playbook, "Insurance", data)
    assert (insurance.o_suggested, insurance.o_ready) == (False, True)
    assert insurance.edit.text.startswith("Insurance. In addition to any other cover")
    # a new clause about audits or caps would only bring them up
    for clause in ("Audit Rights", "Cap On Liability", "Renewal Term"):
        _, proposal = proposal_for(playbook, clause, data)
        assert (proposal.o_suggested, proposal.o_ready) == (False, False)
        assert proposal.edit.text == f"{playbook.position_for(clause).title}."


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
    place = law["suggestion"]
    assert law["target"] == {name: place[name] for name in law["target"]}
    assert place["where"] == "Section 1.1"
    paragraph_text = "".join(piece["text"] for piece in review["paragraphs"][1]["pieces"])
    assert (place["paragraph"], place["new_paragraph"]) == (1, False)
    kept = "".join(item["text"] for item in place["segments"] if item["kind"] != "inserted")
    assert paragraph_text[place["start"] :] == kept == LAW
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
    assert "Governing law (playbook version 3)" in comments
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


def test_changes_in_one_passage_go_into_the_file_together(client):
    review = uploaded(client)
    for clause in ("Renewal Term", "Notice Period To Terminate Renewal"):
        words = clause_of(review, clause)["suggestion"]["text"]
        assert decide(client, review["id"], clause, Choice.ACCEPT, words).status_code == 201
    text = open_word(client.get(f"/v1/contracts/{review['id']}/word").content).document.text
    assert "for twelve (12) month terms unless notice is given sixty (60) days before." in text


def test_our_wording_reaches_the_file_behind_the_passage(open_client):
    duty = "Customer shall maintain insurance for the machines."
    client = open_client(FakeClauseModel({"Insurance": sentences_with("insurance")}))
    review = uploaded(client, word_file(paragraph(f"{duty} It is in dollars.") + paragraph(ACTS)))
    insurance = clause_of(review, "Insurance")
    assert insurance["offer"] == insurance["suggestion"]["text"]
    assert [item["kind"] for item in insurance["suggestion"]["segments"]] == ["kept", "inserted"]
    decide(client, review["id"], "Insurance", Choice.ACCEPT, insurance["offer"])
    answer = client.get(f"/v1/contracts/{review['id']}/word")
    word = open_word(answer.content)
    text = word.document.text
    assert f"{duty} In addition to any other cover in this Agreement, Acme will" in text
    # nothing of the contract is struck
    assert b"<w:del " not in word.package.read("word/document.xml")

    # with the names the other way round, the duty is theirs, and our wording has no place there
    url = f"/v1/contracts/{review['id']}/parties"
    after = client.put(url, json={"we": "Acme", "they": "Customer"}).json()
    insurance = clause_of(after, "Insurance")
    assert (insurance["suggestion"], insurance["offer"]) == (None, "")
    assert insurance["refusal"].startswith("The supplier has to insure already.")
    assert insurance["decision"]["outdated"]
    assert (after["file"]["changes"], after["open"]) == (0, 4)
    assert client.get("/v1/contracts").json()["contracts"][0]["open"] == 4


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
