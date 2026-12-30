"""Unit tests for whose right or duty a passage states: the usual forms of a sentence, the names of
the parties, and everything that has to stay unclear."""

import time

import pytest

from meridian.contracts.parties import Parties, all_names
from meridian.contracts.rights import READER_DICT, PartyNames, Side, read_side

pytestmark = pytest.mark.unit

NAMES = PartyNames(("Customer", "BigCo"), ("Supplier",))
WE, THEY, BOTH = Side.WE, Side.THEY, Side.BOTH


# ============= Forms of a sentence =============


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Customer may terminate this Agreement at any time by notice to Supplier.", WE),
        ("This Agreement may be terminated by Supplier for any reason.", THEY),
        ("Supplier shall have the right, at its own option, to terminate this Agreement.", THEY),
        # the one after "to" does nothing
        ("Upon sixty days' notice to Customer, Supplier may cancel this Agreement.", THEY),
        ("Either party may terminate this Agreement without cause.", BOTH),
        ("Customer or Supplier may terminate this Agreement.", BOTH),
        ("Customer may terminate this Agreement. Supplier may terminate it as well.", BOTH),
        ("Each of the Buyer and Supplier may terminate this Agreement.", BOTH),
        ("(b) by either party with ninety days' notice", BOTH),
        ("until Supplier gives Customer written notice of termination", THEY),
        ("This Agreement ends on 31 December.", None),
        ("The bank may terminate this Agreement.", None),
        ("Supplier may not terminate this Agreement.", None),
        # a new sentence can start with a name
        ("Neither party pays for that. Supplier may terminate this Agreement.", THEY),
    ],
)  # fmt: skip
def test_who_may_end_the_contract(text, expected):
    assert read_side("who may end the contract", text, NAMES) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Supplier may not assign this Agreement without the consent of Customer.", THEY),
        ("Neither party may assign this Agreement without the consent of the other party.", BOTH),
        ("This Agreement may not be assigned by Customer without Supplier's consent.", WE),
        # who has to be asked tells who is bound
        ("This Agreement may not be assigned without the prior consent of Supplier.", WE),
        ("This Agreement cannot be transferred without the consent of the other party.", BOTH),
        ("Neither this Agreement nor any right under it may be assigned by either party.", BOTH),
        ("Customer may assign this Agreement only with the prior consent of Supplier.", WE),
        ("This Agreement is not assignable by Supplier without consent by Customer.", THEY),
        ("Customer may assign this Agreement to an affiliate without consent.", None),
        ("Any assignment without consent is void.", None),
        ("Supplier shall not subcontract its work.", None),
        ("Supplier shall not transfer its warehouse without the consent of Customer.", None),
        # somebody else is bound, and here somebody has to assign
        ("This Agreement may not be assigned by the Broker without consent of Supplier.", None),
        ("On a sale, Supplier is required to assign this Agreement to the buyer.", None),
    ],
)
def test_who_needs_consent_to_assign(text, expected):
    assert read_side("who needs consent to assign", text, NAMES) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Supplier's total liability will not exceed the fees paid in twelve months.", THEY),
        ("IN NO EVENT SHALL CUSTOMER'S LIABILITY EXCEED $100,000.", WE),
        ("Each party's liability is limited to the amounts paid under this Agreement.", BOTH),
        ("In no event will either party be liable for more than $1,000,000.", BOTH),
        ("The liability of Supplier is limited to the fees paid.", THEY),
        ("Neither party is liable for lost data. Customer's liability is limited to $5.", WE),
        # kinds of damages are no cap
        ("Neither party is liable for lost profits or indirect damages.", None),
        ("Supplier disclaims all liability, including but not limited to legal fees.", None),
        ("Supplier's liability is limited to the repair or a refund of the price.", None),
        ("Supplier's liability under this Section 11 will not exceed $150,000.", None),
        ("Supplier's liability per occurrence under Section 7 will not exceed $5,000.", None),
        ("Each party's liability, except under Section 7, is limited to the fees paid.", BOTH),
        ("The liability under this section is limited to the fees paid.", None),
    ],
)
def test_whose_liability_is_capped(text, expected):
    assert read_side("whose liability is capped", text, NAMES) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Customer may audit the books of Supplier once a year.", WE),
        ("Supplier shall give Customer access to its records for an audit.", WE),
        ("Customer shall permit Supplier and its auditors to inspect its records.", THEY),
        ("Such records are open for inspection by Supplier.", THEY),
        ("The records may be audited by an accountant appointed by Customer.", WE),
        ("Supplier, at its own cost and with ten days' notice, may examine the records.", THEY),
        ("Each party may inspect the records of the other.", BOTH),
        ("At BigCo's request, Supplier will make its records available to BigCo for review.", WE),
        # to announce an audit or to pay for it is no access
        ("Supplier shall give Customer ten days' notice of every audit.", None),
        ("The cost of the audit is borne by Customer.", None),
        ("If an audit reveals an underpayment by Customer, it pays the difference.", None),
        ("The records are audited once a year.", None),
        ("Customer shall furnish Supplier with annual audits of its accounts.", None),
        ("Customer may visit the site and shall have access to the online portal.", None),
        ("The regulator may inspect the premises.", None),
    ],
)
def test_who_may_audit(text, expected):
    assert read_side("who may audit", text, NAMES) == expected


@pytest.mark.parametrize(
    ("question", "text", "expected"),
    [
        ("who has to insure", "Supplier shall, at its own cost, maintain insurance.", THEY),
        ("who has to insure", "Customer agrees to obtain insurance for the machines.", WE),
        ("who has to insure", "Each party will carry the insurance that is usual.", BOTH),
        ("who has to insure", "The insurance covers fire and theft.", None),
        ("who may renew", "This Agreement renews automatically for one year.", BOTH),
        ("who may renew", "The term can be extended by mutual agreement.", BOTH),
        ("who may renew", "Customer may renew this Agreement for two more years.", WE),
        ("who may renew", "At Supplier's option, the term is extended by three years.", THEY),
        ("who may renew", "Customer then has the option to renew it for five years.", WE),
        (
            "who may renew",
            "If Supplier notifies Customer of its wish to renew, the term is "
            "automatically extended.",
            THEY,
        ),
        ("who may renew", "At its option, the term will be extended by five years.", None),
        ("who may renew", "Its term will renew unless Customer elects not to renew it.", BOTH),
        (
            "who may renew",
            "If Customer fails to notify Supplier, it will automatically renew.",
            BOTH,
        ),
        ("who may renew", "The term is three years.", None),
        ("against", "It renews unless either party gives sixty days' notice.", BOTH),
        ("against", "It renews unless Customer notifies Supplier in writing.", WE),
        ("against", "Supplier shall give six months' notice of non-renewal.", THEY),
        ("against", "It ends unless notice is given sixty days before the end of the term.", BOTH),
        ("against", "The term is one year.", None),
        # this one ends the contract at any time
        ("against", "Either party may end it with sixty days' written notice.", None),
    ],
)
def test_who_insures_renews_and_gives_notice(question, text, expected):
    whole = "who gives notice against a renewal" if question == "against" else question
    assert read_side(whole, text, NAMES) == expected


# ============= Names =============


def test_a_name_inside_of_other_words_is_no_party():
    for text in (
        "Customer Data may be audited.",
        "The customers may audit Supplier's shop.",
        "Customer-owned tools may inspect themselves.",
    ):
        assert read_side("who may audit", text, NAMES) is None


def test_without_names_only_a_right_of_both_can_be_read():
    names = PartyNames()
    assert read_side("who may audit", "Customer may audit Supplier.", names) is None
    assert read_side("who may audit", "Either party may audit the other.", names) == BOTH


def test_a_pronoun_is_no_name():
    names = PartyNames(("You",), ("We",))
    assert read_side("who may audit", "We may audit you.", names) is None


def test_a_definition_gives_one_party_several_names():
    text = (
        'BIGCO INC. (the "Client", "BigCo", or "Owner") and SmallCo (the \u201cVendor\u201d or '
        '\u201cSmallCo\u201d), each a "Party". The parties ("Client" and "Vendor") agree.'
    )
    names = all_names(text, Parties("the Client", "Vendor"))
    assert names == PartyNames(("Client", "BigCo", "Owner"), ("Vendor", "SmallCo"))
    assert read_side("who may audit", "BigCo may audit SmallCo.", names) == WE
    assert all_names(text, Parties("", "Vendor")).we == ()


# ============= Text that is not kind =============


@pytest.mark.parametrize(
    "part",
    [
        "Customer, ", "Customer shall give ", "Customer may, ", "neither ", "by Supplier ",
        "Customer and ", "Supplier shall permit Customer to audit ", "not assigned ", "(",
        "liability of Supplier exceed ", "either of Customer or ", "Customer's right ",
        "\ue000 may ", "notice of ", "a party (", "terminated ",
    ],
)  # fmt: skip
def test_a_hostile_passage_is_read_in_time(part):
    text = part * (20_000 // len(part))
    start = time.perf_counter()
    for question in READER_DICT:
        read_side(question, text, NAMES)
    assert time.perf_counter() - start < 2.0
