"""Read whose right or duty a passage states: ours, that of the other party, or both.

A wording that protects us in one contract can take a right away from us in the next one, so nothing
is offered before this is known. The reader knows the usual forms of a sentence, such as "Customer
may audit" and "Supplier shall give Customer access". Any other form counts as not clear.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from meridian.contracts.values import flat

# ============= Types =============


class Side(StrEnum):
    """Whose right or duty it is."""

    WE = "we"
    THEY = "they"
    BOTH = "both"


# what a passage can say about the sides, in words that also explain it to a reviewer
Question = Literal[
    "who may end the contract",
    "who needs consent to assign",
    "whose liability is capped",
    "who may audit",
    "who has to insure",
    "who may renew",
    "who gives notice against a renewal",
]


@dataclass(frozen=True)
class PartyNames:
    """Every name that a contract uses for us and for the other party."""

    we: tuple[str, ...] = ()
    they: tuple[str, ...] = ()


@dataclass(frozen=True)
class Act:
    """Somebody who may, shall, or may not do something, and the words that say what."""

    side_set: frozenset[Side]
    kind: Literal["may", "shall", "not"]
    words: str


# ============= Parties =============

# one character stands for every mention of a party, so that a pattern can speak of parties
WE, THEY, EACH, NEITHER, OTHER = "\ue000", "\ue001", "\ue002", "\ue003", "\ue004"
PARTY = f"[{WE}{THEY}{EACH}{NEITHER}]"
MARK_PATTERN = re.compile(f"[{WE}-{OTHER}]")
TWO_SIDES = frozenset({Side.WE, Side.THEY})
SIDE_DICT = {
    WE: frozenset({Side.WE}),
    THEY: frozenset({Side.THEY}),
    EACH: TWO_SIDES,
    NEITHER: TWO_SIDES,
}
COMPANY_FORM = (
    r"(?:,? (?:inc|llc|l\.l\.c|ltd|limited|corp|corporation|gmbh|plc|ag|b\.v|n\.v|s\.a)\b\.?)?"
)
PRONOUN_SET = {"we", "us", "our", "you", "your"}
PARTIES = r"(?:part(?:y|ies)|participants?)(?: hereto| to this agreement)?"
# somebody who audits or ends a contract can be either party, and the audited one is the other
ACTING = r"(?:audit|inspect|terminat|assign|request|notify|renew|extend|cancel)\w*ing"
# in this order, because "the other party" also ends with "party"
MENTION_LIST = [
    (OTHER, rf"the (?:others?|remaining|audited|inspected|non-?\w+ing)(?: {PARTIES})?"),
    (NEITHER, rf"(?:neither|no|none)(?: of)?(?: the)? {PARTIES}"),
    (EACH, rf"(?:either|each|any|both|one|a|all|such|the(?: {ACTING})?)(?: of)?(?: the)?"
           rf" {PARTIES}"),
]  # fmt: skip
PAIR = rf"(?:{WE},? (?:and|or|and/or|nor) {THEY}|{THEY},? (?:and|or|and/or|nor) {WE})"
PAIR_PATTERN = re.compile(
    rf"(?P<neither>neither )?(?:either |each of |both |any of )?{PAIR}", re.IGNORECASE
)
# "either you or Supplier": the other party under a name that is not known
HALF_PAIR_PATTERN = re.compile(
    rf"\b(?P<first>neither|either|each of|both)(?: the)? (?:[\w.&'-]+ ){{1,4}}(?:and|or|nor)"
    rf"(?: the)? [{WE}{THEY}]|\b(?P<second>neither|either|each of|both) [{WE}{THEY}]"
    rf" (?:and|or|nor)(?: the)? [\w.&'-]+",
    re.IGNORECASE,
)


def _mark_name(text: str, mark: str, name_list: Sequence[str]) -> str:
    """Return a text with a character in place of every mention of one party by name."""
    core_list = [re.sub(r"^the ", "", name, flags=re.IGNORECASE) for name in name_list]
    # "you" and "we" change their form in a sentence, and no wording could use them
    core_list = [name for name in core_list if name and name.lower() not in PRONOUN_SET]
    core_list.sort(key=len, reverse=True)
    if not core_list:
        return text
    any_name = "|".join(re.escape(name.replace("\u2019", "'")) for name in core_list)
    pattern = re.compile(
        rf"(?<![\w-])(?:the |such )?(?P<name>{any_name})(?![\w-]){COMPANY_FORM}", re.IGNORECASE
    )
    # the "customers" of somebody are no party
    return pattern.sub(lambda match: mark if match["name"][0].isupper() else match.group(), text)


def _mark_parties(text: str, names: PartyNames) -> str:
    """Return a flat text with a character in place of every mention of a party."""
    text = MARK_PATTERN.sub(" ", flat(text)).replace("\u2019", "'")
    text = _mark_name(_mark_name(text, WE, names.we), THEY, names.they)
    text = PAIR_PATTERN.sub(lambda match: NEITHER if match["neither"] else EACH, text)
    text = HALF_PAIR_PATTERN.sub(
        lambda match: NEITHER if (match["first"] or match["second"]).lower() == "neither" else EACH,
        text,
    )
    for mark, pattern in MENTION_LIST:
        text = re.sub(rf"\b{pattern}\b", mark, text, flags=re.IGNORECASE)
    return text


# ============= Sentences =============

# not after "Inc." or "No.", and not inside of "15.1"
SENTENCE_PATTERN = re.compile(
    rf"(?<!\b[A-Z])(?<!\bNo)(?<!\bInc)(?<!\bLtd)(?<=[.;])\s+(?=\W?[\w{WE}-{OTHER}])"
)
PEOPLE = (
    r"(?:auditors?|accountants?|representatives?|agents?|designees?|nominees?|personnel|employees"
    r"|affiliates?)"
)
# what can stand between a party and its verb, such as "and its auditors" or ", at its own cost,"
BESIDE = (
    rf"(?:'s (?:[\w-]+ ){{0,3}}{PEOPLE})?"
    rf"(?:,? (?:and|or|and/or|through|by|giving)\b[^{WE}-{OTHER}]{{0,200}}?)?"
    r"(?: ?\([^)]{0,200}\))?(?:,.{0,200}?,)?(?: ?\([^)]{0,200}\))?"
)
EXTRA = r"(?:also |further |then |hereby |at all times |only |each |both )*"
NOT = (
    r"(?:may|shall|will|must|can|does|do|is|are)(?: not|not)|cannot|agrees? not to"
    r"|(?:(?:shall|will) )?(?:has|have) no (?:right|ability|power|authority)"
)
MAY = (
    rf"may|can|(?:(?:shall|will) )?{EXTRA}(?:has|have|retains?|reserves?) (?:[\w-]+ ){{0,4}}?"
    rf"(?:rights?|option|ability|opportunity|authority|access)"
    rf"|(?:is|are|shall be|will be) {EXTRA}(?:entitled|permitted|allowed|authori[sz]ed)"
)
SHALL = r"shall|will|must|agrees?|covenants?|undertakes?|(?:is|are) (?:required|obligated|obliged)"
ACT_PATTERN = re.compile(
    rf"(?<!\bto )(?<!\bof )(?<!\bby )(?<!\bfrom )(?<!\bwith )(?<!\bfor )(?<!\bagainst )"
    rf"(?P<who>{PARTY}){BESIDE} {EXTRA}(?:(?P<not>{NOT})|(?P<may>{MAY})|(?P<shall>{SHALL}))\b",
    re.IGNORECASE,
)


def _acts(sentence: str) -> list[Act]:
    """Return who may, shall, or may not do something in a sentence."""
    match_list = list(ACT_PATTERN.finditer(sentence))
    # what a party does ends where the next one starts to do something
    end_list = [match.start() for match in match_list[1:]] + [len(sentence)]
    act_list = []
    for match, end in zip(match_list, end_list, strict=False):
        o_not = match["not"] is not None or match["who"] == NEITHER
        kind: Literal["may", "shall", "not"] = (
            "not" if o_not else "may" if match["may"] is not None else "shall"
        )
        start = match.start("not" if match["not"] else "may" if match["may"] else "shall")
        act_list.append(Act(SIDE_DICT[match["who"]], kind, sentence[start:end]))
    return act_list


def _has(pattern: str, text: str) -> bool:
    """Return whether a text has words, in any case."""
    return re.search(rf"\b(?:{pattern})\b", text, re.IGNORECASE) is not None


def _named(pattern: str, sentence: str) -> frozenset[Side]:
    """Return the sides that stand at `{who}` in a pattern."""
    compiled = re.compile(pattern.replace("{who}", f"(?P<who>{PARTY})"), re.IGNORECASE)
    return frozenset().union(*(SIDE_DICT[match["who"]] for match in compiled.finditer(sentence)))


def _others(side_set: frozenset[Side]) -> frozenset[Side]:
    """Return the other side of each side."""
    return frozenset(Side.THEY if side == Side.WE else Side.WE for side in side_set)


# ============= Questions =============

# "by the Customer", also as "by an auditor appointed by the Customer"
BY = r"by (?:\(?\w\)? )?(?:an? [\w -]{0,60}(?:appointed|selected|designated|engaged) by )?{who}"


def _enders(sentence: str) -> frozenset[Side]:
    """Who may end the contract."""
    side_set = _named(rf"\b(?:terminat\w+|cancell?\w+|revoked)\b.{{0,200}}?\b{BY}", sentence)
    side_set |= _named(r"^\W*(?:\w\) )?by {who}", sentence)
    side_set |= _named(r"{who} giv(?:es|ing)\b.{0,200}?\bterminat", sentence)
    side_set |= _named(r"{who} (?:informs|notifies)\b.{0,200}?\bterminat", sentence)
    for act in _acts(sentence):
        if act.kind == "may" and _has("terminate|cancel|end|revoke|withdraw", act.words):
            side_set |= act.side_set
    return side_set


ASSIGNED = r"(?:assigned|transferred|assignable|transferable)"
# what is assigned, and not a building or a network
CONTRACT = (
    r"agreements?|contracts?|rights?|obligations?|duties|interests?|licen[cs]es?|benefits?|it"
    r"|hereunder|terms"
)


def _bound(sentence: str) -> frozenset[Side]:
    """Who needs consent to assign."""
    side_set: frozenset[Side] = frozenset()
    for act in _acts(sentence):
        found = re.search(r"\b(?:assign|transfer)\b", act.words, re.IGNORECASE)
        if found is None or not _has(CONTRACT, act.words[found.end() :][:200]):
            continue
        if act.kind == "shall":
            # "is required to assign it to the buyer" can protect us, and our wording forbids it
            return frozenset()
        # "may assign it with the consent of Supplier" is no freedom
        o_asks = _has(r"(?:with|upon|after|subject to)\b.{0,60}?\bconsent", act.words)
        if act.kind == "not" or (act.kind == "may" and o_asks):
            side_set |= act.side_set
    refused = re.search(
        rf"\b(?:not|cannot|neither|no|nor)\b.{{0,300}}?\b{ASSIGNED}\b", sentence, re.IGNORECASE
    )
    if refused:
        rest = sentence[refused.end() :]
        # somebody else needs the consent, or the other party under a name that is not known
        if re.search(r"^[^.]{0,200}?\bby (?:the )?(?!operation|law|merger)[A-Z][a-z]", rest):
            return side_set
        # "by Supplier" tells who is bound, and "consent by Customer" who is asked
        side_set |= _named(rf"^(?:(?!consent|approv).){{0,200}}?\b{BY}", rest)
        asked_other = rf"\bconsent (?:of|from|by) {OTHER}|{OTHER}'s? [\w ]{{0,40}}\bconsent\b"
        if not side_set and re.search(asked_other, rest, re.IGNORECASE):
            return TWO_SIDES
        if not side_set:
            asked = _named(r"\bconsent (?:of|from|by) {who}", rest)
            side_set = _others(asked | _named(r"{who}'s? [\w ]{0,40}\bconsent\b", rest))
    return side_set


AMOUNT = (
    r"(?:fees|amounts?|sums?|payments?|compensation|price|charges|consideration|dollars?|revenue"
    r"|usd|eur|gbp)\b|[$\u20ac\u00a3]\s?[\d\[*]"
)
CAP = (
    r"\b(?:exceed|in excess of|greater than|more than|(?<!not )limited to|up to|maximum of)\b"
    r"(?!.{0,60}?\b(?:replac|repair|re-?perform|correct))"
    rf".{{0,250}}?(?:\b{AMOUNT})"
)
# the cap of one section says nothing about the rest
PART_PATTERN = re.compile(
    r"\bliabilit\w+ (?:[\w-]+ ){0,8}?under (?:this |the )?(?:section|article|paragraph|clause)\b",
    re.IGNORECASE,
)


def names_cap(text: str) -> bool:
    """Return whether a passage names an amount as a limit, and not only kinds of damages."""
    line = flat(text)
    return re.search(CAP, line, re.IGNORECASE) is not None and not PART_PATTERN.search(line)


def _capped(sentence: str) -> frozenset[Side]:
    """Whose liability is capped."""
    if not names_cap(sentence):
        return frozenset()
    liability = r"(?:liabilit(?:y|ies)|responsibility)\b"
    side_set = _named(rf"{{who}}'?s? (?:[\w,-]+ ){{0,8}}?{liability}.{{0,600}}?{CAP}", sentence)
    side_set |= _named(rf"\b{liability} of {{who}}.{{0,600}}?{CAP}", sentence)
    side_set |= _named(
        rf"\b(?:shall|will|may|can) {{who}} (?:[\w,-]+ ){{0,6}}?(?:liable|responsible)\b"
        rf".{{0,600}}?{CAP}",
        sentence,
    )
    for act in _acts(sentence):
        if _has("liable|responsible", act.words[:80]) and re.search(CAP, act.words, re.I):
            side_set |= act.side_set
    return side_set


AUDIT = r"audit|inspect|examine|review"
RECORDS = (
    r"records?|books?|accounts|documents?|documentation|facilit\w+|premises|personnel|offices?"
)
AUDITS = r"audits?|inspections?|examinations?|reviews?"
CONDUCT = r"conduct|perform|make|carry out|undertake|request|cause|have|exercise|appoint|engage"
# "allow an audit" gives a right, and "furnish annual audits" gives only paper
PERMIT = r"permit|allow|enable"
HAND = r"make|provide|give|grant|afford|furnish"


def _auditors(sentence: str) -> frozenset[Side]:
    """Who may audit."""
    seen = rf"(?:audited|inspected|examined|reviewed|{AUDITS})"
    # "audit reveals an underpayment by Supplier" names no auditor
    side_set = _named(
        rf"\b{seen}(?:,? (?:and|or) [\w-]+)*"
        rf"(?: (?:may|shall|will|can|be|made|conducted|performed|undertaken|carried out|thereof"
        rf"|requested|at any time))* {BY}",
        sentence,
    )
    side_set |= _named(rf"{{who}}'s? right to (?:{AUDIT})\b", sentence)
    for act in _acts(sentence):
        words = act.words
        if act.kind == "may" and (
            _has(AUDIT, words)
            or _has(rf"(?:{CONDUCT})\b.{{0,80}}?\b(?:{AUDITS})", words)
            or _has(
                rf"(?:has|have|request|to) (?:[\w-]+ ){{0,4}}?access\b.{{0,150}}?\b(?:{RECORDS})",
                words,
            )
        ):
            side_set |= act.side_set
        granted = re.search(rf"\b(?:{PERMIT}|{HAND})\b(?!.{{0,60}}?\bnotice)", words, re.IGNORECASE)
        if act.kind != "shall" or not granted:
            continue
        rest = words[granted.end() :]
        o_seen = _has(
            rf"(?:access|available (?:to|for))\b.{{0,150}}?\b(?:{RECORDS})"
            rf"|(?:{RECORDS})\b.{{0,150}}?\bavailable\b.{{0,60}}?\b(?:to|for)"
            rf"|(?:right|opportunity) to (?:{AUDIT})",
            rest,
        ) or (_has(PERMIT, granted[0]) and _has(rf"{AUDIT}|{AUDITS}", rest))
        if o_seen and re.search(rf"{PARTY}|{OTHER}", rest):
            side_set |= _others(act.side_set)
    return side_set


INSURE = r"maintain|obtain|carry|procure|keep|purchase|provide|have|secure|effect|take out|hold"


def _insurers(sentence: str) -> frozenset[Side]:
    """Who has to insure."""
    side_set: frozenset[Side] = frozenset()
    for act in _acts(sentence):
        if act.kind == "shall" and _has(
            rf"(?:{INSURE})\b.{{0,300}}?\b(?:insurance|coverage|policies|insured?)", act.words
        ):
            side_set |= act.side_set
    return side_set


NOTIFY = (
    r"giv(?:es?|en|ing)|provid(?:es?|ed|ing)|notif(?:y|ies)|delivers?|serves?|sends?|elects?"
    r"|requests?|advises?|informs?|terminates?|cancels?|desires?"
)


def _renewers(sentence: str) -> frozenset[Side]:
    """Who may renew; an automatic renewal and one by agreement concern both."""
    renew = r"(?:renew|extend)"
    side_set = _named(rf"\b{renew}(?:ed|able)\b.{{0,200}}?\b{BY}", sentence)
    side_set |= _named(
        r"\b(?:at|upon|by) {who}'?s? (?:[\w-]+ ){0,3}(?:option|discretion|election|request)\b",
        sentence,
    )
    side_set |= _named(r"\b(?:option|election|request) of {who}", sentence)
    side_set |= _named(
        rf"\bif {{who}} (?:(?!fails|not)[\w-]+ ){{0,3}}?(?:{NOTIFY}|chooses|exercises)\b"
        rf"(?!.{{0,200}}?\bnot (?:to )?{renew}).{{0,200}}?\b{renew}",
        sentence,
    )
    for act in _acts(sentence):
        if act.kind == "may" and _has("renew|extend", act.words):
            side_set |= act.side_set
    if side_set:
        return side_set
    # somebody has a choice here, and it is not clear who
    choice = r"(?:option|elects?|(?<!such )election|discretion|chooses?)\b(?! not)|right to"
    if _has(choice, sentence):
        return frozenset()
    joint = rf"automatic(?:ally)?|mutual(?:ly)?|agree|renews|(?:shall|will) (?:renew|be {renew}ed)"
    return TWO_SIDES if _has(joint, sentence) else frozenset()


# a notice that counts from the end of a term, and not one that ends the contract at any time
AGAINST_RENEWAL_PATTERN = re.compile(
    r"\b(?:prior to|before|preceding|in advance of)\b.{0,90}?"
    r"\b(?:end|expir\w+|renew\w*|anniversary|extension|conclusion)\b"
    r"|\b(?:renew\w*|extend\w*|extension)\b.{0,250}?\b(?:unless|until)\b"
    r"|\bunless\b.{0,250}?\b(?:renew|extend|continue)"
    r"|\b(?:at|upon|on) the (?:end|expir\w+|conclusion|last day)\b"
    r"|\bnon-?renewal\b|\bnot (?:to )?(?:renew|extend)\b"
    r"|\b(?:stop|prevent|avoid|decline)\w*\b.{0,40}?\brenew",
    re.IGNORECASE,
)


def _notifiers(sentence: str) -> frozenset[Side]:
    """Who gives notice against a renewal; one that is only "given" can come from both."""
    if not AGAINST_RENEWAL_PATTERN.search(sentence):
        return frozenset()
    told = (
        r"\b(?:notice|notif\w+|writing|written|terminat\w+|cancel\w*|(?:non-?)?renew\w*|extend)\b"
    )
    side_set = _named(
        rf"{{who}}{BESIDE} (?:has |have |shall |may |will |does not |fails to )*(?:{NOTIFY})\b"
        rf".{{0,200}}?{told}",
        sentence,
    )
    side_set |= _named(
        rf"\b(?:notice|notification|terminated|cancell?\w+)\b.{{0,120}}?\b{BY}", sentence
    )
    side_set |= _named(r"\bnotice (?:from|of) {who}", sentence)
    for act in _acts(sentence):
        if act.kind == "may" and re.search(told, act.words, re.IGNORECASE):
            side_set |= act.side_set
    given = r"notice\b.{0,120}?\b(?:is|has been|shall be) (?:given|received|provided|sent)"
    return side_set or (TWO_SIDES if _has(given, sentence) else frozenset())


# words without which a passage is about something else
SUBJECT_DICT = {
    "who may end the contract": r"terminat|cancel|\bend",
    "who needs consent to assign": r"assign|transfer",
    "whose liability is capped": CAP,
    "who may audit": r"audit|inspect|examin|review|access|available",
    "who has to insure": r"insur|coverage|polic",
    "who may renew": r"renew|extend|extension|continu",
    "who gives notice against a renewal": r"notice|notif|writ",
}

READER_DICT: dict[str, Callable[[str], frozenset[Side]]] = {
    "who may end the contract": _enders,
    "who needs consent to assign": _bound,
    "whose liability is capped": _capped,
    "who may audit": _auditors,
    "who has to insure": _insurers,
    "who may renew": _renewers,
    "who gives notice against a renewal": _notifiers,
}


def is_about(question: Question, text: str) -> bool:
    """Return whether a passage has the words that its question is about."""
    return re.search(SUBJECT_DICT[question], flat(text), re.IGNORECASE) is not None


def read_side(question: Question, text: str, names: PartyNames) -> Side | None:
    """
    Return whose right or duty a passage states, or None when that is not clear.

    Parameters
    ----------
    question : Question
        What to read, such as "who may audit".
    text : str
        The passage.
    names : PartyNames
        The names of the parties in this contract. Without them, only a right or duty of both
        parties can be read.
    """
    marked = _mark_parties(text, names)
    side_set: frozenset[Side] = frozenset().union(
        *(READER_DICT[question](sentence) for sentence in SENTENCE_PATTERN.split(marked))
    )
    if len(side_set) > 1:
        return Side.BOTH
    return next(iter(side_set), None)
