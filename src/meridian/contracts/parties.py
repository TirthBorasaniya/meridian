"""The names that a contract gives its parties.

A wording of the playbook speaks of us and of them, and a contract has its own names for both. They
are guessed from who "shall" or "may" do something, and the reviewer can correct them.
"""

import re
from collections import Counter
from dataclasses import dataclass

from meridian.contracts.playbook import SideNames
from meridian.contracts.rights import PartyNames

# ============= Constants =============

NAME = r"[A-Z][\w&'\u2019-]*"
ACTING_PATTERN = re.compile(
    rf"(?<![\w-])({NAME}(?: {NAME}){{0,2}}) (?:shall|will|may|must|agrees?)\b"
)
# words at the start of a sentence that are no part of a name
FIRST_WORD_PATTERN = re.compile(
    r"^(?:The|This|That|Such|Each|Any|All|No|If|When|Where|In|Both|Either|Neither|Upon)\s+"
)
# last words of what else "shall" do something in a contract
THING_SET = {
    "agreement", "amendment", "exhibit", "fee", "fees", "form", "information", "it", "mark",
    "marks", "order", "payment", "payments", "product", "products", "section", "service",
    "services", "software", "technology", "term", "terms", "there", "they",
}  # fmt: skip
# "Receiving Party" is a role that both can have, and "Party A" is a name
ROLE_PATTERN = re.compile(r"(?:^|\s)(?:party|parties)$", re.IGNORECASE)
NAME_PATTERN = re.compile(r"\{(we|they)\}")
# (the "Client", "GiantCo", or "Owner") gives three names to one party
BRACKET_PATTERN = re.compile(r"\(([^()]{2,200})\)")
QUOTED_PATTERN = re.compile(r"[\"\u201c]([A-Z][^\"\u201c\u201d]{0,60}?),?[\"\u201d]")
MAX_KNOWN_NAMES = 6
MIN_ACTS = 2
# what stands in a wording as long as a name is not known
BLANK_DICT = {"we": "[our company]", "they": "[the other party]"}


# ============= Names =============


@dataclass(frozen=True)
class Parties:
    """What the contract calls us and the other side; an empty name is not known."""

    we: str = ""
    they: str = ""


def acting_names(text: str) -> list[str]:
    """Return who has duties and rights in a contract, the most frequent first."""
    counter: Counter[str] = Counter()
    for match in ACTING_PATTERN.finditer(text):
        name = FIRST_WORD_PATTERN.sub("", match[1])
        if name.split()[-1].lower() not in THING_SET and not ROLE_PATTERN.search(name):
            counter[name] += 1
    return [name for name, count in counter.most_common(MAX_KNOWN_NAMES) if count >= MIN_ACTS]


def _as_written(name: str, text: str) -> str:
    """Return a name with "the" in front when the contract mostly writes it that way."""
    whole = rf"\b{re.escape(name)}\b"
    o_article = 2 * len(re.findall(rf"\b[Tt]he {whole}", text)) > len(re.findall(whole, text))
    return f"the {name}" if o_article else name


def guess_parties(text: str, side_names: SideNames) -> Parties:
    """
    Return the names of the parties, as far as the words of the contract tell them.

    The two names that act most often are the parties. A usual word for a side, such as "Licensee",
    tells which side it is, and the other name is then the other party.
    """
    name_list = acting_names(text)[:2]

    def on_side(word_list: list[str]) -> list[str]:
        known_set = {word.lower() for word in word_list}
        return [name for name in name_list if name.lower() in known_set]

    we_list, they_list = on_side(side_names.we), on_side(side_names.they)
    rest_list = [name for name in name_list if name not in we_list + they_list]
    if len(we_list) > 1 or len(they_list) > 1 or not we_list + they_list:
        return Parties()
    return Parties(
        *(
            _as_written(name, text)
            for name in ((we_list or rest_list or [""])[0], (they_list or rest_list or [""])[0])
        )
    )


def all_names(text: str, parties: Parties) -> PartyNames:
    """Return every name of both parties: the one in use, and those defined along with it."""
    group_list = [
        [name for name in QUOTED_PATTERN.findall(match[1]) if not ROLE_PATTERN.search(name)]
        for match in BRACKET_PATTERN.finditer(text)
    ]

    def core(name: str) -> str:
        return re.sub(r"^the ", "", name, flags=re.IGNORECASE)

    def names_of(name: str, other: str) -> tuple[str, ...]:
        if not name:
            return ()
        found = [core(name)]
        for group in group_list:
            known_set = {item.lower() for item in group}
            # ("Client" and "Supplier", together the "Parties") names both
            if core(name).lower() in known_set and core(other).lower() not in known_set:
                found += group
        return tuple(dict.fromkeys(found))

    return PartyNames(names_of(parties.we, parties.they), names_of(parties.they, parties.we))


def fill_names(text: str, parties: Parties) -> str:
    """Return a wording with the names of the parties, or with a blank for one that is not known."""

    def name_of(match: re.Match[str]) -> str:
        name = getattr(parties, match[1]) or BLANK_DICT[match[1]]
        before = text[: match.start()].rstrip()
        # "the Customer" starts a sentence as "The Customer"
        return name[0].upper() + name[1:] if not before or before[-1] in ".?!" else name

    return NAME_PATTERN.sub(name_of, text)


def needs_names(text: str, parties: Parties) -> bool:
    """Return whether a text waits for a name that is not known."""
    o_open = any(not getattr(parties, match[1]) for match in NAME_PATTERN.finditer(text))
    return o_open or any(blank in text for blank in BLANK_DICT.values())
