"""Unit tests for the parser that keeps the bytes of every element."""

import pytest

from meridian.contracts.xml_tree import XmlError, parse_xml

pytestmark = pytest.mark.unit

DATA = (
    "<?xml version='1.0' encoding='UTF-8'?>\n<!-- a <b> -->\n"
    '<a:doc xmlns:a="urn:x" plain="1 > 0" a:named=\'say "yes"\'>'
    '<a:empty x=">"/><a:none></a:none><b>Ü &amp; <c>in</c> after</b>\n</a:doc>'
).encode()


def test_every_element_knows_its_bytes():
    root = parse_xml(DATA)
    piece_list = [DATA[child.start : child.end].decode() for child in root]
    assert piece_list == ['<a:empty x=">"/>', "<a:none></a:none>", "<b>Ü &amp; <c>in</c> after</b>"]
    assert DATA[root.start : root.end].startswith(b"<a:doc") and root.end == len(DATA)
    assert DATA[root.inner :].startswith(b"<a:empty")
    inner = root.children[2].children[0]
    assert (DATA[inner.start : inner.end], inner.parent) == (b"<c>in</c>", root.children[2])


def test_names_attributes_and_text_are_those_of_the_file():
    root = parse_xml(DATA)
    assert root.tag == "{urn:x}doc"
    assert root.get("plain") == "1 > 0"
    assert root.get("{urn:x}named") == 'say "yes"'
    assert root.get("other") is None
    assert root.children[2].text == "Ü &  after"
    assert root.find("b", "c") is root.children[2].children[0]
    assert root.find("b", "d") is None
    assert [element.tag for element in root.iter("c")] == ["c"]


@pytest.mark.parametrize(
    "data",
    [b"", b"<a>", b"<a></b>", b"text", b"<a>\xff</a>", b'<!DOCTYPE a [<!ENTITY e "x">]><a>&e;</a>'],
)
def test_what_is_not_plain_xml_is_refused(data):
    with pytest.raises(XmlError):
        parse_xml(data)
