"""XML in which every element knows the bytes it came from.

A change to a Word file is written by cutting the original bytes, so that everything else in the
file stays as it is, down to the namespaces and the order of attributes. The parsers of the
standard library do not keep these positions.
"""

import re
from collections.abc import Iterator
from xml.parsers import expat

# ============= Constants =============

# a quoted attribute value can hold ">"
TAG_PATTERN = re.compile(rb"<(?:[^>\"']|\"[^\"]*\"|'[^']*')*>")
SEPARATOR = "}"


class XmlError(ValueError):
    """Bytes that are no well-formed XML, or that hold a document type."""


# ============= Tree =============


class Element:
    """An element with its bytes from `start` to `end`; names are written as `{namespace}name`."""

    __slots__ = ("attributes", "children", "end", "inner", "parent", "start", "tag", "text")

    def __init__(
        self, tag: str, attributes: dict[str, str], parent: "Element | None", start: int, inner: int
    ) -> None:
        self.tag = tag
        self.attributes = attributes
        self.parent = parent
        self.children: list[Element] = []
        self.text = ""
        self.start = start
        # the first byte after the start tag
        self.inner = inner
        self.end = inner

    def __iter__(self) -> Iterator["Element"]:
        return iter(self.children)

    def get(self, name: str, default: str | None = None) -> str | None:
        """Return an attribute."""
        return self.attributes.get(name, default)

    def find(self, *tag_list: str) -> "Element | None":
        """Return the first descendant along a path of tags."""
        element: Element | None = self
        for tag in tag_list:
            element = next((child for child in element or () if child.tag == tag), None)
        return element

    def iter(self, tag: str) -> Iterator["Element"]:
        """Yield this element and its descendants with a tag, in the order of the text."""
        stack = [self]
        while stack:
            element = stack.pop()
            if element.tag == tag:
                yield element
            stack.extend(reversed(element.children))


# ============= Parsing =============


def _qualified(name: str) -> str:
    """Return a name of the parser as `{namespace}name`."""
    return f"{{{name}" if SEPARATOR in name else name


def parse_xml(data: bytes) -> Element:
    """
    Return the root element.

    Raises
    ------
    XmlError
        If the data is no well-formed XML in UTF-8, or holds a document type.
    """
    parser = expat.ParserCreate("UTF-8", namespace_separator=SEPARATOR)
    parser.buffer_text = True
    root: Element | None = None
    open_list: list[Element] = []

    def start(name: str, attributes: dict[str, str]) -> None:
        nonlocal root
        first = parser.CurrentByteIndex
        match = TAG_PATTERN.match(data, first)
        if match is None:
            raise XmlError("a tag does not end")
        parent = open_list[-1] if open_list else None
        element = Element(
            _qualified(name),
            {_qualified(key): value for key, value in attributes.items()},
            parent,
            first,
            match.end(),
        )
        if parent is None:
            root = element
        else:
            parent.children.append(element)
        open_list.append(element)

    def end(_name: str) -> None:
        element = open_list.pop()
        # `<w:tab/>` ends with its own tag, everything else with an end tag
        if data[element.inner - 2 : element.inner] != b"/>":
            element.end = data.index(b">", parser.CurrentByteIndex) + 1

    def text(value: str) -> None:
        if open_list:
            open_list[-1].text += value

    def refuse(*_args: object) -> None:
        # Word never writes one, and entities in it could blow up the text
        raise XmlError("a document type is not allowed")

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = text
    parser.StartDoctypeDeclHandler = refuse
    try:
        parser.Parse(data, True)
    except expat.ExpatError as error:
        raise XmlError(str(error)) from error
    if root is None:
        raise XmlError("no element")
    return root
