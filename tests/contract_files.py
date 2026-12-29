"""Small Word and PDF files for the contract tests, written without a library so that every part of
them is known."""

import io
import zipfile

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
CONTENT_TYPES = (
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-'
    'officedocument.wordprocessingml.document.main+xml"/></Types>'
)


def _relationships(target_dict: dict[str, str]) -> str:
    """Return a relationships part."""
    item_list = [
        f'<Relationship Id="r{number}" Type="{OFFICE}/{kind}" Target="{target}"/>'
        for number, (kind, target) in enumerate(target_dict.items())
    ]
    return f'<Relationships xmlns="{PACKAGE}">{"".join(item_list)}</Relationships>'


def paragraph(text: str, properties: str = "") -> str:
    """Return a paragraph with one run."""
    return (
        f'<w:p><w:pPr>{properties}</w:pPr><w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'
    )


def numbered(text: str, level: int, list_id: int = 1) -> str:
    """Return a paragraph with an automatic number."""
    return paragraph(
        text, f'<w:numPr><w:ilvl w:val="{level}"/><w:numId w:val="{list_id}"/></w:numPr>'
    )


def level(index: int, number_format: str, text: str, extra: str = "") -> str:
    """Return the rule of one list level."""
    return (
        f'<w:lvl w:ilvl="{index}"><w:start w:val="1"/><w:numFmt w:val="{number_format}"/>'
        f'{extra}<w:lvlText w:val="{text}"/></w:lvl>'
    )


# articles, sections, and items: 1. / 1.1 / (a); list 2 restarts the items of the same definition
NUMBERING = (
    '<w:abstractNum w:abstractNumId="7">'
    + level(0, "decimal", "%1.")
    + level(1, "decimal", "%1.%2")
    + level(2, "lowerLetter", "(%3)")
    + "</w:abstractNum>"
    '<w:num w:numId="1"><w:abstractNumId w:val="7"/></w:num>'
    '<w:num w:numId="2"><w:abstractNumId w:val="7"/>'
    '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride>'
    '<w:lvlOverride w:ilvl="2"><w:startOverride w:val="1"/></w:lvlOverride></w:num>'
)


def word_file(
    body: str,
    numbering: str = NUMBERING,
    styles: str = "",
    main: str = "word/document.xml",
    comments: str = "",
) -> bytes:
    """Return a `.docx` file with the given body; it has a comments part only if one is given."""
    folder, _slash, name = main.rpartition("/")

    def part(tag: str, content: str) -> str:
        return f'<w:{tag} xmlns:w="{W_NS}" xmlns:mc="{MC_NS}">{content}</w:{tag}>'

    part_dict = {
        "[Content_Types].xml": CONTENT_TYPES,
        "_rels/.rels": _relationships({"officeDocument": main}),
        main: part("document", f"<w:body>{body}</w:body>"),
        f"{folder}/_rels/{name}.rels": _relationships(
            {"numbering": "numbering.xml", "styles": "styles.xml"}
            | ({"comments": "comments.xml"} if comments else {})
        ),
        f"{folder}/numbering.xml": part("numbering", numbering),
        f"{folder}/styles.xml": part("styles", styles),
    }
    if comments:
        part_dict[f"{folder}/comments.xml"] = part("comments", comments)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for part_name, content in part_dict.items():
            archive.writestr(part_name, content)
    return buffer.getvalue()


def pdf_file(page_list: list[list[str]]) -> bytes:
    """Return a PDF with the given lines per page; an empty line is a gap."""
    object_list = ["<</Type/Catalog/Pages 2 0 R>>", ""]
    kid_list = []
    for line_list in page_list:
        shown = "".join(f"({line}) Tj 0 -14 Td " for line in line_list)
        content = f"BT /F1 11 Tf 72 720 Td {shown}ET"
        number = len(object_list) + 1
        kid_list.append(f"{number} 0 R")
        object_list += [
            f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents {number + 1} 0 R"
            "/Resources<</Font<</F1<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>>>>>>>",
            f"<</Length {len(content)}>>stream\n{content}\nendstream",
        ]
    object_list[1] = f"<</Type/Pages/Kids[{' '.join(kid_list)}]/Count {len(kid_list)}>>"
    data, offset_list = b"%PDF-1.4\n", []
    for number, content in enumerate(object_list, start=1):
        offset_list.append(len(data))
        data += f"{number} 0 obj{content}endobj\n".encode()
    start = len(data)
    data += f"xref\n0 {len(object_list) + 1}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offset_list)
    trailer = f"trailer<</Size {len(object_list) + 1}/Root 1 0 R>>\nstartxref\n{start}\n%%EOF\n"
    return data + trailer.encode()
