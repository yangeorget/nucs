###############################################################################
# __   _            _____    _____
# | \ | |          / ____|  / ____|
# |  \| |  _   _  | |      | (___
# | . ` | | | | | | |       \___ \
# | |\  | | |_| | | |____   ____) |
# |_| \_|  \__,_|  \_____| |_____/
#
# Fast constraint solving in Python  - https://github.com/yangeorget/nucs
#
# Copyright 2024-2027 - Yan Georget
###############################################################################
"""
Checks the references to the documents of the repository: the paths, the Markdown links and the sections.

When a document moves or a title changes, nothing else fails, and the reference is dead. A reference has one of these
forms:

- the path of a document, from the root of the repository or from the directory of the file that names it;
- in a document, a Markdown link: the only form that a document uses for a title. The link has its target, or a label
  that the document defines (`[4.5]: #45-conflict-analysis`);
- in the code, which cannot hold a link, the path and then the numbers of the sections, or a title in double quotes.
"""

import re
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
# without CHANGELOG.md and publications/, which describe the past: their references stay as they were
DOCUMENTS = [
    *(path for path in ROOT.glob("*.md") if path.name != "CHANGELOG.md"),
    *(ROOT / "design").rglob("*.md"),
    *(ROOT / ".claude" / "skills").rglob("*.md"),
]
# without this file: the documents that its cases name do not exist
CODE = [
    path
    for directory in ("nucs", "tests", "scripts")
    for path in (ROOT / directory).rglob("*.py")
    if path != Path(__file__)
]

# not a part of a URL, of a glob (design/*.md) or of a path with a placeholder (<directory>/notes.md)
DOCUMENT_NAME = r"(?<![\w./<>*:-])[\w./-]+\.md\b"
SECTION_NUMBER = r"(?:Part \d+|\d+\.\d+)\b"
# a definition of a label, and the uses of the labels: [text][label], [4.5] and [glucose], but not [0, 1] or List[int]
LABEL_DEFINITION = r"^\[([^\]]+)\]: (\S+)$"
LABEL_USE = rf"\]\[([^\]]+)\]|(?<![\]\w])\[({SECTION_NUMBER}|[a-z][a-z0-9]*(?:-[a-z0-9]+)*)\](?![(\[:])"
SECTION_REFERENCE = rf'({DOCUMENT_NAME})`?,? \(?(?:({SECTION_NUMBER}(?:(?:,| and| to) {SECTION_NUMBER})*)|"([^"]+)")'


class TestDocuments:
    def test_each_document_exists(self) -> None:
        dead = [
            f"{source.relative_to(ROOT)}: {name}"
            for source in DOCUMENTS + CODE
            for name in re.findall(DOCUMENT_NAME, source.read_text())
            if find_document(source, name) is None
        ]
        assert not dead, "no such document:\n" + "\n".join(dead)

    def test_each_link_is_correct(self) -> None:
        dead = []
        for source in DOCUMENTS:
            text = without_code(source.read_text())
            for target in re.findall(r"\]\(([^)]*)\)", text) + list(definitions(text).values()):
                if "://" in target:
                    continue
                name, _, anchor = target.partition("#")
                document = source.parent / name if name else source
                if not document.exists() or (anchor and anchor not in map(anchor_of, titles(document))):
                    dead.append(f"{source.relative_to(ROOT)}: {target}")
        assert not dead, "no such document or section:\n" + "\n".join(dead)

    def test_each_label_is_correct(self) -> None:
        dead = [
            f"{source.relative_to(ROOT)}: {label}"
            for source in DOCUMENTS
            for label in wrong_labels(without_code(source.read_text()))
        ]
        assert not dead, "no definition, or another section:\n" + "\n".join(dead)

    @pytest.mark.parametrize(
        "text,labels",
        [
            ("the analysis ([4.5]) of\n\n[4.5]: #45-conflict-analysis", []),
            ("see [Part 4]\n\n[Part 4]: design/a.md#part-4--the-algorithms", []),
            ("the LBD ([glucose]) and [the\nmeasurements][proposal\n4.8]", ["glucose", "proposal 4.8"]),
            ("the analysis ([4.5])", ["4.5"]),
            # the target exists, but it is another section
            ("[4.5]: #46-backjumping", ["4.5"]),
            ("[4.5]: #451-a-title", ["4.5"]),
            # not a label
            ("x in [0, 1], List[int], [a link](a.md) and [4.5](a.md#45-a-title)", []),
        ],
    )
    def test_wrong_labels(self, text: str, labels: list[str]) -> None:
        assert wrong_labels(text) == labels

    def test_each_experiment_is_in_the_table(self) -> None:
        # a reader looks for an idea in the table only: an entry that is not there is lost
        text = (ROOT / "design" / "experiments.md").read_text()
        entries = re.findall(r"^### (.+)\n\n\*([\d-]+)[^*]*\*\s\*\*(Adopted|Rejected)\.\*\*", text, re.MULTILINE)
        rows = re.findall(r"^\| \[(.+)\]\(#.+?\) \| ([\d-]+) \| (adopted|rejected)", text, re.MULTILINE)
        assert [title for title, _, _ in entries] == re.findall(r"^### (.+)$", text, re.MULTILINE)
        assert sorted(rows) == sorted((title, date, result.lower()) for title, date, result in entries)

    def test_each_section_exists(self) -> None:
        dead = [
            f"{source.relative_to(ROOT)}: {name}, {section}"
            for source in DOCUMENTS + CODE
            for name, sections in section_references(source.read_text())
            for section in sections
            if (document := find_document(source, name)) is None or section not in numbers_and_titles(document)
        ]
        assert not dead, "no such section:\n" + "\n".join(dead)

    @pytest.mark.parametrize(
        "text,references",
        [
            ("the store (design/a.md, 6.4): see", [("design/a.md", ["6.4"])]),
            ("the analysis of `a.md` 4.5. The", [("a.md", ["4.5"])]),
            ("the free search (a.md, 7.0, step 26)", [("a.md", ["7.0"])]),
            ("the first candidate (a.md, Part 5).", [("a.md", ["Part 5"])]),
            # the reference continues on the next line, in a docstring and in a comment
            ("two watches (a.md, 1.8, 3.5,\n    4.4 and 4.8)", [("a.md", ["1.8", "3.5", "4.4", "4.8"])]),
            ("    # the mark (a.md,\n    # 6.4)", [("a.md", ["6.4"])]),
            ('    # negative (see a.md,\n    # "The unsigned\n    # indices")', [("a.md", ["The unsigned indices"])]),
            ('See a.md ("The solve loop")', [("a.md", ["The solve loop"])]),
            # not a section
            ("a.md 1.41x", []),
            ("a.md. 4.5", []),
        ],
    )
    def test_section_references(self, text: str, references: list[tuple[str, list[str]]]) -> None:
        # a form that section_references does not read is a reference that test_each_section_exists does not check
        assert section_references(text) == references


def find_document(source: Path, name: str) -> Path | None:
    """
    Finds the document that a file names.

    :param source: the file that names the document
    :type source: Path
    :param name: the path of the document, from the root of the repository or from the directory of the file
    :type name: str

    :return: the document, or None when it does not exist
    :rtype: Path | None
    """
    return next((path for path in (ROOT / name, source.parent / name) if path.is_file()), None)


def section_references(text: str) -> list[tuple[str, list[str]]]:
    """
    Finds the references to the sections of a document by number or by title.

    :param text: the text of a file
    :type text: str

    :return: the name of the document and its sections, for each reference
    :rtype: list[tuple[str, list[str]]]
    """
    one_line = re.sub(r"\s*\n[\s#]*", " ", text)
    return [
        (name, re.findall(SECTION_NUMBER, numbers) or [title])
        for name, numbers, title in re.findall(SECTION_REFERENCE, one_line)
    ]


def definitions(text: str) -> dict[str, str]:
    """
    Finds the labels that a Markdown text defines.

    :param text: the Markdown text, without its code
    :type text: str

    :return: the target of each label
    :rtype: dict[str, str]
    """
    return dict(re.findall(LABEL_DEFINITION, text, re.MULTILINE))


def wrong_labels(text: str) -> list[str]:
    """
    Finds the labels of links that have no definition, and those that are the number of a section but lead to another one.

    :param text: the Markdown text, without its code
    :type text: str

    :return: the labels
    :rtype: list[str]
    """
    targets = definitions(text)
    used = [re.sub(r"\s+", " ", full or short) for full, short in re.findall(LABEL_USE, text)]
    return [label for label in used if label not in targets] + [
        label
        for label, target in targets.items()
        if re.fullmatch(SECTION_NUMBER, label) and not target.partition("#")[2].startswith(anchor_of(f"{label} "))
    ]


def without_code(text: str) -> str:
    """
    Removes the code blocks and the code spans of a Markdown text: a call through a list, `f[i](x)`, has the form of a
    link.

    :param text: the Markdown text
    :type text: str

    :return: the text without its code
    :rtype: str
    """
    return re.sub(r"`[^`]*`", "", without_code_blocks(text))


def without_code_blocks(text: str) -> str:
    """
    Removes the code blocks of a Markdown text: a comment of a shell command has the form of a title.

    :param text: the Markdown text
    :type text: str

    :return: the text without its code blocks
    :rtype: str
    """
    return re.sub(r"^ *```.*?^ *```", "", text, flags=re.MULTILINE | re.DOTALL)


@cache
def titles(document: Path) -> list[str]:
    """
    Returns the titles of the sections of a document, without their backquotes.

    :param document: the document
    :type document: Path

    :return: the titles
    :rtype: list[str]
    """
    text = without_code_blocks(document.read_text())
    return [title.replace("`", "") for title in re.findall(r"^#+ (.*)$", text, re.MULTILINE)]


def anchor_of(title: str) -> str:
    """
    Returns the anchor that GitHub gives to a title.

    :param title: the title, without its backquotes
    :type title: str

    :return: the anchor
    :rtype: str
    """
    return re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")


def numbers_and_titles(document: Path) -> set[str]:
    """
    Returns what can name a section of a document in the code: its number, when it has one, and its title.

    :param document: the document
    :type document: Path

    :return: the numbers and the titles
    :rtype: set[str]
    """
    numbers = {match.group() for title in titles(document) if (match := re.match(SECTION_NUMBER, title))}
    return numbers.union(titles(document))
