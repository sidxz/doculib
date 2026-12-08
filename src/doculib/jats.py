"""JATS XML to an ordered list of text blocks."""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from xml.etree.ElementTree import Element


@dataclass(frozen=True)
class Block:
    kind: str  # title, abstract, para, caption or table
    section: tuple[str, ...]
    text: str
    label: str = ""


_DROP = {"tex-math", "fig", "table-wrap", "disp-formula", "fn", "supplementary-material"}
_BLOCK = {"title", "p", "label", "list-item", "caption", "tr", "td", "th"}  # a space follows these
_NOT_ABSTRACT = {
    "graphical",
    "teaser",
    "toc",
    "precis",
    "web-summary",
    "author-highlights",
    "key-points",
}


_CITE = "\x00"  # marks a removed citation until the brackets around it are cleaned up
_SEP = r"\s,;–\-"


def text_of(el: Element) -> str:
    """Text of an element, leaving out citations, formulas, figures and tables."""

    def walk(e: Element) -> str:
        parts = [e.text or ""]
        for c in e:
            if c.tag == "xref" and c.get("ref-type") == "bibr":
                inner = _CITE
            elif c.tag in _DROP:
                inner = ""
            else:
                inner = walk(c)
                if c.tag == "sup":
                    if _CITE in inner and not re.sub(f"[{_SEP}{_CITE}]", "", inner):
                        inner = ""  # a superscript that held only citations
                    elif re.match(r"[\d\-−–]", inner) and "".join(parts)[-1:].isdigit():
                        inner = "^" + inner  # 10^6, not 106
            parts += [inner, " " if c.tag in _BLOCK else "", c.tail or ""]
        return "".join(parts)

    # brackets that held only removed citations; "(-)-menthol" and "(+)/(-)" held none
    t = re.sub(f"[\\[(][{_SEP}]*{_CITE}[{_SEP}{_CITE}]*[\\])]", "", walk(el))
    t = " ".join(t.replace(_CITE, "").split())
    return re.sub(r"\s+([.,;:])", r"\1", t).strip()


_SCANNED = {"pmc-ocr-text", "pmc-pdf-text"}  # PMC's own text of a scanned or PDF-only article


def _scanned_text(el: Element) -> str:
    """Whole-article text with hard line breaks: undo line-end hyphenation, collapse whitespace."""
    return " ".join(re.sub(r"(\w)-[ \t]*\r?\n\s*(?=[a-z])", r"\1", "".join(el.itertext())).split())


def _title(el: Element) -> str:
    t = el.find("title")
    return text_of(t) if t is not None else ""


def _abstract(el: Element, heading: str, out: list[Block]) -> None:
    for c in el:
        if c.tag == "p" and (t := text_of(c)):
            out.append(Block("abstract", ("Abstract",), f"{heading}: {t}" if heading else t))
        elif c.tag == "sec":
            _abstract(c, _title(c) or heading, out)


def _float_blocks(el: Element, path: tuple[str, ...]) -> list[Block]:
    """A fig becomes a caption; a table-wrap becomes a caption and a table."""
    label = text_of(lab) if (lab := el.find("label")) is not None else ""
    parts = [text_of(caption)] if (caption := el.find("caption")) is not None else []
    if (foot := el.find("table-wrap-foot")) is not None:  # notes sit in <fn>, dropped elsewhere
        parts += [text_of(p) for p in foot.iter("p")] or [text_of(foot)]
    cap = " ".join(x for x in parts if x)
    out = []
    if cap:
        out.append(Block("caption", path, f"{label.rstrip('.')}. {cap}" if label else cap, label))
    if el.tag == "table-wrap":
        head = list(el.iterfind(".//thead//tr"))
        seen = set(map(id, head))
        rows = head + [r for r in el.iter("tr") if id(r) not in seen]
        lines = []
        for r in rows:
            cells = [text_of(c) for c in r if c.tag in ("th", "td")]
            if any(cells):
                lines.append(" | ".join(cells))
        if lines:
            out.append(Block("table", path, "\n".join(lines), label))
    return out


def parse_jats(xml: bytes) -> list[Block]:
    """Title, abstract, paragraphs (body, then appendices), then captions and tables.

    Raises xml.etree.ElementTree.ParseError on malformed XML.
    """
    root = ET.fromstring(xml)  # noqa: S314 - NCBI's own XML; expat bounds entity expansion
    out: list[Block] = []
    if (t := root.find("front//article-title")) is not None and (text := text_of(t)):
        out.append(Block("title", (), text))
    for ab in root.iterfind("front//abstract"):
        if ab.get("abstract-type") not in _NOT_ABSTRACT:
            _abstract(ab, "", out)
            break

    floats: list[Block] = []

    def walk(el: Element, path: tuple[str, ...]) -> None:
        for c in el:
            if c.tag == "sec":
                title = _title(c)
                walk(c, (*path, title) if title else path)
            elif c.tag in ("boxed-text", "disp-quote"):
                walk(c, path)
            else:
                if c.tag in ("p", "list"):
                    text = text_of(c)
                elif c.tag == "preformat" and c.get("preformat-type") in _SCANNED:
                    text = _scanned_text(c)
                else:
                    text = ""
                if text:
                    out.append(Block("para", path, text))
                for f in c.iter():  # each fig and table-wrap is reached exactly once
                    if f.tag in ("fig", "table-wrap"):
                        floats.extend(_float_blocks(f, path))

    if (body := root.find("body")) is not None:
        walk(body, ())
    for app in root.iterfind("back//app"):
        title = _title(app)
        walk(app, (title,) if title else ())
    for group in root.iterfind("floats-group"):  # figures and tables kept apart from the body
        walk(group, ())
    return out + floats
