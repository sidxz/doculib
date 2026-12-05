"""The user's own PDFs: read one with Docling, check it is the paper its PMID names, and turn
it into the blocks of a paper folder."""

import json
import multiprocessing
import re
import tempfile
import traceback
import unicodedata
from collections.abc import Callable
from pathlib import Path

from doculib.jats import Block

Item = dict  # label (Docling's DocItemLabel value), text, level (headers), page (1-based), rows
MAX_PAGES, READ_TIMEOUT = 300, 180
MIN_BODY_WORDS = 300  # less than this read from a PDF is a scan or a failed read, not a paper
FRONT_WORDS = 40  # before the first heading, a paragraph is kept only if it is prose this long
_TB = re.compile(r"tuberculosis|mycobacteri", re.IGNORECASE)  # config.TB_QUERY's rule
_REFS = re.compile(r"(\d+ )?(references|bibliography|literature cited)\b")
# back matter the PMC route never stores (JATS keeps body and appendices only)
_BACK = re.compile(r"(\d+ )?(acknowledg|authors? contribution|contributors|funding|financial support"
                   r"|disclosure|conflicts? of interest|competing interest|declaration|ethic"
                   r"|data availability|availability of data|data sharing|additional (files|information)"
                   r"|supplementary|supporting information|abbreviations|correspondence|orcid)")
_TEXT = {"text", "paragraph", "list_item"}
_LIGATURES = str.maketrans({"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
                            "\ufb04": "ffl"})


class Unreadable(Exception):
    """The PDF could not be read; the message says why, for the person who gave it."""


def is_tb(record: dict) -> bool:
    return bool(_TB.search(f"{record.get('title') or ''} {record.get('abstract') or ''}"))


def fold(text: str) -> list[str]:
    """Plain lowercase words, mending what PDF text breaks: ligatures, soft hyphens and words
    hyphenated at a line end."""
    t = unicodedata.normalize("NFKC", text).replace("­", "")
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)
    return re.findall(r"[a-z0-9]+", t.lower())


def _is_refs(it: Item) -> bool:
    return it["label"] == "section_header" and bool(_REFS.match(" ".join(fold(it["text"]))))


def _text(it: Item) -> str:
    return it["text"] or "\n".join(" | ".join(r) for r in it["rows"])


def first_pages(items: list[Item]) -> str:
    """The text of pages 1 and 2, page headers included (they often carry the DOI), up to a
    references heading and without reference entries, so a paper that only cites the target
    cannot pass for it."""
    out = []
    for it in items:
        if _is_refs(it):
            break
        if it["page"] <= 2 and it["label"] != "reference" and (t := _text(it)):
            out.append(t)
    return "\n".join(out)


def matches(record: dict, text: str) -> bool:
    """The record's DOI is in `text` (whitespace ignored, so a DOI broken across lines counts),
    or at least 80% of its title's distinct words are."""
    doi = (record.get("doi") or "").lower()
    if doi and doi in re.sub(r"\s+", "", text.lower()):
        return True
    title = set(fold(record["title"]))
    return bool(title) and len(title & set(fold(text))) >= 0.8 * len(title)


def _clean(text: str) -> str:
    """Text as it is stored: soft hyphens (Docling leaves "tubercu\u00ad losis") and ligatures
    mended, whitespace collapsed. Nothing else changes, so evidence stays the paper's words."""
    return " ".join(re.sub(r"\u00ad\s*", "", text).translate(_LIGATURES).split())


def _is_title(text: str, record: dict) -> bool:
    """A heading that is the paper's own title, as Docling often labels it."""
    words, title = set(fold(text)), set(fold(record["title"]))
    return bool(title) and len(words & title) >= 0.8 * len(title) and len(words) <= 1.5 * len(title)


def _prose(text: str) -> bool:
    """Long, and mostly lowercase words: an author list, affiliations or keywords are not."""
    alpha = [w for w in text.split() if w[:1].isalpha()]
    return (len(fold(text)) >= FRONT_WORDS
            and sum(w[0].islower() for w in alpha) >= 0.6 * len(alpha))


def _trigrams(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def to_blocks(items: list[Item], record: dict) -> list[Block]:
    """The paper's body, paragraphs first and then captions and tables, as the JATS reader
    orders them. The title and abstract are the record's and are not included. Dropped: a
    paragraph that repeats the abstract; front matter (on pages 1-2 before the first heading,
    anything but prose); back-matter sections; everything from a references heading on."""
    abstract = _trigrams(fold(record.get("abstract") or ""))
    paras, floats, path = [], [], ()
    front = True  # pages 1-2 until the first real heading or the first prose paragraph
    back = False  # inside a back-matter section
    for it in items:
        label, text = it["label"], _clean(it["text"])
        if label == "section_header":
            head = " ".join(fold(text))
            if _is_refs(it):
                break
            if it["page"] <= 1 and _is_title(text, record):
                continue
            if head in ("abstract", "summary"):
                path = ()
                continue
            front, back = False, bool(_BACK.match(head))
            if text:
                path = path[:max(it["level"], 1) - 1] + (text,)
        elif back:
            continue
        elif label in _TEXT and text:
            tri = _trigrams(fold(text))
            if tri and len(tri & abstract) >= 0.5 * len(tri):
                continue  # the abstract again: the record's copy is already in the folder
            if front and it["page"] <= 2:
                if not _prose(text):
                    continue
                front = False
            paras.append(Block("para", path, text))
        elif label == "caption" and text:
            floats.append(Block("caption", path, text))
        elif label == "table" and it["rows"]:
            floats.append(Block("table", path, _text(it)))
    return paras + floats


def body_words(blocks: list[Block]) -> int:
    return sum(len(b.text.split()) for b in blocks if b.kind == "para")


def _entry(result_path: str, target: Callable, args: tuple) -> None:
    try:
        out = ("ok", target(*args))
    except BaseException:  # noqa: BLE001 - every failure goes back to the parent as text
        out = ("err", traceback.format_exc())
    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh)


def run_killable(target: Callable, args: tuple, timeout: float):
    """target(*args) in a spawned child the parent kills after `timeout` seconds: Docling's
    native code can hang or crash on a bad PDF, and in-process that would take the server with
    it (DocuStore's outage of 2026-07-08). TimeoutError on a hang; RuntimeError, carrying the
    child's traceback, on an exception or a crash. `target` must be importable by name and
    return JSON; the result comes back through a temp file, so no pipe can fill and block."""
    ctx = multiprocessing.get_context("spawn")  # fork would copy the server's threads and locks
    with tempfile.TemporaryDirectory() as d:
        result = Path(d) / "result.json"
        p = ctx.Process(target=_entry, args=(str(result), target, args), daemon=True)
        p.start()
        p.join(timeout)
        if p.is_alive():
            p.kill()
            p.join()
            raise TimeoutError(f"took longer than {timeout:g} s")
        if not result.exists():
            raise RuntimeError(f"the reader crashed (exit code {p.exitcode})")
        status, value = json.loads(result.read_text(encoding="utf-8"))
    if status == "err":
        raise RuntimeError(value)
    return value


def _docling_items(path: str) -> list[Item]:
    """The child's work: Docling's items in reading order. Runs only in the child process."""
    import pypdfium2

    try:
        pdf = pypdfium2.PdfDocument(path)
    except pypdfium2.PdfiumError as e:
        raise Unreadable("the PDF is password-protected" if "password" in str(e).lower()
                         else f"the file is not a PDF this reader can open ({e})") from None
    n = len(pdf)
    pdf.close()
    if n > MAX_PAGES:
        raise Unreadable(f"the PDF has {n} pages; the limit is {MAX_PAGES}")

    from docling.backend.docling_parse_backend import DoclingParseDocumentBackend
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True, generate_page_images=False)
    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        # the classic backend: DocuStore found Docling's default one dropping pages
        format_options={InputFormat.PDF: PdfFormatOption(
            pipeline_options=opts, backend=DoclingParseDocumentBackend)})
    doc = converter.convert(path).document
    out = []
    for it, _ in doc.iterate_items():
        label = str(getattr(it.label, "value", it.label))
        rows = []
        if label == "table":
            try:
                df = it.export_to_dataframe(doc=doc)
                body = df.astype(str).values.tolist()
                named = not all(isinstance(c, int) for c in df.columns)  # a header row was found
                rows = [[str(c) for c in df.columns], *body] if named else body
            except Exception:  # noqa: BLE001 - a table that will not export is left out
                rows = []
        prov = getattr(it, "prov", None)
        out.append({"label": label, "text": getattr(it, "text", "") or "",
                    "level": getattr(it, "level", 0) if label == "section_header" else 0,
                    "page": prov[0].page_no if prov else 0, "rows": rows})
    return out


def read_pdf(path: Path, timeout: float = READ_TIMEOUT) -> list[Item]:
    """Docling's items for the PDF at `path`, read in a child process; Unreadable if it cannot
    be read, is password-protected, is too long, or takes longer than `timeout` seconds."""
    try:
        return run_killable(_docling_items, (str(path),), timeout)
    except TimeoutError:
        raise Unreadable(f"reading took longer than {timeout:g} s") from None
    except RuntimeError as e:  # the child's traceback ends "<module>.<Exception>: <why>"
        raise Unreadable(str(e).strip().splitlines()[-1].split(": ", 1)[-1]) from None
