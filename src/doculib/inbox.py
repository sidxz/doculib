"""A user's own PDFs: read one with Docling, check it is the paper its PMID names, turn it
into an upload apart from the corpus that only its owners see, and take it out again. One copy
per distinct text: whoever adds the same text joins that copy as an owner."""

import hashlib
import itertools
import json
import multiprocessing
import re
import shutil
import tempfile
import traceback
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import structlog

from doculib.config import JEV_MODEL, check_viewer
from doculib.db import Db, copy_for, corpus_by_pmid, put_paper
from doculib.decisions import Key, record
from doculib.folders import build_upload, copy_id, paper_dir, read_meta, update_meta
from doculib.jats import Block
from doculib.logs import cause
from doculib.meta import classify_designs, fetch_citations
from doculib.pubmed import efetch, parse_records
from doculib.rank import design_from_types
from doculib.retrieve import Indexer

Item = dict[
    str, Any
]  # label (Docling's DocItemLabel value), text, level (headers), page (1-based), rows
MAX_PAGES, READ_TIMEOUT = 300, 180
MIN_BODY_WORDS = 300  # less than this read from a PDF is a scan or a failed read, not a paper
FRONT_WORDS = 40  # before the first heading, a paragraph is kept only if it is prose this long
_TB = re.compile(r"tuberculosis|mycobacteri", re.IGNORECASE)  # config.TB_QUERY's rule
_REFS = re.compile(r"(\d+ )?(references|bibliography|literature cited)\b")
# back matter the PMC route never stores (JATS keeps body and appendices only)
_BACK = re.compile(
    r"(\d+ )?(acknowledg|authors? contribution|contributors|funding|financial support"
    r"|disclosure|conflicts? of interest|competing interest|declaration|ethic"
    r"|data availability|availability of data|data sharing|additional (files|information)"
    r"|supplementary|supporting information|abbreviations|correspondence|orcid)"
)
_TEXT = {"text", "paragraph", "list_item"}
_LIGATURES = str.maketrans(
    {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}
)


slog = structlog.get_logger(__name__)
# a copy whose record has no passages is being taken down (its last owner's remove stopped
# partway): it is made afresh, not joined
_LIVE = {"passages.0": {"$exists": True}}


class Unreadable(Exception):
    """The PDF could not be read; the message says why, for the person who gave it."""


class InboxError(Exception):
    """A request the inbox refuses, with the HTTP status and a reason a person can act on."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def is_tb(record: dict[str, Any]) -> bool:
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


def _pairs(words: list[str]) -> set[tuple[str, str]]:
    return set(itertools.pairwise(words))


def matches(record: dict[str, Any], text: str) -> bool:
    """The record's DOI is in `text` (whitespace ignored, so a DOI broken across lines counts),
    or at least 75% of its title's word pairs are. Pairs, not words: a paper on the same topic
    shares the title's words but not their order, and a word the PDF mangles costs two pairs."""
    doi = (record.get("doi") or "").lower()
    if doi and doi in re.sub(r"\s+", "", text.lower()):
        return True
    title = _pairs(fold(record["title"]))
    return bool(title) and len(title & _pairs(fold(text))) >= 0.75 * len(title)


def _clean(text: str) -> str:
    """Text as it is stored: soft hyphens (Docling leaves "tubercu\u00ad losis") and ligatures
    mended, whitespace collapsed. Nothing else changes, so evidence stays the paper's words."""
    return " ".join(re.sub(r"\u00ad\s*", "", text).translate(_LIGATURES).split())


def _is_title(text: str, record: dict[str, Any]) -> bool:
    """A heading that is the paper's own title, as Docling often labels it."""
    words, title = set(fold(text)), set(fold(record["title"]))
    return bool(title) and len(words & title) >= 0.8 * len(title) and len(words) <= 1.5 * len(title)


def _prose(text: str) -> bool:
    """Long, and mostly lowercase words: an author list, affiliations or keywords are not."""
    alpha = [w for w in text.split() if w[:1].isalpha()]
    return len(fold(text)) >= FRONT_WORDS and sum(w[0].islower() for w in alpha) >= 0.6 * len(alpha)


def _trigrams(words: list[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def to_blocks(items: list[Item], record: dict[str, Any]) -> list[Block]:
    """The paper's body, paragraphs first and then captions and tables, as the JATS reader
    orders them. The title and abstract are the record's and are not included. Dropped: a
    paragraph that repeats the abstract; front matter (on pages 1-2 before the first heading,
    anything but prose); back-matter sections and reference lists, up to the next heading (Nature
    and Cell put Methods after the references)."""
    abstract = _trigrams(fold(record.get("abstract") or ""))
    paras: list[Block] = []
    floats: list[Block] = []
    path: tuple[str, ...] = ()
    front = True  # pages 1-2 until the first real heading or the first prose paragraph
    back = False  # inside a back-matter section
    for it in items:
        label, text = it["label"], _clean(it["text"])
        if label == "section_header":
            head = " ".join(fold(text))
            if _is_refs(it):
                front, back = False, True
                continue
            if it["page"] <= 1 and _is_title(text, record):
                continue
            if head in ("abstract", "summary"):
                path = ()
                continue
            front, back = False, bool(_BACK.match(head))
            if text:
                path = (*path[: max(it["level"], 1) - 1], text)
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


def _entry(result_path: str, target: Callable[..., Any], args: tuple[Any, ...]) -> None:
    try:
        out = ("ok", target(*args))
    except BaseException:  # noqa: BLE001 - every failure goes back to the parent as text
        out = ("err", traceback.format_exc())
    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh)


def run_killable(target: Callable[..., Any], args: tuple[Any, ...], timeout: float) -> Any:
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
        raise Unreadable(
            "the PDF is password-protected"
            if "password" in str(e).lower()
            else f"the file is not a PDF this reader can open ({e})"
        ) from None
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
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=opts, backend=DoclingParseDocumentBackend
            )
        },
    )
    from docling_core.types.doc.common.content_layer import ContentLayer

    doc = converter.convert(path).document
    out = []
    it: Any  # a NodeItem: its label, text, level and prov depend on its kind
    # page headers and footers sit in the furniture layer; they often carry the DOI the match
    # check looks for, and to_blocks leaves them out of the body
    for it, _ in doc.iterate_items(
        included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}
    ):
        label = str(getattr(it.label, "value", it.label))
        rows: list[list[str]] = []
        if label == "table":
            try:
                df = it.export_to_dataframe(doc=doc)
                body = df.astype(str).values.tolist()
                named = not all(isinstance(c, int) for c in df.columns)  # a header row was found
                rows = [[str(c) for c in df.columns], *body] if named else body
            except Exception:  # noqa: BLE001 - a table that will not export is left out
                rows = []
        prov = getattr(it, "prov", None)
        out.append(
            {
                "label": label,
                "text": getattr(it, "text", "") or "",
                "level": getattr(it, "level", 0) if label == "section_header" else 0,
                "page": prov[0].page_no if prov else 0,
                "rows": rows,
            }
        )
    return out


def read_pdf(path: Path, timeout: float = READ_TIMEOUT) -> list[Item]:
    """Docling's items for the PDF at `path`, read in a child process; Unreadable if it cannot
    be read, is password-protected, is too long, or takes longer than `timeout` seconds."""
    try:
        items: list[Item] = run_killable(_docling_items, (str(path),), timeout)
        return items
    except TimeoutError:
        raise Unreadable(f"reading took longer than {timeout:g} s") from None
    except RuntimeError as e:  # the child's traceback ends "<module>.<Exception>: <why>"
        raise Unreadable(str(e).strip().splitlines()[-1].split(": ", 1)[-1]) from None


def _ranking(
    db: Db,
    http: httpx.Client,
    pmid: int,
    root: Path,
    types: list[str],
    openrouter_key: str | None,
    payer: str,
) -> dict[str, Any]:
    """Citation count and study design for one paper (PubMed types `types`); a service that
    fails is logged and left for the next metadata pass. Says which of the two the paper now
    has. With no `openrouter_key` the design is not attempted; what it costs is recorded as
    paid by `payer`, whose key it is."""

    def design() -> None:
        out = classify_designs(
            db, http, key=openrouter_key or "", root=root, max_usd=0.01, workers=1, pmids=[pmid]
        )
        if out["spent_usd"]:
            key = Key("design", JEV_MODEL, "", "", str(pmid))
            record(db, [(key, {"payer": payer}, out["spent_usd"], None, "answer")])

    steps: list[tuple[str, Callable[[], object]]] = [
        ("citations", lambda: fetch_citations(db, http, pause=0, pmids=[pmid]))
    ]
    if openrouter_key is not None:
        steps.append(("design", design))
    for name, fetch in steps:
        try:
            fetch()
        except Exception as e:  # the paper is added either way  # noqa: BLE001 - logged with its cause
            slog.error("inbox ranking failed", step=name, pmid=pmid, **cause(e))
    m = db.paper_meta.find_one({"_id": pmid}) or {}
    return {
        "citations": m.get("citations") is not None,
        "design": m.get("design") is not None or design_from_types(types) is not None,
    }


def _record(http: httpx.Client, pmid: int) -> dict[str, Any] | None:
    """PubMed's record of `pmid`; None if PubMed does not know it."""
    try:
        return next((r for r in parse_records(efetch(http, [pmid])) if r["pmid"] == pmid), None)
    except httpx.HTTPError as e:
        raise InboxError(502, "PubMed did not answer; try again in a minute") from e


def check_pmid(pmid: int, *, viewer: str, db: Db, http: httpx.Client) -> dict[str, Any]:
    """What `viewer` may see we hold for `pmid`, before any PDF is chosen; another user's copy
    is never mentioned. PubMed is asked only about a PMID neither the corpus nor the viewer has,
    for its title (so a mistyped PMID shows) and the TB rule."""
    row = corpus_by_pmid(db, pmid)
    if row and row["has_fulltext"]:
        return {
            "outcome": "already_full_text",
            "pmid": pmid,
            "id": row["id"],
            "source": row["source"],
            "removable": False,
            "title": row["title"],
        }
    if own := copy_for(db, pmid, viewer):
        return {
            "outcome": "already_full_text",
            "pmid": pmid,
            "id": own["id"],
            "source": "pdf",
            "removable": True,
            "title": own["title"],
        }
    if row:
        return {"outcome": "abstract_only", "pmid": pmid, "id": row["id"], "title": row["title"]}
    rec = _record(http, pmid)
    if rec is None:
        return {"outcome": "unknown_pmid", "pmid": pmid}
    return {"outcome": "new" if is_tb(rec) else "not_tb", "pmid": pmid, "title": rec["title"]}


STEPS = ("pubmed", "read", "match", "index", "ranking")  # add_pdf's steps, in order


def _plus(xs: list[str], x: str) -> list[str]:
    return xs if x in xs else [*xs, x]


def _sync(db: Db, own: dict[str, Any], root: Path, indexer: Indexer) -> None:
    """The copy's meta.json and points put back in line with its record, which says who owns
    it: finishes an add, a join or a leave that stopped partway."""
    if (paper_dir(own["id"], root) / "meta.json").exists():
        update_meta(own["id"], root, owners=own["owners"], pdf_shas=own["pdf_shas"])
    indexer(db, own["id"], root)


def _forget(db: Db, pid: str) -> None:
    """The cached decisions on copy `pid`'s passages, deleted; paid calls are kept."""
    db.decisions.delete_many({"passage_id": {"$regex": f"^{re.escape(pid)}:"}})


def _join(db: Db, pid: str, viewer: str, shas: list[str], root: Path, indexer: Indexer) -> int:
    """`viewer` an owner of the copy `pid`, and `shas` (none or the viewer's PDF's) among its
    PDFs: meta.json, then the record (from which on `viewer` sees the copy), then the points, so
    no point carries an owner the record lacks. Stopped before the record, the next add joins
    again; after it, the next add finds `viewer` an owner and _sync finishes it. Returns the
    copy's passage count."""
    rec = db.uploads.find_one({"_id": pid}, {"owners": 1, "pdf_shas": 1, "passages.id": 1})
    assert rec is not None, "a copy is joined only once found"
    update_meta(
        pid,
        root,
        owners=_plus(rec["owners"], viewer),
        pdf_shas=rec["pdf_shas"] + [x for x in shas if x not in rec["pdf_shas"]],
    )
    db.uploads.update_one(
        {"_id": pid}, {"$addToSet": {"owners": viewer, "pdf_shas": {"$each": shas}}}
    )
    indexer(db, pid, root)
    return len(rec["passages"])


def add_pdf(
    pmid: int,
    pdf: bytes,
    *,
    viewer: str,
    anyway: frozenset[str] = frozenset(),
    db: Db,
    http: httpx.Client,
    indexer: Indexer,
    read: Callable[[Path], list[Item]],
    root: Path,
    inbox: Path,
    step: Callable[[str], None] = lambda name: None,
    openrouter_key: str | None = None,
) -> dict[str, Any]:
    """Add the paper PMID `pmid` from `viewer`'s PDF as an upload only its owners see, or say
    why not; the corpus is never changed. `anyway` names the refusals the user ticked "Add
    anyway" for, each on its own: "not_tb" and "mismatch". `viewer` joins an existing copy of
    `pmid`, unread, if it was added from these bytes past refusals `anyway` covers, or else if
    the PDF reads to its text; the answer is the one a new copy gets. `step(name)` is called as
    each of STEPS starts, for a page that shows progress. A new copy is written folder, then
    record, then points: an add that stopped between them is finished by adding again."""
    inbox = inbox / check_viewer(viewer)  # a path is never made from an unchecked id
    if not pdf.startswith(b"%PDF"):
        raise InboxError(415, "the file is not a PDF")
    row = corpus_by_pmid(db, pmid)
    if row and row["has_fulltext"]:
        return {
            "outcome": "already_full_text",
            "pmid": pmid,
            "id": row["id"],
            "source": row["source"],
            "removable": False,
        }
    if own := copy_for(db, pmid, viewer):
        _sync(db, own, root, indexer)
        return {
            "outcome": "already_full_text",
            "pmid": pmid,
            "id": own["id"],
            "source": "pdf",
            "removable": True,
        }
    step("pubmed")
    rec = _record(http, pmid)
    if rec is None:
        return {"outcome": "unknown_pmid", "pmid": pmid}
    passed = set()  # the refusals this PDF is added past
    if row is None and not is_tb(rec):
        if "not_tb" not in anyway:
            return {"outcome": "not_tb", "pmid": pmid, "title": rec["title"]}
        passed.add("not_tb")

    step("read")
    inbox.mkdir(parents=True, exist_ok=True)
    # a copy's pdf_shas are bytes that pass exactly its `anyway`: step 3 trusts them unread
    shas = [hashlib.sha256(pdf).hexdigest()]
    same = db.uploads.find_one({"pmid": pmid, "pdf_shas": shas[0], **_LIVE}, {"anyway": 1})
    if same and set(same["anyway"]) <= anyway:  # these bytes were read and checked before
        step("match")  # the steps a read shows, so the page cannot tell
        (inbox / f"{pmid}.pdf").write_bytes(pdf)
        pid, join = same["_id"], True
    else:
        pending = inbox / f"{pmid}.pending.pdf"  # kept as <pmid>.pdf only if the paper is added
        pending.write_bytes(pdf)
        try:
            try:
                items = read(pending)
            except Unreadable as e:
                return {"outcome": "unreadable", "pmid": pmid, "reason": str(e)}
            blocks = to_blocks(items, rec)
            if body_words(blocks) < MIN_BODY_WORDS:
                return {"outcome": "no_text", "pmid": pmid}
            step("match")
            text = first_pages(items)
            if not matches(rec, text):
                if "mismatch" not in anyway:
                    return {
                        "outcome": "mismatch",
                        "pmid": pmid,
                        "title": rec["title"],
                        "first_lines": [x for x in (y.strip() for y in text.splitlines()) if x][
                            :10
                        ],
                    }
                passed.add("mismatch")
            pending.replace(inbox / f"{pmid}.pdf")
        finally:
            pending.unlink(missing_ok=True)
        pid = copy_id(rec, blocks)  # the same text as a copy: join it, the read is discarded
        copy = db.uploads.find_one({"_id": pid, **_LIVE}, {"anyway": 1})
        join = copy is not None
        if copy is not None and set(copy["anyway"]) != passed:
            shas = []  # these bytes needed other ticks: whoever adds them next is read again
    step("index")
    (inbox / f"{pmid}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    if join:
        n = _join(db, pid, viewer, shas, root, indexer)
    else:
        if db.uploads.find_one({"_id": pid}, {"_id": 1}):
            _forget(db, pid)  # a copy being taken down: its verdicts do not pass to this one
        build_upload(
            rec,
            blocks,
            {
                "owners": [viewer],
                "pdf_shas": shas,
                "anyway": sorted(passed),
                "added_at": datetime.now(UTC).isoformat(),
                "was_abstract": row is not None,
            },
            root,
        )
        n = put_paper(db, pid, root)
        indexer(db, pid, root)
    step("ranking")
    return {
        "outcome": "added",
        "pmid": pmid,
        "id": pid,
        "title": rec["title"],
        "was_abstract": row is not None,
        "lines": read_meta(pid, root)["n_lines"],
        "passages": n,
        "ranking": _ranking(db, http, pmid, root, rec["pub_types"], openrouter_key, viewer),
    }


def remove_pdf(
    pmid: int, *, viewer: str, db: Db, indexer: Indexer, root: Path, inbox: Path
) -> dict[str, Any]:
    """Take `viewer` out of the owners of their upload of paper `pmid`, and the copy itself out
    when no owner is left. The record is how a repeated remove finds the copy, so it is written
    last, and a remove that stopped anywhere is finished by the next one. A leave: meta.json,
    then the points (the indexer drops an owner meta.json no longer names), then the record. The
    last owner: the points, the folder, the copy's cached decisions, then the record; the record
    of paid calls is kept. The corpus was never changed, so an abstract-only paper is back as it
    was; the PDF and its record stay in the inbox."""
    own = copy_for(db, pmid, viewer)
    if own is None:
        if corpus_by_pmid(db, pmid) is None:
            raise InboxError(404, f"PMID {pmid} is not in the corpus")
        raise InboxError(409, "only a paper added from a PDF can be removed")
    pid = own["id"]
    if rest := [o for o in own["owners"] if o != viewer]:
        update_meta(pid, root, owners=rest, pdf_shas=own["pdf_shas"])
        indexer(db, pid, root)
        db.uploads.update_one({"_id": pid}, {"$pull": {"owners": viewer}})
    else:
        db.uploads.update_one({"_id": pid}, {"$set": {"passages": []}})  # the indexer drops all
        indexer(db, pid, root)
        if (folder := paper_dir(pid, root)).exists():
            shutil.rmtree(folder)
        _forget(db, pid)
        put_paper(db, pid, root)  # the folder is gone, so the record goes
    return {
        "outcome": "removed",
        "pmid": pmid,
        "id": pid,
        "now": "abstract" if corpus_by_pmid(db, pmid) else "gone",
    }
