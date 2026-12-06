import re
import shutil
import zlib
from pathlib import Path
from types import SimpleNamespace

from conftest import mongo_db
from qdrant_client import QdrantClient

from doculib.db import put_paper, rebuild
from doculib.folders import build_paper, build_pdf_paper
from doculib.index import (
    SEARCH_MARGIN,
    embed_text,
    ensure_collection,
    index_passages,
    prune,
    search,
    sync_editions,
)
from doculib.jats import Block, parse_jats

REC = {"pmid": 111, "pmcid": None, "doi": None, "title": "A title.",
       "abstract": "BACKGROUND: One. Two.\nRESULTS: Three.", "journal": "J Test", "date": "2021-07-15",
       "year": 2021, "authors": [], "pub_types": [], "mesh": [], "is_book": False}
PMC = {"pmcid": "PMC999", "version": 1, "license_code": "CC BY", "is_manuscript": False, "is_retracted": False}


def words(t):
    return re.findall(r"\w+", t.lower())


def dense(texts):
    out = []
    for t in texts:
        v = [0.0] * 768
        for w in words(t):
            v[zlib.crc32(w.encode()) % 768] += 1.0
        out.append(v)
    return out


def sparse(texts, query=False):
    out = []
    for t in texts:
        ix = sorted({zlib.crc32(w.encode()) % 100_000 for w in words(t)})
        out.append((ix, [1.0] * len(ix)))
    return out


def setup(tmp_path):
    papers, db = tmp_path / "papers", mongo_db(tmp_path)
    build_paper(REC, None, None, papers)  # PMID111, personal only
    blocks = parse_jats((Path(__file__).parent / "fixtures/article.xml").read_bytes())
    build_paper(REC | {"pmid": 222, "pmcid": "PMC999"}, PMC, blocks, papers)  # PMC999, public
    rebuild(db, papers)
    client = QdrantClient(":memory:")
    ensure_collection(client)
    ensure_collection(client)  # a second call is harmless
    return client, db, papers


def n_passages(db, **only) -> int:
    return sum(len(d["passages"]) for d in db.papers.find(only))


def test_index_once_then_search_within_an_edition(tmp_path):
    client, db, papers = setup(tmp_path)
    n = n_passages(db)
    assert index_passages(client, db, dense, sparse, papers) == n
    assert index_passages(client, db, dense, sparse, papers) == 0  # nothing new on a rerun

    hits = search(client, dense, sparse, "three", "personal", 5)
    assert hits[0]["paper_id"] == "PMID111"
    assert set(hits[0]) == {"passage_id", "score", "paper_id", "first", "last", "section", "kind"}
    assert hits[0]["passage_id"] == "PMID111:2-4" and (hits[0]["first"], hits[0]["last"]) == (2, 4)
    public = search(client, dense, sparse, "three", "public", 5)
    assert "PMID111" not in {h["paper_id"] for h in public}  # personal-only never leaks
    assert search(client, dense, sparse, "isoniazid", "public", 5)[0]["kind"] == "table"


def test_sync_editions_follows_a_rule_change(tmp_path):
    client, db, papers = setup(tmp_path)
    index_passages(client, db, dense, sparse, papers)
    db.papers.update_one({"_id": "PMC999"}, {"$set": {"editions": ["personal"]}})
    sync_editions(client, db)
    assert search(client, dense, sparse, "isoniazid", "public", 5) == []


def test_embed_text_carries_title_and_section():
    assert embed_text("T", "Results > MIC", "x") == "T | Results > MIC\nx"
    assert embed_text("T", "", "x") == "T\nx"


def test_changed_text_is_embedded_again_and_vanished_passages_pruned(tmp_path):
    client, db, papers = setup(tmp_path)
    index_passages(client, db, dense, sparse, papers)
    n_pmc = n_passages(db, _id="PMC999")
    build_paper(REC | {"abstract": "BACKGROUND: Uno. Two.\nRESULTS: Three."}, None, None, papers)
    shutil.rmtree(papers / "PMC999")
    rebuild(db, papers)
    assert index_passages(client, db, dense, sparse, papers) == 1  # same passage id, new text
    assert search(client, dense, sparse, "uno", "personal", 5)[0]["paper_id"] == "PMID111"
    assert prune(client, db) == n_pmc
    assert prune(client, db) == 0
    assert {h["paper_id"] for h in search(client, dense, sparse, "isoniazid", "personal", 50)} == {"PMID111"}


POINTS = [(0.5, "P9:1-1"), (0.25, "P8:1-1"), (0.25, "P2:1-1"), (0.2, "P3:1-1")]


class Stub:
    """Stands in for Qdrant: records query_points' arguments and returns the points it holds."""

    def __init__(self, points):
        self.points, self.kwargs = points, {}

    def query_points(self, collection, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(points=[SimpleNamespace(score=s, payload={
            "passage_id": p, "paper_id": p.split(":")[0], "first": 1, "last": 1, "section": "",
            "kind": "text"}) for s, p in self.points])


def test_ties_at_the_cut_are_broken_by_passage_id():
    client = Stub(POINTS)
    assert [h["passage_id"] for h in search(client, dense, sparse, "q", limit=2)] == [
        "P9:1-1", "P2:1-1"]
    assert client.kwargs["limit"] == 2 + SEARCH_MARGIN
    assert [p.limit for p in client.kwargs["prefetch"]] == [100, 100]  # the depth answers rest on
    search(client, dense, sparse, "q", limit=120)
    assert [p.limit for p in client.kwargs["prefetch"]] == [120, 120]


def test_results_come_back_in_a_fixed_order():
    a = search(Stub(POINTS), dense, sparse, "q", limit=4)
    assert a == search(Stub(POINTS[::-1]), dense, sparse, "q", limit=4)
    assert [h["passage_id"] for h in a] == ["P9:1-1", "P2:1-1", "P8:1-1", "P3:1-1"]


def test_one_paper_is_indexed_and_pruned_alone(tmp_path):
    client, db, papers = setup(tmp_path)
    build_pdf_paper(REC, [Block("para", ("Results",), " ".join(["word"] * 200) + ".")], {}, papers)
    n = put_paper(db, "PMID111", papers)  # the PubMed abstract (2-4) and the body
    assert index_passages(client, db, dense, sparse, papers, paper_id="PMID111") == n
    assert {p.payload["paper_id"] for p in client.scroll("passages", limit=100)[0]} == {"PMID111"}
    index_passages(client, db, dense, sparse, papers)  # now PMC999 too
    shutil.rmtree(papers / "PMID111")
    put_paper(db, "PMID111", papers)
    assert prune(client, db, paper_id="PMID111") == n
    assert {p.payload["paper_id"] for p in client.scroll("passages", limit=100)[0]} == {"PMC999"}
