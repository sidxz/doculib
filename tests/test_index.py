import re
import shutil
import zlib
from pathlib import Path
from types import SimpleNamespace

from conftest import mongo_db
from qdrant_client import QdrantClient

from doculib.db import put_paper, rebuild
from doculib.folders import build_paper, build_upload
from doculib.index import (
    RESCORED,
    SEARCH_MARGIN,
    embed_text,
    ensure_collection,
    index_passages,
    prune,
    search,
    set_owners,
    sync_editions,
)
from doculib.jats import Block, parse_jats

REC = {
    "pmid": 111,
    "pmcid": None,
    "doi": None,
    "title": "A title.",
    "abstract": "BACKGROUND: One. Two.\nRESULTS: Three.",
    "journal": "J Test",
    "date": "2021-07-15",
    "year": 2021,
    "authors": [],
    "pub_types": [],
    "mesh": [],
    "is_book": False,
}
PMC = {
    "pmcid": "PMC999",
    "version": 1,
    "license_code": "CC BY",
    "is_manuscript": False,
    "is_retracted": False,
}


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


def add_upload(db, papers, owners=("local",)):
    """An upload of PMID111 with a body of its own, recorded: (its id, its passage count)."""
    uid = build_upload(
        REC,
        [Block("para", ("Results",), " ".join(["word"] * 200) + ".")],
        {
            "owners": list(owners),
            "pdf_shas": [],
            "anyway": [],
            "added_at": "t",
            "was_abstract": True,
        },
        papers,
    )
    return uid, put_paper(db, uid, papers)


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
    assert {h["paper_id"] for h in search(client, dense, sparse, "isoniazid", "personal", 50)} == {
        "PMID111"
    }


POINTS = [(0.5, "P9:1-1"), (0.25, "P8:1-1"), (0.25, "P2:1-1"), (0.2, "P3:1-1")]


class Stub:
    """Stands in for Qdrant: records query_points' arguments and returns the points it holds."""

    def __init__(self, points):
        self.points, self.kwargs = points, {}

    def query_points(self, collection, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            points=[
                SimpleNamespace(
                    score=s,
                    payload={
                        "passage_id": p,
                        "paper_id": p.split(":")[0],
                        "first": 1,
                        "last": 1,
                        "section": "",
                        "kind": "text",
                    },
                )
                for s, p in self.points
            ]
        )


def test_ties_at_the_cut_are_broken_by_passage_id():
    client = Stub(POINTS)
    assert [h["passage_id"] for h in search(client, dense, sparse, "q", limit=2)] == [
        "P9:1-1",
        "P2:1-1",
    ]
    assert client.kwargs["limit"] == 2 + SEARCH_MARGIN
    assert [p.limit for p in client.kwargs["prefetch"]] == [100, 100]  # the depth answers rest on
    assert client.kwargs["prefetch"][0].params == RESCORED  # the dense side, from the int8 copy
    search(client, dense, sparse, "q", limit=120)
    assert [p.limit for p in client.kwargs["prefetch"]] == [120, 120]


def test_results_come_back_in_a_fixed_order():
    a = search(Stub(POINTS), dense, sparse, "q", limit=4)
    assert a == search(Stub(POINTS[::-1]), dense, sparse, "q", limit=4)
    assert [h["passage_id"] for h in a] == ["P9:1-1", "P2:1-1", "P8:1-1", "P3:1-1"]


def test_one_paper_is_indexed_and_pruned_alone(tmp_path):
    client, db, papers = setup(tmp_path)
    uid, n = add_upload(db, papers)  # the PubMed abstract (2-4) and the body
    assert index_passages(client, db, dense, sparse, papers, paper_id=uid) == n
    pts = client.scroll("passages", limit=100)[0]
    assert {p.payload["paper_id"] for p in pts} == {uid}
    assert all(p.payload["owners"] == ["local"] for p in pts)
    index_passages(client, db, dense, sparse, papers)  # now the corpus too, never the upload
    assert all(
        "owners" not in p.payload
        for p in client.scroll("passages", limit=100)[0]
        if p.payload["paper_id"] != uid
    )
    assert prune(client, db) == 0  # the whole-collection prune keeps the upload
    shutil.rmtree(tmp_path / "uploads" / uid)
    put_paper(db, uid, papers)
    assert prune(client, db, paper_id=uid) == n
    assert {p.payload["paper_id"] for p in client.scroll("passages", limit=100)[0]} == {
        "PMID111",
        "PMC999",
    }


def test_the_whole_prune_leaves_an_upload_it_has_no_record_of(tmp_path):
    client, db, papers = setup(tmp_path)
    uid, n = add_upload(db, papers)
    index_passages(client, db, dense, sparse, papers, paper_id=uid)
    db.uploads.delete_many({})  # as if indexed after the prune built its keep-set
    assert prune(client, db) == 0
    assert len(client.scroll("passages", limit=100)[0]) == n


def test_the_search_shows_a_viewer_its_own_uploads_in_place_of_their_abstracts(tmp_path):
    client, db, papers = setup(tmp_path)
    uid, _ = add_upload(db, papers)
    index_passages(client, db, dense, sparse, papers)
    index_passages(client, db, dense, sparse, papers, paper_id=uid)

    def papers_found(**kw):
        return {h["paper_id"] for h in search(client, dense, sparse, "three", "personal", 50, **kw)}

    assert papers_found() == {"PMID111", "PMC999"}  # no viewer: the corpus only
    assert papers_found(viewer="bob") == {"PMID111", "PMC999"}
    assert papers_found(viewer="local", hidden=["PMID111"]) == {uid, "PMC999"}
    assert uid not in {
        h["paper_id"] for h in search(client, dense, sparse, "three", "public", 50, viewer="local")
    }
    set_owners(client, uid, ["bob"])
    assert uid in papers_found(viewer="bob") and uid not in papers_found(viewer="local")


def test_the_viewer_filter_applies_to_both_prefetches_and_the_fusion():
    client = Stub(POINTS)
    search(client, dense, sparse, "q", viewer="local", hidden=["PMID1"])
    f = client.kwargs["query_filter"]
    assert [p.filter for p in client.kwargs["prefetch"]] == [f, f] and len(f.should) == 2


class Collection:
    """Stands in for an existing Qdrant collection (the local one keeps no payload indexes)."""

    def __init__(self, *fields):
        self.schema, self.made = dict.fromkeys(fields), []

    def collection_exists(self, name):
        return True

    def get_collection(self, name):
        return SimpleNamespace(
            payload_schema=self.schema, config=SimpleNamespace(quantization_config=self.quantized)
        )

    def create_payload_index(self, name, field, schema):
        self.made.append(field)
        self.schema[field] = schema

    def update_collection(self, name, quantization_config):
        self.made.append("quantized")
        self.quantized = quantization_config

    quantized = None


def test_an_existing_collection_gains_the_owners_index_and_the_quantized_vectors_once():
    live = Collection("editions", "paper_id")
    ensure_collection(live)
    ensure_collection(live)
    assert live.made == ["owners", "quantized"]
