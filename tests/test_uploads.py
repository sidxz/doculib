"""Uploads: a paper added from a PDF is a copy apart from the corpus, seen only by its owner,
through every route."""

import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import HIT, REC, FakeClaude, answer, corpus, keeping_jev, no_sleep
from fastapi.testclient import TestClient
from pymongo.errors import AutoReconnect
from qdrant_client import QdrantClient
from test_api_inbox import PDF, by_doi, put, web
from test_index import dense, sparse

from doculib.api import create_app, current_viewer
from doculib.config import check_viewer
from doculib.db import rebuild
from doculib.folders import read_meta
from doculib.inbox import add_pdf
from doculib.index import ensure_collection, index_passages, prune, set_owners
from doculib.pilot import build
from doculib.retrieve import candidates, real_indexer, real_search

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """PMID111 abstract-only and indexed; the real search and indexer over an in-memory Qdrant.
    `app(viewer)` is a client acting for `viewer` (None: the app's own current_viewer)."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    no_sleep(monkeypatch, "doculib.pmc", "doculib.pubmed", "doculib.jev")
    papers, db = corpus(tmp_path, REC)
    client = QdrantClient(":memory:")
    ensure_collection(client)
    index_passages(client, db, dense, sparse, papers)
    monkeypatch.setattr("doculib.retrieve._real", {"client": client, "dense": dense,
                                                   "sparse": sparse})
    w = SimpleNamespace(db=db, papers=papers, uploads=tmp_path / "uploads",
                        inbox=tmp_path / "inbox", client=client)

    def app(viewer="local", **kw):
        a = create_app(**{"search_fn": real_search(db), "db": db, "root": papers,
                          "call": FakeClaude(answer), "http": web(), "indexer": real_indexer(),
                          "read_pdf": by_doi, "inbox": w.inbox} | kw)
        if viewer is not None:
            a.dependency_overrides[current_viewer] = lambda: viewer
        return TestClient(a)

    def points(pid):
        return sorted((p.payload["passage_id"], tuple(p.payload.get("owners", ())))
                      for p in client.scroll("passages", limit=1000)[0]
                      if p.payload["paper_id"] == pid)

    def ids(c, q):
        return {r["paper"]["id"] for r in c.get("/search", params={"q": q}).json()["results"]}

    w.app, w.points, w.ids = app, points, ids
    return w


def test_add_writes_an_upload_not_the_corpus(world):
    before = world.db.papers.find_one("PMID111")
    out = put(world.app("local"), 111).json()
    uid = out["id"]
    assert out["outcome"] == "added" and uid.startswith("UP111-") and out["was_abstract"] is True
    m = read_meta(uid, world.papers)
    assert (world.uploads / uid / "meta.json").exists() and m["owners"] == ["local"]
    assert m["source"] == "pdf" and m["editions"] == ["personal"] and len(m["pdf_shas"]) == 1
    rec = world.db.uploads.find_one(uid)
    assert {k: rec[k] for k in ("owners", "pdf_shas", "anyway", "content_sha", "added_at",
                                "was_abstract")} == {
        k: m[k] for k in ("owners", "pdf_shas", "anyway", "content_sha", "added_at",
                          "was_abstract")}
    assert uid == f"UP111-{m['content_sha'][:12]}"
    assert read_meta("PMID111", world.papers)["source"] == "pubmed"
    assert world.db.papers.find_one("PMID111") == before
    assert world.db.papers.count_documents({}) == 1
    assert (world.inbox / "local" / "111.pdf").read_bytes() == PDF
    assert {o for _, o in world.points(uid)} == {("local",)}


def test_search_gives_the_uploader_full_text_and_others_the_abstract(world):
    local, bob = world.app("local"), world.app("bob")
    uid = put(local, 111).json()["id"]
    assert world.ids(local, "three") == {uid}  # the abstract is hidden, the copy shown
    assert world.ids(local, "cells grew slowly") == {uid}
    assert world.ids(bob, "three") == world.ids(bob, "cells grew slowly") == {"PMID111"}
    hits = real_search(world.db)("three", "personal", 20, None)  # a job acting for no one
    assert {h["paper_id"] for h in hits} == {"PMID111"}
    assert {c.paper_id for c in candidates(hits, "personal", world.db, world.papers)} == {
        "PMID111"}


def test_others_cannot_reach_an_upload(world):
    local, bob = world.app("local"), world.app("bob")
    uid = put(local, 111).json()["id"]
    assert local.get(f"/papers/{uid}").status_code == 200
    assert bob.get(f"/papers/{uid}").status_code == 404
    assert local.get(f"/papers/{uid}", params={"edition": "public"}).status_code == 404
    assert bob.get("/papers/111/pdf").json() == {"outcome": "abstract_only", "pmid": 111,
                                                 "id": "PMID111", "title": "A title."}
    r = bob.delete("/papers/111/pdf")
    assert (r.status_code, r.json()["detail"]) == (409, "only a paper added from a PDF can be removed")
    assert world.db.uploads.find_one(uid)["owners"] == ["local"]


def test_guard_fails_closed(world):
    uid = put(world.app("local"), 111).json()["id"]
    set_owners(world.client, uid, ["bob"])  # the index is wrong; the database is right
    hits = [h for h in real_search(world.db)("cells grew slowly", "personal", 20, "bob")
            if h["paper_id"] == uid]
    assert hits  # the index let bob's search reach the copy
    assert candidates(hits, "personal", world.db, world.papers, viewer="bob") == []
    assert candidates(hits, "personal", world.db, world.papers, viewer=None) == []
    assert candidates(hits, "personal", world.db, world.papers, viewer="local") != []


def test_guard_skips_a_vanished_folder(world):
    local = world.app("local")
    uid = put(local, 111).json()["id"]
    hits = real_search(world.db)("cells grew slowly", "personal", 20, "local")
    assert {h["paper_id"] for h in hits} == {uid}
    shutil.rmtree(world.uploads / uid)  # removed between the search and the read
    assert candidates(hits, "personal", world.db, world.papers, viewer="local") == []
    r = local.get("/search", params={"q": "cells grew slowly"})
    assert r.status_code == 200 and r.json()["results"] == []


def test_viewer_must_be_a_safe_name(world, tmp_path, monkeypatch):
    for bad in ("../x", "a/b", "", "x" * 65, "a b", "local\n"):
        with pytest.raises(ValueError):
            check_viewer(bad)
    assert check_viewer("local") == "local" and check_viewer("A-b_9") == "A-b_9"
    # at start
    r = subprocess.run([sys.executable, "-c", "import doculib.config"], check=False,
                       env=os.environ | {"DOCULIB_USER": "../x"}, capture_output=True, text=True)
    assert r.returncode == 1 and "ValueError: DOCULIB_USER" in r.stderr
    # by the dependency
    monkeypatch.setattr("doculib.api.USER", "../x")
    c = world.app(viewer=None)
    assert c.get("/search", params={"q": "three"}).status_code == 403
    assert c.get("/papers/PMID111").status_code == 403
    assert c.get("/papers/111/pdf").status_code == 403
    assert put(c, 111).status_code == 403
    assert c.delete("/papers/111/pdf").status_code == 403
    assert c.post("/claims/support", json={"claim": "Is DnaN a target?"}).status_code == 403
    # and by the inbox itself
    with pytest.raises(ValueError):
        add_pdf(111, PDF, viewer="../x", db=world.db, http=web(), indexer=real_indexer(),
                read=by_doi, root=world.papers, inbox=world.inbox)
    assert not world.inbox.exists() and not (tmp_path / "x").exists()


def test_remove_puts_the_abstract_back_for_the_uploader(world):
    local = world.app("local")
    uid = put(local, 111).json()["id"]
    out = local.delete("/papers/111/pdf").json()
    assert out == {"outcome": "removed", "pmid": 111, "id": uid, "now": "abstract"}
    assert not (world.uploads / uid).exists() and world.db.uploads.find_one(uid) is None
    assert world.points(uid) == []
    assert world.ids(local, "three") == {"PMID111"}
    assert (world.inbox / "local" / "111.pdf").exists()  # the undo for a wrong add


def test_a_new_pmid_is_an_upload_only(world):
    local, bob = world.app("local"), world.app("bob")
    out = put(local, 555, anyway=("not_tb",)).json()
    assert out["outcome"] == "added" and out["id"].startswith("UP555-")
    assert out["was_abstract"] is False and out["ranking"] == {"citations": True, "design": True}
    assert not (world.papers / "PMID555").exists() and world.db.papers.count_documents({}) == 1
    assert read_meta(out["id"], world.papers)["anyway"] == ["not_tb"]
    assert local.get("/papers/555/pdf").json()["removable"] is True
    assert bob.get("/papers/555/pdf").json()["outcome"] == "not_tb"  # PubMed's answer, as before
    assert bob.delete("/papers/555/pdf").status_code == 404
    assert local.delete("/papers/555/pdf").json()["now"] == "gone"


def test_rebuild_leaves_uploads(world, tmp_path):
    uid = put(world.app("local"), 111).json()["id"]
    record, points = world.db.uploads.find_one(uid), world.points(uid)
    files = {f.name: f.read_bytes() for f in (world.uploads / uid).iterdir()}
    raw = tmp_path / "raw"
    (raw / "pubmed").mkdir(parents=True)
    (raw / "pmc").mkdir()
    (raw / "pubmed" / "a.xml.gz").write_bytes(gzip.compress((FIX / "pubmed.xml").read_bytes()))
    rebuild(world.db, world.papers)
    build(raw, world.papers, world.db)
    prune(world.client, world.db)  # pilot.index's prune of the whole collection
    assert world.db.uploads.find_one(uid) == record and world.points(uid) == points != []
    assert {f.name: f.read_bytes() for f in (world.uploads / uid).iterdir()} == files


def test_repeating_finishes_a_half_done_add_and_remove(world, monkeypatch):
    local = world.app("local")
    real = __import__("doculib.inbox", fromlist=["put_paper"]).put_paper
    monkeypatch.setattr("doculib.inbox.put_paper", lambda *a, **k: (_ for _ in ()).throw(
        AutoReconnect("the database went away")))
    assert put(local, 111).status_code == 503
    [uid] = [d.name for d in world.uploads.iterdir()]  # the folder is written, the record not
    assert world.db.uploads.find_one(uid) is None and world.points(uid) == []
    monkeypatch.setattr("doculib.inbox.put_paper", real)
    assert put(local, 111).json()["outcome"] == "added"
    n = len(world.db.uploads.find_one(uid)["passages"])
    assert n >= 2 and len(world.points(uid)) == n

    monkeypatch.setattr("doculib.inbox.put_paper", lambda *a, **k: (_ for _ in ()).throw(
        AutoReconnect("the database went away")))
    assert local.delete("/papers/111/pdf").status_code == 503
    assert not (world.uploads / uid).exists() and world.db.uploads.find_one(uid) is not None
    assert world.points(uid) == []  # the points went first
    monkeypatch.setattr("doculib.inbox.put_paper", real)
    assert local.delete("/papers/111/pdf").json()["now"] == "abstract"
    assert world.db.uploads.find_one(uid) is None and world.points(uid) == []
    assert world.ids(local, "three") == {"PMID111"}


def test_a_remove_whose_points_failed_is_finished_by_removing_again(world):
    local = world.app("local")
    uid = put(local, 111).json()["id"]

    def down(d, pid, root):
        raise RuntimeError("qdrant down")
    with pytest.raises(RuntimeError):
        world.app("local", indexer=down).delete("/papers/111/pdf")
    assert world.db.uploads.find_one(uid) is not None  # the handle the next remove finds
    assert local.delete("/papers/111/pdf").json()["now"] == "abstract"
    assert world.points(uid) == [] and not (world.uploads / uid).exists()
    assert world.db.uploads.find_one(uid) is None
    assert world.ids(local, "three") == {"PMID111"}


def test_claims_search_as_the_viewer(world):
    asked = []

    def search(q, edition, limit, viewer):
        asked.append(viewer)
        return [HIT]

    bob = world.app("bob", search_fn=search, http=keeping_jev())
    r = bob.post("/claims/support", json={"claim": "Is DnaN a target?"})
    assert r.status_code == 200 and r.json()["supports"]
    bob.post("/claims/support/stream", json={"claim": "Is DnaN a target?"})
    bob.get("/search", params={"q": "DnaN"})
    assert asked == ["bob", "bob", "bob"]
