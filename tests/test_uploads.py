"""Uploads: a paper added from a PDF is a copy apart from the corpus, seen only by its owners,
through every route; one copy per distinct text, shared by everyone who added it."""

import gzip
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import (
    HIT,
    QDRANT,
    REC,
    TEST,
    FakeClaude,
    answer,
    corpus,
    keeping_jev,
    make_app,
    no_sleep,
)
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pymongo.collection import Collection
from pymongo.errors import AutoReconnect
from qdrant_client import QdrantClient
from test_api_inbox import PDF, by_doi, put, reader, web
from test_index import dense, sparse

from doculib.config import check_viewer
from doculib.db import rebuild
from doculib.folders import read_meta
from doculib.inbox import add_pdf
from doculib.index import ensure_collection, index_passages, prune, set_owners
from doculib.retrieve import candidates, real_indexer, real_search
from doculib.settings import Settings
from doculib.tools.pilot import build
from doculib.web.deps import current_viewer

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def world(tmp_path, monkeypatch):
    """PMID111 abstract-only and indexed; the real search and indexer over an in-memory Qdrant.
    `app(viewer)` is a client acting for `viewer` (None: the app's own current_viewer)."""
    no_sleep(monkeypatch, "doculib.pmc", "doculib.pubmed", "doculib.jev")
    papers, db = corpus(tmp_path, REC)
    client = QdrantClient(":memory:")
    ensure_collection(client)
    index_passages(client, db, dense, sparse, papers)
    monkeypatch.setattr(
        "doculib.retrieve._real", {"client": client, "dense": dense, "sparse": sparse}
    )
    w = SimpleNamespace(
        db=db, papers=papers, uploads=tmp_path / "uploads", inbox=tmp_path / "inbox", client=client
    )

    def app(viewer="local", **kw):
        a = make_app(
            **{
                "search_fn": real_search(db, **QDRANT),
                "db": db,
                "root": papers,
                "call": FakeClaude(answer),
                "http": web(),
                "indexer": real_indexer(**QDRANT),
                "read_pdf": by_doi,
                "inbox": w.inbox,
            }
            | kw
        )
        if viewer is not None:
            a.dependency_overrides[current_viewer] = lambda: viewer
        return TestClient(a)

    def points(pid):
        return sorted(
            (p.payload["passage_id"], tuple(p.payload.get("owners", ())))
            for p in client.scroll("passages", limit=1000)[0]
            if p.payload["paper_id"] == pid
        )

    def ids(c, q):
        return {r["paper"]["id"] for r in c.get("/v1/search", params={"q": q}).json()["results"]}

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
    assert {
        k: rec[k]
        for k in ("owners", "pdf_shas", "anyway", "content_sha", "added_at", "was_abstract")
    } == {
        k: m[k] for k in ("owners", "pdf_shas", "anyway", "content_sha", "added_at", "was_abstract")
    }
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
    hits = real_search(world.db, **QDRANT)("three", "personal", 20, None)  # a job acting for no one
    assert {h["paper_id"] for h in hits} == {"PMID111"}
    assert {c.paper_id for c in candidates(hits, "personal", world.db, world.papers)} == {"PMID111"}


def test_others_cannot_reach_an_upload(world):
    local, bob = world.app("local"), world.app("bob")
    uid = put(local, 111).json()["id"]
    assert local.get(f"/v1/papers/{uid}").status_code == 200
    assert bob.get(f"/v1/papers/{uid}").status_code == 404
    assert local.get(f"/v1/papers/{uid}", params={"edition": "public"}).status_code == 404
    assert bob.get("/v1/papers/111/pdf").json() == {
        "outcome": "abstract_only",
        "pmid": 111,
        "id": "PMID111",
        "title": "A title.",
    }
    r = bob.delete("/v1/papers/111/pdf")
    assert (r.status_code, r.json()["detail"]) == (
        409,
        "only a paper added from a PDF can be removed",
    )
    assert world.db.uploads.find_one(uid)["owners"] == ["local"]


def test_guard_fails_closed(world):
    uid = put(world.app("local"), 111).json()["id"]
    set_owners(world.client, uid, ["bob"])  # the index is wrong; the database is right
    hits = [
        h
        for h in real_search(world.db, **QDRANT)("cells grew slowly", "personal", 20, "bob")
        if h["paper_id"] == uid
    ]
    assert hits  # the index let bob's search reach the copy
    assert candidates(hits, "personal", world.db, world.papers, viewer="bob") == []
    assert candidates(hits, "personal", world.db, world.papers, viewer=None) == []
    assert candidates(hits, "personal", world.db, world.papers, viewer="local") != []


def test_guard_skips_a_vanished_folder(world):
    local = world.app("local")
    uid = put(local, 111).json()["id"]
    hits = real_search(world.db, **QDRANT)("cells grew slowly", "personal", 20, "local")
    assert {h["paper_id"] for h in hits} == {uid}
    shutil.rmtree(world.uploads / uid)  # removed between the search and the read
    assert candidates(hits, "personal", world.db, world.papers, viewer="local") == []
    r = local.get("/v1/search", params={"q": "cells grew slowly"})
    assert r.status_code == 200 and r.json()["results"] == []


def test_viewer_must_be_a_safe_name(world, tmp_path, monkeypatch):
    for bad in ("../x", "a/b", "", "x" * 65, "a b", "local\n"):
        with pytest.raises(ValueError):
            check_viewer(bad)
    assert check_viewer("local") == "local" and check_viewer("A-b_9") == "A-b_9"
    with pytest.raises(ValidationError, match="DOCULIB_USER"):  # at start
        Settings(_env_file=None, user="../x")
    # by the dependency, should a bad one get past the settings
    c = world.app(viewer=None, settings=TEST.model_copy(update={"user": "../x"}))
    assert c.get("/v1/search", params={"q": "three"}).status_code == 403
    assert c.get("/v1/papers/PMID111").status_code == 403
    assert c.get("/v1/papers/111/pdf").status_code == 403
    assert put(c, 111).status_code == 403
    assert c.delete("/v1/papers/111/pdf").status_code == 403
    assert c.post("/v1/claims/support", json={"claim": "Is DnaN a target?"}).status_code == 403
    # and by the inbox itself
    with pytest.raises(ValueError):
        add_pdf(
            111,
            PDF,
            viewer="../x",
            db=world.db,
            http=web(),
            indexer=real_indexer(**QDRANT),
            read=by_doi,
            root=world.papers,
            inbox=world.inbox,
            openrouter_key="test-key",
        )
    assert not world.inbox.exists() and not (tmp_path / "x").exists()


def test_an_upload_without_an_openrouter_key_is_added_with_no_design_and_no_jev_call(world):
    seen = []
    http = web()
    http.event_hooks["request"].append(lambda r: seen.append(str(r.url)))
    out = add_pdf(
        555,
        PDF,
        viewer="local",
        anyway=frozenset({"not_tb"}),
        db=world.db,
        http=http,
        indexer=real_indexer(**QDRANT),
        read=by_doi,
        root=world.papers,
        inbox=world.inbox,
        openrouter_key=None,
    )
    assert out["outcome"] == "added" and out["ranking"]["design"] is False
    assert seen and not any("decisions" in u for u in seen)


def test_remove_puts_the_abstract_back_for_the_uploader(world):
    local = world.app("local")
    uid = put(local, 111).json()["id"]
    out = local.delete("/v1/papers/111/pdf").json()
    assert out == {"outcome": "removed", "pmid": 111, "id": uid, "now": "abstract"}
    assert not (world.uploads / uid).exists() and world.db.uploads.find_one(uid) is None
    assert world.points(uid) == []
    assert world.ids(local, "three") == {"PMID111"}
    assert (world.inbox / "local" / "111.pdf").exists()  # the undo for a wrong add


def test_a_new_pmid_is_an_upload_only(world):
    local, bob = world.app("local"), world.app("bob")
    out = put(local, 555, anyway=("not_tb",)).json()
    assert out["outcome"] == "added" and out["id"].startswith("UP555-")
    assert out["was_abstract"] is False and out["ranking"] == {"citations": True, "design": False}
    assert not (world.papers / "PMID555").exists() and world.db.papers.count_documents({}) == 1
    assert read_meta(out["id"], world.papers)["anyway"] == ["not_tb"]
    assert local.get("/v1/papers/555/pdf").json()["removable"] is True
    assert bob.get("/v1/papers/555/pdf").json()["outcome"] == "not_tb"  # PubMed's answer, as before
    assert bob.delete("/v1/papers/555/pdf").status_code == 404
    assert local.delete("/v1/papers/555/pdf").json()["now"] == "gone"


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
    monkeypatch.setattr(
        "doculib.inbox.put_paper",
        lambda *a, **k: (_ for _ in ()).throw(AutoReconnect("the database went away")),
    )
    assert put(local, 111).status_code == 503
    [uid] = [d.name for d in world.uploads.iterdir()]  # the folder is written, the record not
    assert world.db.uploads.find_one(uid) is None and world.points(uid) == []
    monkeypatch.setattr("doculib.inbox.put_paper", real)
    assert put(local, 111).json()["outcome"] == "added"
    n = len(world.db.uploads.find_one(uid)["passages"])
    assert n >= 2 and len(world.points(uid)) == n

    monkeypatch.setattr(
        "doculib.inbox.put_paper",
        lambda *a, **k: (_ for _ in ()).throw(AutoReconnect("the database went away")),
    )
    assert local.delete("/v1/papers/111/pdf").status_code == 503
    assert not (world.uploads / uid).exists() and world.db.uploads.find_one(uid) is not None
    assert world.points(uid) == []  # the points went first
    monkeypatch.setattr("doculib.inbox.put_paper", real)
    assert local.delete("/v1/papers/111/pdf").json()["now"] == "abstract"
    assert world.db.uploads.find_one(uid) is None and world.points(uid) == []
    assert world.ids(local, "three") == {"PMID111"}


def test_a_remove_whose_points_failed_is_finished_by_removing_again(world):
    local = world.app("local")
    uid = put(local, 111).json()["id"]

    def down(d, pid, root):
        raise RuntimeError("qdrant down")

    with pytest.raises(RuntimeError):
        world.app("local", indexer=down).delete("/v1/papers/111/pdf")
    assert world.db.uploads.find_one(uid) is not None  # the handle the next remove finds
    assert local.delete("/v1/papers/111/pdf").json()["now"] == "abstract"
    assert world.points(uid) == [] and not (world.uploads / uid).exists()
    assert world.db.uploads.find_one(uid) is None
    assert world.ids(local, "three") == {"PMID111"}


def test_claims_search_as_the_viewer(world):
    asked = []

    def search(q, edition, limit, viewer):
        asked.append(viewer)
        return [HIT]

    bob = world.app("bob", search_fn=search, http=keeping_jev())
    r = bob.post("/v1/claims/support", json={"claim": "Is DnaN a target?"})
    assert r.status_code == 200 and r.json()["supports"]
    bob.post("/v1/claims/support/stream", json={"claim": "Is DnaN a target?"})
    bob.get("/v1/search", params={"q": "DnaN"})
    assert asked == ["bob", "bob", "bob"]


OTHER = PDF + b"%%x\n"  # other bytes, the same text when read
CLAIM_Q = {"claim": "Is DnaN a target?"}


def counting(read=by_doi):
    """`read`, recording each path it is given in `.calls`."""

    def r(path):
        r.calls.append(path)
        return read(path)

    r.calls = []
    return r


def owners(world, uid):
    """Who owns copy `uid`: in its record, in its meta.json and on its points."""
    return (
        world.db.uploads.find_one(uid)["owners"],
        read_meta(uid, world.papers)["owners"],
        {o for _, o in world.points(uid)},
    )


def test_same_bytes_join_without_a_read(world):
    read = counting()
    first = put(world.app("local", read_pdf=read), 111).json()
    second = put(world.app("bob", read_pdf=read), 111).json()
    assert len(read.calls) == 1 and first["outcome"] == "added"
    assert second == first  # nothing says someone else had it
    [rec] = world.db.uploads.find()
    assert rec["_id"] == first["id"] and len(rec["pdf_shas"]) == 1
    assert owners(world, rec["_id"]) == (["local", "bob"], ["local", "bob"], {("local", "bob")})
    assert (world.inbox / "bob" / "111.pdf").read_bytes() == PDF
    assert (world.inbox / "bob" / "111.json").exists()
    assert world.ids(world.app("bob"), "cells grew slowly") == {rec["_id"]}


def test_same_text_from_other_bytes_is_one_copy(world):
    read = counting()
    first = put(world.app("local", read_pdf=read), 111).json()
    second = put(world.app("bob", read_pdf=read), 111, body=OTHER).json()
    assert len(read.calls) == 2 and second == first
    [rec] = world.db.uploads.find()
    assert rec["owners"] == ["local", "bob"] and len(set(rec["pdf_shas"])) == 2
    assert read_meta(rec["_id"], world.papers)["pdf_shas"] == rec["pdf_shas"]
    assert (world.inbox / "bob" / "111.pdf").read_bytes() == OTHER


def test_different_text_makes_two_copies(world):
    def other(path):
        return [
            *by_doi(path)[:2],
            {
                "label": "text",
                "level": 0,
                "page": 2,
                "rows": [],
                "text": "the mice were treated daily with the drug " * 40,
            },
        ]

    a = put(world.app("local"), 111).json()
    b = put(world.app("bob", read_pdf=other), 111, body=OTHER).json()
    assert a["outcome"] == b["outcome"] == "added" and a["id"] != b["id"]
    assert sorted((d["_id"], d["owners"]) for d in world.db.uploads.find()) == sorted(
        [(a["id"], ["local"]), (b["id"], ["bob"])]
    )
    assert world.ids(world.app("local"), "cells grew slowly") == {a["id"]}
    assert world.ids(world.app("bob"), "mice treated daily") == {b["id"]}


def test_ticks_follow_the_viewers_own_pdf(world):
    first = put(world.app("local", read_pdf=stamped("local")), 111, anyway=("mismatch",)).json()
    uid = first["id"]
    assert first["outcome"] == "added" and world.db.uploads.find_one(uid)["anyway"] == ["mismatch"]
    read = counting(stamped("bob"))
    bob = world.app("bob", read_pdf=read)
    refused = put(bob, 111).json()  # the same bytes, but not the tick the copy was added with
    assert refused["outcome"] == "mismatch" and refused["first_lines"][0] == "Downloaded by bob"
    assert world.db.uploads.find_one(uid)["owners"] == ["local"]
    assert not (world.inbox / "bob" / "111.pdf").exists()
    assert put(bob, 111, anyway=("mismatch",)).json() == first
    assert len(read.calls) == 1  # with the tick, the same bytes are not read again
    # other bytes of the same text, whose match passes: carol needs no tick
    assert put(world.app("carol"), 111, body=OTHER).json() == first
    assert world.db.uploads.count_documents({}) == 1
    assert world.db.uploads.find_one(uid)["owners"] == ["local", "bob", "carol"]


def test_remove_by_one_keeps_it_for_the_other(world):
    local, bob = world.app("local"), world.app("bob")
    uid = put(local, 111).json()["id"]
    put(bob, 111)
    out = local.delete("/v1/papers/111/pdf").json()
    assert out == {"outcome": "removed", "pmid": 111, "id": uid, "now": "abstract"}
    assert owners(world, uid) == (["bob"], ["bob"], {("bob",)})
    assert world.ids(bob, "cells grew slowly") == {uid}
    assert world.ids(local, "three") == {"PMID111"}
    assert local.get(f"/v1/papers/{uid}").status_code == 404
    assert bob.get(f"/v1/papers/{uid}").status_code == 200
    assert (world.inbox / "local" / "111.pdf").exists()


def test_last_owner_removes_everything(world):
    fake = FakeClaude(answer)
    local, bob = world.app("local"), world.app("bob")
    uid = put(local, 111).json()["id"]
    put(bob, 111)
    for v in ("local", "carol"):  # carol's verdicts are on the abstract
        assert (
            world.app(v, call=fake, http=keeping_jev())
            .post("/v1/claims/support", json=CLAIM_Q)
            .status_code
            == 200
        )

    def mine():
        return [d for d in world.db.decisions.find() if d["passage_id"].startswith(f"{uid}:")]

    rest = [d for d in world.db.decisions.find() if not d["passage_id"].startswith(f"{uid}:")]
    assert mine() and any(d["passage_id"].startswith("PMID111:") for d in rest)
    calls = world.db.calls.count_documents({})
    assert local.delete("/v1/papers/111/pdf").json()["now"] == "abstract"
    assert mine()  # bob still holds the copy
    assert bob.delete("/v1/papers/111/pdf").json() == {
        "outcome": "removed",
        "pmid": 111,
        "id": uid,
        "now": "abstract",
    }
    assert not (world.uploads / uid).exists() and world.db.uploads.find_one(uid) is None
    assert world.points(uid) == [] and mine() == []
    assert list(world.db.decisions.find()) == rest
    assert world.db.calls.count_documents({}) == calls
    assert world.ids(bob, "three") == world.ids(local, "three") == {"PMID111"}


def test_co_owners_share_verdicts(world):
    fake = FakeClaude(answer)

    def ask(v):
        r = world.app(v, call=fake, http=keeping_jev()).post("/v1/claims/support", json=CLAIM_Q)
        return {e["passage_id"] for e in r.json()["supports"]}

    uid = put(world.app("local"), 111).json()["id"]
    seen = ask("local")
    n = len(fake.calls)
    assert n and {p.partition(":")[0] for p in seen} == {uid}
    put(world.app("bob"), 111)
    assert ask("bob") == seen and len(fake.calls) == n


DOWN = AutoReconnect("the database went away")  # any failure; this one answers 503


def _down(*a, **k):
    raise DOWN


def stop_at(m, boundary):
    """The next join or leave fails as it writes `boundary`: the copy's folder (meta.json), its
    record, or its points."""
    if boundary == "folder":
        m.setattr("doculib.inbox.update_meta", _down)
    elif boundary == "record":
        real = Collection.update_one

        def update_one(self, flt, update, *a, **k):
            if self.name == "uploads" and {"$addToSet", "$pull"} & update.keys():
                raise DOWN
            return real(self, flt, update, *a, **k)

        m.setattr(Collection, "update_one", update_one)
    else:
        m.setattr("doculib.index.set_owners", _down)  # read when an app builds its indexer


@pytest.mark.parametrize("boundary", ["folder", "record", "points"])
def test_a_join_that_stopped_is_finished_by_adding_again(world, monkeypatch, boundary):
    first = put(world.app("local"), 111).json()
    uid = first["id"]
    with monkeypatch.context() as m:
        stop_at(m, boundary)
        assert put(world.app("bob"), 111, body=OTHER).status_code == 503
    carol, bob = world.app("carol"), world.app("bob")
    granted = boundary == "points"  # the record, which decides who sees it, was written
    assert world.db.uploads.find_one(uid)["owners"] == (["local", "bob"] if granted else ["local"])
    assert all("bob" not in o for _, o in world.points(uid))  # no tag the record does not grant
    assert bob.get(f"/v1/papers/{uid}").status_code == (200 if granted else 404)
    assert carol.get(f"/v1/papers/{uid}").status_code == 404
    assert world.ids(carol, "cells grew slowly") == {"PMID111"}

    again = put(bob, 111, body=OTHER).json()
    assert again == (
        {"outcome": "already_full_text", "pmid": 111, "id": uid, "source": "pdf", "removable": True}
        if granted
        else first
    )
    assert owners(world, uid) == (["local", "bob"], ["local", "bob"], {("local", "bob")})
    assert world.ids(bob, "cells grew slowly") == {uid}
    assert world.ids(carol, "cells grew slowly") == {"PMID111"}


@pytest.mark.parametrize("boundary", ["folder", "points", "record"])
def test_a_leave_that_stopped_is_finished_by_removing_again(world, monkeypatch, boundary):
    uid = put(world.app("local"), 111).json()["id"]
    put(world.app("bob"), 111)
    with monkeypatch.context() as m:
        stop_at(m, boundary)
        assert world.app("local").delete("/v1/papers/111/pdf").status_code == 503
    local, bob, carol = world.app("local"), world.app("bob"), world.app("carol")
    assert world.db.uploads.find_one(uid)["owners"] == ["local", "bob"]  # the handle
    assert world.ids(bob, "cells grew slowly") == {uid}
    assert bob.get(f"/v1/papers/{uid}").status_code == 200
    assert carol.get(f"/v1/papers/{uid}").status_code == 404

    assert local.delete("/v1/papers/111/pdf").json() == {
        "outcome": "removed",
        "pmid": 111,
        "id": uid,
        "now": "abstract",
    }
    assert owners(world, uid) == (["bob"], ["bob"], {("bob",)})
    assert world.ids(local, "three") == {"PMID111"} and world.ids(bob, "cells grew slowly") == {uid}
    assert local.get(f"/v1/papers/{uid}").status_code == 404


def test_adding_again_after_a_stopped_leave_mends_the_copy(world, monkeypatch):
    """The record still names local, so local still owns the copy: the add puts the folder and
    the points back in line with it."""
    uid = put(world.app("local"), 111).json()["id"]
    put(world.app("bob"), 111)
    with monkeypatch.context() as m:
        stop_at(m, "record")
        assert world.app("local").delete("/v1/papers/111/pdf").status_code == 503
    assert read_meta(uid, world.papers)["owners"] == ["bob"]
    local = world.app("local")
    assert put(local, 111).json()["outcome"] == "already_full_text"
    assert owners(world, uid) == (["local", "bob"], ["local", "bob"], {("local", "bob")})
    assert world.ids(local, "cells grew slowly") == {uid}


def test_a_copy_being_taken_down_is_not_joined(world):
    """local's last-owner remove stopped after emptying the record; bob's add of the same text
    makes the copy afresh instead of joining a copy with no passages, and none of local's cached
    verdicts on it pass to bob."""
    fake = FakeClaude(answer)

    def ask(v):
        r = world.app(v, call=fake, http=keeping_jev()).post("/v1/claims/support", json=CLAIM_Q)
        assert r.status_code == 200

    uid = put(world.app("local"), 111).json()["id"]
    ask("local")
    on_copy = {"passage_id": {"$regex": f"^{uid}:"}}
    assert world.db.decisions.count_documents(on_copy)
    with pytest.raises(RuntimeError):
        world.app("local", indexer=lambda *a: (_ for _ in ()).throw(RuntimeError("down"))).delete(
            "/v1/papers/111/pdf"
        )
    assert world.db.uploads.find_one(uid)["passages"] == []
    bob = world.app("bob")
    out = put(bob, 111).json()
    assert out["outcome"] == "added" and out["id"] == uid and out["passages"] >= 2
    assert owners(world, uid) == (["bob"], ["bob"], {("bob",)})
    assert world.db.decisions.count_documents(on_copy) == 0
    n = len(fake.calls)
    ask("bob")
    assert len(fake.calls) > n  # judged afresh
    assert world.ids(bob, "cells grew slowly") == {uid}
    assert world.ids(world.app("local"), "three") == {"PMID111"}


def stamped(who):
    """A reader whose first page has no DOI and not the title, so the match fails."""
    return reader(f"Downloaded by {who}")


def test_bytes_added_past_a_refusal_the_copy_lacks_are_checked_again(world):
    """Bob's bytes needed a tick local's did not: they are not trusted unread for anyone after
    him, who would otherwise learn that someone holds the paper."""
    first = put(world.app("local"), 111).json()  # the match passes, no tick
    uid = first["id"]
    bob = world.app("bob", read_pdf=stamped("bob"))
    assert put(bob, 111, body=OTHER, anyway=("mismatch",)).json() == first
    assert world.db.uploads.find_one(uid)["owners"] == ["local", "bob"]
    carol = put(world.app("carol", read_pdf=stamped("carol")), 111, body=OTHER).json()
    assert carol["outcome"] == "mismatch" and carol["first_lines"][0] == "Downloaded by carol"
    assert bob.delete("/v1/papers/111/pdf").json()["outcome"] == "removed"
    again = put(bob, 111, body=OTHER).json()
    assert again["outcome"] == "mismatch" and again["first_lines"][0] == "Downloaded by bob"
    assert world.db.uploads.find_one(uid)["owners"] == ["local"]


def test_bytes_needing_fewer_ticks_than_the_copy_still_join(world):
    """Bob's bytes needed no tick where local's needed one: they are not recorded either (step 3
    would ask the next adder of them for local's tick), and whoever adds them next is read and
    joins with no tick."""
    first = put(world.app("local", read_pdf=stamped("local")), 111, anyway=("mismatch",)).json()
    uid = first["id"]
    assert put(world.app("bob"), 111, body=OTHER).json() == first  # the match passes
    assert len(world.db.uploads.find_one(uid)["pdf_shas"]) == 1
    read = counting()
    assert put(world.app("carol", read_pdf=read), 111, body=OTHER).json() == first
    assert len(read.calls) == 1
    assert world.db.uploads.find_one(uid)["owners"] == ["local", "bob", "carol"]
