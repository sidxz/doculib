"""tools.owner: one iD's uploads moved to another."""

import json

import pytest
from conftest import mongo_db
from qdrant_client import QdrantClient, models

from doculib.index import COLLECTION, EMBED_DIM, ensure_collection
from doculib.tools import owner

OLD, NEW = "0000-0001-0000-0001", "0000-0002-0000-0002"


def world(tmp_path, both_inbox=False):
    papers = tmp_path / "papers"
    d = tmp_path / "uploads" / "UP111-0123456789ab"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"id": "UP111-0123456789ab", "owners": [OLD, "x"]}))
    db = mongo_db(tmp_path)
    db.uploads.insert_one({"_id": "UP111-0123456789ab", "owners": [OLD, "x"]})
    db.uploads.insert_one({"_id": "UP222-0123456789ab", "owners": ["x"]})
    client = QdrantClient(":memory:")
    ensure_collection(client)
    client.upsert(
        COLLECTION,
        [
            models.PointStruct(
                id=1,
                vector={
                    "dense": [0.1] * EMBED_DIM,
                    "sparse": models.SparseVector(indices=[0], values=[1.0]),
                },
                payload={"paper_id": "UP111-0123456789ab", "owners": [OLD, "x"]},
            )
        ],
    )
    inbox = tmp_path / "inbox"
    (inbox / OLD).mkdir(parents=True)
    if both_inbox:
        (inbox / NEW).mkdir()
    return db, client, papers, inbox


def test_the_owner_moves_everywhere_and_a_second_run_changes_nothing(tmp_path):
    db, client, papers, inbox = world(tmp_path)
    assert owner.move(db, client, papers, inbox, OLD, NEW) == [
        f"upload UP111-0123456789ab: {OLD} -> {NEW}",
        f"inbox {OLD} -> {NEW}",
    ]
    assert db.uploads.find_one({"_id": "UP111-0123456789ab"})["owners"] == [NEW, "x"]
    assert db.uploads.find_one({"_id": "UP222-0123456789ab"})["owners"] == ["x"]
    meta = json.loads((tmp_path / "uploads" / "UP111-0123456789ab" / "meta.json").read_text())
    assert meta["owners"] == [NEW, "x"]
    assert client.scroll(COLLECTION)[0][0].payload["owners"] == [NEW, "x"]
    assert (inbox / NEW).is_dir() and not (inbox / OLD).exists()
    assert owner.move(db, client, papers, inbox, OLD, NEW) == []


def test_it_refuses_when_both_inbox_folders_exist(tmp_path):
    db, client, papers, inbox = world(tmp_path, both_inbox=True)
    with pytest.raises(ValueError, match="both"):
        owner.move(db, client, papers, inbox, OLD, NEW)
    assert db.uploads.find_one({"_id": "UP111-0123456789ab"})["owners"] == [OLD, "x"]
    assert (inbox / OLD).is_dir()


def test_a_run_that_died_before_qdrant_is_finished_by_the_next(tmp_path):
    db, client, papers, inbox = world(tmp_path)
    pid = "UP111-0123456789ab"
    # Mongo and meta.json done
    db.uploads.update_one({"_id": pid}, {"$set": {"owners": [NEW, "x"]}})
    meta = tmp_path / "uploads" / pid / "meta.json"
    meta.write_text(json.dumps({"id": pid, "owners": [NEW, "x"]}))
    assert client.scroll(COLLECTION)[0][0].payload["owners"] == [OLD, "x"]  # Qdrant not
    assert owner.move(db, client, papers, inbox, OLD, NEW)[0] == f"upload {pid}: {OLD} -> {NEW}"
    assert client.scroll(COLLECTION)[0][0].payload["owners"] == [NEW, "x"]
    assert owner.move(db, client, papers, inbox, OLD, NEW) == []


def test_every_page_of_old_points_is_read(tmp_path):
    db, client, papers, inbox = world(tmp_path)
    for i in range(2, 6):  # more uploads' points than one page of 2
        db.uploads.insert_one({"_id": f"UP{i}00-0123456789ab", "owners": [NEW]})
        client.upsert(
            COLLECTION,
            [
                models.PointStruct(
                    id=i,
                    vector={
                        "dense": [0.1] * EMBED_DIM,
                        "sparse": models.SparseVector(indices=[0], values=[1.0]),
                    },
                    payload={"paper_id": f"UP{i}00-0123456789ab", "owners": [OLD]},
                )
            ],
        )
    owner.move(db, client, papers, inbox, OLD, NEW, page=2)
    assert {tuple(p.payload["owners"]) for p in client.scroll(COLLECTION, limit=100)[0]} == {
        (NEW, "x"),
        (NEW,),
    }


def test_an_orphan_upload_never_ends_up_with_empty_owners(tmp_path):
    db, client, papers, inbox = world(tmp_path)  # UP111 has points, a record and a folder
    db.uploads.delete_one({"_id": "UP111-0123456789ab"})  # now only Qdrant knows it
    (tmp_path / "uploads" / "UP111-0123456789ab" / "meta.json").unlink()
    owner.move(db, client, papers, inbox, OLD, NEW)
    assert client.scroll(COLLECTION)[0][0].payload["owners"] == [NEW, "x"]
