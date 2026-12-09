"""python -m doculib.tools.owner --from OLD --to NEW: the uploads of one iD moved to another.

OLD becomes NEW in the uploads' records, each upload folder's meta.json, the upload points in
Qdrant, and the inbox folder's name. Run again, it changes nothing."""

import argparse
import sys
from pathlib import Path

from qdrant_client import QdrantClient, models

from doculib.config import COLLECTION, check_viewer
from doculib.db import Db, connect
from doculib.folders import _put_meta, read_meta
from doculib.index import set_owners
from doculib.logs import configure
from doculib.settings import get_settings


def _swapped(owners: list[str], old: str, new: str) -> list[str]:
    return list(dict.fromkeys(new if o == old else o for o in owners))


def move(
    db: Db, client: QdrantClient, papers: Path, inbox: Path, old: str, new: str, page: int = 1000
) -> list[str]:
    """Replace `old` with `new`; returns what was changed, one line each. Refuses (ValueError,
    nothing changed) if both inbox folders exist."""
    if (inbox / old).exists() and (inbox / new).exists():
        raise ValueError(f"both {inbox / old} and {inbox / new} exist; merge them by hand first")
    changed = []
    folders = papers.parent / "uploads"
    in_folders = {
        m.parent.name
        for m in folders.glob("*/meta.json")
        if old in read_meta(m.parent.name, papers).get("owners", [])
    }
    held: dict[str, list[str]] = {}  # points a run died before fixing: found by their own tag
    only_old = models.Filter(
        must=[models.FieldCondition(key="owners", match=models.MatchValue(value=old))]
    )
    offset = None
    while True:
        points, offset = client.scroll(
            COLLECTION,
            scroll_filter=only_old,
            limit=page,
            offset=offset,
            with_payload=["paper_id", "owners"],
            with_vectors=False,
        )
        for p in points:
            if p.payload:
                held.setdefault(p.payload["paper_id"], p.payload["owners"])
        if offset is None:
            break
    ids = sorted(
        {d["_id"] for d in db.uploads.find({"owners": old}, {"_id": 1})} | in_folders | held.keys()
    )
    # Qdrant, then meta.json, then Mongo last: a run that dies is finished by the next
    for pid in ids:
        rec = db.uploads.find_one({"_id": pid}, {"owners": 1})
        m = folders / pid / "meta.json"
        meta = read_meta(pid, papers) if m.exists() else None
        # never empty: empty owners would make an upload's points visible to everyone
        owners = _swapped((rec or meta or {}).get("owners") or held.get(pid, []), old, new)
        if not owners:
            continue
        set_owners(client, pid, owners)
        if meta and old in meta.get("owners", []):
            _put_meta(m.parent, meta | {"owners": owners})
        if rec:
            db.uploads.update_one({"_id": pid}, {"$set": {"owners": owners}})
        changed.append(f"upload {pid}: {old} -> {new}")
    if (inbox / old).exists():
        (inbox / old).rename(inbox / new)
        changed.append(f"inbox {old} -> {new}")
    return changed


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    configure(s.log_level)
    ap = argparse.ArgumentParser(prog="python -m doculib.tools.owner")
    ap.add_argument("--from", dest="old", type=check_viewer, required=True)
    ap.add_argument("--to", dest="new", type=check_viewer, required=True)
    a = ap.parse_args(argv)
    client = QdrantClient(s.qdrant_url, api_key=s.qdrant_api_key, timeout=300)
    try:
        changed = move(connect(s.mongo, s.mongo_db), client, s.papers, s.inbox, a.old, a.new)
    except ValueError as e:
        sys.exit(str(e))
    print("\n".join(changed) or "nothing changed")


if __name__ == "__main__":
    main()
