"""Qdrant collection, embedding, upsert and hybrid search over passages."""

import json
import sqlite3
import uuid
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from qdrant_client import QdrantClient, models

from doculib.config import COLLECTION, DENSE_DATATYPE, EMBED_DIM, EMBED_MODEL, PAPERS, SPARSE_MODEL
from doculib.folders import read_lines

Dense = Callable[[list[str]], list[list[float]]]
Sparse = Callable[..., list[tuple[list[int], list[float]]]]  # (texts, query=False)
SEARCH_MARGIN = 8


def load_models(device: str = "cuda") -> tuple[Dense, Sparse]:
    from fastembed import SparseTextEmbedding
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(EMBED_MODEL, device=device)
    bm25 = SparseTextEmbedding(SPARSE_MODEL)

    def dense(texts: list[str]) -> list[list[float]]:
        return st.encode(texts, batch_size=32, normalize_embeddings=True).tolist()

    def sparse(texts: list[str], query: bool = False) -> list[tuple[list[int], list[float]]]:
        out = bm25.query_embed(texts) if query else bm25.embed(texts)
        return [(e.indices.tolist(), e.values.tolist()) for e in out]

    return dense, sparse


def ensure_collection(client: QdrantClient, name: str = COLLECTION,
                      datatype: str = DENSE_DATATYPE) -> None:
    if client.collection_exists(name):
        return
    client.create_collection(
        name,
        vectors_config={"dense": models.VectorParams(
            size=EMBED_DIM, distance=models.Distance.COSINE, datatype=models.Datatype(datatype))},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for field in ("editions", "paper_id"):
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)


def embed_text(title: str, section: str, text: str) -> str:
    return f"{title} | {section}\n{text}" if section else f"{title}\n{text}"


def _point_id(passage_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, passage_id))


def index_passages(client: QdrantClient, con: sqlite3.Connection, dense: Dense, sparse: Sparse,
                   root: Path = PAPERS, batch: int = 64, paper_id: str | None = None) -> int:
    """Embed and upsert passages Qdrant lacks or holds with other text, of one paper when
    `paper_id` is given; a rerun is a resume."""
    rows = con.execute(
        "SELECT p.id, p.paper_id, p.first_line, p.last_line, p.section, p.kind,"
        " d.title, d.editions, d.year, p.sha"
        " FROM passages p JOIN documents d ON d.id = p.paper_id"
        " WHERE ? IS NULL OR p.paper_id = ? ORDER BY p.id", (paper_id, paper_id))
    added = 0
    while chunk := rows.fetchmany(batch):
        ids = [_point_id(r[0]) for r in chunk]
        have = {str(p.id): p.payload.get("sha") for p in client.retrieve(
            COLLECTION, ids, with_payload=["sha"], with_vectors=False)}
        todo = [(i, r) for i, r in zip(ids, chunk) if have.get(i) != r[9]]
        if not todo:
            continue
        texts = [embed_text(r[6] or "", r[4], "\n".join(read_lines(r[1], r[2], r[3], root)))
                 for _, r in todo]
        points = [
            models.PointStruct(
                id=i,
                vector={"dense": d, "sparse": models.SparseVector(indices=s[0], values=s[1])},
                payload={"passage_id": r[0], "paper_id": r[1], "first": r[2], "last": r[3],
                         "section": r[4], "kind": r[5], "editions": json.loads(r[7]),
                         "year": r[8], "sha": r[9]})
            for (i, r), d, s in zip(todo, dense(texts), sparse(texts))
        ]
        client.upsert(COLLECTION, points=points)
        added += len(points)
    return added


def prune(client: QdrantClient, con: sqlite3.Connection, paper_id: str | None = None) -> int:
    """Delete points whose passage SQLite no longer holds, of one paper when `paper_id` is
    given; return how many."""
    keep = {r[0] for r in con.execute("SELECT id FROM passages WHERE ? IS NULL OR paper_id = ?",
                                      (paper_id, paper_id))}
    only = None if paper_id is None else models.Filter(must=[models.FieldCondition(
        key="paper_id", match=models.MatchValue(value=paper_id))])
    stale, offset = [], None
    while True:
        points, offset = client.scroll(COLLECTION, scroll_filter=only, limit=10_000, offset=offset,
                                       with_payload=["passage_id"], with_vectors=False)
        stale += [p.id for p in points if p.payload["passage_id"] not in keep]
        if offset is None:
            break
    for i in range(0, len(stale), 1000):
        client.delete(COLLECTION, points_selector=models.PointIdsList(points=stale[i:i + 1000]))
    return len(stale)


def sync_editions(client: QdrantClient, con: sqlite3.Connection) -> None:
    """Copy each paper's editions from SQLite to its points, after the rule table changes."""
    by_editions = defaultdict(list)
    for pid, editions in con.execute("SELECT id, editions FROM documents"):
        by_editions[editions].append(pid)
    for editions, pids in by_editions.items():
        for i in range(0, len(pids), 1000):
            client.set_payload(
                COLLECTION, payload={"editions": json.loads(editions)},
                points=models.Filter(must=[models.FieldCondition(
                    key="paper_id", match=models.MatchAny(any=pids[i:i + 1000]))]))


def search(client: QdrantClient, dense: Dense, sparse: Sparse, query: str,
           edition: str = "personal", limit: int = 20) -> list[dict]:
    """Dense and BM25 prefetches, each filtered to one edition, fused by reciprocal rank."""
    only = models.Filter(must=[models.FieldCondition(
        key="editions", match=models.MatchValue(value=edition))])
    n = max(limit, 100)
    (dv,), ((si, sv),) = dense([query]), sparse([query], query=True)
    res = client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(query=dv, using="dense", limit=n, filter=only),
            models.Prefetch(query=models.SparseVector(indices=si, values=sv), using="sparse",
                            limit=n, filter=only),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=only,
        limit=limit + SEARCH_MARGIN,
        with_payload=True,
    )
    # Fused scores tie, in pairs or larger groups, and Qdrant orders ties arbitrarily: fetch past
    # the cut, then sort by passage id within a score, so the order is fixed and so is which tied
    # points make the cut.
    # ponytail: holds while the ties at the cut end within SEARCH_MARGIN places past it; fetch
    # every point at the cut score if a larger tie ever shows
    hits = sorted(res.points, key=lambda p: (-p.score, p.payload["passage_id"]))[:limit]
    keys = ("passage_id", "paper_id", "first", "last", "section", "kind")
    return [{"score": p.score, **{k: p.payload[k] for k in keys}} for p in hits]
