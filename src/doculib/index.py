"""Qdrant collection, embedding, upsert and hybrid search over passages. The corpus and the
uploads share one collection; only upload points carry `owners`."""

import uuid
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from itertools import batched
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from doculib.config import COLLECTION, EMBED_DIM, EMBED_MODEL, SPARSE_MODEL
from doculib.db import Db
from doculib.folders import read_lines

Dense = Callable[[list[str]], list[list[float]]]
Sparse = Callable[..., list[tuple[list[int], list[float]]]]  # (texts, query=False)
SEARCH_MARGIN = 8


def load_models(device: str | None = None) -> tuple[Dense, Sparse]:
    """The dense and sparse embedders; `device` None is the GPU if there is one, else the CPU."""
    import torch
    from fastembed import SparseTextEmbedding
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(
        EMBED_MODEL, device=device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    bm25 = SparseTextEmbedding(SPARSE_MODEL)

    def dense(texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = st.encode(
            texts, batch_size=32, normalize_embeddings=True
        ).tolist()
        return vectors

    def sparse(texts: list[str], query: bool = False) -> list[tuple[list[int], list[float]]]:
        out = bm25.query_embed(texts) if query else bm25.embed(texts)
        return [(e.indices.tolist(), e.values.tolist()) for e in out]

    return dense, sparse


# An int8 copy of the dense vectors kept in RAM: the search walks it and reads only the candidates'
# full vectors from disk, so a cold index on slow storage answers in time. Rescored with 2x
# oversampling, its top 20 matched an exact search as well as the float index did (99.1% to 98.8%,
# 97 queries, 2026-12-10); without rescoring, 91%.
QUANTIZED = models.ScalarQuantization(
    scalar=models.ScalarQuantizationConfig(
        type=models.ScalarType.INT8, quantile=0.99, always_ram=True
    )
)
RESCORED = models.SearchParams(
    quantization=models.QuantizationSearchParams(rescore=True, oversampling=2.0)
)


def ensure_collection(
    client: QdrantClient, name: str = COLLECTION, datatype: str = "float32"
) -> None:
    """The collection and its keyword indexes; an existing collection gains the owners index and
    the quantized vectors."""
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config={
                "dense": models.VectorParams(
                    size=EMBED_DIM,
                    distance=models.Distance.COSINE,
                    datatype=models.Datatype(datatype),
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
            quantization_config=QUANTIZED,
        )
        for field in ("editions", "paper_id"):
            client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    info = client.get_collection(name)
    if "owners" not in info.payload_schema:
        client.create_payload_index(name, "owners", models.PayloadSchemaType.KEYWORD)
    if info.config.quantization_config is None:
        client.update_collection(name, quantization_config=QUANTIZED)


def embed_text(title: str, section: str, text: str) -> str:
    return f"{title} | {section}\n{text}" if section else f"{title}\n{text}"


def _point_id(passage_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, passage_id))


def _passages(db: Db, paper_id: str | None) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """(paper, passage) for every corpus passage, or for one paper's (corpus or upload) when
    `paper_id` is given."""
    # a getMore every 100 papers, so the cursor never idles out while a batch is embedded
    only = {} if paper_id is None else {"_id": paper_id}
    coll = db.uploads if paper_id and paper_id.startswith("UP") else db.papers
    for d in (
        coll.find(only, {"title": 1, "editions": 1, "year": 1, "owners": 1, "passages": 1})
        .sort("_id")
        .batch_size(100)
    ):
        for p in d["passages"]:
            yield d, p


def index_passages(
    client: QdrantClient,
    db: Db,
    dense: Dense,
    sparse: Sparse,
    root: Path,
    batch: int = 64,
    paper_id: str | None = None,
) -> int:
    """Embed and upsert passages Qdrant lacks or holds with other text, of one paper when
    `paper_id` is given; a rerun is a resume."""
    added = 0
    for chunk in batched(_passages(db, paper_id), batch):
        ids = [_point_id(p["id"]) for _, p in chunk]
        have = {
            str(x.id): (x.payload or {}).get("sha")
            for x in client.retrieve(COLLECTION, ids, with_payload=["sha"], with_vectors=False)
        }
        todo = [(i, d, p) for i, (d, p) in zip(ids, chunk, strict=True) if have.get(i) != p["sha"]]
        if not todo:
            continue
        texts = [
            embed_text(
                d["title"] or "",
                p["section"],
                "\n".join(read_lines(d["_id"], p["first"], p["last"], root)),
            )
            for _, d, p in todo
        ]
        points = [
            models.PointStruct(
                id=i,
                vector={"dense": dv, "sparse": models.SparseVector(indices=s[0], values=s[1])},
                payload={
                    "passage_id": p["id"],
                    "paper_id": d["_id"],
                    "first": p["first"],
                    "last": p["last"],
                    "section": p["section"],
                    "kind": p["kind"],
                    "editions": d["editions"],
                    "year": d["year"],
                    "sha": p["sha"],
                    **({"owners": d["owners"]} if "owners" in d else {}),
                },
            )
            for (i, d, p), dv, s in zip(todo, dense(texts), sparse(texts), strict=True)
        ]
        client.upsert(COLLECTION, points=points)
        added += len(points)
    return added


def prune(client: QdrantClient, db: Db, paper_id: str | None = None) -> int:
    """Delete points whose passage the database no longer holds, of one paper when `paper_id`
    is given; return how many."""
    keep = {p["id"] for _, p in _passages(db, paper_id)}
    # the whole-collection prune sees corpus points only: an upload indexed during its scroll
    # would not be in any keep-set
    only = (
        models.Filter(
            must=[models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))]
        )
        if paper_id
        else models.Filter(
            must=[models.IsEmptyCondition(is_empty=models.PayloadField(key="owners"))]
        )
    )
    stale, offset = [], None
    while True:
        points, offset = client.scroll(
            COLLECTION,
            scroll_filter=only,
            limit=10_000,
            offset=offset,
            with_payload=["passage_id"],
            with_vectors=False,
        )
        stale += [p.id for p in points if (p.payload or {})["passage_id"] not in keep]
        if offset is None:
            break
    for i in range(0, len(stale), 1000):
        client.delete(COLLECTION, points_selector=models.PointIdsList(points=stale[i : i + 1000]))
    return len(stale)


def sync_editions(client: QdrantClient, db: Db) -> None:
    """Copy each paper's editions from the database to its points, after the rule table
    changes."""
    by_editions = defaultdict(list)
    for d in db.papers.find({}, {"editions": 1}):
        by_editions[tuple(d["editions"])].append(d["_id"])
    for editions, pids in by_editions.items():
        for i in range(0, len(pids), 1000):
            client.set_payload(
                COLLECTION,
                payload={"editions": list(editions)},
                points=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="paper_id", match=models.MatchAny(any=pids[i : i + 1000])
                        )
                    ]
                ),
            )


def set_owners(client: QdrantClient, paper_id: str, owners: list[str]) -> None:
    """`owners` on every point of the upload `paper_id`."""
    client.set_payload(
        COLLECTION,
        payload={"owners": owners},
        points=models.Filter(
            must=[models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))]
        ),
    )


def search(
    client: QdrantClient,
    dense: Dense,
    sparse: Sparse,
    query: str,
    edition: str = "personal",
    limit: int = 20,
    viewer: str | None = None,
    hidden: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Dense and BM25 prefetches fused by reciprocal rank, each over the edition's corpus points
    but the papers in `hidden` and, given a viewer, the viewer's own upload points. The filter
    keeps others' uploads from taking places; the guard in retrieve.candidates protects them."""
    ed = models.FieldCondition(key="editions", match=models.MatchValue(value=edition))
    only = models.Filter(
        must=[ed, models.IsEmptyCondition(is_empty=models.PayloadField(key="owners"))],
        must_not=[models.FieldCondition(key="paper_id", match=models.MatchAny(any=list(hidden)))]
        if hidden
        else None,
    )
    if viewer is not None:
        only = models.Filter(
            should=[
                only,
                models.Filter(
                    must=[
                        ed,
                        models.FieldCondition(key="owners", match=models.MatchValue(value=viewer)),
                    ]
                ),
            ]
        )
    n = max(limit, 100)
    (dv,), ((si, sv),) = dense([query]), sparse([query], query=True)
    res = client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(query=dv, using="dense", limit=n, filter=only, params=RESCORED),
            models.Prefetch(
                query=models.SparseVector(indices=si, values=sv),
                using="sparse",
                limit=n,
                filter=only,
            ),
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
    hits = sorted(res.points, key=lambda p: (-p.score, (p.payload or {})["passage_id"]))[:limit]
    keys = ("passage_id", "paper_id", "first", "last", "section", "kind")
    return [{"score": p.score, **{k: (p.payload or {})[k] for k in keys}} for p in hits]
