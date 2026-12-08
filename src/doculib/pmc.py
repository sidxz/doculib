"""Fetch one article's metadata and JATS XML from the PMC open-access bucket, once."""

import gzip
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from doculib.config import BUCKET


def retrying_get(client: httpx.Client, tries: int = 3) -> Callable[..., httpx.Response]:
    """A GET that retries transport errors, 429 and 5xx (sleeping 1, 2, 4 s) and then raises.

    Any other response, a 404 included, is returned as it is.
    """

    def get(url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        for i in range(tries):
            last = i == tries - 1
            try:
                r = client.get(url, params=params)
            except httpx.TransportError:  # timeouts, resets, refused connections
                if last:
                    raise
            else:
                if r.status_code != 429 and r.status_code < 500:
                    return r
                if last:
                    r.raise_for_status()
            time.sleep(2**i)
        raise AssertionError("unreachable")

    return get


def write_gz(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(gzip.compress(data))
    tmp.replace(path)  # a crash never leaves a half-written file under the real name


def fetch_article(
    get: Callable[[str], httpx.Response], pmcid: str, raw_dir: Path
) -> dict[str, Any] | None:
    """The bucket's metadata for `pmcid`, or None when the bucket does not hold it."""
    js, miss = raw_dir / f"{pmcid}.json.gz", raw_dir / f"{pmcid}.miss"
    if js.exists():
        kept: dict[str, Any] = json.loads(gzip.decompress(js.read_bytes()))
        return kept
    if miss.exists():
        return None

    version = 1
    r = get(f"{BUCKET}/{pmcid}.1/{pmcid}.1.json")
    if r.status_code == 404:
        listing = get(f"{BUCKET}/?list-type=2&prefix={pmcid}.")
        listing.raise_for_status()
        key = re.compile(re.escape(pmcid) + r"\.(\d+)/")
        versions = [
            int(m[1])
            for k in re.findall(r"<Key>([^<]+)</Key>", listing.text)
            if (m := key.match(k))
        ]
        if not versions:
            raw_dir.mkdir(parents=True, exist_ok=True)
            miss.touch()
            return None
        version = max(versions)
        r = get(f"{BUCKET}/{pmcid}.{version}/{pmcid}.{version}.json")
    r.raise_for_status()
    x = get(f"{BUCKET}/{pmcid}.{version}/{pmcid}.{version}.xml")
    x.raise_for_status()

    raw_dir.mkdir(parents=True, exist_ok=True)
    write_gz(raw_dir / f"{pmcid}.xml.gz", x.content)
    write_gz(js, r.content)  # last: its presence means both files are complete
    fetched: dict[str, Any] = json.loads(r.content)
    return fetched


def load_article(pmcid: str, raw_dir: Path) -> tuple[dict[str, Any], bytes] | None:
    """Metadata and XML from disk, or None. Never touches the network."""
    js = raw_dir / f"{pmcid}.json.gz"
    if not js.exists():
        return None
    xml = gzip.decompress((raw_dir / f"{pmcid}.xml.gz").read_bytes())
    return json.loads(gzip.decompress(js.read_bytes())), xml
