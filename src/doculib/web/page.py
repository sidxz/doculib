"""GET / and GET /settings: the page, under a Content-Security-Policy made for it."""

import base64
import hashlib
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

PAGE = Path(__file__).parent.parent / "static" / "index.html"
router = APIRouter()


def page_policy(html: str, analytics: dict[str, Any] | None) -> str:
    """The page's Content-Security-Policy: its one inline script, by hash, Umami's host only where
    the site counts visits, and everything else from this site alone."""
    m = re.search(r"<script>(.*?)</script>", html, re.DOTALL)
    assert m is not None, "the page has its one inline script"
    script = m.group(1)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    umami = ""
    if analytics:
        src = urlsplit(analytics["src"])
        umami = f" {src.scheme}://{src.netloc}"
    # ponytail: inline styles allowed; hash the <style> and drop the svg's style= to tighten
    return (
        f"default-src 'self'; script-src 'sha256-{digest}'{umami}; "
        f"connect-src 'self'{umami}; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )


@router.get("/", include_in_schema=False)
@router.get("/settings", include_in_schema=False)  # the same page; its script shows the keys
def page(request: Request) -> FileResponse:  # no-cache: a redeployed page is picked up on load
    return FileResponse(
        PAGE,
        media_type="text/html",
        headers={"Cache-Control": "no-cache", "Content-Security-Policy": request.app.state.policy},
    )
