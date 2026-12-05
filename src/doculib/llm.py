"""Credentials, Claude request parameters, one real-time or streamed call, and reading a reply."""

import logging
import os
from collections.abc import Callable, Iterator
from pathlib import Path

from doculib.config import EFFORT, ENV_FILE, PRICE

Call = Callable[[dict], tuple[str | None, dict]]  # params -> (JSON text or None, info)
StreamCall = Callable[[dict], Iterator[str | dict]]  # params -> text pieces, then one info dict
FALLBACK_BETA = "server-side-fallback-2026-07-01"
log = logging.getLogger(__name__)
_unpriced: set[str] = set()  # served models PRICE lacks, already warned about


def load_env(path: Path = ENV_FILE) -> None:
    """KEY=value lines into os.environ, never overriding what is set; logs nothing."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.removeprefix("export ").split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def require(name: str) -> str:
    if not os.environ.get(name):
        raise RuntimeError(f"{name} is not set; put it in {ENV_FILE}")
    return os.environ[name]


def anthropic_client():
    import anthropic

    return anthropic.Anthropic(max_retries=4)  # ANTHROPIC_API_KEY or an `ant auth login` profile


def params(model: str, system: str, user: str, schema: dict, max_tokens: int = 16000) -> dict:
    """One request; valid for messages.create and as a batch request's params."""
    return {"model": model, "max_tokens": max_tokens, "system": system,
            "messages": [{"role": "user", "content": user}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": EFFORT[model],
                              "format": {"type": "json_schema", "schema": schema}}}


def read_message(m) -> tuple[str | None, dict]:
    """The JSON text, or None on a refusal, a cut-off or no text; and what the reply cost."""
    info = {"input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens,
            "served_by": m.model, "stop_reason": m.stop_reason, "refusal": None,
            "attempts": [(a.model, a.input_tokens, a.output_tokens)  # one per fallback attempt
                         for a in getattr(m.usage, "iterations", None) or []]}
    if m.stop_reason == "refusal":
        info["refusal"] = getattr(m.stop_details, "category", None) or "unknown"
        return None, info
    if m.stop_reason == "max_tokens":
        return None, info
    after = max((i for i, b in enumerate(m.content) if b.type == "fallback"), default=-1)
    text = "".join(b.text for b in m.content[after + 1:] if b.type == "text")  # the rescuer's
    return text or None, info


def call_claude(client, p: dict) -> tuple[str | None, dict]:
    """The real `Call`. Opus carries the server-side refusal fallback; batches cannot."""
    if p["model"].startswith("claude-opus"):
        m = client.beta.messages.create(**p, betas=[FALLBACK_BETA], fallbacks="default")
    else:
        m = client.messages.create(**p)
    return read_message(m)


def stream_claude(client, p: dict) -> Iterator[str | dict]:
    """The real `StreamCall`, with the refusal fallback; a rescue continues on the same stream."""
    # a mid-stream fallback continues the declined text and never invalidates it: one answer
    with client.beta.messages.stream(**p, betas=[FALLBACK_BETA], fallbacks="default") as s:
        yield from s.text_stream
        yield read_message(s.get_final_message())[1]


def cost(model: str, info: dict, batch: bool = False) -> float:
    """Each attempt at its own model's price: a declined attempt is still billed for its input."""
    attempts = info.get("attempts") or [
        (info.get("served_by"), info["input_tokens"], info["output_tokens"])]
    usd = 0.0
    for served, tin, tout in attempts:
        pin, pout = PRICE[model] if not served else PRICE.get(served) or _dearest(served)
        usd += tin * pin + tout * pout
    return usd / 1e6 * (0.5 if batch else 1)


def _dearest(served: str) -> tuple[float, float]:
    """PRICE's highest input and output prices, so a cost is never below what was paid."""
    if served not in _unpriced:
        _unpriced.add(served)
        log.warning("no price for %s in PRICE; counting it at the dearest row", served)
    return max(p for p, _ in PRICE.values()), max(p for _, p in PRICE.values())


def schema_of(model_cls) -> dict:
    return model_cls.model_json_schema()
