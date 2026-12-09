"""Credentials, Claude request parameters, one real-time or streamed call on Claude or OpenAI,
and reading a reply."""

import logging
import os
import threading
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel

from doculib.config import (
    EFFORT,
    OPENROUTER_HOSTS,
    OPENROUTER_IDS,
    PRICE,
    ROUTE_NAMES,
    WEB_SEARCH_USD,
    Route,
    provider,
    served_on,
)
from doculib.logs import cause

Call = Callable[
    [dict[str, Any]], tuple[str | None, dict[str, Any]]
]  # params -> (JSON text or None, info)
StreamCall = Callable[
    [dict[str, Any]], Iterator[str | dict[str, Any]]
]  # params -> text pieces, then one info dict
ClientFactory = Callable[[str | None, str], Any]  # (base_url, key) -> an SDK client
OPENROUTER = "https://openrouter.ai/api"  # the Anthropic SDK's base; the OpenAI SDK's adds /v1
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# OpenAI turning a request away for policy, as a 400's code or a failed response's error.code:
# the policy codes the openai SDK's ResponseError lists (types/responses/response_error.py)
POLICY = {"invalid_prompt", "bio_policy"}
log = logging.getLogger(__name__)
slog = structlog.get_logger(__name__)
_unpriced: set[str] = set()  # served models PRICE lacks, already warned about
# The SDKs' clients and replies are Any here: tests pass fakes for both, and the replies'
# beta fields (fallback blocks, usage.iterations, a message's phase) are read through getattr


class ModelError(Exception):
    """A model service failed in a way that is not a refusal; `status_code` is the HTTP status it
    answered with, if any."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def key_failed(route: Route, status: int) -> bool:
    """Whether `status` from `route` says the person's key failed: 401 or 402 (no credit) from
    any, 403 from Anthropic or OpenAI. OpenRouter's 403 is its moderation flagging the input,
    which fails that call alone."""
    return status in (401, 402) or (status == 403 and route != "openrouter")


class KeyRefused(ModelError):
    """The person's own key failed (key_failed): the ask stops instead of failing open. The message
    names the provider and the status, never the key."""

    def __init__(self, route: Route, status: int):
        name = ROUTE_NAMES[route]
        super().__init__(
            f"{name} says your account has no credit (status 402)"
            if status == 402
            else f"{name} refused your key (status {status}); check it in Settings",
            status,
        )


def _own_key(route: Route, e: Exception) -> None:
    """Raise KeyRefused when `e` is the provider refusing the person's key or its credit."""
    status = getattr(e, "status_code", None)
    if isinstance(status, int) and key_failed(route, status):
        raise KeyRefused(route, status) from e


class NoKey(Exception):
    """The route a call needs has no saved key."""

    def __init__(self, route: Route):
        super().__init__(f"No {ROUTE_NAMES[route]} key saved; add one in Settings")


def route_for(model: str, step: str, keys: Mapping[Route, str], asked: Route | None) -> Route:
    """The route a call goes by: the one asked for, else the maker's, else OpenRouter."""
    if asked:
        if asked not in keys:
            raise NoKey(asked)
        if model not in served_on(asked, step):
            raise ValueError(f"{ROUTE_NAMES[asked]} does not serve {model} for the {step}")
        return asked
    if (maker := provider(model)) in keys:
        return maker
    if "openrouter" in keys and model in served_on("openrouter", step):
        return "openrouter"
    raise NoKey(provider(model))


def load_env(path: Path) -> None:
    """KEY=value lines into os.environ, never overriding what is set; logs nothing."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.removeprefix("export ").split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def anthropic_client(base_url: str | None, key: str) -> Any:
    import anthropic

    if base_url:  # a bearer token only: no X-Api-Key, whatever the environment holds
        return anthropic.Anthropic(auth_token=key, base_url=base_url, max_retries=4)
    return anthropic.Anthropic(api_key=key, max_retries=4)


def openai_client(base_url: str | None, key: str) -> Any:
    import openai

    return openai.OpenAI(api_key=key, base_url=base_url, max_retries=4)


def params(
    model: str, system: str, user: str, schema: dict[str, Any], max_tokens: int = 16000
) -> dict[str, Any]:
    """One request, as messages.create takes it."""
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": EFFORT[model],
            "format": {"type": "json_schema", "schema": schema},
        },
    }


def read_message(m: Any) -> tuple[str | None, dict[str, Any]]:
    """The JSON text, or None on a refusal, a cut-off or no text; and what the reply cost."""
    info = {
        "input_tokens": m.usage.input_tokens,
        "output_tokens": m.usage.output_tokens,
        "served_by": m.model,
        "stop_reason": m.stop_reason,
        "refusal": None,
        "attempts": [
            (a.model, a.input_tokens, a.output_tokens)  # one per fallback attempt
            for a in getattr(m.usage, "iterations", None) or []
        ],
    }
    if searches := getattr(getattr(m.usage, "server_tool_use", None), "web_search_requests", 0):
        info["searches"] = searches  # billed apiece
    _charged(info, m.usage)
    if m.stop_reason == "refusal":
        info["refusal"] = getattr(m.stop_details, "category", None) or "unknown"
        return None, info
    if m.stop_reason == "max_tokens":
        return None, info
    after = max((i for i, b in enumerate(m.content) if b.type == "fallback"), default=-1)
    text = "".join(b.text for b in m.content[after + 1 :] if b.type == "text")  # the rescuer's
    return text or None, info


def call_claude(
    client: Any, p: dict[str, Any], plain: bool = False
) -> tuple[str | None, dict[str, Any]]:
    """The real `Call`. Opus carries the server-side refusal fallback; `plain` requests, which
    OpenRouter needs, go without it."""
    if p["model"].startswith("claude-opus") and not plain:
        m = client.beta.messages.create(**p, betas=[FALLBACK_BETA], fallbacks="default")
    else:
        m = client.messages.create(**p)
    return read_message(m)


def stream_claude(
    client: Any, p: dict[str, Any], plain: bool = False
) -> Iterator[str | dict[str, Any]]:
    """The real `StreamCall`, with the refusal fallback unless `plain`; a rescue continues on
    the same stream."""
    # a mid-stream fallback continues the declined text and never invalidates it: one answer
    if plain:
        with client.messages.stream(**p) as s:
            yield from s.text_stream
            yield read_message(s.get_final_message())[1]
        return
    with client.beta.messages.stream(**p, betas=[FALLBACK_BETA], fallbacks="default") as s:
        yield from s.text_stream
        yield read_message(s.get_final_message())[1]


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """A copy OpenAI's strict mode takes: every object closed, every property required (an
    optional field stays nullable through pydantic's anyOf with null)."""

    def walk(x: Any) -> Any:
        if isinstance(x, list):
            return [walk(v) for v in x]
        if not isinstance(x, dict):
            return x
        x = {k: walk(v) for k, v in x.items()}
        if x.get("type") == "object":
            x |= {"additionalProperties": False, "required": list(x.get("properties", {}))}
        return x

    out: dict[str, Any] = walk(schema)
    return out


def openai_request(p: dict[str, Any]) -> dict[str, Any]:
    """The Responses API arguments for an Anthropic-shaped request (`params`, `summary_params`)."""
    r = {
        "model": p["model"],
        "instructions": p["system"],
        "input": p["messages"][0]["content"],
        "max_output_tokens": p["max_tokens"],
        "reasoning": {"effort": p["output_config"]["effort"]},
        "store": False,
    }  # never read back: the claims stay off OpenAI's stored responses
    if tools := p.get("tools"):  # OpenAI's own tools (web_search); no Claude step sends any
        r["tools"] = tools
    if hosts := p.get("provider"):  # OpenRouter's: the hosts it may send the request to
        r["extra_body"] = {"provider": hosts}
    if fmt := p["output_config"].get("format"):
        r["text"] = {
            "format": {
                "type": "json_schema",
                "name": fmt["schema"].get("title", "answer"),
                "schema": strict_schema(fmt["schema"]),
                "strict": True,
            }
        }
    return r


def read_response(r: Any) -> tuple[str | None, dict[str, Any]]:
    """read_message for OpenAI: the outcome in the stop_reason and refusal words callers read."""
    info = {
        "input_tokens": r.usage.input_tokens if r.usage else 0,
        "output_tokens": r.usage.output_tokens if r.usage else 0,  # reasoning included
        "served_by": r.model,
        "stop_reason": "end_turn",
        "refusal": None,
        "attempts": [],
    }
    if searches := sum(o.type == "web_search_call" for o in r.output):  # billed apiece
        info["searches"] = searches
    _charged(info, r.usage)
    parts = [
        c for o in r.output if o.type == "message" and o.phase != "commentary" for c in o.content
    ]  # the final answer's (or no phase), not a commentary's
    reason = r.incomplete_details.reason if r.incomplete_details else None
    refusal = (
        "openai:refusal"
        if any(c.type == "refusal" for c in parts)
        else "openai:content_filter"
        if reason == "content_filter"
        else "openai:policy"
        if r.error and r.error.code in POLICY
        else None
    )
    if refusal:
        return None, info | {"stop_reason": "refusal", "refusal": refusal}
    if r.status != "completed":  # cut off at max_output_tokens, or failed: billed, no answer
        if reason != "max_output_tokens":
            slog.error(
                "OpenAI ended a response",
                model=r.model,
                status=r.status,
                code=r.error.code if r.error else reason,
            )
        return None, info | {
            "stop_reason": "max_tokens" if reason == "max_output_tokens" else r.status
        }
    return "".join(c.text for c in parts if c.type == "output_text") or None, info


def _charged(info: dict[str, Any], usage: Any) -> None:
    """info["charged_usd"]: what OpenRouter says it billed for the reply (usage.cost), when it
    says; Anthropic and OpenAI give no such figure."""
    c = getattr(usage, "cost", None)
    if isinstance(c, int | float) and not isinstance(c, bool):
        info["charged_usd"] = float(c)


def _rejected(p: dict[str, Any], e: Any) -> dict[str, Any]:
    """The info of a request OpenAI turned away for policy; any other failure is logged and
    raised as a ModelError."""
    if e.code not in POLICY:
        slog.error("OpenAI failed a request", model=p["model"], **cause(e))
        status = getattr(e, "status_code", None)  # never str(e): it may quote the key
        raise ModelError(f"{type(e).__name__} (status {status})", status) from e
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "served_by": p["model"],
        "stop_reason": "refusal",
        "refusal": "openai:policy",
        "attempts": [],
    }


def _as_asked(p: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    """info naming the model asked for when a dated snapshot of it answered (gpt-6-luna-2026-11-30),
    so it is priced as that model; any other name (gpt-6-luna-pro) is kept and priced as is."""
    date = info["served_by"].removeprefix(p["model"] + "-")
    if date != info["served_by"] and date.replace("-", "").isdigit():
        info["served_by"] = p["model"]
    return info


def call_openai(client: Any, p: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    """The `Call` for a gpt- model. OpenAI has no refusal fallback."""
    import openai

    try:
        r = client.responses.create(**openai_request(p))
    except openai.APIError as e:
        return None, _rejected(p, e)
    text, info = read_response(r)
    return text, _as_asked(p, info)


def stream_openai(client: Any, p: dict[str, Any]) -> Iterator[str | dict[str, Any]]:
    """The `StreamCall` for a gpt- model: the text as it comes, then the final response's info."""
    import openai

    final: Any = None
    commentary: set[int] = set()  # the output indexes of commentary messages
    try:
        with client.responses.stream(**openai_request(p)) as s:  # a 400 comes here, before text
            for e in s:
                if (
                    e.type == "response.output_item.added"
                    and e.item.type == "message"
                    and e.item.phase == "commentary"
                ):  # where the SDK reads phase too
                    commentary.add(e.output_index)
                elif e.type == "response.output_text.delta" and e.output_index not in commentary:
                    yield e.delta
                # get_final_response would raise on any end but completed
                elif e.type in ("response.completed", "response.incomplete", "response.failed"):
                    final = e.response
    except openai.APIError as e:
        yield _rejected(p, e)
        return
    if final is None:
        raise ModelError("OpenAI's stream ended without a final response")
    yield _as_asked(p, read_response(final)[1])


def _home(info: dict[str, Any]) -> dict[str, Any]:
    """info naming doculib's model for an OpenRouter id, dated or not."""
    served = info["served_by"]
    for ours, theirs in OPENROUTER_IDS.items():
        if served == theirs or served.startswith(theirs + "-"):
            info["served_by"] = ours
            break
    return info


def _bound(
    route: Route, key: str, anthropic: ClientFactory | None, openai: ClientFactory | None
) -> tuple[Callable[[str], Any], Callable[[dict[str, Any]], tuple[str, dict[str, Any]]]]:
    """(provider -> its client, built on first use and once, for this route and key; params ->
    (provider, the params this route sends)). A None factory is this module's own, looked up
    then."""
    built: dict[str, Any] = {}
    lock = threading.Lock()

    def client(name: str) -> Any:
        with lock:
            if name not in built:
                base = None
                if route == "openrouter":
                    base = OPENROUTER if name == "anthropic" else OPENROUTER + "/v1"
                make = (
                    (anthropic or anthropic_client)
                    if name == "anthropic"
                    else (openai or openai_client)
                )
                built[name] = make(base, key)
            return built[name]

    def send(p: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        maker = provider(p["model"])
        name = "anthropic" if maker == "anthropic" else "openai"  # the API it is asked through
        if route == "openrouter":
            q = p | {"model": OPENROUTER_IDS[p["model"]]}
            if hosts := OPENROUTER_HOSTS.get(p["model"]):
                q["provider"] = {"only": hosts}
            return name, q
        if route != maker:
            raise ValueError(f"{ROUTE_NAMES[route]} does not serve {p['model']}")
        return name, p

    return client, send


def make_call(
    route: Route,
    key: str,
    anthropic: ClientFactory | None = None,
    openai: ClientFactory | None = None,
) -> Call:
    """The `Call` for any model on `route`, with `key`: Claude's or OpenAI's by its name."""
    client, send = _bound(route, key, anthropic, openai)

    def call(p: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        name, q = send(p)
        try:
            if route != "openrouter":
                return (call_claude if name == "anthropic" else call_openai)(client(name), q)
            if name == "openai":
                text, info = call_openai(client(name), q)
                return text, _home(info)
            text, info = call_claude(client(name), q, plain=True)
        except Exception as e:
            _own_key(route, e)
            raise
        info = _home(info)
        if info["refusal"]:
            info["keep_refusal"] = False
        return text, info

    return call


def make_stream_call(
    route: Route,
    key: str,
    anthropic: ClientFactory | None = None,
    openai: ClientFactory | None = None,
) -> StreamCall:
    """The `StreamCall` for any model on `route`, with `key`."""
    client, send = _bound(route, key, anthropic, openai)

    def stream_call(p: dict[str, Any]) -> Iterator[str | dict[str, Any]]:
        name, q = send(p)
        try:
            if route != "openrouter":
                own = stream_claude if name == "anthropic" else stream_openai
                yield from own(client(name), q)
                return
            pieces = (
                stream_openai(client(name), q)
                if name == "openai"
                else stream_claude(client(name), q, plain=True)
            )
            for x in pieces:
                if isinstance(x, dict):
                    x = _home(x)
                    if name == "anthropic" and x["refusal"]:
                        x["keep_refusal"] = False
                yield x
        except Exception as e:
            _own_key(route, e)
            raise

    return stream_call


def paid_by(call: Call, payer: str) -> Call:
    """`call`, its info naming `payer`, whose key pays for it, so decisions.record keeps who."""

    def paid(p: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        text, info = call(p)
        return text, info | {"payer": payer}

    return paid


def paid_by_stream(stream_call: StreamCall, payer: str) -> StreamCall:
    """paid_by for a `StreamCall`: its final info names `payer`."""

    def paid(p: dict[str, Any]) -> Iterator[str | dict[str, Any]]:
        for x in stream_call(p):
            yield x | {"payer": payer} if isinstance(x, dict) else x

    return paid


def cost(model: str, info: dict[str, Any]) -> float:
    """What OpenRouter billed, when it says; else each attempt at its own model's price (a
    declined attempt is still billed for its input), and the searches."""
    if "charged_usd" in info:
        return float(info["charged_usd"])
    attempts = info.get("attempts") or [
        (info.get("served_by"), info["input_tokens"], info["output_tokens"])
    ]
    usd = 0.0
    for served, tin, tout in attempts:
        pin, pout = PRICE[model] if not served else PRICE.get(served) or _dearest(served)
        usd += tin * pin + tout * pout
    return float(usd / 1e6 + info.get("searches", 0) * WEB_SEARCH_USD)


def _dearest(served: str) -> tuple[float, float]:
    """PRICE's highest input and output prices, so a cost is never below what was paid."""
    if served not in _unpriced:
        _unpriced.add(served)
        log.warning("no price for %s in PRICE; counting it at the dearest row", served)
    return max(p for p, _ in PRICE.values()), max(p for _, p in PRICE.values())


def schema_of(model_cls: type[BaseModel]) -> dict[str, Any]:
    return model_cls.model_json_schema()
