import copy
from contextlib import nullcontext
from types import SimpleNamespace as NS

import anthropic
import httpx2
import openai
import pytest

from doculib.claims import Claim
from doculib.llm import (
    FALLBACK_BETA,
    OPENROUTER,
    KeyRefused,
    ModelError,
    NoKey,
    anthropic_client,
    call_openai,
    cost,
    make_call,
    make_stream_call,
    openai_request,
    paid_by,
    paid_by_stream,
    params,
    read_message,
    read_response,
    route_for,
    schema_of,
    stream_openai,
    strict_schema,
)
from doculib.summary import PROBE, summary_params
from doculib.verdict import Verdict

LUNA = "gpt-6-luna"


def text(t: str) -> NS:
    return NS(type="output_text", text=t)


REFUSAL = NS(type="refusal", refusal="I can't help with that.")


def message(*parts, phase=None) -> NS:
    return NS(type="message", phase=phase, content=list(parts))


def response(*parts, status="completed", reason=None, error=None, usage=(1300, 900)) -> NS:
    """A Responses API reply: a reasoning item, then one message holding `parts`."""
    return NS(
        model=LUNA,
        status=status,
        output=[NS(type="reasoning"), message(*parts)],
        incomplete_details=NS(reason=reason) if reason else None,
        error=NS(code=error, message="An error occurred.") if error else None,
        usage=NS(input_tokens=usage[0], output_tokens=usage[1]),
    )


def openai_answering(reply) -> NS:
    """A fake OpenAI client: responses.create records its arguments and returns or raises reply."""
    seen = []

    def create(**kw):
        seen.append(kw)
        if isinstance(reply, Exception):
            raise reply
        return reply(kw) if callable(reply) else reply

    return NS(responses=NS(create=create), seen=seen)


def api_error(code: str | None, cls=openai.BadRequestError, status=400) -> openai.APIStatusError:
    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    return cls(
        f"Error code: {status} ({code})",
        body={"code": code, "message": "x"},
        response=httpx2.Response(status, request=req),
    )


def objects(node):
    """Every object schema under node, $defs included."""
    if isinstance(node, list):
        for x in node:
            yield from objects(x)
    elif isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for x in node.values():
            yield from objects(x)


def test_strict_schema_closes_every_object():
    for model in (Verdict, Claim):
        schema = schema_of(model)
        before = copy.deepcopy(schema)
        strict = strict_schema(schema)
        found = list(objects(strict))
        assert len(found) == (2 if model is Claim else 1)  # Claim's Entity sits under $defs
        for o in found:
            assert o["additionalProperties"] is False
            assert sorted(o["required"]) == sorted(o["properties"])
        assert schema == before


def test_a_request_is_translated():
    schema = schema_of(Verdict)
    r = openai_request(params(LUNA, "SYS", "USER", schema))
    assert (r["model"], r["instructions"], r["input"]) == (LUNA, "SYS", "USER")
    assert (r["max_output_tokens"], r["reasoning"]) == (16000, {"effort": "medium"})
    f = r["text"]["format"]
    assert (f["type"], f["strict"], f["name"]) == ("json_schema", True, "Verdict")
    assert f["schema"] == strict_schema(schema)
    assert not {"thinking", "system", "messages", "output_config"} & set(r)
    assert r["store"] is False  # nothing is read back from OpenAI's stored responses
    summary = openai_request(summary_params(PROBE) | {"model": LUNA})
    assert "text" not in summary and summary["reasoning"] == {"effort": "medium"}


def test_an_answer_is_read():
    assert read_response(response(text('{"a": 1}'))) == (
        '{"a": 1}',
        {
            "input_tokens": 1300,
            "output_tokens": 900,
            "served_by": LUNA,
            "stop_reason": "end_turn",
            "refusal": None,
            "attempts": [],
        },
    )


def test_a_refusal_part_is_a_refusal():
    t, info = read_response(response(REFUSAL))
    assert (t, info["refusal"], info["stop_reason"]) == (None, "openai:refusal", "refusal")


def test_a_content_filter_is_a_refusal():
    t, info = read_response(response(text('{"a"'), status="incomplete", reason="content_filter"))
    assert (t, info["refusal"], info["stop_reason"]) == (None, "openai:content_filter", "refusal")


def test_a_cut_off_is_not_an_answer():
    t, info = read_response(response(text('{"a"'), status="incomplete", reason="max_output_tokens"))
    assert (t, info["refusal"], info["stop_reason"]) == (None, None, "max_tokens")
    assert (info["input_tokens"], info["output_tokens"]) == (1300, 900)  # billed, so priced


def test_a_failed_response_is_logged_and_not_an_answer(caplog):
    t, info = read_response(response(text("Partial"), status="failed", error="server_error"))
    assert (t, info["refusal"], info["stop_reason"]) == (None, None, "failed")
    assert "gpt-6-luna" in caplog.text and "server_error" in caplog.text
    caplog.clear()
    read_response(response(text('{"a"'), status="incomplete", reason="max_output_tokens"))
    assert caplog.text == ""  # a cut-off is an outcome, not a failure


def test_a_dated_model_name_is_priced_as_the_model_asked(caplog):
    p, r = params(LUNA, "SYS", "USER", schema_of(Verdict)), response(text('{"a": 1}'))
    r.model = "gpt-6-luna-2026-11-30"
    _, info = call_openai(openai_answering(r), p)
    assert info["served_by"] == LUNA
    assert cost(LUNA, info) == pytest.approx((1300 * 0.10 + 900 * 0.50) / 1e6)
    assert "no price" not in caplog.text
    client = NS(
        responses=NS(stream=lambda **kw: nullcontext([NS(type="response.completed", response=r)]))
    )
    assert list(stream_openai(client, p))[-1]["served_by"] == LUNA
    r.model = "gpt-6-luna-pro"  # another model, priced as itself (or dearest), never as luna
    assert call_openai(openai_answering(r), p)[1]["served_by"] == "gpt-6-luna-pro"


def test_a_policy_rejection_is_a_refusal(caplog):
    p = params(LUNA, "SYS", "USER", schema_of(Verdict))
    t, info = call_openai(openai_answering(api_error("invalid_prompt")), p)
    assert (t, info["refusal"], info["stop_reason"]) == (None, "openai:policy", "refusal")
    assert (info["input_tokens"], info["output_tokens"]) == (0, 0)
    assert caplog.text == ""  # a refusal is an outcome, not a failure
    with pytest.raises(ModelError) as e:  # a schema OpenAI rejects is an error, and logged
        call_openai(openai_answering(api_error("invalid_json_schema")), p)
    assert isinstance(e.value.__cause__, openai.BadRequestError)
    assert LUNA in caplog.text and "invalid_json_schema" in caplog.text
    # the same policy, reported on a response that failed rather than as a 400
    t, info = read_response(response(status="failed", error="bio_policy"))
    assert (t, info["refusal"]) == (None, "openai:policy")

    # and a summary turned away as it opens ends on that refusal
    def refused(**kw):
        raise api_error("bio_policy")

    [info] = stream_openai(
        NS(responses=NS(stream=refused)), summary_params(PROBE) | {"model": LUNA}
    )
    assert info["refusal"] == "openai:policy"


def test_an_openai_failure_is_a_model_error():
    p = params(LUNA, "SYS", "USER", schema_of(Verdict))
    with pytest.raises(ModelError, match="RateLimitError"):
        call_openai(openai_answering(api_error(None, openai.RateLimitError, 429)), p)


def delta(t: str, index: int = 0) -> NS:
    return NS(type="response.output_text.delta", delta=t, output_index=index)


def test_a_stream_yields_text_then_info():
    events = [
        NS(type="response.created"),
        delta("Hel"),
        delta("lo"),
        NS(type="response.completed", response=response(text("Hello"))),
    ]
    seen = []
    client = NS(responses=NS(stream=lambda **kw: seen.append(kw) or nullcontext(events)))
    p = summary_params(PROBE) | {"model": LUNA}
    out = list(stream_openai(client, p))
    assert out[:2] == ["Hel", "lo"] and seen == [openai_request(p)]
    assert out[2] == {
        "input_tokens": 1300,
        "output_tokens": 900,
        "served_by": LUNA,
        "stop_reason": "end_turn",
        "refusal": None,
        "attempts": [],
    }
    cut = response(text("Hel"), status="incomplete", reason="max_output_tokens")
    events[-1] = NS(type="response.incomplete", response=cut)
    assert list(stream_openai(client, p))[-1]["stop_reason"] == "max_tokens"  # a cut-off ends too
    del events[-1]  # a stream that closes with no completed, incomplete or failed event
    with pytest.raises(ModelError, match="ended without a final response"):
        list(stream_openai(client, p))


def test_only_the_final_answer_is_read():
    r = response()
    r.output = [
        message(text("Checking the passage. "), phase="commentary"),
        message(text('{"a": 1}'), phase="final_answer"),
    ]
    assert read_response(r)[0] == '{"a": 1}'
    events = [
        NS(type="response.created"),
        NS(type="response.output_item.added", output_index=0, item=r.output[0]),
        delta("Checking the passage. ", 0),
        NS(type="response.output_item.added", output_index=1, item=r.output[1]),
        delta("Hel", 1),
        delta("lo", 1),
        NS(type="response.completed", response=r),
    ]
    client = NS(responses=NS(stream=lambda **kw: nullcontext(events)))
    assert list(stream_openai(client, summary_params(PROBE) | {"model": LUNA}))[:-1] == [
        "Hel",
        "lo",
    ]


def test_every_reply_names_who_paid_for_it():
    info = {"served_by": LUNA}
    call = paid_by(lambda p: ("{}", info), "0000-0001-0000-0001")
    assert call({})[1]["payer"] == "0000-0001-0000-0001"
    stream = paid_by_stream(lambda p: iter(["Ye", "s", info]), "0000-0001-0000-0001")
    assert list(stream({})) == ["Ye", "s", {"served_by": LUNA, "payer": "0000-0001-0000-0001"}]
    assert info == {"served_by": LUNA}  # a copy is stamped: a fake's info may be shared


def test_openrouters_charge_is_the_cost_when_it_gives_one():
    r = response(text("{}"))
    r.usage.cost = 0.0123  # OpenRouter's usage.cost: what it billed, web search and all
    assert cost(LUNA, read_response(r)[1]) == pytest.approx(0.0123)
    m = claude_reply()
    m.usage.cost = 0.0042
    assert cost("claude-opus-5-5", read_message(m)[1]) == pytest.approx(0.0042)


def test_a_reply_without_a_charge_is_priced_from_the_table():
    info = read_response(response(text("{}")))[1]  # 1300 in, 900 out at $0.10 / $0.50
    assert cost(LUNA, info) == pytest.approx((1300 * 0.10 + 900 * 0.50) / 1e6)
    assert cost("claude-opus-5-5", read_message(claude_reply())[1]) == pytest.approx(
        (10 * 4.0 + 5 * 20.0) / 1e6
    )


def never(base_url, key):
    raise AssertionError("the other provider's client was built")


def claude_reply(model="claude-opus-5-5", stop="end_turn"):
    return NS(
        stop_reason=stop,
        content=[NS(type="text", text='{"b": 2}')],
        stop_details=NS(category="cyber") if stop == "refusal" else None,
        model=model,
        usage=NS(input_tokens=10, output_tokens=5),
    )


def claude_client(reply, seen, plain_only=False):
    def create(**kw):
        seen.append(kw)
        return reply

    def beta_used(**kw):
        raise AssertionError("the beta endpoint was used")

    beta = NS(messages=NS(create=beta_used, stream=beta_used) if plain_only else NS(create=create))
    return NS(beta=beta, messages=NS(create=create))


def test_the_router_never_builds_the_other_client():
    fake, built = openai_answering(response(text('{"a": 1}'))), []
    call = make_call(
        "openai", "k", anthropic=never, openai=lambda b, k: built.append((b, k)) or fake
    )
    assert call(params(LUNA, "SYS", "USER", schema_of(Verdict)))[0] == '{"a": 1}'
    assert call(params(LUNA, "SYS", "USER2", schema_of(Verdict)))[0] == '{"a": 1}'
    assert [kw["input"] for kw in fake.seen] == ["USER", "USER2"] and built == [(None, "k")]

    seen = []
    claude = claude_client(claude_reply(), seen)
    call = make_call("anthropic", "ak", anthropic=lambda b, k: claude, openai=never)
    assert call(params("claude-opus-5-5", "SYS", "USER", schema_of(Verdict)))[0] == '{"b": 2}'
    assert seen[0]["fallbacks"] == "default"  # call_claude's Opus path


def test_the_openrouter_route_sends_only_the_persons_key_even_with_a_model_key_in_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "server-key")
    h = anthropic_client(OPENROUTER, "person-key").auth_headers
    assert h == {"Authorization": "Bearer person-key"}


def test_a_claude_model_on_openrouter_is_asked_by_its_openrouter_id_without_the_fallback():
    seen, made = [], []
    client = claude_client(
        claude_reply("anthropic/claude-opus-5.5-20261101"), seen, plain_only=True
    )
    call = make_call(
        "openrouter", "ok", anthropic=lambda b, k: made.append((b, k)) or client, openai=never
    )
    _, info = call(params("claude-opus-5-5", "SYS", "USER", schema_of(Verdict)))
    assert made == [("https://openrouter.ai/api", "ok")]
    assert seen[0]["model"] == "anthropic/claude-opus-5.5"
    assert "betas" not in seen[0] and "fallbacks" not in seen[0]
    assert info["served_by"] == "claude-opus-5-5"


def test_a_gpt_model_on_openrouter_uses_the_responses_api_at_openrouters_v1():
    made = []
    reply = response(text("{}"))
    reply.model = "openai/gpt-6-luna"
    fake = openai_answering(reply)
    call = make_call(
        "openrouter", "ok", anthropic=never, openai=lambda b, k: made.append((b, k)) or fake
    )
    _, info = call(params(LUNA, "SYS", "USER", schema_of(Verdict)))
    assert made == [("https://openrouter.ai/api/v1", "ok")]
    assert fake.seen[0]["model"] == "openai/gpt-6-luna" and info["served_by"] == LUNA


@pytest.mark.parametrize(
    ("model", "theirs", "extra"),
    [
        ("gemini-4-argon", "google/gemini-4-argon", None),  # Google is its only host
        ("ergo-1.0", "amazon/ergo-1.0", {"provider": {"only": ["amazon-bedrock"]}}),
    ],
)
def test_a_model_only_openrouter_serves_goes_by_its_responses_api_to_its_makers_hosts(
    model, theirs, extra
):
    made = []
    reply = response(text("{}"))
    reply.model = theirs + "-20261201"
    fake = openai_answering(reply)
    call = make_call(
        "openrouter", "ok", anthropic=never, openai=lambda b, k: made.append((b, k)) or fake
    )
    _, info = call(params(model, "SYS", "USER", schema_of(Claim)))
    assert made == [("https://openrouter.ai/api/v1", "ok")]
    assert fake.seen[0]["model"] == theirs and info["served_by"] == model
    assert fake.seen[0].get("extra_body") == extra
    assert fake.seen[0]["text"]["format"]["strict"] is True


def test_the_maker_route_keeps_todays_request_and_the_opus_fallback():
    seen, made = [], []
    client = claude_client(claude_reply(), seen)
    call = make_call("anthropic", "ak", anthropic=lambda b, k: made.append((b, k)) or client)
    call(params("claude-opus-5-5", "SYS", "USER", schema_of(Verdict)))
    assert made == [(None, "ak")]
    assert seen[0]["betas"] == [FALLBACK_BETA] and seen[0]["model"] == "claude-opus-5-5"


def test_a_claude_refusal_through_openrouter_is_marked_not_to_keep():
    p = params("claude-opus-5-5", "SYS", "USER", schema_of(Verdict))
    client = claude_client(claude_reply(stop="refusal"), [])
    via = make_call("openrouter", "k", anthropic=lambda b, k: client)(p)[1]
    direct = make_call("anthropic", "k", anthropic=lambda b, k: client)(p)[1]
    assert via["refusal"] and via["keep_refusal"] is False
    assert direct["refusal"] and "keep_refusal" not in direct


def test_a_failing_call_never_puts_the_key_in_the_log_or_the_error(caplog):
    key = "sk-secret-1234"
    fake = openai_answering(
        openai.AuthenticationError(
            f"Incorrect API key provided: {key}",
            body=None,
            response=httpx2.Response(
                401, request=httpx2.Request("POST", "https://api.openai.com/v1/responses")
            ),
        )
    )
    call = make_call("openai", key, openai=lambda b, k: fake)
    with pytest.raises(ModelError) as e:
        call(params(LUNA, "SYS", "USER", schema_of(Verdict)))
    assert "AuthenticationError" in caplog.text  # it was logged, and without the key
    assert key not in str(e.value) and key not in caplog.text
    assert str(e.value) == "OpenAI refused your key (status 401); check it in Settings"


def test_a_stream_on_an_account_without_credit_says_so_and_names_the_provider():
    key = "sk-ant-secret-0000"

    def stream(**kw):
        request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.APIStatusError(
            f"no credit on {key}", body=None, response=httpx2.Response(402, request=request)
        )

    client = NS(beta=NS(messages=NS(stream=stream)), messages=NS(stream=stream))
    call = make_stream_call("anthropic", key, anthropic=lambda b, k: client, openai=never)
    with pytest.raises(KeyRefused) as e:
        list(call(params("claude-opus-5-5", "SYS", "USER", schema_of(Verdict))))
    assert str(e.value) == "Anthropic says your account has no credit (status 402)"


def test_a_claude_stream_through_openrouter_is_plain_mapped_back_and_not_kept_on_refusal():
    seen = []

    class Stream:
        text_stream = iter(["He", "llo"])

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return claude_reply("anthropic/claude-opus-5.5-20261101", stop="refusal")

    def stream(**kw):
        seen.append(kw)
        return Stream()

    def beta_used(**kw):
        raise AssertionError("the beta endpoint was used")

    client = NS(beta=NS(messages=NS(stream=beta_used)), messages=NS(stream=stream))
    call = make_stream_call("openrouter", "k", anthropic=lambda b, k: client, openai=never)
    out = list(call(params("claude-opus-5-5", "SYS", "USER", schema_of(Verdict))))
    assert out[:2] == ["He", "llo"]
    assert seen[0]["model"] == "anthropic/claude-opus-5.5" and "betas" not in seen[0]
    assert out[-1]["served_by"] == "claude-opus-5-5" and out[-1]["keep_refusal"] is False


@pytest.mark.parametrize(
    ("keys", "asked", "model", "step", "route"),
    [
        ({"anthropic": "a", "openrouter": "o"}, None, "claude-opus-5-5", "claim", "anthropic"),
        ({"openrouter": "o"}, None, "gpt-6-luna", "judge", "openrouter"),
        ({"openai": "x", "openrouter": "o"}, "openrouter", "gpt-6-luna", "judge", "openrouter"),
        ({"anthropic": "a", "openrouter": "o"}, None, "gemini-4-argon", "summary", "openrouter"),
    ],
)
def test_route_for_picks_the_asked_route_else_the_maker_else_openrouter(
    keys, asked, model, step, route
):
    assert route_for(model, step, keys, asked) == route


def test_route_for_refuses_a_route_without_its_key_and_a_route_that_does_not_serve_the_model():
    with pytest.raises(NoKey, match="Anthropic"):
        route_for("claude-opus-5-5", "claim", {"openrouter": "o"}, "anthropic")
    with pytest.raises(ValueError):
        route_for("gpt-6-luna", "judge", {"anthropic": "a"}, "anthropic")
    with pytest.raises(NoKey):
        route_for("gpt-6-luna", "judge", {"anthropic": "a"}, None)
    with pytest.raises(NoKey, match="OpenRouter"):
        route_for("ergo-1.0", "claim", {"anthropic": "a", "openai": "x"}, None)
    with pytest.raises(ValueError):
        route_for("gemini-4-neon", "claim", {"openai": "x"}, "openai")
    with pytest.raises(ValueError):  # the claim and the summary only
        route_for("gemini-4-argon", "judge", {"openrouter": "o"}, "openrouter")
