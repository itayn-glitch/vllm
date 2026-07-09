#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A/B test for VLLM_WONDERFUL_COMPACT_JSON.

Sends N identical tool-call chat-completion requests to a vLLM OpenAI-compatible
server and measures, per request:

Streaming mode (default; this is the path production tool calls take):
  - time to FIRST tool-call delta chunk
  - time to arguments-complete (last chunk carrying an argument delta)
  - total tool-call-done time (stream end)
  - number of delta chunks
  - completion tokens (via stream_options.include_usage)

Non-streaming mode (--no-stream):
  - completion tokens (usage.completion_tokens) and end-to-end latency

In both modes the tool-call arguments are reassembled/parsed and checked for
semantic equality across all requests (json.loads equality, ignoring key
order and whitespace).

Two traffic shapes:
  - default: a single forced book_trip tool (isolated microbenchmark)
  - --multi-tool: prod-shaped -- 8 realistic tools (incl. a ~50-property
    nested CRM schema) with tool_choice="auto" and a prompt that reliably
    elicits a create_crm_contact call; --force-tool NAME pins one tool.
    Semantic equality is then checked per tool.

Run against the server twice -- once with the flag OFF and once with it ON
(VLLM_WONDERFUL_COMPACT_JSON=1) -- to prove "same quality, fewer tokens,
faster streaming tail".

Example:
  # arm A (flag off)
  python tools/ab_compact_json.py --base-url http://localhost:8000/v1 --n 20 \
      --model my-model
  # arm B (flag on): restart the server with VLLM_WONDERFUL_COMPACT_JSON=1,
  # then run the same command again and compare.

Offline self-test of the delta-reassembly logic (no server needed):
  python tools/ab_compact_json.py --self-test
"""

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field

# A realistic weather/booking-style tool with a nested JSON schema.
TOOL = {
    "type": "function",
    "function": {
        "name": "book_trip",
        "description": (
            "Book a trip: look up weather at the destination and reserve a "
            "hotel room for the given date range."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "destination": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "country": {"type": "string"},
                    },
                    "required": ["city", "country"],
                },
                "dates": {
                    "type": "object",
                    "properties": {
                        "check_in": {"type": "string"},
                        "check_out": {"type": "string"},
                    },
                    "required": ["check_in", "check_out"],
                },
                "guests": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "age": {"type": "integer"},
                        },
                        "required": ["name", "age"],
                    },
                },
                "preferences": {
                    "type": "object",
                    "properties": {
                        "smoking": {"type": "boolean"},
                        "room_type": {
                            "type": "string",
                            "enum": ["single", "double", "suite"],
                        },
                        "budget_per_night": {"type": "number"},
                    },
                    "required": ["smoking", "room_type", "budget_per_night"],
                },
            },
            "required": ["destination", "dates", "guests", "preferences"],
        },
    },
}

PROMPT = (
    "Book a trip to Paris, France for Alice (age 34) and Bob (age 31), "
    "checking in on 2026-08-01 and checking out on 2026-08-05. "
    "They want a non-smoking suite with a budget of 250 per night. "
    "Call the book_trip tool with exactly this information."
)


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# A LONG nested CRM-style schema (~50 properties across nested objects/arrays)
# to exercise prod-shaped grammar compilation and long argument streams.
_CRM_CONTACT_TOOL = _fn(
    "create_crm_contact",
    "Create a full CRM contact record for a newly onboarded customer, "
    "including identity, contact channels, addresses, company, preferences, "
    "loyalty, and consent information.",
    {
        "identity": {
            "type": "object",
            "properties": {
                "first_name": {"type": "string"},
                "last_name": {"type": "string"},
                "middle_name": {"type": "string"},
                "date_of_birth": {"type": "string"},
                "gender": {
                    "type": "string",
                    "enum": ["female", "male", "other", "undisclosed"],
                },
                "language": {"type": "string"},
                "timezone": {"type": "string"},
            },
            "required": ["first_name", "last_name"],
        },
        "emails": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "address": {"type": "string"},
                    "type": {"type": "string", "enum": ["work", "personal"]},
                    "primary": {"type": "boolean"},
                    "verified": {"type": "boolean"},
                },
                "required": ["address", "type", "primary"],
            },
        },
        "phones": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "number": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["mobile", "landline", "voip"],
                    },
                    "country_code": {"type": "string"},
                    "extension": {"type": "string"},
                    "sms_ok": {"type": "boolean"},
                },
                "required": ["number", "type", "country_code"],
            },
        },
        "addresses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {
                        "type": "string",
                        "enum": ["billing", "shipping", "home", "office"],
                    },
                    "street1": {"type": "string"},
                    "street2": {"type": "string"},
                    "city": {"type": "string"},
                    "state": {"type": "string"},
                    "postal_code": {"type": "string"},
                    "country": {"type": "string"},
                    "is_default": {"type": "boolean"},
                },
                "required": ["label", "street1", "city", "country"],
            },
        },
        "company": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "industry": {"type": "string"},
                "size": {
                    "type": "string",
                    "enum": ["1-10", "11-50", "51-200", "201-1000", "1000+"],
                },
                "website": {"type": "string"},
                "job_title": {"type": "string"},
                "department": {"type": "string"},
            },
            "required": ["name"],
        },
        "preferences": {
            "type": "object",
            "properties": {
                "marketing_opt_in": {"type": "boolean"},
                "preferred_channel": {
                    "type": "string",
                    "enum": ["email", "sms", "phone", "whatsapp"],
                },
                "newsletter_frequency": {
                    "type": "string",
                    "enum": ["daily", "weekly", "monthly", "never"],
                },
                "do_not_disturb": {
                    "type": "object",
                    "properties": {
                        "start": {"type": "string"},
                        "end": {"type": "string"},
                        "timezone": {"type": "string"},
                    },
                    "required": ["start", "end"],
                },
            },
            "required": ["marketing_opt_in", "preferred_channel"],
        },
        "loyalty": {
            "type": "object",
            "properties": {
                "tier": {
                    "type": "string",
                    "enum": ["bronze", "silver", "gold", "platinum"],
                },
                "points": {"type": "integer"},
                "member_since": {"type": "string"},
                "referral_code": {"type": "string"},
            },
            "required": ["tier", "points"],
        },
        "consent": {
            "type": "object",
            "properties": {
                "gdpr_accepted": {"type": "boolean"},
                "terms_version": {"type": "string"},
                "accepted_at": {"type": "string"},
            },
            "required": ["gdpr_accepted", "terms_version"],
        },
        "tags": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "string"},
        "source": {
            "type": "string",
            "enum": ["phone_call", "web_form", "referral", "import"],
        },
    },
    ["identity", "emails", "phones", "preferences", "consent", "source"],
)

# Realistic multi-tool catalog (8 tools, varied schema shapes) for
# prod-shaped --multi-tool runs.
MULTI_TOOLS = [
    _CRM_CONTACT_TOOL,
    TOOL,  # book_trip (nested booking payload)
    _fn(
        "get_weather",
        "Get the current weather and a short forecast for a location.",
        {
            "location": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "country": {"type": "string"},
                },
                "required": ["city"],
            },
            "units": {"type": "string", "enum": ["metric", "imperial"]},
            "days": {"type": "integer"},
        },
        ["location"],
    ),
    _fn(
        "search_flights",
        "Search for flights between two airports on given dates.",
        {
            "origin": {"type": "string"},
            "destination": {"type": "string"},
            "depart_date": {"type": "string"},
            "return_date": {"type": "string"},
            "passengers": {"type": "integer"},
            "cabin": {
                "type": "string",
                "enum": ["economy", "premium_economy", "business", "first"],
            },
            "direct_only": {"type": "boolean"},
        },
        ["origin", "destination", "depart_date", "passengers"],
    ),
    _fn(
        "cancel_reservation",
        "Cancel an existing reservation by its confirmation number.",
        {
            "confirmation_number": {"type": "string"},
            "reason": {
                "type": "string",
                "enum": ["customer_request", "schedule_change", "price", "other"],
            },
            "refund_to_original_payment": {"type": "boolean"},
        },
        ["confirmation_number", "reason"],
    ),
    _fn(
        "update_booking",
        "Update dates, room type, or guest list on an existing booking.",
        {
            "booking_id": {"type": "string"},
            "new_dates": {
                "type": "object",
                "properties": {
                    "check_in": {"type": "string"},
                    "check_out": {"type": "string"},
                },
                "required": ["check_in", "check_out"],
            },
            "room_type": {
                "type": "string",
                "enum": ["single", "double", "suite"],
            },
            "add_guests": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                    },
                    "required": ["name"],
                },
            },
        },
        ["booking_id"],
    ),
    _fn(
        "send_confirmation_email",
        "Send a confirmation email for a completed action.",
        {
            "to": {"type": "string"},
            "template": {
                "type": "string",
                "enum": ["booking_confirmed", "cancellation", "profile_created"],
            },
            "cc": {"type": "array", "items": {"type": "string"}},
            "include_invoice": {"type": "boolean"},
        },
        ["to", "template"],
    ),
    _fn(
        "get_exchange_rate",
        "Get the exchange rate between two currencies.",
        {
            "base_currency": {"type": "string"},
            "quote_currency": {"type": "string"},
            "amount": {"type": "number"},
        },
        ["base_currency", "quote_currency"],
    ),
]

# Prompt that reliably elicits a create_crm_contact call under
# tool_choice="auto": it names the action and supplies every required field.
MULTI_PROMPT = (
    "A new customer just finished onboarding on a phone call. Create a CRM "
    "contact for her now with exactly these details. Name: Dana Levi, born "
    "1990-05-12, speaks Hebrew, timezone Asia/Jerusalem. Work email "
    "dana.levi@acme.example (primary, verified); personal email "
    "dana@example.com (not primary, not verified). Mobile phone +972 "
    "521234567 (country code +972), SMS ok. Billing address: 12 Herzl St, "
    "Tel Aviv, Israel (default). She works at Acme Robotics (industry "
    "manufacturing, size 51-200) as Head of Operations. She opted in to "
    "marketing, prefers WhatsApp, wants a monthly newsletter, and asked not "
    "to be disturbed between 21:00 and 08:00 Asia/Jerusalem time. Loyalty: "
    "gold tier, 1200 points. She accepted GDPR terms version 2.3. Tag her "
    "as vip and manufacturing. Source: phone_call."
)


def build_payload(
    model: str,
    stream: bool,
    prompt: str = PROMPT,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    max_tokens: int = 512,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "tools": tools if tools is not None else [TOOL],
        "tool_choice": tool_choice
        if tool_choice is not None
        else {"type": "function", "function": {"name": "book_trip"}},
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return payload


def _request(base_url: str, payload: dict) -> urllib.request.Request:
    url = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    return urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )


def post(base_url: str, payload: dict, timeout: float) -> dict:
    with urllib.request.urlopen(_request(base_url, payload), timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def reassemble_tool_calls(tool_call_deltas: list[list[dict]]) -> list[dict]:
    """Reassemble OpenAI streaming tool-call deltas into full tool calls.

    ``tool_call_deltas`` is the sequence of ``choices[0].delta.tool_calls``
    lists observed across chunks. Deltas are merged by their ``index`` field:
    id/name are taken from the first delta that carries them, and
    ``function.arguments`` fragments are concatenated in arrival order.

    Returns a list of ``{"id", "name", "arguments"}`` dicts ordered by index.
    """
    calls: dict[int, dict] = {}
    for deltas in tool_call_deltas:
        for delta in deltas or []:
            idx = delta.get("index", 0)
            call = calls.setdefault(idx, {"id": None, "name": None, "arguments": ""})
            if delta.get("id") and call["id"] is None:
                call["id"] = delta["id"]
            fn = delta.get("function") or {}
            if fn.get("name") and call["name"] is None:
                call["name"] = fn["name"]
            if fn.get("arguments"):
                call["arguments"] += fn["arguments"]
    return [calls[idx] for idx in sorted(calls)]


@dataclass
class StreamResult:
    """Timings (seconds from request start) and data for one streamed request."""

    first_tool_delta_time: float | None = None
    args_complete_time: float | None = None
    total_time: float = 0.0
    num_chunks: int = 0
    completion_tokens: int | None = None
    tool_call_deltas: list[list[dict]] = field(default_factory=list)

    @property
    def first_call(self) -> tuple[str | None, dict]:
        """(tool name, parsed arguments) of the first reassembled tool call."""
        calls = reassemble_tool_calls(self.tool_call_deltas)
        if not calls:
            raise ValueError("stream contained no tool-call deltas")
        return calls[0]["name"], json.loads(calls[0]["arguments"])

    @property
    def arguments(self) -> dict:
        return self.first_call[1]


def iter_sse_data(resp) -> Iterator[dict]:
    """Yield parsed JSON payloads from an SSE chat-completion stream."""
    for raw_line in resp:
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            break
        yield json.loads(data)


def stream_request(base_url: str, payload: dict, timeout: float) -> StreamResult:
    result = StreamResult()
    t0 = time.perf_counter()
    with urllib.request.urlopen(_request(base_url, payload), timeout=timeout) as resp:
        for chunk in iter_sse_data(resp):
            now = time.perf_counter() - t0
            usage = chunk.get("usage")
            if usage and usage.get("completion_tokens") is not None:
                result.completion_tokens = usage["completion_tokens"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            result.num_chunks += 1
            delta = choices[0].get("delta") or {}
            tool_calls = delta.get("tool_calls")
            if tool_calls:
                result.tool_call_deltas.append(tool_calls)
                if result.first_tool_delta_time is None:
                    result.first_tool_delta_time = now
                if any(
                    (tc.get("function") or {}).get("arguments") for tc in tool_calls
                ):
                    result.args_complete_time = now
    result.total_time = time.perf_counter() - t0
    return result


def extract_tool_call_nonstream(resp: dict) -> tuple[str | None, dict]:
    """(tool name, parsed arguments) of the first tool call in a response."""
    msg = resp["choices"][0]["message"]
    tool_calls = msg.get("tool_calls") or []
    if not tool_calls:
        raise ValueError("response contained no tool_calls: " + json.dumps(msg)[:500])
    fn = tool_calls[0]["function"]
    return fn.get("name"), json.loads(fn["arguments"])


def canonical(obj) -> str:
    """Order-independent canonical form for semantic JSON equality."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _stats(values: list[float]) -> str:
    if not values:
        return "n/a"
    return f"mean={statistics.mean(values):.3f}s p50={statistics.median(values):.3f}s"


def _fmt_t(value: float | None) -> str:
    return f"{value:.3f}s" if value is not None else "n/a"


def self_test() -> int:
    """Offline unit test of the delta-reassembly path (no server needed)."""
    args_json = json.dumps(
        {
            "destination": {"city": "Paris", "country": "France"},
            "guests": [{"name": "Alice", "age": 34}],
        }
    )
    # Split arguments into 5-char fragments, as a streaming server would.
    frags = [args_json[i : i + 5] for i in range(0, len(args_json), 5)]
    deltas: list[list[dict]] = [
        [{"index": 0, "id": "call_1", "function": {"name": "book_trip"}}]
    ]
    deltas += [[{"index": 0, "function": {"arguments": f}}] for f in frags]
    # A second, interleaved tool call to exercise index-based merging.
    deltas.insert(3, [{"index": 1, "id": "call_2", "function": {"name": "t2"}}])
    deltas.insert(5, [{"index": 1, "function": {"arguments": '{"a": 1}'}}])

    calls = reassemble_tool_calls(deltas)
    assert len(calls) == 2, calls
    assert calls[0]["id"] == "call_1" and calls[0]["name"] == "book_trip"
    assert json.loads(calls[0]["arguments"]) == json.loads(args_json)
    assert calls[1]["id"] == "call_2" and calls[1]["name"] == "t2"
    assert json.loads(calls[1]["arguments"]) == {"a": 1}

    # Semantic equality must ignore key order.
    reordered = {"guests": [{"age": 34, "name": "Alice"}],
                 "destination": {"country": "France", "city": "Paris"}}
    assert canonical(json.loads(calls[0]["arguments"])) == canonical(reordered)

    # StreamResult.first_call/.arguments use the same reassembly path.
    res = StreamResult(tool_call_deltas=deltas)
    assert res.arguments == json.loads(args_json)
    assert res.first_call == ("book_trip", json.loads(args_json))

    # The multi-tool catalog must be well-formed, with a genuinely long
    # nested schema in the mix.
    names = [t["function"]["name"] for t in MULTI_TOOLS]
    assert len(names) == len(set(names)) and len(names) >= 6, names

    def count_props(schema: object) -> int:
        if not isinstance(schema, dict):
            return 0
        n = len(schema.get("properties", {})) if isinstance(
            schema.get("properties"), dict
        ) else 0
        return n + sum(count_props(v) for v in schema.values())

    crm_props = count_props(_CRM_CONTACT_TOOL["function"]["parameters"])
    assert crm_props >= 40, f"CRM schema has only {crm_props} properties"

    print(
        "self-test OK: reassembly + semantic-equality paths verified; "
        f"{len(names)} multi-tools, CRM schema has {crm_props} properties"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", help="e.g. http://localhost:8000/v1")
    ap.add_argument("--n", type=int, default=20, help="number of requests")
    ap.add_argument(
        "--model",
        default=None,
        help="model id; if omitted, the server's first model is used",
    )
    ap.add_argument(
        "--no-stream",
        action="store_true",
        help="use non-streaming requests (default is streaming)",
    )
    ap.add_argument(
        "--multi-tool",
        action="store_true",
        help="prod-shaped mode: 8 tools (incl. a ~50-property CRM schema) "
        "with tool_choice=auto instead of a single forced tool",
    )
    ap.add_argument(
        "--force-tool",
        default=None,
        metavar="NAME",
        help="in --multi-tool mode, pin tool_choice to this function name "
        "instead of auto",
    )
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="run offline unit test of delta reassembly and exit",
    )
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.base_url:
        ap.error("--base-url is required (or use --self-test)")
    if args.force_tool and not args.multi_tool:
        ap.error("--force-tool requires --multi-tool")
    if args.multi_tool and args.force_tool:
        tool_names = {t["function"]["name"] for t in MULTI_TOOLS}
        if args.force_tool not in tool_names:
            ap.error(
                f"--force-tool {args.force_tool!r} not in catalog: "
                f"{sorted(tool_names)}"
            )

    model = args.model
    if model is None:
        try:
            url = args.base_url.rstrip("/") + "/models"
            with urllib.request.urlopen(url, timeout=args.timeout) as resp:
                model = json.loads(resp.read().decode("utf-8"))["data"][0]["id"]
        except Exception as e:  # noqa: BLE001
            print(f"error: could not auto-detect model, pass --model: {e}")
            return 2
        print(f"auto-detected model: {model}")

    streaming = not args.no_stream
    if args.multi_tool:
        tool_choice: str | dict = (
            {"type": "function", "function": {"name": args.force_tool}}
            if args.force_tool
            else "auto"
        )
        payload = build_payload(
            model,
            stream=streaming,
            prompt=MULTI_PROMPT,
            tools=MULTI_TOOLS,
            tool_choice=tool_choice,
            max_tokens=1024,
        )
    else:
        payload = build_payload(model, stream=streaming)

    tokens: list[int] = []
    latencies: list[float] = []
    first_deltas: list[float] = []
    args_completes: list[float] = []
    chunk_counts: list[int] = []
    canon_by_tool: dict[str, list[str]] = {}
    first_args_by_tool: dict[str, dict] = {}

    for i in range(args.n):
        try:
            if streaming:
                res = stream_request(args.base_url, payload, args.timeout)
                name, parsed = res.first_call
                ct = res.completion_tokens
                latencies.append(res.total_time)
                chunk_counts.append(res.num_chunks)
                if res.first_tool_delta_time is not None:
                    first_deltas.append(res.first_tool_delta_time)
                if res.args_complete_time is not None:
                    args_completes.append(res.args_complete_time)
                line = (
                    f"req {i:>3}: tool={name} tokens={ct} "
                    f"first_delta={_fmt_t(res.first_tool_delta_time)} "
                    f"args_done={_fmt_t(res.args_complete_time)} "
                    f"total={res.total_time:.3f}s chunks={res.num_chunks}"
                )
            else:
                t0 = time.perf_counter()
                resp = post(args.base_url, payload, args.timeout)
                dt = time.perf_counter() - t0
                name, parsed = extract_tool_call_nonstream(resp)
                ct = resp.get("usage", {}).get("completion_tokens")
                latencies.append(dt)
                line = f"req {i:>3}: tool={name} tokens={ct} latency={dt:.3f}s"
        except urllib.error.HTTPError as e:
            print(f"request {i} HTTP {e.code}: {e.read().decode('utf-8')[:500]}")
            return 1
        except Exception as e:  # noqa: BLE001
            print(f"request {i}: {e}")
            return 1

        name = name or "<unnamed>"
        first_args_by_tool.setdefault(name, parsed)
        tokens.append(ct if ct is not None else -1)
        canon_by_tool.setdefault(name, []).append(canonical(parsed))
        args_ok = canonical(parsed) == canonical(first_args_by_tool[name])
        print(f"{line} args_ok={args_ok}")

    n = len(latencies)
    valid_tokens = [t for t in tokens if t >= 0]
    mean_tokens = sum(valid_tokens) / max(1, len(valid_tokens))
    all_same = all(len(set(forms)) == 1 for forms in canon_by_tool.values())

    print("\n=== summary ===")
    print(f"mode:               {'streaming' if streaming else 'non-streaming'}")
    if args.multi_tool:
        choice = args.force_tool or "auto"
        print(f"tools:              {len(MULTI_TOOLS)} (tool_choice={choice})")
    print(f"requests:           {n}")
    print(f"mean tokens:        {mean_tokens:.2f}")
    print(f"min/max tokens:     {min(tokens)}/{max(tokens)}")
    print(f"total latency:      {_stats(latencies)}")
    if streaming:
        print(f"first tool delta:   {_stats(first_deltas)}")
        print(f"arguments complete: {_stats(args_completes)}")
        if chunk_counts:
            print(
                f"delta chunks:       mean={statistics.mean(chunk_counts):.1f} "
                f"p50={statistics.median(chunk_counts):.1f}"
            )
    print("per-tool semantic match:")
    for name in sorted(canon_by_tool):
        forms = canon_by_tool[name]
        unique = sorted(set(forms))
        verdict = "IDENTICAL" if len(unique) == 1 else "MISMATCH"
        print(f"  {name}: {len(forms)} call(s), {len(unique)} distinct -> {verdict}")
        if len(unique) > 1:
            for u in unique:
                print("    " + u)
    print(f"overall:            {'ALL IDENTICAL' if all_same else 'MISMATCH'}")
    for name in sorted(first_args_by_tool):
        print(f"\nsample arguments for {name}:")
        sample = json.dumps(first_args_by_tool[name], indent=2)
        print("  " + sample.replace("\n", "\n  "))

    # Exit non-zero if any tool's arguments were not semantically identical,
    # so the A/B harness can flag a quality regression.
    return 0 if all_same else 3


if __name__ == "__main__":
    sys.exit(main())
