#!/usr/bin/env python3
"""Exercise the OpenAI tool wire format without executing any tools."""

import argparse
import json
import urllib.error
import urllib.request

from chat_request import chat_request


def collect_stream(response):
    calls = {}
    content = []
    finish_reason = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError(event["error"])
        for choice in event.get("choices", []):
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = choice.get("delta", {})
            content.append(delta.get("content") or "")
            for part in delta.get("tool_calls", []):
                index = part["index"]
                if type(index) is not int or index < 0:
                    raise ValueError("invalid tool call index")
                call = calls.setdefault(index, {
                    "id": "", "type": "", "function": {"name": "", "arguments": ""},
                })
                call["id"] += part.get("id") or ""
                call["type"] = part.get("type") or call["type"]
                for key, fragment in (part.get("function") or {}).items():
                    call["function"][key] += fragment or ""
    else:
        raise ValueError("SSE ended before [DONE]")
    if set(calls) != set(range(len(calls))):
        raise ValueError("noncontiguous tool call indices")
    return finish_reason, "".join(content), [calls[index] for index in range(len(calls))]


def check_case(args, name, prompt, expected, *, choice="auto", strict=True, parallel=False, stream=False):
    properties = {"city": {"type": "string"}}
    if expected and "days" in expected[0]:
        properties |= {
            "days": {"type": "integer"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        }
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for one city.",
                "strict": strict,
                "parameters": {
                    "type": "object", "properties": properties,
                    "required": list(properties), "additionalProperties": False,
                },
            },
        }],
        "tool_choice": choice, "parallel_tool_calls": parallel, "stream": stream,
        "temperature": 0, "max_tokens": 4096,
    }
    if args.effort == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["reasoning_effort"] = args.effort
    request = chat_request(args.base_url, payload)
    result = {"case": name, "pass": False}
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            result["status"] = response.status
            if stream:
                finish, content, calls = collect_stream(response)
            else:
                selected = json.load(response)["choices"][0]
                finish = selected["finish_reason"]
                content = selected["message"].get("content") or ""
                calls = selected["message"].get("tool_calls") or []
        result.update(finish_reason=finish, content=content[:400], tool_calls=calls)
        if finish != ("tool_calls" if expected else "stop"):
            raise ValueError("unexpected finish_reason")
        if expected and content.strip():
            raise ValueError("ordinary content preceded or followed the requested call")
        if not expected and not content.strip():
            raise ValueError("expected an ordinary response")
        actual = []
        ids = set()
        for call in calls:
            function = call["function"]
            if call["type"] != "function" or function["name"] != "get_weather":
                raise ValueError("unexpected tool name or type")
            if not call["id"] or call["id"] in ids:
                raise ValueError("missing or duplicate tool call ID")
            ids.add(call["id"])
            actual.append(json.dumps(json.loads(function["arguments"]), sort_keys=True))
        if sorted(actual) != sorted(json.dumps(item, sort_keys=True) for item in expected):
            raise ValueError("unexpected call count or arguments")
        result["pass"] = True
    except urllib.error.HTTPError as error:
        result.update(status=error.code, error=error.read(2048).decode(errors="replace"))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        result["error"] = str(error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("model")
    parser.add_argument("--effort", default="xhigh")
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--no-parallel", action="store_true")
    args = parser.parse_args()
    call = "Call get_weather with city Tallinn. Call the tool now, no text."
    tallinn = [{"city": "Tallinn"}]
    results = [
        check_case(args, "non_strict_auto_control", call, tallinn, strict=False),
        check_case(args, "strict_auto", call, tallinn),
        check_case(args, "strict_required_typed",
                   "Call get_weather for Tallinn, 3 days, unit celsius. No text.",
                   [{"city": "Tallinn", "days": 3, "unit": "celsius"}], choice="required"),
        check_case(args, "strict_auto_no_tool", "Say hello without using any tools.", []),
    ]
    if not args.no_stream:
        results.append(check_case(args, "strict_required_stream", call, tallinn, choice="required", stream=True))
    if not args.no_parallel:
        cities = ("Tallinn", "Helsinki", "Riga")
        results.append(check_case(args, "strict_required_parallel",
                                  "Make three separate get_weather calls now: Tallinn, Helsinki, Riga. No text.",
                                  [{"city": city} for city in cities], choice="required", parallel=True))
    print(json.dumps({"model": args.model, "reasoning_effort": args.effort,
                      "passed": sum(result["pass"] for result in results),
                      "total": len(results), "results": results}, indent=2))
    return 0 if all(result["pass"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
