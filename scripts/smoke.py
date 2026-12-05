"""Gateway smoke checks. Tool calls are only inspected, never executed."""
import base64
import concurrent.futures
import io
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8041"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen4-35b-a3b-nvfp4"


def post(payload, timeout=600):
    request = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(
        {"model": MODEL, **payload}).encode(), headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    return body, time.perf_counter() - started


def reasoning(message):
    return message.get("reasoning_content") or message.get("reasoning") or ""


def check(name, ok, detail):
    print(json.dumps({"check": name, "pass": bool(ok), **detail}, ensure_ascii=False), flush=True)
    return bool(ok)


def text():
    body, elapsed = post({"messages": [{"role": "user", "content": "What is 17 * 23? Reply with the number."}],
                          "max_tokens": 4096})
    message = body["choices"][0]["message"]
    return check("text_reasoning", "391" in (message["content"] or "") and reasoning(message), {
        "content": message["content"], "reasoning_chars": len(reasoning(message)),
        "usage": body["usage"], "seconds": round(elapsed, 2)})


def thinking_off():
    body, _ = post({"messages": [{"role": "user", "content": "Name the capital of France in one word."}],
                    "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False}})
    message = body["choices"][0]["message"]
    return check("thinking_off", "paris" in (message["content"] or "").lower(), {
        "content": message["content"], "reasoning_chars": len(reasoning(message))})


def stream():
    request = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps({
        "model": MODEL, "stream": True, "max_tokens": 2048, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": "Write a haiku about GPUs."}]}).encode(),
        headers={"Content-Type": "application/json"})
    chunks, content, thought, usage = 0, "", "", None
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                chunks += 1
                content += delta.get("content") or ""
                thought += reasoning(delta)
    return check("stream", content.strip() and chunks > 5, {
        "chunks": chunks, "content": content, "reasoning_chars": len(thought), "usage": usage})


def tools():
    weather = {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    messages = [{"role": "user", "content": "What's the weather in Lisbon right now? Use the tool."}]
    body, _ = post({"messages": messages, "tools": [weather], "max_tokens": 4096})
    message = body["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    ok = check("tool_call", calls and calls[0]["function"]["name"] == "get_weather"
               and json.loads(calls[0]["function"]["arguments"]).get("city", "").lower() == "lisbon",
               {"tool_calls": calls, "finish_reason": body["choices"][0]["finish_reason"]})
    if not ok:
        return False
    messages += [{"role": "assistant", "content": message.get("content"), "tool_calls": calls},
                 {"role": "tool", "tool_call_id": calls[0]["id"], "content": '{"temp_c": 19, "sky": "clear"}'}]
    body, _ = post({"messages": messages, "tools": [weather], "max_tokens": 4096})
    content = body["choices"][0]["message"]["content"] or ""
    return check("tool_result_roundtrip", "19" in content, {"content": content})


def image():
    from PIL import Image, ImageDraw
    picture = Image.new("RGB", (256, 256), "white")
    ImageDraw.Draw(picture).ellipse((48, 48, 208, 208), fill="red")
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    body, _ = post({"max_tokens": 4096, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What shape and color is in this image? Answer briefly."}]}]})
    content = (body["choices"][0]["message"]["content"] or "").lower()
    return check("image", "red" in content and "circle" in content, {"content": content, "usage": body["usage"]})


def concurrent_requests(count=4):
    def one(index):
        body, elapsed = post({"messages": [{"role": "user", "content": f"What is {index} + {index}? Reply with the number."}],
                              "max_tokens": 2048})
        return index, body["choices"][0]["message"]["content"], elapsed
    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        results = list(pool.map(one, range(2, 2 + count)))
    return check("concurrent", all(str(2 * i) in (c or "") for i, c, _ in results),
                 {"results": [[i, c, round(e, 2)] for i, c, e in results]})


if __name__ == "__main__":
    selected = sys.argv[3].split(",") if len(sys.argv) > 3 else [
        "text", "thinking_off", "stream", "tools", "image", "concurrent_requests"]
    outcomes = []
    for name in selected:
        try:
            outcomes.append(globals()[name]())
        except Exception as error:
            outcomes.append(check(name, False, {"error": repr(error)}))
    sys.exit(0 if all(outcomes) else 1)
