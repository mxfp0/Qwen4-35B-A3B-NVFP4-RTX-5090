"""Shared reasoning settings for the OpenAI chat benchmarks."""
import json
import os
import urllib.request


def reasoning_effort(model, options=None):
    options = options or {}
    template = options.get("chat_template_kwargs", {})
    if template.get("enable_thinking") is False:
        return "off"
    swift_prefixes = ("swift-qwen4-", "nvidia-swift-qwen4-", "swift-nvidia-qwen4-")
    default = "xhigh" if model.startswith(swift_prefixes) else None
    return (options.get("reasoning_effort") or template.get("reasoning_effort")
            or os.environ.get("REASONING_EFFORT", default))


def chat_request(base, payload):
    effort = reasoning_effort(payload["model"], payload)
    template = payload.get("chat_template_kwargs", {})
    if effort and template.get("enable_thinking") is not False and "reasoning_effort" not in template:
        payload = {**payload, "reasoning_effort": effort}
    return urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(payload).encode(),
                                  {"Content-Type": "application/json"})
