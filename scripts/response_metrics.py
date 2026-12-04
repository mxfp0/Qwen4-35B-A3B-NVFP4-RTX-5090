"""Add vLLM-style `metrics` (TTFT, mean ITL) to chat responses; llama-swap reads them."""
import sys
from pathlib import Path

ROOT = Path("/sgl-workspace/sglang/python/sglang/srt/entrypoints/openai")

HELPER = '''

def response_timing_metrics(meta_info, completion_tokens):
    ttft = meta_info.get("first_token_latency")
    received = meta_info.get("request_received_ts")
    finished = meta_info.get("request_finished_ts")
    if not ttft or ttft <= 0:
        return None
    metrics = {"time_to_first_token_ms": ttft * 1000}
    if received and finished and completion_tokens > 1:
        decode = finished - received - ttft
        if decode > 0:
            metrics["mean_itl_ms"] = decode * 1000 / (completion_tokens - 1)
    return metrics
'''

EDITS = {
    "protocol.py": [
        ('''    metadata: Optional[Dict[str, Any]] = None
    sglext: Optional[SglExt] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        return data


class DeltaMessage(BaseModel):''',
         '''    metadata: Optional[Dict[str, Any]] = None
    sglext: Optional[SglExt] = None
    metrics: Optional[Dict[str, Any]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        if self.metrics is None:
            data.pop("metrics", None)
        return data


class DeltaMessage(BaseModel):'''),
        ('''    choices: List[ChatCompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = None
    sglext: Optional[SglExt] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        return data''',
         '''    choices: List[ChatCompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = None
    sglext: Optional[SglExt] = None
    metrics: Optional[Dict[str, Any]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.sglext is None:
            data.pop("sglext", None)
        if self.metrics is None:
            data.pop("metrics", None)
        return data'''),
    ],
    "serving_chat.py": [
        ('''                usage_chunk = ChatCompletionStreamResponse(
                    id=wire.response_id(content["meta_info"]["id"]),
                    created=created,
                    choices=[],  # Empty choices array as per OpenAI spec
                    model=request.model,
                    usage=usage,
                )''',
         '''                usage_chunk = ChatCompletionStreamResponse(
                    id=wire.response_id(content["meta_info"]["id"]),
                    created=created,
                    choices=[],  # Empty choices array as per OpenAI spec
                    model=request.model,
                    usage=usage,
                    metrics=response_timing_metrics(content["meta_info"], usage.completion_tokens)
                    if request.n == 1 else None,
                )'''),
        ('''            metadata=build_endpoint_weight_version_metadata(ret[0]["meta_info"]),
            sglext=response_sglext,
        )''',
         '''            metadata=build_endpoint_weight_version_metadata(ret[0]["meta_info"]),
            sglext=response_sglext,
            metrics=response_timing_metrics(ret[0]["meta_info"], usage.completion_tokens)
            if len(ret) == 1 else None,
        )'''),
    ],
}


def main():
    for name, edits in EDITS.items():
        path = ROOT / name
        source = path.read_text()
        if "metrics: Optional[Dict[str, Any]] = None\n\n    @model_serializer" in source or \
                "response_timing_metrics" in source:
            continue
        for old, new in edits:
            if source.count(old) != 1:
                sys.exit(f"response_metrics: unexpected {name}; image changed?")
            source = source.replace(old, new)
        if name == "serving_chat.py":
            source += HELPER
        path.write_text(source)
    print("response_metrics: patched chat responses", flush=True)


if __name__ == "__main__":
    main()
