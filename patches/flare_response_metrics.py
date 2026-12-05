"""Opt-in vLLM-style per-request `metrics` (TTFT, mean ITL) for Hyperflare.

Activated at runtime by FLARE_RESPONSE_METRICS=1 so gateways like llama-swap
can display Prefill and Decode speeds in Activity without changing default output.
"""
from pathlib import Path

ROOT = Path("/opt/hyperflare-inference/helios/src/server")

# 1. helios/src/server/protocol/encode.rs
encode_p = ROOT / "protocol/encode.rs"
t = encode_p.read_text()

if "FLARE_RESPONSE_METRICS" not in t:
    edits = [
        (
            "    text_format: Option<Value>,\n    incomplete_item: Option<usize>,\n}",
            "    text_format: Option<Value>,\n    incomplete_item: Option<usize>,\n    started_at: std::time::Instant,\n    first_token_at: Option<std::time::Instant>,\n    finished_at: Option<std::time::Instant>,\n}",
        ),
        (
            "            text_format: None,\n            incomplete_item: None,\n        }",
            "            text_format: None,\n            incomplete_item: None,\n            started_at: std::time::Instant::now(),\n            first_token_at: None,\n            finished_at: None,\n        }",
        ),
        (
            "    /// Count raw generated tokens before text decoding can merge or hide them.\n    pub fn observe_generated_token(&mut self, index: usize) {\n        self.usage[index].generated += 1;\n    }",
            """    /// Record the arrival time of a generated token for opt-in response timing metrics.
    pub fn mark_token_time(&mut self) {
        let now = std::time::Instant::now();
        if self.first_token_at.is_none() {
            self.first_token_at = Some(now);
        }
        self.finished_at = Some(now);
    }

    fn metrics_value(&self) -> Option<Value> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ENABLED.get_or_init(|| {
            std::env::var("FLARE_RESPONSE_METRICS")
                .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        }) {
            return None;
        }
        let first = self.first_token_at?;
        let ttft_ms = first.saturating_duration_since(self.started_at).as_secs_f64() * 1000.0;
        if ttft_ms <= 0.0 {
            return None;
        }
        let generated: u64 = self.usage.iter().map(|u| u.generated as u64).sum();
        let mut metrics = json!({"time_to_first_token_ms": ttft_ms});
        if generated > 1 {
            let end = self.finished_at.unwrap_or_else(std::time::Instant::now);
            let decode_ms = end.saturating_duration_since(first).as_secs_f64() * 1000.0;
            if decode_ms > 0.0 {
                metrics["mean_itl_ms"] = json!(decode_ms / (generated - 1) as f64);
            }
        }
        Some(metrics)
    }

    /// Count raw generated tokens before text decoding can merge or hide them.
    pub fn observe_generated_token(&mut self, index: usize) {
        self.mark_token_time();
        self.usage[index].generated += 1;
    }""",
        ),
        (
            "        self.reasons[index] = Some(reason);",
            "        self.finished_at = Some(std::time::Instant::now());\n        self.reasons[index] = Some(reason);",
        ),
        (
            '                        frame.data["choices"] = json!([]);\n                        frame.data["usage"] = self.usage_value();\n                        frames.push(frame);',
            '                        frame.data["choices"] = json!([]);\n                        frame.data["usage"] = self.usage_value();\n                        if let Some(metrics) = self.metrics_value() {\n                            frame.data["metrics"] = metrics;\n                        }\n                        frames.push(frame);',
        ),
        (
            '                if self.prompt_format.is_some() { response["prompt_logprobs"] = json!(self.prompt_values[0]); }\n                response',
            '                if self.prompt_format.is_some() { response["prompt_logprobs"] = json!(self.prompt_values[0]); }\n                if let Some(metrics) = self.metrics_value() { response["metrics"] = metrics; }\n                response',
        ),
        (
            '                json!({"id":self.id,"object":"text_completion","created":self.created,"model":self.model,"choices":self.outputs.iter().enumerate().map(|(i,o)| {\n                    let logprobs = if self.logprob_format.is_some() {\n                        let generated = crate::server::logprobs::legacy(&self.logprob_entries[i]);\n                        if self.echo_logprobs {\n                            let mut prompt = self.prompt_legacy[i].clone();\n                            crate::server::logprobs::append_legacy(&mut prompt, generated);\n                            prompt\n                        } else { generated }\n                    } else { Value::Null };\n                    let mut choice = json!({"index":i,"text":o.text(),"logprobs":logprobs,"finish_reason":self.reasons[i]});\n                    if self.prompt_format.is_some() { choice["prompt_logprobs"] = json!(self.prompt_values[i]); }\n                    choice\n                }).collect::<Vec<_>>(),"usage":self.usage_value()})',
            '                let mut response = json!({"id":self.id,"object":"text_completion","created":self.created,"model":self.model,"choices":self.outputs.iter().enumerate().map(|(i,o)| {\n                    let logprobs = if self.logprob_format.is_some() {\n                        let generated = crate::server::logprobs::legacy(&self.logprob_entries[i]);\n                        if self.echo_logprobs {\n                            let mut prompt = self.prompt_legacy[i].clone();\n                            crate::server::logprobs::append_legacy(&mut prompt, generated);\n                            prompt\n                        } else { generated }\n                    } else { Value::Null };\n                    let mut choice = json!({"index":i,"text":o.text(),"logprobs":logprobs,"finish_reason":self.reasons[i]});\n                    if self.prompt_format.is_some() { choice["prompt_logprobs"] = json!(self.prompt_values[i]); }\n                    choice\n                }).collect::<Vec<_>>(),"usage":self.usage_value()});\n                if let Some(metrics) = self.metrics_value() { response["metrics"] = metrics; }\n                response',
        ),
    ]
    for old, new in edits:
        assert t.count(old) == 1, f"encode.rs anchor not found: {old[:80]!r}"
        t = t.replace(old, new)
    encode_p.write_text(t)

# 2. helios/src/server/http.rs
http_p = ROOT / "http.rs"
t = http_p.read_text()

if "encoder.mark_token_time()" not in t:
    old = "            let result = match event {\n                GenerationEvent::PromptLogprobs"
    new = """            if matches!(
                &event,
                GenerationEvent::Token(_)
                    | GenerationEvent::LogprobToken(_)
                    | GenerationEvent::Protocol(_)
                    | GenerationEvent::ObservedToken { .. }
            ) {
                encoder.mark_token_time();
            }
            let result = match event {
                GenerationEvent::PromptLogprobs"""
    assert t.count(old) == 1, "http.rs anchor not found"
    http_p.write_text(t.replace(old, new))

print("flare_response_metrics: patched encode.rs and http.rs")
