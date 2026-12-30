"""Deterministic CPU-only HTTP integration tests; no live inference is contacted.

Wire format references:
https://platform.openai.com/docs/api-reference/chat/create
https://platform.openai.com/docs/api-reference/chat/streaming
https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation
The fixtures use the documented choices/delta/message/usage envelopes and SSE
data fields. Expert telemetry is explicitly a mock custom extension, not an
assertion that OpenAI or Sonder defines that field.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time as real_time
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.bench import run_orrery_vs_qwen3_bench as bench


@dataclass
class Reply:
    body: bytes
    content_type: str = "text/event-stream"
    status: int = 200
    headers: dict[str, str] = field(default_factory=dict)
    raw_chunked: bool = False
    body_parts: tuple[bytes, ...] = ()
    part_delay_s: float = 0.0


def event(value):
    return b"data: " + json.dumps(value, ensure_ascii=False).encode("utf-8") + b"\n\n"


def streaming_reply(text, *, usage=True, experts=None, done=True, completion_tokens=7):
    chunks = [
        event({"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}),
        event({"choices": [{"index": 0, "delta": {"content": text[:1]}, "finish_reason": None}]}),
        event({"choices": [{"index": 0, "delta": {"content": text[1:]}, "finish_reason": None}]}),
        event({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
    ]
    tail = {"choices": []}
    if usage:
        tail["usage"] = {"prompt_tokens": 10, "completion_tokens": completion_tokens,
                         "total_tokens": 10 + completion_tokens}
    if experts is not None:
        tail["telemetry"] = {"active_experts": experts}
    chunks.append(event(tail))
    if done:
        chunks.append(b"data: [DONE]\n\n")
    return Reply(b"".join(chunks))


def json_reply(text, *, usage=True, extras=None):
    value = {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
    if usage:
        value["usage"] = {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17}
    value.update(extras or {})
    return Reply(json.dumps(value).encode("utf-8"), "application/json")


@pytest.fixture
def server_factory():
    """Bind only ephemeral loopback ports and always close the serving threads."""
    running = []

    def start(responder):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                payload = json.loads(raw.decode("utf-8"))
                requests.append({"path": self.path, "payload": payload, "authorization": self.headers.get("Authorization")})
                reply = responder(payload)
                parts = reply.body_parts or (reply.body,)
                self.send_response(reply.status)
                self.send_header("Content-Type", reply.content_type)
                if reply.raw_chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.close_connection = True
                else:
                    self.send_header("Content-Length", str(sum(len(part) for part in parts)))
                for name, value in reply.headers.items():
                    self.send_header(name, value)
                self.end_headers()
                with contextlib.suppress(BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    for index, part in enumerate(parts):
                        if index and reply.part_delay_s:
                            real_time.sleep(reply.part_delay_s)
                        self.wfile.write(part)
                        self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        running.append((server, thread))
        return f"http://127.0.0.1:{server.server_port}", requests

    yield start
    for server, thread in reversed(running):
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()


def exact_case():
    return replace(bench.CASES[0], id="fixture_exact", kind="exact", prompt="Return only 42.", expected="42", schema=None)


def request(server_factory, reply, **kwargs):
    url, recorded = server_factory(lambda _payload: reply)
    result = bench.run_request(bench.build_endpoint(url), "mock-model", exact_case(), **kwargs)
    return result, recorded


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/", "/v1/chat/completions"])
def test_endpoint_accepts_documented_base_url_forms(suffix):
    assert bench.build_endpoint("http://127.0.0.1:11439" + suffix) == "http://127.0.0.1:11439/v1/chat/completions"


def test_manifest_covers_24_unique_cases_and_all_requested_domains():
    assert len(bench.CASES) == 24
    assert len({case.id for case in bench.CASES}) == 24
    assert {case.category for case in bench.CASES} == {
        "coding_python", "coding_cpp", "coding_rust", "coding_ts", "shell", "sql", "json_schema", "math", "speed"
    }
    assert sum(case.kind == "speed" for case in bench.CASES) == 4
    assert all(case.prompt for case in bench.CASES)


def test_full_two_model_run_scores_48_mock_responses(server_factory):
    by_prompt = {case.prompt: case for case in bench.CASES}

    def respond(payload):
        prompt = payload["messages"][-1]["content"]
        # The request may prepend an instruction, so locate the exact case prompt.
        matches = [case for original, case in by_prompt.items() if original in prompt]
        assert len(matches) == 1
        case = matches[0]
        answer = json.dumps(case.expected) if case.kind == "json" else str(case.expected)
        if case.kind == "json":
            fmt = payload["response_format"]
            assert fmt["type"] == "json_schema"
            assert fmt["json_schema"]["strict"] is True
            assert fmt["json_schema"]["schema"] == case.schema
        return streaming_reply(answer, completion_tokens=80 if case.kind == "speed" else 7)

    url, recorded = server_factory(respond)
    report = bench.run_benchmark(url, "orrery-fixture", url + "/v1", "qwen-fixture")
    assert len(report["results"]) == 48
    assert len(recorded) == 48
    assert {row["payload"]["model"] for row in recorded} == {"orrery-fixture", "qwen-fixture"}
    assert all(row["path"] == "/v1/chat/completions" for row in recorded)
    for result in report["results"]:
        assert result["error"] is None
        assert result["passed"] is (None if result["kind"] == "speed" else True)
        if result["kind"] == "speed":
            assert result["speed_valid"] is True
    for label in ("orrery", "qwen"):
        assert report["summary"][label]["scored_passed"] == 20
        assert report["summary"][label]["scored_total"] == 20
        assert report["summary"][label]["errors"] == 0
        assert report["summary"][label]["speed_probes_valid"] == 4


def test_streaming_sends_usage_option_and_bearer_header(server_factory):
    result, recorded = request(server_factory, streaming_reply("42"), api_key="mock-key")
    assert result["passed"] is True
    assert recorded[0]["authorization"] == "Bearer mock-key"
    payload = recorded[0]["payload"]
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert payload["temperature"] == 0


def test_streaming_collects_text_usage_and_measured_ttft(server_factory):
    result, _ = request(server_factory, streaming_reply("42"))
    assert result["text"] == "42"
    assert result["completion_tokens"] == 7
    assert 0 <= result["ttft_s"] <= result["wall_s"]
    assert result["tokens_per_s"] > 0
    assert result["tokens_per_s"] == pytest.approx(7 / (result["wall_s"] - result["ttft_s"]))
    assert result["active_experts"] is None


def test_missing_stream_usage_does_not_estimate_tokens(server_factory):
    result, _ = request(server_factory, streaming_reply("42", usage=False))
    assert result["passed"] is True
    assert result["completion_tokens"] is None
    assert result["tokens_per_s"] is None


def test_custom_expert_telemetry_pointer_is_reported(server_factory):
    result, _ = request(server_factory, streaming_reply("42", experts=2), experts_pointer="/telemetry/active_experts")
    assert result["passed"] is True
    assert result["active_experts"] == {"count": 2, "ids": None, "source": "/telemetry/active_experts"}


def test_absent_custom_telemetry_stays_unknown(server_factory):
    result, _ = request(server_factory, streaming_reply("42"), experts_pointer="/telemetry/active_experts")
    assert result["active_experts"] is None


def test_nonstream_response_has_no_client_ttft(server_factory):
    result, recorded = request(server_factory, json_reply("42", extras={"timings": {"ttft_ms": 12}}), stream=False)
    assert result["text"] == "42"
    assert result["passed"] is True
    assert result["completion_tokens"] == 7
    assert result["ttft_s"] is None
    assert result["tokens_per_s"] is None
    assert recorded[0]["payload"]["stream"] is False
    assert "stream_options" not in recorded[0]["payload"]


def test_nonstream_missing_usage_stays_unknown(server_factory):
    result, _ = request(server_factory, json_reply("42", usage=False), stream=False)
    assert result["passed"] is True
    assert result["completion_tokens"] is None
    assert result["tokens_per_s"] is None


def test_wrong_exact_answer_fails_without_transport_error(server_factory):
    result, _ = request(server_factory, streaming_reply("43"))
    assert result["passed"] is False
    assert result["error"] is None


def test_malformed_sse_json_is_recorded_as_error(server_factory):
    result, _ = request(server_factory, Reply(b"data: {not-json}\n\ndata: [DONE]\n\n"))
    assert result["error"]
    assert result["passed"] is False


def test_http_failure_is_recorded_once_without_retry(server_factory):
    result, recorded = request(server_factory, Reply(b'{"error":{"message":"fixture unavailable"}}', "application/json", 503))
    assert result["error"]
    assert "503" in result["error"]
    assert result["passed"] is False
    assert len(recorded) == 1


def test_stream_error_envelope_is_recorded(server_factory):
    result, _ = request(server_factory, Reply(event({"error": {"message": "fixture failure", "type": "server_error"}}) + b"data: [DONE]\n\n"))
    assert result["error"]
    assert result["passed"] is False


def test_empty_nonstream_choices_is_error(server_factory):
    result, _ = request(server_factory, Reply(b'{"choices":[]}', "application/json"), stream=False)
    assert result["error"]
    assert result["passed"] is False


def test_malformed_nonstream_json_is_error(server_factory):
    result, _ = request(server_factory, Reply(b"not-json", "application/json"), stream=False)
    assert result["error"]
    assert result["passed"] is False


def schema_case():
    return replace(
        exact_case(), id="fixture_schema", kind="json", expected={"count": 2, "ok": True},
        schema={"type": "object", "properties": {"count": {"type": "integer"}, "ok": {"type": "boolean"}},
                "required": ["count", "ok"], "additionalProperties": False},
    )


@pytest.mark.parametrize("text", [
    '{"count":2,"ok":true}',
    '{"ok":true,"count":2}',
])
def test_strict_schema_accepts_valid_json_independent_of_key_order(server_factory, text):
    url, _ = server_factory(lambda _payload: streaming_reply(text))
    result = bench.run_request(bench.build_endpoint(url), "mock-model", schema_case())
    assert result["passed"] is True
    assert result["error"] is None


@pytest.mark.parametrize("text", [
    '{"count":2}',
    '{"count":2,"ok":true,"extra":0}',
    '{"count":true,"ok":true}',
    '{"count":"2","ok":true}',
    '```json\n{"count":2,"ok":true}\n```',
    '{"count":2,"ok":true} trailing',
])
def test_strict_schema_rejects_invalid_or_wrapped_answers(server_factory, text):
    url, _ = server_factory(lambda _payload: streaming_reply(text))
    result = bench.run_request(bench.build_endpoint(url), "mock-model", schema_case())
    assert result["passed"] is False
    assert result["error"] is None


def test_sse_comments_crlf_and_multiline_data_are_parsed(server_factory):
    # SSE permits comments and consecutive data lines joined with newline.
    body = (b": keepalive\r\n\r\n"
            b'data: {"choices":\r\ndata: [{"index":0,"delta":{"content":"42"},"finish_reason":"stop"}]}\r\n\r\n'
            b"data: [DONE]\r\n\r\n")
    result, _ = request(server_factory, Reply(body))
    assert result["text"] == "42"
    assert result["passed"] is True


def test_unicode_stream_text_is_decoded_as_utf8(server_factory):
    case = replace(exact_case(), expected="λ42")
    url, _ = server_factory(lambda _payload: streaming_reply("λ42"))
    result = bench.run_request(bench.build_endpoint(url), "mock-model", case)
    assert result["text"] == "λ42"
    assert result["passed"] is True


def test_benchmark_repeats_each_case_for_both_models(server_factory):
    url, recorded = server_factory(lambda _payload: streaming_reply("42"))
    report = bench.run_benchmark(url, "first", url, "second", cases=[exact_case()], repeats=2)
    assert len(recorded) == 4
    assert len(report["results"]) == 4
    assert sum(row["label"] == "orrery" for row in report["results"]) == 2
    assert sum(row["label"] == "qwen" for row in report["results"]) == 2
    assert all(row["passed"] is True for row in report["results"])


def test_http_redirect_to_nonloopback_is_never_followed(server_factory, monkeypatch):
    original_connect = socket.create_connection
    blocked_connections = []

    def local_only_connect(address, *args, **kwargs):
        if address[0] not in {"127.0.0.1", "localhost", "::1"}:
            blocked_connections.append(address)
            raise OSError("test guard blocked non-loopback dial")
        return original_connect(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", local_only_connect)
    # RFC 5737 TEST-NET-1 address. The socket guard prevents even an attempted
    # external dial if redirect handling regresses.
    reply = Reply(b"", "application/json", 302,
                  {"Location": "http://192.0.2.1:11439/v1/chat/completions"})
    result, recorded = request(server_factory, reply)
    assert blocked_connections == []
    assert len(recorded) == 1
    assert result["error"] == "HTTP 302"
    assert result["passed"] is False


def test_list_cases_cli_reports_manifest_without_running_benchmark(monkeypatch, capsys):
    def forbidden_benchmark(*_args, **_kwargs):
        pytest.fail("--list-cases must not contact inference")

    monkeypatch.setattr(bench, "run_benchmark", forbidden_benchmark)
    assert bench.main(["--list-cases"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 25
    assert {line.split("\t")[0] for line in lines[:-1]} == {case.id for case in bench.CASES}
    label, digest = lines[-1].split("\t")
    assert label == "manifest_sha256"
    assert len(digest) == 64
    assert all(character in "0123456789abcdef" for character in digest)


def test_cli_rejects_invalid_output_and_accepts_temp_dir_output(monkeypatch, capsys, tmp_path):
    def forbidden_benchmark(*_args, **_kwargs):
        pytest.fail("invalid output must be rejected before inference")

    with monkeypatch.context() as mp:
        mp.setattr(bench, "run_benchmark", forbidden_benchmark)
        with pytest.raises(SystemExit) as exc:
            bench.main(["--orrery-model", "fixture", "--qwen-model", "fixture", "--output", str(tmp_path)])
        assert exc.value.code == 2
        assert "output" in capsys.readouterr().err.lower()

    fake_report = {
        "results": [],
        "summary": {
            "orrery": {"scored_passed": 0, "scored_total": 0, "errors": 0, "median_ttft_s": None, "median_tokens_per_s": None},
            "qwen": {"scored_passed": 0, "scored_total": 0, "errors": 0, "median_ttft_s": None, "median_tokens_per_s": None},
        },
    }
    monkeypatch.setattr(bench, "run_benchmark", lambda *_args, **_kwargs: fake_report)
    out_file = tmp_path / "user_bench_results.json"
    assert bench.main(["--orrery-model", "fixture", "--qwen-model", "fixture", "--output", str(out_file)]) == 0
    assert json.loads(out_file.read_text(encoding="utf-8")) == fake_report


@pytest.mark.parametrize(("amount", "expected_pass"), [
    ("1250.0", True),
    ("1.25e3", True),
    ("1250.0000000000000000001", False),
    ("true", False),
])
def test_invoice_integer_schema_uses_exact_json_number_semantics(server_factory, amount, expected_pass):
    # JSON Schema considers a number integral when its mathematical value is an
    # integer, regardless of decimal/exponent spelling. A boolean is separate.
    # https://json-schema.org/understanding-json-schema/reference/numeric
    case = next(case for case in bench.CASES if case.id == "json_invoice")
    text = '{"invoice_id":"INV-204","currency":"USD","amount_cents":' + amount + ',"paid":false}'
    url, _ = server_factory(lambda _payload: streaming_reply(text))
    result = bench.run_request(bench.build_endpoint(url), "mock-model", case)
    assert result["error"] is None
    assert result["passed"] is expected_pass


def test_truncated_http_chunked_sse_is_a_transport_error(server_factory):
    # RFC 9112 section 7.1: the hex chunk size is followed by that many octets,
    # CRLF, and eventually the zero-sized last chunk. This declares 256 octets
    # but disconnects after a short body, with no terminating last chunk.
    reply = Reply(b'100\r\ndata: {"choices": []}\n\n', raw_chunked=True)
    result, recorded = request(server_factory, reply)
    assert len(recorded) == 1
    assert result["passed"] is False
    assert result["error"].startswith("transport:")


def test_reasoning_stream_ttft_precedes_visible_answer_ttft(server_factory, monkeypatch):
    clock_values = itertools.count(100.0, 0.1)
    # Replace only the harness's time binding, leaving server/pytest clocks real.
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(clock_values)))
    body = b"".join([
        event({"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}),
        event({"choices": [{"index": 0, "delta": {"reasoning_content": "Compute the result."}, "finish_reason": None}]}),
        event({"choices": [{"index": 0, "delta": {"content": "42"}, "finish_reason": "stop"}]}),
        event({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17}}),
        b"data: [DONE]\n\n",
    ])
    result, _ = request(server_factory, Reply(body))
    assert result["error"] is None
    assert result["passed"] is True
    assert result["text"] == "42"
    assert 0 < result["ttft_s"] < result["answer_ttft_s"] < result["wall_s"]
    assert result["tokens_per_s"] == pytest.approx(7 / (result["wall_s"] - result["ttft_s"]))


def test_invalid_short_speed_probe_is_excluded_from_speed_summary(server_factory):
    case = next(case for case in bench.CASES if case.kind == "speed")
    url, _ = server_factory(lambda _payload: streaming_reply("short answer", completion_tokens=7))
    report = bench.run_benchmark(url, "first", url, "second", cases=[case])
    assert len(report["results"]) == 2
    for result in report["results"]:
        assert result["error"] is None
        assert result["passed"] is None
        assert result["speed_valid"] is False
        assert result["wall_s"] > 0
    for summary in report["summary"].values():
        assert summary["speed_probes_valid"] == 0
        assert summary["median_ttft_s"] is None
        assert summary["median_tokens_per_s"] is None


def test_sse_heartbeats_cannot_extend_total_request_deadline(server_factory):
    # Each heartbeat arrives within the socket read timeout, but the complete
    # stream takes 0.25 seconds. The request budget is only 0.1 seconds.
    parts = (b": keepalive\n\n",) * 25 + (b"data: [DONE]\n\n",)
    reply = Reply(b"", body_parts=parts, part_delay_s=0.01)
    result, recorded = request(server_factory, reply, timeout_s=0.1)
    assert len(recorded) == 1
    assert result["passed"] is False
    assert result["error"].startswith("transport:")
    assert "timeout" in result["error"].lower()


@pytest.mark.parametrize("bad_key", [
    "SECRET_KEY_123\n",
    "SECRET_KEY_123\r",
    "SECRET_KEY_123\r\n",
    "SECRET_KEY_123\x07",
    "SECRET_KEY_123\x1b",
    "SECRET_KEY_123\x00",
    "SECRET_KEY_123_π",
    "SECRET_KEY_123 extra",
    "",
])
def test_malformed_api_key_never_leaks_secret_to_report_file_stdout_or_stderr(
    monkeypatch, capsys, tmp_path, bad_key
):
    secret_marker = "SECRET_KEY_123"
    with pytest.raises(ValueError, match="invalid api_key format") as req_exc:
        bench.run_request("http://127.0.0.1:11439", "mock-model", exact_case(), api_key=bad_key)
    assert secret_marker not in str(req_exc.value)

    with pytest.raises(ValueError, match="invalid api_key format") as bench_exc:
        bench.run_benchmark(
            "http://127.0.0.1:11439", "orrery-fixture",
            "http://127.0.0.1:11435", "qwen-fixture",
            cases=(exact_case(),), api_key=bad_key,
        )
    assert secret_marker not in str(bench_exc.value)

    out_file = tmp_path / "malformed_key_results.json"
    if "\x00" in bad_key:
        monkeypatch.setattr(bench.os, "environ", {**os.environ, "ORRERY_BENCH_API_KEY": bad_key})
    else:
        monkeypatch.setenv("ORRERY_BENCH_API_KEY", bad_key)
    with pytest.raises(SystemExit) as cli_exc:
        bench.main(["--orrery-model", "orrery-fixture", "--qwen-model", "qwen-fixture", "--output", str(out_file)])
    assert cli_exc.value.code == 2
    captured = capsys.readouterr()
    assert secret_marker not in captured.out
    assert secret_marker not in captured.err
    assert not out_file.exists()


def test_transport_value_error_redacts_api_key_defense_in_depth(monkeypatch):
    secret = "SECRET_KEY_123"

    class FailingOpener:
        def open(self, *_args, **_kwargs):
            raise ValueError(f"Invalid header value b'Bearer {secret}'")

    monkeypatch.setattr(bench, "build_opener", lambda *_args, **_kwargs: FailingOpener())
    result = bench.run_request("http://127.0.0.1:11439", "mock-model", exact_case(), api_key=secret)
    assert result["passed"] is False
    assert result["error"] == "transport: ValueError"
    assert secret not in json.dumps(result)


@pytest.mark.parametrize("unc_path", [
    r"\/192.0.2.1\share\bench_results.json",
    r"/\192.0.2.1/share/bench_results.json",
    r"\\192.0.2.1\share\bench_results.json",
    r"//192.0.2.1/share/bench_results.json",
])
def test_mixed_slash_unc_output_paths_are_rejected_lexically(monkeypatch, capsys, unc_path):
    def forbidden_fs(*_args, **_kwargs):
        pytest.fail("UNC path must be rejected lexically before any filesystem/SMB syscall")

    for attr in ("resolve", "exists", "is_dir", "stat", "open"):
        monkeypatch.setattr(Path, attr, forbidden_fs)

    with pytest.raises(ValueError, match="local file path"):
        bench._resolve_output_path(unc_path)

    with pytest.raises(SystemExit) as exc:
        bench.main(["--orrery-model", "orrery-fixture", "--qwen-model", "qwen-fixture", "--output", unc_path])
    assert exc.value.code == 2
    assert "local file path" in capsys.readouterr().err.lower()
