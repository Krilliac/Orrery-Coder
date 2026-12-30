"""CPU-only tests. No weights, accelerators, child programs or real network."""

from collections import namedtuple
from contextlib import nullcontext
import ctypes
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.serving import launch_dual_pc_layer_split as app


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected live operation")

    for obj, names in [(app.subprocess, ("run", "Popen")), (app.socket, ("socket",)),
                       (app.http.client, ("HTTPConnection",)), (app, ("live",))]:
        for name in names:
            monkeypatch.setattr(obj, name, unexpected)


LIVE = app.live


def plan(*args):
    return app.build_plan(app.parse_args(args))


def value(argv, option):
    assert argv.count(option) == 1
    return argv[argv.index(option) + 1]


@pytest.mark.parametrize("experts,quant", [(16, "Q8_0"), (32, "Q8_0"), (64, "Q4_K_M")])
def test_default_plans_are_offline(experts, quant, capsys, monkeypatch):
    def no_path_probe(*args):
        pytest.fail("probed filesystem while planning")

    with monkeypatch.context() as m:
        m.setattr(Path, "stat", no_path_probe)
        m.setattr(Path, "open", no_path_probe)
        assert app.main(["--experts", str(experts)]) == 0
        implicit = capsys.readouterr().out
        assert app.main(["--dry-run", "--experts", str(experts)]) == 0
        assert capsys.readouterr().out == implicit
    result = json.loads(implicit)
    assert result["status"] == "dry-run" and not result["verified"]
    assert result["quant"] == quant
    assert result["alias"] == f"Orrery-MoE-{experts}x1B"
    assert result["main_layers"] == 9 and result["node_layers"] == 11
    assert result["blocks_inclusive"] == {"CUDA0": [0, 8], "RPC0": [9, 19]}
    assert result["output_device"] == "RPC0"
    for host, key in (("main", "main_bytes"), ("node1", "node_bytes")):
        assert result["minimum_free_mib"][host] == (result[key] + 2**20 - 1) // 2**20 + 1024
    worker, server = result["worker"], result["server"]
    assert worker == ["ggml-rpc-server", "--host", "10.77.0.2", "--port", "50052",
                      "--device", "Vulkan0"]
    assert result["discovery"][-3:] == ["--rpc", "10.77.0.2:50052", "--list-devices"]
    assert value(server, "--rpc") == "10.77.0.2:50052"
    assert value(server, "--host") == "127.0.0.1"
    assert value(server, "--device") == "CUDA0,RPC0"
    assert server.index("--rpc") < server.index("--device")
    assert value(server, "-sm") == "layer" and value(server, "-ngl") == "all"
    assert value(server, "--fit") == "off" and value(server, "--load-mode") == "none"
    assert value(server, "-ctk") == value(server, "-ctv") == "q8_0"
    assert "wlp5s0" not in implicit and "0.0.0.0" not in implicit
    # Emulate llama-model.cpp's strict upper_bound on 20 blocks + output.
    a, b = map(int, value(server, "-ts").split(","))
    assert [i for i in range(21) if i / 21 < a / (a + b)] == list(range(9))


@pytest.mark.parametrize("n", [16, 32, 64])
@pytest.mark.parametrize("quant,size", [
    ("Q4_K_M", 419020800), ("Q5_K_M", 483183821), ("Q6_K", 569083167),
    ("Q8_0", 735313920), ("BF16", 1384120320),
])
def test_wave31_adapter_admission(n, quant, size):
    args = ["--experts", str(n), "--quant", quant]
    if (n == 64 and quant != "Q4_K_M") or (n == 32 and quant == "BF16"):
        with pytest.raises(app.Refused, match="no automatic"):
            plan(*args)
        return
    result = plan(*args)
    assert result.main_bytes == (size * 9 // 20) * n <= 12 * 2**30
    assert result.node_bytes == size * n - result.main_bytes <= 14 * 2**30
    assert result.main_layers == 9 and result.node_layers == 11


def test_over_budget_never_enters_live(capsys):
    assert app.main(["--launch", "main", "--experts", "64", "--quant", "Q8_0"]) == 1
    assert "Q4_K_M" in json.loads(capsys.readouterr().err)["reason"]


def test_paths_and_ports_stay_separate_arguments():
    path = "models/test dir/a & b.gguf"
    server_bin = "bin dir/llama-server.exe"
    p = plan("--model", path, "--port", "8111", "--rpc-port", "50111",
             "--server-bin", server_bin, "--node-device", "Vulkan1")
    assert value(p.server, "-m") == path
    assert value(p.worker, "--device") == "Vulkan1"
    assert value(p.server, "--port") == "8111"
    assert value(p.server, "--rpc") == "10.77.0.2:50111"
    assert value(p.worker, "--port") == "50111"
    assert p.discovery[0] == p.server[0] == server_bin


@pytest.mark.parametrize("args", [
    ["--rpc-host", "0.0.0.0"], ["--host", "wlp5s0"], ["--rpc", "10.77.0.3"],
    ["--launch", "node1", "--dry-run"], ["--check", "main", "--launch", "main"],
    ["--la", "main"], ["--experts", "8"], ["--quant", "F32"],
])
def test_cli_rejects_overrides_and_abbreviations(args):
    with pytest.raises(SystemExit) as error:
        app.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("args", [
    ("--port", "1023"), ("--rpc-port", "65536"), ("--ctx-size", "0"),
    ("--ctx-size", "4097"), ("--ctx-size", "65536"), ("--timeout", "0"),
    ("--timeout", "3601"), ("--model", "bad.pt"), ("--model", "bad.safetensors"),
    ("--model", r"\\host\share\name.gguf"), ("--model", "http://host/a.gguf"),
    ("--model", r"\/192.0.2.1\share\name.gguf"), ("--model", r"/\192.0.2.1/share/name.gguf"),
    ("--server-bin", r"\/192.0.2.1\share\llama-server.exe"),
    ("--rpc-bin", r"/\192.0.2.1/share/ggml-rpc-server"),
    ("--model", "bad\npath.gguf"), ("--node-device", "Vulkan0,CPU"),
    ("--node-device", "wlp5s0"), ("--rpc-bin", ""), ("--server-bin", "server\n"),
])
def test_invalid_settings(args):
    with pytest.raises(app.Refused):
        plan(*args)


@pytest.mark.parametrize("unc_path", [
    r"\/192.0.2.1\share\model.gguf",
    r"/\192.0.2.1/share/model.gguf",
])
def test_mixed_slash_unc_paths_rejected_lexically_without_filesystem_probe(monkeypatch, unc_path):
    def forbidden_fs(*_args, **_kwargs):
        pytest.fail("mixed-slash UNC path must be rejected lexically without filesystem/SMB probes")

    for attr in ("resolve", "stat", "exists", "is_file", "open"):
        monkeypatch.setattr(Path, attr, forbidden_fs)

    with pytest.raises(app.Refused, match="local"):
        plan("--model", unc_path)


@pytest.mark.parametrize("role", ["main", "node1"])
def test_cpu_lock_blocks_explicit_launch(role, monkeypatch, capsys):
    monkeypatch.setattr(app, "live", LIVE)
    assert app.main(["--launch", role]) == 1
    assert "CUDA_VISIBLE_DEVICES" in capsys.readouterr().err


DEVICES = """Available devices:
  RPC0: 10.77.0.2:50052 (16384 MiB, 15500 MiB free)
  CUDA0: NVIDIA GeForce RTX 5070 Ti (16303 MiB, 13312 MiB free)
"""
GPU = "  Vulkan0: AMD Radeon RX 9060 XT (RADV GFX1200) (16384 MiB, 15500 MiB free)"


def test_discovery_matches_by_name():
    app.verify_discovery(plan("--experts", "64"), DEVICES)


@pytest.mark.parametrize("bad", [
    DEVICES.replace("5070 Ti", "5070"), DEVICES.replace("RPC0", "RPC1"),
    DEVICES.replace("10.77.0.2", "10.77.0.3"), DEVICES.replace("13312", "8192"),
    DEVICES.replace("15500", "14500"), DEVICES.replace("13312", "18000"),
    DEVICES + "  RPC1: 10.77.0.2:50052 (100 MiB, 90 MiB free)\n", "", "invalid",
])
def test_discovery_rejects_ambiguous_bad_or_insufficient_devices(bad):
    with pytest.raises(app.Refused):
        app.verify_discovery(plan("--experts", "64"), bad)


def test_worker_requires_exact_device_and_endpoint():
    seen = app.Startup(plan(), "node1")
    seen.observe(GPU)
    assert not seen.ready.is_set()
    seen.observe("  endpoint       : 10.77.0.2:50052")
    assert seen.ready.is_set()


@pytest.mark.parametrize("row", ["  endpoint       : 0.0.0.0:50052",
                                 GPU.replace("9060 XT", "780M"), GPU.replace("15500", "9000"),
                                 GPU.replace("Vulkan0", "Vulkan1")])
def test_worker_rejects_wrong_card(row):
    state = app.Startup(plan(), "node1")
    state.drain(io.StringIO(row))
    assert state.failure and not state.ready.is_set()


def server_log():
    yield "print_info: file type   = Q8_0"
    yield "print_info: n_layer_all           = 20"
    yield "print_info: n_expert              = 32"
    yield "print_info: n_expert_used         = 2"
    for i in range(21):
        dev = "CUDA0" if i < 9 else "RPC0"
        yield f"load_tensors: layer {i:3} assigned to device {dev}, is_swa = 0"
    yield "llama_context: pipeline parallelism enabled"
    yield "srv       main: model loaded"


def test_main_requires_output_and_pipeline():
    lines = list(server_log())
    seen = app.Startup(plan(), "main")
    for line in lines[:-3] + lines[:-3]:
        seen.observe(line)
    assert not seen.ready.is_set()
    seen.observe(lines[-2])
    with pytest.raises(app.Refused, match="missing pipeline startup evidence: 20"):
        seen.observe(lines[-1])
    seen.observe(lines[-3])
    assert not seen.ready.is_set()
    seen.observe(lines[-1])
    assert seen.ready.is_set()
    seen.observe("user prompt mentioning n_expert = 66")


def test_scheduler_fallback_after_enablement():
    seen = app.Startup(plan(), "main")
    for line in list(server_log())[:-1]:
        seen.observe(line)
    seen.drain(io.StringIO("compute buffer allocation failed, retrying without pipeline parallelism"))
    assert "fell back" in seen.failure and not seen.ready.is_set()


@pytest.mark.parametrize("bad", [
    "load_tensors: layer   9 assigned to device CUDA0, is_swa = 0",
    "load_tensors: layer  12 assigned to device CPU, is_swa = 0",
    "load_tensors: layer  21 assigned to device RPC0, is_swa = 0",
    "print_info: n_expert = 64", "print_info: n_expert_used = 1", "print_info: n_layer_all = 24",
    "print_info: file type   = Q4_K - Medium",
])
def test_reject_wrong_metadata_or_placement(bad):
    with pytest.raises(app.Refused):
        app.Startup(plan(), "main").observe(bad)


Address = namedtuple("Address", "ip port")


def listener(host="127.0.0.1", port=8080, pid=123):
    return NS(status="LISTEN", laddr=Address(host, port), pid=pid, raddr=())


def rpc_connection(pid=123, source="10.77.0.1", node="10.77.0.2", reverse=False):
    local, peer = Address(source, 55000), Address(node, 50052)
    if reverse:
        local, peer = peer, local
    return NS(status="ESTABLISHED", laddr=local, raddr=peer, pid=pid)


def processes(*rows, argv=None):
    return NS(net_connections=lambda kind: rows,
              Process=lambda pid: NS(cmdline=lambda: list(argv or plan().server)))


def test_owned_connection_and_passive_check():
    ps = processes(listener(), rpc_connection())
    assert app.verify_sockets(plan(), "main", ps, 123) == 123
    assert app.verify_sockets(plan(), "main", ps) == 123
    with pytest.raises(app.Refused, match="arguments"):
        app.verify_sockets(plan("--experts", "64"), "main", ps)


@pytest.mark.parametrize("rows,error", [
    ([], app.Pending), ([listener()], app.Pending),
    ([listener(), rpc_connection(pid=42)], app.Pending),
    ([listener(), rpc_connection(source="192.168.0.1")], app.Pending),
    ([listener(), rpc_connection(node="10.77.0.1")], app.Pending),
    ([listener("0.0.0.0")], app.Refused), ([listener(pid=42)], app.Refused),
    ([listener(), listener("::")], app.Refused),
    ([listener(), listener("0.0.0.0", 8100), rpc_connection()], app.Refused),
])
def test_http_alone_or_wrong_listener_cannot_pass(rows, error):
    with pytest.raises(error):
        app.verify_sockets(plan(), "main", processes(*rows), 123)


def test_no_takeover_or_second_rpc_session():
    for row in (listener(), rpc_connection()):
        with pytest.raises(app.Refused):
            app.verify_sockets(plan(), "main", processes(row), vacant=True)
    assert app.verify_sockets(plan(), "main", processes(), vacant=True) == 0


def test_worker_listener_and_peer():
    worker = listener("10.77.0.2", 50052)
    assert app.verify_sockets(plan(), "node1", processes(worker, argv=plan().worker)) == 123
    assert app.verify_sockets(plan(), "node1", processes(worker, rpc_connection(reverse=True)), 123)
    with pytest.raises(app.Refused, match="unexpected RPC client"):
        bad = rpc_connection(reverse=True, source="192.168.1.10")
        app.verify_sockets(plan(), "node1", processes(worker, bad), 123)
    with pytest.raises(app.Refused):
        app.verify_sockets(plan(), "node1", processes(listener("0.0.0.0", 50052)), 123)


def link(monkeypatch, name="enp5s0", source="10.77.0.2", mask="255.255.255.252", up=True):
    route = Mock()
    route.getsockname.return_value = (source, 52000)
    monkeypatch.setattr(app.socket, "socket", lambda *a: nullcontext(route))
    addr = NS(family=app.socket.AF_INET, address=source, netmask=mask)
    ps = NS(net_if_addrs=lambda: {name: [addr]}, net_if_stats=lambda: {name: NS(isup=up)})
    return ps, route


@pytest.mark.parametrize("kwargs", [
    {"name": "wlp5s0"}, {"name": "wlan0"}, {"name": "Wi-Fi"},
    {"mask": "255.255.255.0"}, {"source": "192.168.0.12"}, {"up": False},
])
def test_bad_interface_refused_before_launch(monkeypatch, kwargs):
    ps, _ = link(monkeypatch, **kwargs)
    with pytest.raises(app.Refused):
        app.verify_link("node1", 50052, ps)


def test_dedicated_wired_interface_and_renamed_wifi(monkeypatch):
    ps, route = link(monkeypatch)
    monkeypatch.setattr(Path, "is_dir", lambda path: path.name == "device")
    monkeypatch.setattr(Path, "exists", lambda path: False)
    monkeypatch.setattr(Path, "read_text", lambda path: "1\n")
    app.verify_link("node1", 50052, ps)
    route.connect.assert_called_once_with(("10.77.0.1", 50052))
    route.send.assert_not_called()
    monkeypatch.setattr(Path, "exists", lambda path: path.name == "phy80211")
    with pytest.raises(app.Refused):
        app.verify_link("node1", 50052, ps)


def test_main_source_and_direction(monkeypatch):
    ps, route = link(monkeypatch, name="Ethernet", source="10.77.0.1")
    app.verify_link("main", 50052, ps)
    route.connect.assert_called_once_with(("10.77.0.2", 50052))


def valid_props():
    p = plan("--experts", "64")
    return dict(model_alias=p.alias, model_path=p.model, model_ftype="Q4_K - Medium",
                total_slots=1, is_sleeping=False, default_generation_settings={"n_ctx": 8192})


@pytest.mark.parametrize("update", [
    {"model_alias": "other"}, {"model_path": "other.gguf"}, {"model_ftype": "Q8_0"},
    {"is_sleeping": True}, {"is_sleeping": None}, {"total_slots": 2},
    {"default_generation_settings": {"n_ctx": 4096}}, {"default_generation_settings": None},
])
def test_wrong_instance_rejected(monkeypatch, update):
    replies = iter([{"status": "ok"}, {**valid_props(), **update}])
    monkeypatch.setattr(app, "get_json", lambda *a: next(replies))
    with pytest.raises(app.Refused):
        app.verify_http(plan("--experts", "64"))


def test_health_and_props_in_order(monkeypatch):
    get = Mock(side_effect=[{"status": "ok"}, valid_props()])
    monkeypatch.setattr(app, "get_json", get)
    app.verify_http(plan("--experts", "64"))
    assert [call.args[:2] for call in get.call_args_list] == [(8080, "/health"), (8080, "/props")]
    get.side_effect = [{"status": "loading"}]
    with pytest.raises(app.Pending):
        app.verify_http(plan())


@pytest.mark.parametrize("code,body,error", [
    (200, b'{"status":"ok"}', None), (200, b"bad", app.Refused), (200, b"[]", app.Refused),
    (302, b"", app.Refused), (503, b"", app.Pending), (401, b"", app.Refused),
    pytest.param(200, b" " * (app.MAX_BODY + 1), app.Refused, id="oversize"),
])
def test_http_bounded_no_redirects(monkeypatch, code, body, error):
    client = Mock()
    client.getresponse.return_value = nullcontext(NS(status=code, length=0, read=io.BytesIO(body).read))
    factory = Mock(return_value=client)
    monkeypatch.setattr(app.http.client, "HTTPConnection", factory)
    if error:
        with pytest.raises(error):
            app.get_json(8080, "/health")
    else:
        assert app.get_json(8080, "/health") == {"status": "ok"}
    factory.assert_called_once_with("127.0.0.1", 8080, timeout=3)
    client.close.assert_called_once()


def test_http_timeout(monkeypatch):
    client = Mock()
    client.request.side_effect = TimeoutError()
    monkeypatch.setattr(app.http.client, "HTTPConnection", Mock(return_value=client))
    with pytest.raises(app.Pending):
        app.get_json(8080, "/health")
    client.close.assert_called_once()


@pytest.mark.parametrize("length", [15, 99])
def test_http_wire_format_in_memory(monkeypatch, length):
    # Use the stdlib HTTP parser against a byte stream, with no network.
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(
        f"HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n".encode()
        + b'{"status":"ok"}')
    client = Mock()
    client.sock = sock

    def parse_response():
        response = app.http.client.HTTPResponse(sock)
        response.begin()
        return response

    client.getresponse.side_effect = parse_response
    monkeypatch.setattr(app.http.client, "HTTPConnection", Mock(return_value=client))
    if length == 15:
        assert app.get_json(8080, "/health") == {"status": "ok"}
    else:
        with pytest.raises(app.Refused, match="incomplete"):
            app.get_json(8080, "/health")


def test_deadline_expired_before_http():
    with pytest.raises(app.Pending, match="timed out"):
        app.get_json(8080, "/props", 0)


def test_slow_body_is_bounded(monkeypatch):
    client = Mock()
    client.getresponse.return_value = nullcontext(NS(status=200, length=0, read=lambda n: b'{}'))
    monkeypatch.setattr(app.http.client, "HTTPConnection", Mock(return_value=client))
    monkeypatch.setattr(app.time, "monotonic", Mock(side_effect=[1, 1.25, 2.1]))
    timer = Mock()
    monkeypatch.setattr(app.threading, "Timer", timer)
    with pytest.raises(app.Pending, match="timed out"):
        app.get_json(8080, "/props", 2)
    timer.assert_called_once_with(.75, app._interrupt_read, (client.sock,))
    timer.return_value.cancel.assert_called_once()
    app._interrupt_read(client.sock)
    client.sock.shutdown.assert_called_once_with(app.socket.SHUT_RDWR)


def test_prevent_ambient_rpc_registration(monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_RPC", "bad")
    with pytest.raises(app.Refused, match="LLAMA_ARG"):
        app.child_environment("main")


def test_monitor_loading_then_ready_and_health_loss(monkeypatch, capsys):
    p = plan()
    proc = Mock(pid=99)
    proc.poll.return_value = None
    evidence = app.Startup(p, "main")
    evidence.drain(io.StringIO("\n".join(server_log())))
    check = Mock(side_effect=[app.Pending("loading"), 99, app.Pending(), 99,
                              app.Pending(), app.Pending(), app.Pending("broken")])
    monkeypatch.setattr(app, "verify_health", check)
    monkeypatch.setattr(app.time, "sleep", lambda delay: None)
    with pytest.raises(app.Refused, match="lost main health: broken"):
        app.monitor(p, "main", None, proc, evidence, app.time.monotonic() + 10)
    assert check.call_count == 7
    assert json.loads(capsys.readouterr().out)["status"] == "ready"


@pytest.mark.parametrize("exit_code,failure,reason", [
    (None, "", "timed out"), (0, "", "exited with code 0"),
    (9, "", "exited with code 9"), (None, "wrong device", "wrong device"),
])
def test_monitor_failed_startup(exit_code, failure, reason):
    proc = Mock(returncode=exit_code)
    proc.poll.return_value = exit_code
    state = app.Startup(plan(), "main", failure=failure)
    with pytest.raises(app.Refused, match=reason):
        app.monitor(plan(), "main", None, proc, state, 0)


def test_supervisor_stops_only_owned_child_on_interrupt(monkeypatch):
    p = plan("--rpc-bin", str(Path.cwd() / "test-worker"))
    monkeypatch.setattr(Path, "is_file", lambda path: True)
    monkeypatch.setattr(app.os, "access", lambda *args: True)
    monkeypatch.setattr(app.sys, "platform", "linux")
    monkeypatch.setattr(app, "verify_link", Mock())
    proc = Mock(pid=91, stdout=io.StringIO(GPU))
    proc.poll.return_value = None
    start = Mock(return_value=proc)
    monkeypatch.setattr(app.subprocess, "Popen", start)
    monkeypatch.setattr(app, "monitor", Mock(side_effect=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        app.launch(p, "node1", processes(), 10)
    assert start.call_args.args == (p.worker,)
    assert start.call_args.kwargs["shell"] is False
    assert start.call_args.kwargs["env"]["GGML_RPC_NO_RDMA"] == "1"
    proc.terminate.assert_called_once()
    proc.kill.assert_not_called()
    assert proc.stdout.closed


def test_cleanup_escalates_only_after_timeout():
    proc = Mock()
    proc.poll.return_value = None
    proc.wait.side_effect = [app.subprocess.TimeoutExpired("fake", 5), -9]
    app.stop_child(proc)
    proc.terminate.assert_called_once()
    proc.kill.assert_called_once()
    assert proc.wait.call_count == 2


@pytest.fixture
def simulated_main(monkeypatch):
    p = plan("--server-bin", str(Path.cwd() / "test server.exe"),
             "--model", str(Path.cwd() / "mock model.gguf"))
    monkeypatch.setattr(Path, "is_file", lambda path: True)
    monkeypatch.setattr(app.os, "access", lambda *args: True)
    monkeypatch.setattr(app.sys, "platform", "win32")
    monkeypatch.setattr(app, "child_environment", lambda role: {"CUDA_VISIBLE_DEVICES": "-1"})
    monkeypatch.setattr(app, "verify_link", Mock())
    kernel = Mock()
    kernel.GetErrorMode.return_value = 0
    monkeypatch.setattr(ctypes, "windll", NS(kernel32=kernel), raising=False)
    monkeypatch.setattr(app.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    discover = Mock(return_value=NS(returncode=0, stdout=DEVICES))
    proc = Mock(pid=123, stdout=io.StringIO("\n".join(server_log())))
    proc.poll.return_value = None
    spawn = Mock(return_value=proc)
    monkeypatch.setattr(app.subprocess, "run", discover)
    monkeypatch.setattr(app.subprocess, "Popen", spawn)
    return p, discover, spawn, kernel


@pytest.mark.parametrize("case", ["exit", "timeout", "no_rpc", "bad_route", "occupied"])
def test_main_discovery_failure_never_spawns_server(simulated_main, case):
    p, discover, spawn, _ = simulated_main
    ps = processes()
    if case == "exit":
        discover.return_value.returncode = 1
    elif case == "timeout":
        discover.side_effect = app.subprocess.TimeoutExpired("fake", 10)
    elif case == "no_rpc":
        discover.return_value.stdout = ""
    elif case == "bad_route":
        app.verify_link.side_effect = [None, app.Refused("route changed")]
    else:
        ps = processes(listener())
    with pytest.raises((app.Refused, app.subprocess.TimeoutExpired)):
        app.launch(p, "main", ps, 10)
    assert discover.call_count == (0 if case == "occupied" else 1)
    spawn.assert_not_called()


def test_main_foreground_start_to_cleanup(simulated_main, monkeypatch, capsys):
    p, discover, spawn, kernel = simulated_main
    proc = spawn.return_value
    ps = Mock()
    ps.net_connections.side_effect = [[], [listener(), rpc_connection()]]
    props = dict(valid_props(), model_alias=p.alias, model_path=p.model, model_ftype="Q8_0")
    monkeypatch.setattr(app, "get_json", Mock(side_effect=[{"status": "ok"}, props]))
    original_sleep = app.time.sleep

    def interrupt_when_serving(delay):
        if delay == 5:
            raise KeyboardInterrupt()
        original_sleep(.001)

    monkeypatch.setattr(app.time, "sleep", interrupt_when_serving)
    with pytest.raises(KeyboardInterrupt):
        app.launch(p, "main", ps, 2)
    assert [json.loads(line)["status"] for line in capsys.readouterr().out.splitlines()] == [
        "starting", "ready"]
    assert discover.call_args.args == (p.discovery,)
    assert 0 < discover.call_args.kwargs["timeout"] <= 2
    assert spawn.call_args.args == (p.server,)
    kernel.SetErrorMode.assert_called_once_with(0x8003)
    for invocation in (spawn.call_args, discover.call_args):
        assert invocation.kwargs["shell"] is False
        assert invocation.kwargs["creationflags"] == 0x08000000
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once_with(timeout=5)
    assert proc.stdout.closed


@pytest.mark.parametrize("role", ["main", "node1"])
def test_check_action_never_spawns(monkeypatch, role, capsys):
    model = str(Path.cwd() / "mock model.gguf")
    args = ["--check", role, "--model", model]
    p = plan(*args)
    monkeypatch.setattr(app, "live", LIVE)
    monkeypatch.setattr(app.sys, "platform", "win32" if role == "main" else "linux")
    monkeypatch.setattr(app, "verify_link", Mock())
    if role == "main":
        ps = processes(listener(), rpc_connection(), argv=p.server)
        props = dict(valid_props(), model_alias=p.alias, model_path=model, model_ftype="Q8_0")
        monkeypatch.setattr(app, "get_json", Mock(side_effect=[{"status": "ok"}, props]))
    else:
        ps = processes(listener("10.77.0.2", 50052), argv=p.worker)
    monkeypatch.setitem(app.sys.modules, "psutil", ps)
    assert app.main(args) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["pid"] == 123 and info["status"] == "healthy"
