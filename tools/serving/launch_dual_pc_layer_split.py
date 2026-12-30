"""Plan or supervise an Orrery-MoE layer split on the dedicated 10.77.0.0/30 link.

Default: offline JSON plan, no I/O beyond stdout. Live actions are host-local.
Use --launch node1 first, then --launch main. Each remains in the foreground.
Use --check on the corresponding host to inspect a running service.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field


MAIN, NODE, LOOPBACK = "10.77.0.1", "10.77.0.2", "127.0.0.1"
LAYERS = 20
MIB = 1 << 20
GIB = 1 << 30
DEFAULT_QUANT = {16: "Q8_0", 32: "Q8_0", 64: "Q4_K_M"}
# Wave 31 lane 04, sizing="adapter". Q5/Q6 only have roadmap estimates.
EXPERT_BYTES = {
    "BF16": 1_384_120_320, "Q8_0": 735_313_920, "Q6_K": math.ceil(.53 * GIB),
    "Q5_K_M": math.ceil(.45 * GIB), "Q4_K_M": 419_020_800,
}
FTYPE = {"Q4_K_M": "Q4_K - Medium", "Q5_K_M": "Q5_K - Medium"}
DEVICE_ROW = re.compile(r"^\s*(\w+): (.*?) \((\d{1,10}) MiB, (\d{1,10}) MiB free\)\s*$")
MAX_BODY = 1 << 20


class Refused(RuntimeError):
    """Configuration or runtime invariant violated. Never fall back to another device."""


class Pending(RuntimeError):
    """Transient readiness failure."""


@dataclass(frozen=True)
class Plan:
    experts: int
    quant: str
    alias: str
    model: str
    context: int
    rpc_port: int
    port: int
    node_device: str
    main_layers: int
    node_layers: int
    main_bytes: int
    node_bytes: int
    worker: tuple[str, ...]
    discovery: tuple[str, ...]
    server: tuple[str, ...]

    @property
    def endpoint(self) -> str:
        return f"{NODE}:{self.rpc_port}"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="print the offline plan (default)")
    action.add_argument("--launch", choices=("main", "node1"), help="start and supervise here")
    action.add_argument("--check", choices=("main", "node1"), help="inspect here without launching")
    parser.add_argument("--experts", type=int, choices=tuple(DEFAULT_QUANT), default=32)
    parser.add_argument("--quant", type=str.upper, choices=tuple(EXPERT_BYTES),
                        help="default Q8_0 for 16/32, Q4_K_M for 64")
    parser.add_argument("--model", help="local GGUF path (absolute on Main for live actions)")
    parser.add_argument("--server-bin", default="llama-server.exe",
                        help="absolute Windows path for Main launch")
    parser.add_argument("--rpc-bin", default="ggml-rpc-server",
                        help="absolute Linux path for Node1 launch")
    parser.add_argument("--node-device", default="Vulkan0", help="one Vulkan device, verified at startup")
    parser.add_argument("--rpc-port", type=int, default=50052)
    parser.add_argument("--port", type=int, default=8080, help="loopback HTTP port")
    parser.add_argument("--ctx-size", type=int, default=8192, help="multiple of 256, at most 32768")
    parser.add_argument("--timeout", type=int, default=300, help="startup deadline in seconds (1..3600)")
    return parser.parse_args(argv)


def _is_unc_path(raw: str) -> bool:
    return (
        raw.replace("/", "\\").startswith("\\\\")
        or raw.lstrip().replace("/", "\\").startswith("\\\\")
        or PureWindowsPath(raw).drive.startswith("\\\\")
    )


def build_plan(args) -> Plan:
    n = args.experts
    quant = args.quant or DEFAULT_QUANT[n]
    alias = f"Orrery-MoE-{n}x1B"
    model = args.model if args.model is not None else f"{alias}-{quant}.gguf"
    for path in (model, args.server_bin, args.rpc_bin):
        if (not path.strip() or path.startswith("-") or _is_unc_path(path) or "://" in path
                or any(ord(c) < 32 for c in path)):
            raise Refused("expected a local model or binary path")
    if not model.lower().endswith(".gguf"):
        raise Refused("expected a local .gguf path")
    if not re.fullmatch(r"Vulkan[0-9]{1,2}", args.node_device):
        raise Refused("select exactly one Vulkan device on Node1")
    if not all(1024 <= p <= 65535 for p in (args.port, args.rpc_port)):
        raise Refused("ports must be in 1024..65535")
    if not 256 <= args.ctx_size <= 32768 or args.ctx_size % 256:
        raise Refused("context must be a multiple of 256 in 256..32768")
    if not 1 <= args.timeout <= 3600:
        raise Refused("startup timeout must be in 1..3600 seconds")

    # Among fully resident cuts, Wave 31's tie-break minimizes the higher
    # utilization. No DDR/NVMe simulation is a valid full-offload admission.
    size = EXPERT_BYTES[quant]
    cuts = []
    for cut in range(1, LAYERS):
        left = size * cut // LAYERS
        right = size - left
        if left * n <= 12 * GIB and right * n <= 14 * GIB:
            cuts.append((max(left * 14, right * 12), cut, left * n, right * n))
    if not cuts:
        raise Refused(f"{alias} {quant} exceeds the 12/14 GiB expert budgets; "
                      "no automatic CPU or disk spill. Try Q4_K_M.")
    _, cut, main_bytes, node_bytes = min(cuts)
    # llama-model.cpp counts the output layer in the denominator too.
    # With upper_bound, 9,12 maps indices 0..8 to CUDA0 and 9..20 to RPC0.
    split = f"{cut},{LAYERS + 1 - cut}"
    worker = (args.rpc_bin, "--host", NODE, "--port", str(args.rpc_port),
              "--device", args.node_device)
    base = (args.server_bin, "--offline", "--rpc", f"{NODE}:{args.rpc_port}")
    server = base + (
        "--device", "CUDA0,RPC0", "-sm", "layer", "-ts", split, "-ngl", "all",
        "--fit", "off", "--load-mode", "none", "--lazy-mode", "off",
        "--host", LOOPBACK, "--port", str(args.port), "--no-webui",
        "--parallel", "1", "--ctx-size", str(args.ctx_size),
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "--log-colors", "off", "-lv", "5", "--alias", alias, "-m", model,
    )
    return Plan(n, quant, alias, model, args.ctx_size, args.rpc_port, args.port,
                args.node_device, cut, LAYERS - cut, main_bytes, node_bytes,
                worker, base + ("--list-devices",), server)


def dry_run(plan: Plan) -> dict:
    return {
        "status": "dry-run", "verified": False, **asdict(plan),
        "expert_budget_gib": {"main": 12, "node1": 14},
        "minimum_free_mib": {"main": math.ceil(plan.main_bytes / MIB) + 1024,
                             "node1": math.ceil(plan.node_bytes / MIB) + 1024},
        "blocks_inclusive": {"CUDA0": [0, plan.main_layers - 1],
                             "RPC0": [plan.main_layers, LAYERS - 1]},
        "output_device": "RPC0",
        "sizing": "roadmap" if plan.quant in ("Q6_K", "Q5_K_M") else "adapter",
        "rpc": plan.endpoint, "health": f"http://{LOOPBACK}:{plan.port}/health",
        "order": ["node1 worker", "main discovery", "main server"],
        "warning": "Experimental unauthenticated RPC. Isolate the wired /30 and allow only "
                   "10.77.0.1 through Node1's firewall. Use supervised launches, not bare argv.",
    }


def check_device(match, label: str, identity: str, required: int) -> None:
    name, description, total, free = match.groups()
    if not re.search(identity, description, re.IGNORECASE):
        raise Refused(f"{label} {name} does not match the expected device")
    # Require one extra GiB for non-expert weights, KV, and runtime allocations.
    if int(free) > int(total) or int(free) * MIB < required + GIB:
        raise Refused(f"{label} reports too little or inconsistent free memory ({free}/{total} MiB)")


def verify_discovery(plan: Plan, output: str) -> None:
    rows = [m for line in output.splitlines() if (m := DEVICE_ROW.fullmatch(line))]
    local = [m for m in rows if m[1] == "CUDA0"]
    remote = [m for m in rows if m[1].startswith("RPC")]
    if len(local) != 1 or len(remote) != 1 or remote[0][1] != "RPC0":
        raise Refused("discovery requires CUDA0 and exactly one RPC device (RPC0)")
    check_device(local[0], "Main", r"\bRTX\s+5070\s+Ti\b", plan.main_bytes)
    check_device(remote[0], "Node1", "^" + re.escape(plan.endpoint) + "$", plan.node_bytes)


@dataclass
class Startup:
    """Retain only structured startup evidence, never prompts or raw server logs."""
    plan: Plan
    role: str
    seen: set[str] = field(default_factory=set)
    failure: str = ""
    ready: threading.Event = field(default_factory=threading.Event)

    def observe(self, line: str) -> None:
        if self.ready.is_set():
            return  # User requests logged after loading are not startup evidence.
        p = self.plan
        if self.role == "node1":
            if endpoint := re.fullmatch(r"\s*endpoint\s*:\s*(\S+)\s*", line):
                if endpoint[1] != p.endpoint:
                    raise Refused("worker reported an unexpected bind address")
                self.seen.add("endpoint")
            if match := DEVICE_ROW.fullmatch(line):
                if match[1] != p.node_device:
                    raise Refused("unexpected GPU exposed on Node1")
                check_device(match, "Node1", r"\bRX\s+9060\s+XT\b", p.node_bytes)
                self.seen.add("gpu")
            if self.seen == {"endpoint", "gpu"}:
                self.ready.set()
            return

        if "retrying without pipeline parallelism" in line:
            raise Refused("runtime fell back to non-pipelined execution")
        if "pipeline parallelism enabled" in line:
            self.seen.add("pipeline")
        if match := re.search(r"\bfile type\s*=\s*(.*?)\s*$", line):
            if match[1] != FTYPE.get(p.quant, p.quant):
                raise Refused("model file type differs from the requested quantization")
        if match := re.search(r"\b(n_layer_all|n_expert|n_expert_used)\s*=\s*(\d+)\s*$", line):
            expected = {"n_layer_all": LAYERS, "n_expert": p.experts, "n_expert_used": 2}
            if int(match[2]) != expected[match[1]]:
                raise Refused(f"model metadata mismatch for {match[1]}")
            self.seen.add(match[1])
        if match := re.search(r"load_tensors: layer\s+(\d+) assigned to device ([^,\s]+)", line):
            i = int(match[1])
            if i > LAYERS or match[2] != ("CUDA0" if i < p.main_layers else "RPC0"):
                raise Refused(f"incorrect device assignment for layer {i}")
            self.seen.add(str(i))
        # Wait past graph reservation. The scheduler can report "enabled"
        # and subsequently retry without pipelining on allocation failure.
        if line.rstrip().endswith(": model loaded"):
            required = {"n_layer_all", "n_expert", "n_expert_used", "pipeline"}
            required.update(str(i) for i in range(LAYERS + 1))
            if missing := required - self.seen:
                raise Refused("missing pipeline startup evidence: " + ", ".join(sorted(missing)))
            self.ready.set()

    def drain(self, pipe) -> None:
        try:
            while line := pipe.readline(16384):
                if not self.failure:
                    self.observe(line)
        except (OSError, ValueError, Refused) as exc:
            self.failure = str(exc)


def verify_link(role: str, port: int, ps) -> None:
    source, peer = (NODE, MAIN) if role == "node1" else (MAIN, NODE)
    # UDP connect selects a route without sending a datagram.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect((peer, port))
        if route.getsockname()[0] != source:
            raise Refused(f"wrong source route to {peer}, expected {source}")
    interfaces = [(name, addr.netmask) for name, addrs in ps.net_if_addrs().items()
                  for addr in addrs if addr.family == socket.AF_INET and addr.address == source]
    if len(interfaces) != 1 or interfaces[0][1] != "255.255.255.252":
        raise Refused(f"{source} must belong to exactly one dedicated /30 interface")
    name = interfaces[0][0]
    stats = ps.net_if_stats().get(name)
    if not stats or not stats.isup or re.search(r"^wl|wi-?fi|wireless", name, re.I):
        raise Refused("dedicated interface is down or wireless")
    if role == "node1":
        nic = Path("/sys/class/net") / name
        if (not (nic / "device").is_dir() or (nic / "wireless").exists()
                or (nic / "phy80211").exists() or (nic / "type").read_text().strip() != "1"):
            raise Refused("Node1 requires a physical wired Ethernet interface")


def verify_sockets(plan: Plan, role: str, ps, pid: int | None = None, *, vacant=False) -> int:
    """Check socket ownership without competing for the worker's single client."""
    worker = role == "node1"
    host, port = (NODE, plan.rpc_port) if worker else (LOOPBACK, plan.port)
    rows = ps.net_connections(kind="tcp")
    listeners = [r for r in rows if r.status == "LISTEN" and r.laddr.port == port]
    if vacant:
        if listeners:
            raise Refused(f"port {port} already in use")
        if not worker and any(r.status == "ESTABLISHED" and r.raddr == (NODE, plan.rpc_port)
                              for r in rows):
            raise Refused("Main already has a client connected to the worker")
        return 0
    if not listeners:
        raise Pending(f"no listener on {host}:{port}")
    owner = listeners[0].pid
    if (len(listeners) != 1 or listeners[0].laddr.ip != host or not owner
            or (pid is not None and owner != pid)
            or any(r.status == "LISTEN" and r.pid == owner and r.laddr.port != port for r in rows)):
        raise Refused(f"unsafe binding or unexpected owner on port {port}")
    if pid is None:
        expected = plan.worker if worker else plan.server
        if ps.Process(owner).cmdline()[1:] != list(expected[1:]):
            raise Refused("running process arguments do not match this plan")
    connections = [r for r in rows if r.status == "ESTABLISHED" and r.pid == owner]
    if worker:
        if any(r.laddr.port == port and r.raddr.ip != MAIN for r in connections):
            raise Refused("unexpected RPC client")
    elif not any(r.laddr.ip == MAIN and r.raddr == (NODE, plan.rpc_port) for r in connections):
        raise Pending("server has no established Main-to-Node1 RPC connection")
    return owner


def _interrupt_read(sock) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass  # The response may already have closed the socket.


def get_json(port: int, path: str, deadline: float = math.inf) -> dict:
    # Direct HTTPConnection never follows redirects or honors proxy variables.
    now = time.monotonic()
    end = min(deadline, now + 3)
    if end <= now:
        raise Pending(f"{path} timed out")
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=end - now)
    timer = None
    try:
        conn.connect()
        # A socket inactivity timeout alone allows a slow trickle forever.
        # Keep a reference even when HTTPConnection hands off to HTTPResponse.
        timer = threading.Timer(max(0, end - time.monotonic()), _interrupt_read, (conn.sock,))
        timer.daemon = True
        timer.start()
        conn.request("GET", path, headers={"Connection": "close"})
        with conn.getresponse() as response:
            if response.status == 503:
                raise Pending(f"{path} HTTP 503")
            if response.status != 200:
                raise Refused(f"{path} HTTP {response.status}")
            data = response.read(MAX_BODY + 1)
            if time.monotonic() >= end:
                raise Pending(f"{path} timed out")
            if len(data) > MAX_BODY or response.length not in (None, 0):
                raise Refused(f"{path} oversized or incomplete response")
        result = json.loads(data)
        if not isinstance(result, dict):
            raise Refused(f"{path} must return a JSON object")
        return result
    except (ValueError, RecursionError) as exc:
        raise Refused(f"invalid JSON from {path}") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise Pending(f"{path} unavailable ({type(exc).__name__})") from exc
    finally:
        if timer is not None:
            timer.cancel()
        conn.close()


def verify_http(plan: Plan, deadline: float = math.inf) -> None:
    if get_json(plan.port, "/health", deadline).get("status") != "ok":
        raise Pending("server is not ready")
    props = get_json(plan.port, "/props", deadline)
    expected = {"model_alias": plan.alias, "model_path": plan.model,
                "model_ftype": FTYPE.get(plan.quant, plan.quant), "total_slots": 1}
    for key, value in expected.items():
        if props.get(key) != value:
            raise Refused(f"/props mismatch for {key}")
    if props.get("is_sleeping") is not False:
        raise Refused("server is sleeping or did not report sleep state")
    settings = props.get("default_generation_settings")
    if not isinstance(settings, dict) or settings.get("n_ctx") != plan.context:
        raise Refused("/props context mismatch")


def verify_health(plan: Plan, role: str, ps, pid=None, deadline=math.inf) -> int:
    verify_link(role, plan.rpc_port, ps)
    owner = verify_sockets(plan, role, ps, pid)
    if role == "main":
        verify_http(plan, deadline)
    return owner


def child_environment(role: str) -> dict:
    # llama.cpp processes config and environment before CLI flags, including
    # registering extra RPC devices. Refuse ambient overrides before discovery.
    if role == "main":
        if any(k.upper().startswith(("LLAMA_ARG_", "LLAMA_API_KEY")) for k in os.environ):
            raise Refused("use an isolated environment without LLAMA_ARG_* or LLAMA_API_KEY*")
        for key in ("PROGRAMDATA", "APPDATA"):
            if root := os.getenv(key):
                if any((Path(root) / name / "config.ini").exists() for name in ("llama", "llama.cpp")):
                    raise Refused(f"ambient llama config under {key} must be isolated")
    return {**os.environ, "GGML_RPC_NO_RDMA": "1"}


def stop_child(proc) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def report(**fields):
    print(json.dumps(fields, ensure_ascii=True), flush=True)


def monitor(plan, role, ps, proc, evidence, deadline):
    serving = False
    failures = 0
    last = "missing startup evidence"
    while True:
        if proc.poll() is not None:
            raise Refused(f"{role} child exited with code {proc.returncode}")
        if evidence.failure:
            raise Refused(evidence.failure)
        if not serving and time.monotonic() >= deadline:
            raise Refused(f"{role} startup timed out: {last} ({len(evidence.seen)} signals)")
        try:
            if not evidence.ready.is_set():
                raise Pending("waiting for verified devices or pipeline/layer assignments")
            verify_health(plan, role, ps, proc.pid, math.inf if serving else deadline)
            if not serving:
                if time.monotonic() >= deadline:
                    raise Refused(f"{role} startup timed out")
                if evidence.failure or proc.poll() is not None:
                    raise Refused(evidence.failure or "process exited during readiness check")
                report(status="ready", role=role, pid=proc.pid, rpc=plan.endpoint,
                       verified="device and listener" if role == "node1" else "pipeline, layers, RPC and HTTP")
                serving = True
            failures = 0
        except Pending as exc:
            last = str(exc)
            failures += 1
            if serving and failures >= 3:
                raise Refused(f"lost {role} health: {last}") from exc
        time.sleep(5 if serving else min(.5, max(0, deadline - time.monotonic())))


def launch(plan: Plan, role: str, ps, timeout: int) -> None:
    cmd = plan.worker if role == "node1" else plan.server
    binary = Path(cmd[0])
    if not binary.is_absolute() or not binary.is_file() or not os.access(binary, os.X_OK):
        raise Refused("supply an absolute path to the trusted executable for this host")
    if role == "main":
        if binary.suffix.lower() != ".exe":
            raise Refused("Main requires a local .exe")
        if not Path(plan.model).is_file():
            raise Refused("model path does not name a file")
    env = child_environment(role)
    deadline = time.monotonic() + timeout
    verify_link(role, plan.rpc_port, ps)
    verify_sockets(plan, role, ps, vacant=True)
    flags = 0
    if sys.platform == "win32":
        import ctypes
        # Suppress critical-error and Windows Error Reporting popups in children.
        kernel = ctypes.windll.kernel32
        kernel.SetErrorMode(kernel.GetErrorMode() | 0x0001 | 0x0002 | 0x8000)
        flags = subprocess.CREATE_NO_WINDOW
    options = dict(shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                   env=env, creationflags=flags)
    if role == "main":
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise Refused("preflight exceeded startup deadline")
        devices = subprocess.run(plan.discovery, timeout=min(30, remaining), **options)
        if devices.returncode:
            raise Refused(f"RPC discovery failed with code {devices.returncode}")
        verify_discovery(plan, devices.stdout)
        verify_link(role, plan.rpc_port, ps)
    if time.monotonic() >= deadline:
        raise Refused("preflight exceeded startup deadline")
    evidence = Startup(plan, role)
    proc = subprocess.Popen(cmd, **options)
    try:
        reader = threading.Thread(target=evidence.drain, args=(proc.stdout,), daemon=True)
        reader.start()
        report(status="starting", role=role, pid=proc.pid, rpc=plan.endpoint,
               model=plan.alias, quant=plan.quant, timeout_s=timeout)
        monitor(plan, role, ps, proc, evidence, deadline)
    finally:
        stop_child(proc)
        proc.stdout.close()


def live(plan: Plan, args) -> None:
    role = args.launch or args.check
    if args.launch and os.getenv("CUDA_VISIBLE_DEVICES", "auto").strip() in ("", "-1"):
        raise Refused("GPU launch disabled by CUDA_VISIBLE_DEVICES")
    if sys.platform != ("win32" if role == "main" else "linux"):
        raise Refused("Main runs on Windows and Node1 runs on Linux")
    if role == "main" and not Path(plan.model).is_absolute():
        raise Refused("specify an absolute local --model for Main")
    try:
        import psutil
    except ImportError as exc:
        raise Refused("live actions require psutil on this host") from exc
    try:
        if args.check:
            pid = verify_health(plan, role, psutil)
            report(status="healthy", role=role, pid=pid, rpc=plan.endpoint,
                   verified="passive process, network and binding checks" +
                            (", HTTP and model identity" if role == "main" else ""))
        else:
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            launch(plan, role, psutil, args.timeout)
    except psutil.Error as exc:
        raise Refused(f"cannot verify process/network state: {type(exc).__name__}") from exc


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        plan = build_plan(args)
        if args.launch or args.check:
            live(plan, args)
        else:
            report(**dry_run(plan))
        return 0
    except KeyboardInterrupt:
        report(status="stopped")
        return 130
    except (Refused, Pending, OSError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "error", "reason": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
