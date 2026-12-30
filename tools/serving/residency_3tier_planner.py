"""Offline Orrery expert capacity and serial decode simulation (Python 3.10+).

Only IDs and byte counts enter the model. Each stage owns a contiguous layer
range and an independent exclusive VRAM/DDR cache over immutable local NVMe.
No device discovery, model access, network traffic or runtime dependencies.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass, fields
import json
import math
import random
from typing import Iterable, Iterator

GIB = 1 << 30
LAYERS = 20
LINK = "10.77.0.0/30"
EXPERT_COUNTS = (8, 16, 32, 64, 128)
# Roadmap sizes are rounded estimates. Retain integer bytes for all capacity tests.
ROADMAP_GIB = {"BF16": 1.29, "Q8_0": 0.68, "Q6_K": 0.53, "Q5_K_M": 0.45, "Q4_K_M": 0.37}
# Routed payload only, from the adapter's gpu_admission helper at b4233d01e.
ADAPTER_BYTES = {"BF16": 11_072_962_560 // 8, "Q8_0": 5_882_511_360 // 8,
                 "Q4_K_M": 3_352_166_400 // 8}


def _integer(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class Stage:
    device: str
    start_layer: int  # zero-based, inclusive
    layers: int
    shard_bytes: int  # local slice of one routed expert
    vram_gib: int
    ram_gib: int
    vram_slots: int
    ram_slots: int
    vram_count: int
    ram_count: int
    nvme_count: int  # shards outside both caches after preload


@dataclass(frozen=True, slots=True)
class Plan:
    experts: int
    quant: str
    size_source: str
    expert_bytes: int
    main: Stage
    node1: Stage
    hot: int  # both shards in VRAM
    warm: int  # at least one in RAM, neither requires a disk read
    cold: int  # at least one shard on disk only
    library_bytes: int  # full, immutable backing store across the two PCs
    overflow_bytes: int  # subset outside the caches, counting partial experts


def _stage(device: str, start: int, layers: int, shard: int, n: int,
           vram: int, ram: int) -> Stage:
    v_slots, r_slots = vram * GIB // shard, ram * GIB // shard
    hot = min(n, v_slots)
    warm = min(n - hot, r_slots)
    return Stage(device, start, layers, shard, vram, ram, v_slots, r_slots,
                 hot, warm, n - hot - warm)


def plan_residency(experts: int, quant: str, *, main_layers: int | None = None,
                   sizing: str = "roadmap") -> Plan:
    """Choose a cut maximizing disk-free IDs, then GPU-only IDs, then VRAM balance.

    Both PCs preload low IDs first. The adapter profile uses roadmap estimates
    where the launch helper has no payload figure. Budgets are net of reserves.
    """
    _integer("experts", experts)
    if quant not in ROADMAP_GIB:
        raise ValueError(f"unknown quantization {quant!r}")
    if sizing not in ("roadmap", "adapter"):
        raise ValueError("sizing must be roadmap or adapter")
    if main_layers is not None:
        _integer("main_layers", main_layers)
        if main_layers >= LAYERS:
            raise ValueError(f"main_layers must be below {LAYERS}")
    source = "adapter" if sizing == "adapter" and quant in ADAPTER_BYTES else "roadmap"
    size = ADAPTER_BYTES[quant] if source == "adapter" else math.ceil(ROADMAP_GIB[quant] * GIB)

    def at_cut(cut: int) -> Plan:
        # Split integer bytes once. Node1 takes any indivisible remainder.
        left = size * cut // LAYERS
        a = _stage("Main RTX 5070 Ti", 0, cut, left, experts, 12, 16)
        b = _stage("Node1 RX 9060 XT", cut, LAYERS - cut, size - left, experts, 14, 38)
        hot = min(a.vram_count, b.vram_count)
        cold = max(a.nvme_count, b.nvme_count)
        overflow = a.nvme_count * left + b.nvme_count * (size - left)
        return Plan(experts, quant, source, size, a, b, hot, experts - hot - cold,
                    cold, experts * size, overflow)

    def score(plan: Plan) -> tuple[int, int, float]:
        pressure = max(s.shard_bytes / s.vram_gib for s in (plan.main, plan.node1))
        return plan.cold, -plan.hot, pressure

    if main_layers is not None:
        return at_cut(main_layers)
    return min((at_cut(cut) for cut in range(1, LAYERS)), key=score)


@dataclass(slots=True)
class Access:
    """Counts are local shard events. Promotions equal ram_hits + nvme_reads."""
    vram_hits: int = 0
    ram_hits: int = 0
    nvme_reads: int = 0
    vram_evictions: int = 0
    ram_evictions: int = 0

    def accumulate(self, other: Access) -> None:
        self.vram_hits += other.vram_hits
        self.ram_hits += other.ram_hits
        self.nvme_reads += other.nvme_reads
        self.vram_evictions += other.vram_evictions
        self.ram_evictions += other.ram_evictions


class TierCache:
    """Exclusive LRU by local expert shard. Dict order runs from LRU to MRU."""

    def __init__(self, vram_slots: int, ram_slots: int, experts: int, *,
                 cold_start: bool = False):
        _integer("vram_slots", vram_slots)
        _integer("ram_slots", ram_slots, 0)
        _integer("experts", experts)
        self.experts = experts
        self.vram_slots = vram_slots
        self.ram_slots = ram_slots
        hot = 0 if cold_start else min(vram_slots, experts)
        cached = 0 if cold_start else min(vram_slots + ram_slots, experts)
        self.vram = OrderedDict.fromkeys(reversed(range(hot)))
        self.ram = OrderedDict.fromkeys(reversed(range(hot, cached)))

    def access(self, ids: Iterable[int]) -> Access:
        """Serve one token atomically. Later IDs in a tie become more recent."""
        active = tuple(ids)
        if not active or len(active) > self.vram_slots:
            raise ValueError("active set must be nonempty and fit in local VRAM")
        if any(type(i) is not int or not 0 <= i < self.experts for i in active):
            raise ValueError("expert IDs must be in-range integers")
        if len(set(active)) != len(active):
            raise ValueError("active expert IDs must be distinct")
        counts = Access()
        # Remove all requested shards first. A miss cannot evict a later hit
        # from the same token or cause an unnecessary DDR capacity eviction.
        for i in active:
            if i in self.vram:
                del self.vram[i]
                counts.vram_hits += 1
            elif i in self.ram:
                del self.ram[i]
                counts.ram_hits += 1
            else:
                counts.nvme_reads += 1
        while len(self.vram) + len(active) > self.vram_slots:
            victim, _ = self.vram.popitem(last=False)
            counts.vram_evictions += 1
            if self.ram_slots:
                if len(self.ram) == self.ram_slots:
                    self.ram.popitem(last=False)
                    counts.ram_evictions += 1
                self.ram[victim] = None
        for i in active:
            self.vram[i] = None
        return counts


@dataclass(frozen=True, slots=True)
class Timing:
    """Illustrative effective rates, not measurements. Transfers are serialized."""
    base_ms: float = 1.0
    main_vram_gib_s: float = 500.0
    node1_vram_gib_s: float = 240.0
    pcie_gib_s: float = 24.0
    nvme_gib_s: float = 4.0
    nvme_us: float = 80.0
    link_gbps: float = 1.0  # decimal gigabits, unlike the local GiB/s rates
    link_us: float = 100.0
    activation_bytes: int = 2048 * 2

    def __post_init__(self) -> None:
        _integer("activation_bytes", self.activation_bytes)
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{field.name} must be finite and nonnegative")
            if field.name.endswith(("_gib_s", "_gbps")) and value == 0:
                raise ValueError(f"{field.name} must be positive")

    @property
    def link_ms(self) -> float:
        return self.link_us / 1000 + 8 * self.activation_bytes / (self.link_gbps * 1e6)


@dataclass(frozen=True, slots=True)
class TokenEstimate:
    main: Access
    node1: Access
    base_ms: float
    vram_ms: float
    pcie_ms: float
    nvme_ms: float
    link_ms: float

    @property
    def total_ms(self) -> float:
        return self.base_ms + self.vram_ms + self.pcie_ms + self.nvme_ms + self.link_ms


def iter_tokens(plan: Plan, trace: Iterable[Iterable[int]], *, timing: Timing = Timing(),
                cold_start: bool = False) -> Iterator[TokenEstimate]:
    """Replay one route per token on both halves, yielding the serial critical path."""
    a, b = plan.main, plan.node1
    main = TierCache(a.vram_slots, a.ram_slots, plan.experts, cold_start=cold_start)
    node = TierCache(b.vram_slots, b.ram_slots, plan.experts, cold_start=cold_start)
    left, right = a.shard_bytes / GIB, b.shard_bytes / GIB
    read_ms = 1000 * (left / timing.main_vram_gib_s + right / timing.node1_vram_gib_s)
    for route in trace:
        active = tuple(route)
        x, y = main.access(active), node.access(active)
        # All misses stage through host memory. Displaced VRAM shards are
        # copied back to DDR. Clean DDR evictions need no write to NVMe.
        pcie_gib = (left * (x.ram_hits + x.nvme_reads + x.vram_evictions)
                    + right * (y.ram_hits + y.nvme_reads + y.vram_evictions))
        disk_gib = left * x.nvme_reads + right * y.nvme_reads
        disk_ms = (1000 * disk_gib / timing.nvme_gib_s
                   + (x.nvme_reads + y.nvme_reads) * timing.nvme_us / 1000)
        yield TokenEstimate(x, y, timing.base_ms, len(active) * read_ms,
                            1000 * pcie_gib / timing.pcie_gib_s, disk_ms, timing.link_ms)


@dataclass(frozen=True, slots=True)
class Simulation:
    tokens: int
    main: Access
    node1: Access
    nvme_tokens: int
    nvme_read_bytes: int
    mean_ms: float
    p95_ms: float
    tok_s: float
    mean_components_ms: dict[str, float]


def simulate(plan: Plan, trace: Iterable[Iterable[int]], *, timing: Timing = Timing(),
             cold_start: bool = False) -> Simulation:
    """Compute single-stream throughput and nearest-rank p95 over the given trace."""
    main, node = Access(), Access()
    latencies = []
    nvme_tokens = 0
    totals = dict.fromkeys(("base", "vram", "pcie", "nvme", "link"), 0.0)
    for step in iter_tokens(plan, trace, timing=timing, cold_start=cold_start):
        main.accumulate(step.main)
        node.accumulate(step.node1)
        if step.main.nvme_reads or step.node1.nvme_reads:
            nvme_tokens += 1
        latencies.append(step.total_ms)
        for key in totals:
            totals[key] += getattr(step, key + "_ms")
    n = len(latencies)
    if not n:
        raise ValueError("trace must contain at least one token")
    read_bytes = main.nvme_reads * plan.main.shard_bytes + node.nvme_reads * plan.node1.shard_bytes
    mean = math.fsum(latencies) / n
    p95 = sorted(latencies)[math.ceil(0.95 * n) - 1]
    return Simulation(n, main, node, nvme_tokens, read_bytes, mean, p95, 1000 / mean,
                      {key: value / n for key, value in totals.items()})


def synthetic_trace(experts: int, tokens: int, *, top_k: int = 2, seed: int = 42,
                    skew: float = 1.0) -> Iterator[tuple[int, ...]]:
    """Seeded rank^-skew routing without replacement. Zero skew is uniform."""
    _integer("experts", experts)
    _integer("tokens", tokens)
    _integer("top_k", top_k)
    if top_k > experts:
        raise ValueError("top_k exceeds expert count")
    if type(skew) not in (float, int) or not math.isfinite(skew) or skew < 0:
        raise ValueError("skew must be finite and nonnegative")
    rng = random.Random(seed)
    for _ in range(tokens):
        remaining = list(range(experts))
        route = []
        for _ in range(top_k):
            # Normalize to the most likely remaining ID to avoid all-zero
            # weights at large skew. Each draw removes one ID, even at skew 0.
            best = 1 + remaining[0]
            weights = [(best / (1 + i)) ** skew for i in remaining]
            chosen = rng.choices(remaining, weights=weights)[0]
            remaining.remove(chosen)
            route.append(chosen)
        yield tuple(route)


def _print_table(rows: list[tuple[Plan, Simulation]], args: argparse.Namespace) -> None:
    print(f"Serial decode estimates | Main 12/16 + Node1 14/38 GiB VRAM/DDR5 | {LINK}")
    print(f"{args.tokens} tokens, top-{args.top_k}, skew {args.skew:g}, seed {args.seed}, "
          f"{'empty' if args.cold_start else 'preloaded'} caches | "
          "V/R/N = VRAM/DDR5/NVMe-only at capacity")
    print("Model   Quant   Source   Main+Node  Main V/R/N  Node V/R/N   IDs V/R/N  "
          "SSD GiB  Spill GiB  SSD tok%   ms/tok    p95 ms    tok/s")
    for p, s in rows:
        a, b = p.main, p.node1
        main = f"{a.vram_count}/{a.ram_count}/{a.nvme_count}"
        node = f"{b.vram_count}/{b.ram_count}/{b.nvme_count}"
        ids = f"{p.hot}/{p.warm}/{p.cold}"
        print(f"{p.experts:>3}x1B  {p.quant:<7} {p.size_source:<7}  {a.layers:>3}+{b.layers:<3}  "
              f"{main:>10}  {node:>10}  {ids:>10}  {p.library_bytes/GIB:7.2f}  "
              f"{p.overflow_bytes/GIB:9.2f}  {100*s.nvme_tokens/s.tokens:8.2f}  "
              f"{s.mean_ms:7.3f}  {s.p95_ms:8.3f}  {s.tok_s:7.2f}")
    print("IDs use the slower shard. SSD GiB includes all backing shards. "
          "SSD tok% counts tokens reading either SSD. Use --json for assumptions and events.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--experts", type=int, choices=EXPERT_COUNTS, help="filter by expert count")
    parser.add_argument("--quant", type=str.upper, choices=tuple(ROADMAP_GIB), help="filter by format")
    parser.add_argument("--sizing", choices=("roadmap", "adapter"), default="roadmap",
                        help="adapter overrides BF16, Q8_0 and Q4_K_M routed sizes only")
    parser.add_argument("--main-layers", type=int, help="fix Main's layer count (1-19), otherwise optimize")
    parser.add_argument("--tokens", type=int, default=2048, help="tokens per scenario")
    parser.add_argument("--top-k", type=int, default=2, help="distinct routed experts per token")
    parser.add_argument("--skew", type=float, default=1.0, help="rank power exponent, 0 for uniform")
    parser.add_argument("--seed", type=int, default=42, help="repeatable routing seed")
    parser.add_argument("--cold-start", action="store_true", help="start both caches empty")
    parser.add_argument("--json", action="store_true", help="emit structured results to stdout")
    rates = parser.add_argument_group("Illustrative timing inputs")
    descriptions = {
        "base_ms": "fixed per-token overhead including shared compute (ms)",
        "main_vram_gib_s": "Main effective routed weight bandwidth (GiB/s)",
        "node1_vram_gib_s": "Node1 effective routed weight bandwidth (GiB/s)",
        "pcie_gib_s": "effective DDR5 to/from VRAM rate on each PC (GiB/s)",
        "nvme_gib_s": "local NVMe read rate on each PC (GiB/s)",
        "nvme_us": "fixed overhead per shard read from disk (microseconds)",
        "link_gbps": "activation link payload rate (decimal Gbit/s)",
        "link_us": "fixed link overhead per token (microseconds)",
        "activation_bytes": "bytes crossing the layer boundary per token",
    }
    for field in fields(Timing):
        rates.add_argument("--" + field.name.replace("_", "-"), type=type(field.default),
                           default=field.default, help=descriptions[field.name])
    args = parser.parse_args(argv)
    rows = []
    try:
        timing = Timing(**{f.name: getattr(args, f.name) for f in fields(Timing)})
        for count in (EXPERT_COUNTS if args.experts is None else (args.experts,)):
            plans = [plan_residency(count, quant, main_layers=args.main_layers, sizing=args.sizing)
                     for quant in (ROADMAP_GIB if args.quant is None else (args.quant,))]
            if any(args.top_k > min(p.main.vram_slots, p.node1.vram_slots) for p in plans):
                raise ValueError("top-k must fit both VRAM caches for every selected scenario")
            trace = list(synthetic_trace(count, args.tokens, top_k=args.top_k,
                                         skew=args.skew, seed=args.seed))
            for plan in plans:
                result = simulate(plan, trace, timing=timing, cold_start=args.cold_start)
                rows.append((plan, result))
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        assumptions = {
            "model": "serial single-stream estimate, one shared route across both stages",
            "subnet": LINK, "activations_per_token": 1, "layers": LAYERS,
            "vram_gib": 26, "ram_gib": 54, "sizing": args.sizing,
            "main_layers": args.main_layers if args.main_layers is not None else "auto",
            "tokens": args.tokens, "top_k": args.top_k, "skew": args.skew,
            "seed": args.seed, "cold_start": args.cold_start, "timing": asdict(timing),
        }
        print(json.dumps({"assumptions": assumptions,
                          "results": [{"plan": asdict(p), "simulation": asdict(s)} for p, s in rows]},
                         indent=2, allow_nan=False))
    else:
        _print_table(rows, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
