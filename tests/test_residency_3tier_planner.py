"""CPU-only checks against roadmap sizes and explicit cache transitions."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.serving import residency_3tier_planner as planner


GIB = 1 << 30
SIZES = {"BF16": 1.29, "Q8_0": 0.68, "Q6_K": 0.53,
         "Q5_K_M": 0.45, "Q4_K_M": 0.37}
SCENARIOS = [(n, q) for n in (8, 16, 32, 64, 128) for q in SIZES]


@pytest.mark.parametrize("experts,quant", SCENARIOS)
def test_all_25_plans_respect_each_machine_and_conserve_shards(experts, quant):
    plan = planner.plan_residency(experts, quant)
    assert plan.experts == experts
    assert plan.quant == quant
    assert plan.expert_bytes == math.ceil(SIZES[quant] * GIB)
    assert plan.main.layers + plan.node1.layers == 20
    assert plan.main.shard_bytes + plan.node1.shard_bytes == plan.expert_bytes
    for stage, vram, ram in ((plan.main, 12, 16), (plan.node1, 14, 38)):
        assert 1 <= stage.layers <= 19
        assert stage.vram_slots == vram * GIB // stage.shard_bytes
        assert stage.ram_slots == ram * GIB // stage.shard_bytes
        assert stage.vram_count <= stage.vram_slots
        assert stage.ram_count <= stage.ram_slots
        assert stage.vram_count + stage.ram_count + stage.nvme_count == experts
        assert min(stage.vram_count, stage.ram_count, stage.nvme_count) >= 0
    assert plan.hot == min(plan.main.vram_count, plan.node1.vram_count)
    in_memory = min(experts - plan.main.nvme_count,
                    experts - plan.node1.nvme_count)
    assert plan.warm == in_memory - plan.hot
    assert plan.cold == experts - in_memory


@pytest.mark.parametrize("experts,quant", SCENARIOS)
def test_auto_split_maximizes_memory_then_vram_residency(experts, quant):
    chosen = planner.plan_residency(experts, quant)
    candidates = [planner.plan_residency(experts, quant, main_layers=k)
                  for k in range(1, 20)]
    def score(p):
        return p.hot + p.warm, p.hot

    assert score(chosen) == max(map(score, candidates))


@pytest.mark.parametrize("quant,payload", [
    ("BF16", 11_072_962_560 // 8),
    ("Q8_0", 5_882_511_360 // 8),
    ("Q4_K_M", 3_352_166_400 // 8),
])
def test_adapter_sizing_uses_cited_routed_payload(quant, payload):
    assert planner.plan_residency(8, quant, sizing="adapter").expert_bytes == payload


@pytest.mark.parametrize("kwargs", [
    {"experts": 0}, {"experts": -1}, {"experts": 1.5},
    {"quant": "Q3_UNKNOWN"}, {"main_layers": 0}, {"main_layers": 20},
    {"main_layers": 4.5}, {"sizing": "unknown"},
])
def test_plan_rejects_invalid_inputs(kwargs):
    arguments = {"experts": 8, "quant": "Q8_0", **kwargs}
    with pytest.raises(ValueError):
        planner.plan_residency(**arguments)


def test_lru_ram_promotion_has_exclusive_ownership_and_no_disk_read():
    cache = planner.TierCache(2, 2, 6)
    event = cache.access((1, 2))
    assert (event.vram_hits, event.ram_hits, event.nvme_reads) == (1, 1, 0)
    assert (event.vram_evictions, event.ram_evictions) == (1, 0)
    assert list(cache.vram) == [1, 2]
    assert set(cache.ram) == {0, 3}
    assert not set(cache.vram).intersection(cache.ram)


def test_all_active_experts_are_pinned_before_first_promotion():
    cache = planner.TierCache(2, 2, 6)
    # Expert 1 starts as the VRAM eviction candidate. A naive loop loses its hit.
    event = cache.access((2, 1))
    assert event.vram_hits == 1
    assert event.ram_hits == 1
    assert event.vram_evictions == 1
    assert list(cache.vram) == [2, 1]
    assert list(cache.ram) == [3, 0]


def test_cold_lru_promotions_eventually_evict_ram_and_allow_reload():
    cache = planner.TierCache(2, 2, 6, cold_start=True)
    events = [cache.access(pair) for pair in ((0, 1), (2, 3), (4, 5), (0, 1))]
    assert all(event.nvme_reads == 2 for event in events)
    assert sum(event.vram_evictions for event in events) == 6
    assert sum(event.ram_evictions for event in events) == 4
    assert set(cache.vram) == {0, 1}
    assert len(cache.ram) <= 2
    assert not set(cache.vram).intersection(cache.ram)


@pytest.mark.parametrize("token", [(), (0, 0), (-1,), (6,), (1.5,), (True,), (1, 2, 3)])
def test_cache_rejects_invalid_token_without_mutating_residency(token):
    cache = planner.TierCache(2, 2, 6)
    before = (list(cache.vram), list(cache.ram))
    with pytest.raises(ValueError):
        cache.access(token)
    assert (list(cache.vram), list(cache.ram)) == before


def test_all_hot_latency_matches_explicit_unit_conversion():
    plan = planner.plan_residency(8, "Q8_0", main_layers=10)
    result = planner.simulate(plan, [(0, 1)])
    expected_ms = (1 + 2 * plan.main.shard_bytes / GIB / 500 * 1000
                   + 2 * plan.node1.shard_bytes / GIB / 240 * 1000
                   + 0.1 + 4096 * 8 / 1e9 * 1000)
    assert result.tokens == 1
    assert result.mean_ms == pytest.approx(expected_ms)
    assert result.p95_ms == pytest.approx(expected_ms)
    assert result.tok_s == pytest.approx(1000 / expected_ms)
    assert result.nvme_tokens == 0
    assert result.main.vram_hits == result.node1.vram_hits == 2


def test_cold_start_charges_each_disk_read_and_host_to_device_transfer():
    plan = planner.plan_residency(8, "Q8_0", main_layers=10)
    hot = planner.simulate(plan, [(0, 1)])
    cold = planner.simulate(plan, [(0, 1)], cold_start=True)
    extra_ms = (2 * plan.expert_bytes / GIB / 24 * 1000
                + 2 * plan.expert_bytes / GIB / 4 * 1000 + 4 * 0.08)
    assert cold.mean_ms == pytest.approx(hot.mean_ms + extra_ms)
    assert cold.nvme_tokens == 1
    assert cold.main.nvme_reads == cold.node1.nvme_reads == 2
    assert cold.main.vram_evictions == cold.node1.vram_evictions == 0


def test_repeat_trace_is_reproducible_and_hits_after_cold_load():
    plan = planner.plan_residency(8, "Q4_K_M")
    trace = [(0, 1)] * 5
    first = planner.simulate(plan, trace, cold_start=True)
    assert asdict(first) == asdict(planner.simulate(plan, trace, cold_start=True))
    assert first.tokens == 5
    assert first.nvme_tokens == 1
    assert first.main.vram_hits == first.node1.vram_hits == 8
    assert first.main.nvme_reads == first.node1.nvme_reads == 2


def test_cli_json_selects_scenario_and_retains_assumptions(capsys):
    planner.main(["--json", "--tokens", "4", "--experts", "32",
                  "--quant", "Q8_0", "--main-layers", "10", "--seed", "1",
                  "--skew", "0", "--top-k", "2", "--cold-start",
                  "--sizing", "adapter"])
    output = json.loads(capsys.readouterr().out)
    assert output["assumptions"]
    assert len(output["results"]) == 1
    assert output["results"][0]["plan"]["experts"] == 32
    assert output["results"][0]["simulation"]["tokens"] == 4


def test_asymmetric_split_avoids_spill_despite_same_combined_memory():
    equal = planner.plan_residency(128, "Q6_K", main_layers=10)
    auto = planner.plan_residency(128, "Q6_K")
    assert equal.cold == equal.main.nvme_count == 23
    assert equal.node1.nvme_count == 0
    assert equal.overflow_bytes == 23 * equal.main.shard_bytes
    assert auto.main.layers == 8 and auto.node1.start_layer == 8
    assert (auto.hot, auto.warm, auto.cold) == (44, 84, 0)
    assert auto.overflow_bytes == 0
    assert auto.library_bytes == equal.library_bytes == 128 * auto.expert_bytes


def test_adapter_can_change_fit_and_marks_roadmap_fallback():
    assert planner.plan_residency(64, "Q4_K_M", main_layers=10).hot == 64
    assert planner.plan_residency(64, "Q4_K_M", main_layers=10, sizing="adapter").hot == 61
    assert planner.plan_residency(64, "Q4_K_M", sizing="adapter").hot == 64
    for quant in ("Q6_K", "Q5_K_M"):
        assert planner.plan_residency(64, quant, sizing="adapter").size_source == "roadmap"


def test_one_local_ssd_miss_both_demotions_and_one_link_transfer():
    plan = planner.plan_residency(128, "Q8_0", main_layers=10)
    timing = planner.Timing(link_gbps=2.5, link_us=30, activation_bytes=8192)
    result = planner.simulate(plan, [(0, 127)], timing=timing)
    assert result.main == planner.Access(1, 0, 1, 1, 1)
    assert result.node1 == planner.Access(1, 1, 0, 1, 0)
    assert result.nvme_read_bytes == plan.main.shard_bytes
    ms = result.mean_components_ms
    assert ms["nvme"] == pytest.approx(plan.main.shard_bytes / GIB / 4 * 1000 + 0.08)
    assert ms["pcie"] == pytest.approx(2 * plan.expert_bytes / GIB / 24 * 1000)
    assert ms["link"] == pytest.approx(0.03 + 8192 * 8 / 2.5e6)
    assert sum(ms.values()) == pytest.approx(result.mean_ms)


def test_per_token_and_aggregate_timing_match_with_one_outlier():
    plan = planner.plan_residency(8, "BF16")
    trace = [(0, 1)] * 20
    steps = list(planner.iter_tokens(plan, trace, cold_start=True))
    result = planner.simulate(plan, iter(trace), cold_start=True)
    assert steps[0].total_ms > steps[1].total_ms
    assert result.p95_ms == steps[1].total_ms
    assert result.tok_s == pytest.approx(20_000 / sum(s.total_ms for s in steps))
    with pytest.raises(ValueError):
        planner.simulate(plan, [])


@pytest.mark.parametrize("invalid", [
    {"pcie_gib_s": 0}, {"link_gbps": -1}, {"nvme_gib_s": math.nan},
    {"base_ms": math.inf}, {"activation_bytes": 0}, {"nvme_us": -0.1},
])
def test_invalid_timing_is_rejected(invalid):
    with pytest.raises(ValueError):
        planner.Timing(**invalid)


def test_seeded_synthetic_routes_are_distinct_and_repeatable():
    trace = list(planner.synthetic_trace(8, 100, seed=9, skew=0))
    assert trace == list(planner.synthetic_trace(8, 100, seed=9, skew=0))
    assert trace != list(planner.synthetic_trace(8, 100, seed=10, skew=0))
    assert all(len(set(route)) == len(route) == 2 for route in trace)
    assert list(planner.synthetic_trace(8, 1, top_k=8, skew=1e6)) == [tuple(range(8))]


def test_cli_full_matrix_with_event_conservation(capsys):
    assert planner.main(["--json", "--tokens", "99"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert len(doc["results"]) == 25
    assert {(r["plan"]["experts"], r["plan"]["quant"]) for r in doc["results"]} == set(SCENARIOS)
    for row in doc["results"]:
        sim = row["simulation"]
        for host in ("main", "node1"):
            counts = sim[host]
            misses = counts["ram_hits"] + counts["nvme_reads"]
            assert counts["vram_hits"] + misses == 198
            assert counts["vram_evictions"] == misses
            assert counts["ram_evictions"] == counts["nvme_reads"]
        assert sim["tok_s"] * sim["mean_ms"] == pytest.approx(1000)
        assert bool(sim["nvme_tokens"]) == bool(sim["nvme_read_bytes"])


@pytest.mark.parametrize("args", [
    ["--tokens", "0"], ["--skew", "nan"], ["--top-k", "9", "--experts", "8"],
    ["--main-layers", "20"], ["--nvme-gib-s", "0"],
])
def test_invalid_cli_args_fail_cleanly(args, capsys):
    with pytest.raises(SystemExit) as error:
        planner.main(args)
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
