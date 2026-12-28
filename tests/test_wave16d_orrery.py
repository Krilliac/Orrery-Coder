"""Wave-16D consumer regressions using only selected source nodes and tiny fixtures.

Defaults to the repository root (`Path(__file__).resolve().parents[1]`), or accepts
`WAVE16D_SOURCE_ROOT` to target an alternate source tree.
"""

import __future__
import argparse
import ast
import json
import math
import os
import re
import shutil
import stat
import struct
import sys
import tempfile
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest


@pytest.fixture
def tmp_path(tmp_path_factory):
    root = os.environ.get("WAVE16D_FIXTURES_ROOT")
    if root is None:
        return tmp_path_factory.mktemp("wave16d")
    # Keep the proof directory's Windows sandbox ACL when creating a case directory.
    path = Path(root) / uuid4().hex[:12]
    path.mkdir(mode=0o750)
    return path


@pytest.fixture
def load_source(monkeypatch):
    source_root = Path(os.environ.get("WAVE16D_SOURCE_ROOT", Path(__file__).resolve().parents[1])).resolve()
    sequence = 0

    def load(relative_path, names, namespace=None):
        nonlocal sequence
        path = (source_root / relative_path).resolve()
        if not path.is_relative_to(source_root):
            raise ValueError(f"source module outside snapshot: {relative_path}")

        wanted = set(names)
        selected = []
        found = set()
        parsed = ast.parse(path.read_bytes(), filename=str(path))
        for node in parsed.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                defined = {node.name}
            elif isinstance(node, ast.Assign):
                defined = {target.id for target in node.targets if isinstance(target, ast.Name)}
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                defined = {node.target.id}
            else:
                continue
            if defined & wanted:
                selected.append(node)
                found.update(defined)

        assert wanted <= found, f"missing source symbols in {relative_path}: {sorted(wanted - found)}"
        sequence += 1
        name = f"_wave16d_{path.stem}_{sequence}"
        module = types.ModuleType(name)
        module.__file__ = str(path)
        module.__dict__.update(namespace or {})
        monkeypatch.setitem(sys.modules, name, module)
        code = compile(
            ast.Module(body=selected, type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        )
        exec(code, module.__dict__)
        return module

    return load


def _shard_module(load_source):
    return load_source(
        "orrery/export_gguf.py",
        {"_resolve_contained_shard_path", "_CheckpointTensorStore"},
        {"Path": Path, "json": json, "os": os},
    )


def _shard_index(tmp_path, mapping):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping}), encoding="utf-8"
    )


def test_o1_shared_shard_resolved_and_opened_once(load_source, tmp_path):
    module = _shard_module(load_source)
    _shard_index(tmp_path, {"_orig_mod.first": "tiny.safetensors", "second": "tiny.safetensors"})
    (tmp_path / "tiny.safetensors").write_bytes(b"synthetic")
    resolver = Mock(wraps=module._resolve_contained_shard_path)
    module._resolve_contained_shard_path = resolver
    opened = Mock(return_value=object())
    module.safe_open = opened
    store = module._CheckpointTensorStore(tmp_path)
    assert resolver.call_count == 1, "O1 resolver must be called once per distinct shard"
    opened.assert_called_once_with(
        str((tmp_path / "tiny.safetensors").resolve()), framework="pt", device="cpu", backend="pread"
    )
    assert list(store.keys()) == ["first", "second"]
    assert len(store._handles) == 1


@pytest.mark.parametrize("shard", [[], {}, 7, None, "", ".", "..", "../outside", "a/b", "a\\b", "x:y", "a\x00b"])
def test_o1_invalid_shard_rejected_before_open(load_source, tmp_path, shard):
    module = _shard_module(load_source)
    _shard_index(tmp_path, {"key": shard})
    opened = Mock()
    module.safe_open = opened
    try:
        with pytest.raises(ValueError, match="[Ss]hard"):
            module._CheckpointTensorStore(tmp_path)
    except TypeError as exc:
        pytest.fail(f"O1 string validation must precede cache lookup: {exc}")
    opened.assert_not_called()


@pytest.mark.parametrize("kind", ["symlink", "reparse"])
def test_o1_link_rejected_before_resolver_or_open(load_source, tmp_path, monkeypatch, kind):
    module = _shard_module(load_source)
    _shard_index(tmp_path, {"key": "tiny.safetensors"})
    original_lstat = os.lstat
    shard = os.path.normcase(str((tmp_path / "tiny.safetensors").resolve()))

    def fake_lstat(path, *args, **kwargs):
        if os.path.normcase(str(path)) == shard:
            return SimpleNamespace(
                st_mode=stat.S_IFLNK if kind == "symlink" else stat.S_IFREG,
                st_file_attributes=0x0400 if kind == "reparse" else 0,
            )
        return original_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", fake_lstat)
    module.safe_open = Mock()
    module._resolve_contained_shard_path = Mock()
    with pytest.raises(ValueError, match="symlink/reparse"):
        module._CheckpointTensorStore(tmp_path)
    module.safe_open.assert_not_called()
    module._resolve_contained_shard_path.assert_not_called()


def test_o1_missing_shard_never_opened(load_source, tmp_path):
    module = _shard_module(load_source)
    _shard_index(tmp_path, {"key": "missing.safetensors"})
    module.safe_open = Mock()
    with pytest.raises(FileNotFoundError):
        module._CheckpointTensorStore(tmp_path)
    module.safe_open.assert_not_called()


def test_o1_filesystem_root_separator(load_source, monkeypatch):
    module = _shard_module(load_source)
    root = Path(Path.cwd().anchor)
    monkeypatch.setattr(os.path, "isfile", lambda path: True)
    try:
        resolved = module._resolve_contained_shard_path(root, root, "tiny.safetensors")
    except ValueError as exc:
        pytest.fail(f"O1 filesystem root must retain its existing separator: {exc}")
    assert resolved == root / "tiny.safetensors"


class _MetadataComplete(Exception):
    pass


def _export_module(load_source, tmp_path, *, active=2, shared=64, experts=8):
    config = {
        "model_type": "orrery", "document_start": {}, "vocab_size": 128,
        "hidden_size": 32, "intermediate_size": 64,
        "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_experts": experts, "num_experts_per_tok": active,
        "shared_expert_intermediate_size": shared,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    constants = {
        "GGUF_MAGIC", "GGUF_VERSION", "GGUF_DEFAULT_ALIGNMENT", "GGUF_TYPE_UINT32",
        "GGUF_TYPE_INT32", "GGUF_TYPE_FLOAT32", "GGUF_TYPE_BOOL", "GGUF_TYPE_STRING",
        "GGUF_TYPE_ARRAY", "GGML_TYPE_F32", "GGML_TYPE_F16", "GGML_TYPE_BF16", "GGML_TYPE_Q8_0",
        "LLAMA_FTYPE_ALL_F32", "LLAMA_FTYPE_MOSTLY_F16", "LLAMA_FTYPE_MOSTLY_BF16",
        "LLAMA_FTYPE_MOSTLY_Q4_0", "OUTTYPE_MAP", "LLAMA_EXPERT_GATING_SOFTMAX",
        "_pack_string", "GGUFWriter", "export_orrery_to_gguf",
    }
    tokenizer = Mock(return_value={"pre": "gpt-2", "tokens": []})
    module = load_source(
        "orrery/export_gguf.py", constants,
        {
            "Path": Path, "json": json, "os": os, "struct": struct,
            "check_exportable_config": lambda *args, **kwargs: 0.0,
            "_collect_layer_prefixes": lambda cfg: [("model.trunk.0", "gqa")],
            "_load_tokenizer_payload": tokenizer,
            "_check_value_lam_keys": lambda *args: None,
            "fold_loop_cond": lambda store, cfg, embed, head: (embed, head, False),
        },
    )
    writers = []
    original_writer = module.GGUFWriter

    class CaptureWriter(original_writer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            writers.append(self)

        def add_string_array(self, key, values):
            raise _MetadataComplete()

    module.GGUFWriter = CaptureWriter
    module._CheckpointTensorStore = Mock(side_effect=AssertionError("Unexpected checkpoint file read"))
    store = SimpleNamespace(keys=lambda: [], get=lambda key: object())
    return module, tokenizer, writers, store


def _metadata_values(writer):
    values = {}
    types = {}
    for key, value_type, payload in writer._kv:
        types[key] = value_type
        if value_type == 4:
            values[key] = struct.unpack("<I", payload)[0]
        elif value_type == 7:
            values[key] = bool(struct.unpack("<B", payload)[0])
        elif value_type == 8:
            size = struct.unpack("<Q", payload[:8])[0]
            values[key] = payload[8:8 + size].decode("utf-8")
        elif value_type == 6:
            values[key] = struct.unpack("<f", payload)[0]
    return values, types


@pytest.mark.parametrize("shared_multiple", [1, 2])
def test_b1_8x2_typed_metadata(load_source, tmp_path, shared_multiple):
    module, tokenizer, writers, store = _export_module(load_source, tmp_path, shared=64 * shared_multiple)
    with pytest.raises(_MetadataComplete):
        module.export_orrery_to_gguf(tmp_path, tmp_path / "tiny.gguf", tensor_store=store)
    meta, types = _metadata_values(writers[0])
    assert meta["general.architecture"] == "glm4moe"
    assert meta["glm4moe.expert_count"] == 8
    assert meta["glm4moe.expert_used_count"] == 2
    assert meta["glm4moe.expert_shared_count"] == shared_multiple
    assert meta["glm4moe.expert_feed_forward_length"] == 64
    assert meta["glm4moe.expert_weights_norm"] is True
    assert meta["glm4moe.expert_gating_func"] == 1
    assert meta["glm4moe.expert_weights_scale"] == 1.0
    assert meta["glm4moe.leading_dense_block_count"] == 0
    assert meta["glm4moe.nextn_predict_layers"] == 0
    for key in ("expert_count", "expert_used_count", "expert_shared_count", "expert_gating_func"):
        assert types[f"glm4moe.{key}"] == 4
    assert types["glm4moe.expert_weights_norm"] == 7
    tokenizer.assert_called_once()


@pytest.mark.parametrize("active", [0, 9, True, 2.5, "2", None])
def test_b1_malformed_active_rejected_before_tokenizer(load_source, tmp_path, active):
    module, tokenizer, writers, store = _export_module(load_source, tmp_path, active=active)
    try:
        with pytest.raises(ValueError, match="num_experts_per_tok"):
            module.export_orrery_to_gguf(tmp_path, tmp_path / "tiny.gguf", tensor_store=store)
    except (_MetadataComplete, TypeError) as exc:
        pytest.fail(f"B1 malformed active count must be rejected explicitly before tokenizer: {type(exc).__name__}")
    tokenizer.assert_not_called()
    assert not writers


def test_b1_nonmultiple_shared_width_rejected(load_source, tmp_path):
    module, tokenizer, writers, store = _export_module(load_source, tmp_path, shared=65)
    with pytest.raises(ValueError, match="multiple"):
        module.export_orrery_to_gguf(tmp_path, tmp_path / "tiny.gguf", tensor_store=store)
    tokenizer.assert_not_called()
    assert not writers


def test_b1_dense_control(load_source, tmp_path):
    module, _, writers, store = _export_module(load_source, tmp_path, experts=1, active=1)
    with pytest.raises(_MetadataComplete):
        module.export_orrery_to_gguf(tmp_path, tmp_path / "tiny.gguf", tensor_store=store)
    meta, _ = _metadata_values(writers[0])
    assert meta["general.architecture"] == "qwen3"
    assert not any(key.startswith("glm4moe.") for key in meta)


_O2_MULTILANG = 'orrery-zero/eval/multilang/run_multilang_eval.py'
_O2_EXECUTORS = 'orrery-zero/eval/multilang/executors.py'
_O2_QUALITY = 'orrery/quality_baseline.py'


def _o2_executors(available):
    tool = SimpleNamespace(available=available, version='synthetic ready' if available else 'synthetic Java unavailable')
    calls = []

    def status(lang, *, allow_unsandboxed_exec=False):
        calls.append((lang, allow_unsandboxed_exec))
        return tool

    ex = SimpleNamespace(
        toolchain_status=status,
        execution_toolchains=lambda **kwargs: {'java': tool},
        normalize_lang=lambda value: {'java': 'java', 'python': 'py'}[value.strip().lower()],
        STATUS_SKIPPED='skipped_toolchain', STATUS_INFRA_ERROR='infra_error',
    )
    return ex, tool, calls


def _o2_result(passed):
    return SimpleNamespace(passed=passed, status='pass' if passed else 'fail', stderr_tail='', seconds=0.0)


def _o2_multilang_namespace(ex, tmp_path, run_calls):
    path = tmp_path / 'java.jsonl'
    path.write_text('{}\n', encoding='utf-8')
    problem = {'name': 'tiny', 'prompt': '', 'tests': 'assert true', 'canonical': 'canonical', 'stop_tokens': []}

    def sample(lang, program, **options):
        run_calls.append((lang, options))
        return _o2_result(program.startswith('canonical'))

    return {
        'ex': ex, 'math': math, 'threading': threading,
        'ThreadPoolExecutor': ThreadPoolExecutor,
        'SUITES': {'java_suite': ('java', path)},
        'MAX_CONSECUTIVE_INFRA': 5, 'OVER_WINDOW': None,
        'STATUS_OVER_WINDOW': 'over_window',
        'OVER_WINDOW_DENOMINATOR': 'synthetic',
        'STATUSES': ('pass', 'fail', 'compile_error', 'timeout', 'skipped', 'infra_error', 'over_window'),
        'dataset_provenance': lambda *args: ({'synthetic': True}, None),
        'load_problems': lambda path: [problem],
        'run_sample': sample,
        'sha256_file': lambda path: 'synthetic-sha256',
    }


@pytest.mark.parametrize('allow', [False, True], ids=['guarded', 'unsandboxed'])
@pytest.mark.parametrize('available', [False, True], ids=['unavailable', 'available'])
def test_o2_evaluation_consumes_language_status(load_source, tmp_path, available, allow):
    ex, tool, calls = _o2_executors(available)
    executed = []
    namespace = _o2_multilang_namespace(ex, tmp_path, executed)
    module = load_source(_O2_MULTILANG, [
        'resolve_target', 'evaluate_language', 'summarize_language', 'empty_counts',
        '_status_bucket', 'pass_at_k', 'truncate_at_stop', 'assemble_program',
    ], namespace)
    result = module.evaluate_language(
        ' JAVA ', data_dir=tmp_path, limit=None, n=1, tool_timeout=0.1,
        compile_timeout=0.1, workers=1, completions_for=lambda *args: ['canonical'],
        only_names=None, ks=[1], dump=None, allow_unsandboxed_exec=allow,
    )
    assert calls == [('java', allow)], 'O2 evaluation bypassed per-language toolchain_status'
    assert result['toolchain'] == tool.version
    if available:
        assert result['status'] == 'ok'
        assert result['pass_at_1'] == 1.0
        assert len(executed) == 1
        assert executed[0][1]['allow_unsandboxed_exec'] is allow
    else:
        assert result['status'] == 'SKIPPED'
        assert result['reason'] == tool.version
        assert executed == []


@pytest.mark.parametrize('allow', [False, True], ids=['guarded', 'unsandboxed'])
@pytest.mark.parametrize('available', [False, True], ids=['unavailable', 'available'])
def test_o2_self_check_consumes_language_status(load_source, tmp_path, available, allow):
    ex, tool, calls = _o2_executors(available)
    executed = []
    namespace = _o2_multilang_namespace(ex, tmp_path, executed)
    module = load_source(_O2_MULTILANG,
                         ['run_self_check', 'truncate_at_stop', 'assemble_program'], namespace)
    result = module.run_self_check(1, 0.1, 0.1, allow_unsandboxed_exec=allow)
    assert calls == [('java', allow)], 'O2 self-check bypassed per-language toolchain_status'
    suite = result['suites']['java_suite']
    if available:
        assert result['ok'] is True
        assert suite['canonical_pass'] == suite['negative_control_fail'] == 1
        assert len(executed) == 2
        assert all(options['allow_unsandboxed_exec'] is allow for _, options in executed)
        assert all(options['trusted_input'] is True for _, options in executed)
    else:
        assert result['ok'] is False
        assert suite == {'status': 'SKIPPED', 'reason': tool.version}
        assert executed == []


@pytest.mark.parametrize('allow', [False, True], ids=['guarded', 'unsandboxed'])
@pytest.mark.parametrize('available', [False, True], ids=['unavailable', 'available'])
def test_o2_quality_controls_consume_language_status(load_source, available, allow):
    ex, tool, calls = _o2_executors(available)
    scope = []
    executed = []
    original_status = ex.toolchain_status

    def scoped_status(lang, **options):
        assert scope == ['inside']
        return original_status(lang, **options)

    ex.toolchain_status = scoped_status

    @contextmanager
    def isolation_scope(settings):
        scope.append('inside')
        try:
            yield
        finally:
            scope.pop()

    def run_programs(items, settings, *, trusted):
        executed.extend(items)
        assert trusted is True
        return [_o2_result(True), _o2_result(False)]

    settings = SimpleNamespace(allow_unsandboxed_exec=allow, record=lambda: {'synthetic': True})
    problem = SimpleNamespace(exec_lang='java', canonical_program='good', negative_program='bad',
                              pid='tiny', canonical_via='raw')
    module = load_source(_O2_QUALITY, ['toolchain', 'run_controls'], {
        'RM': SimpleNamespace(ex=ex), 'isolation_scope': isolation_scope,
        '_run_programs': run_programs, '_NEGATIVE_CAUGHT': ('fail', 'compile_error'),
    })
    result = module.run_controls({'java_suite': [problem]}, settings)['java_suite']
    assert calls == [('java', allow)], 'O2 quality controls bypassed per-language toolchain_status'
    assert scope == []
    if available:
        assert result['status'] == 'ok'
        assert result['ok'] is True
        assert result['canonical']['passed'] == result['negative']['caught'] == 1
        assert executed == [('java', 'good'), ('java', 'bad')]
    else:
        assert result['status'] == 'UNMEASURED'
        assert result['reason'] == tool.version
        assert executed == []


@pytest.mark.parametrize('backend,language,available,reason', [
    (None, ' JAVA ', False, 'no isolation backend'),
    ('synthetic', ' JAVA ', False, 'Java harness lacks'),
    ('synthetic', ' PYTHON ', True, 'synthetic Python ready'),
], ids=['no-backend', 'unavailable-java', 'available-alias'])
def test_o2_status_helper_controls(load_source, backend, language, available, reason):
    def refuse_probe():
        pytest.fail('O2 synthetic status test attempted a host probe')

    module = load_source(_O2_EXECUTORS, [
        'ALIASES', 'LANGS', 'normalize_lang', 'execution_toolchains', 'toolchain_status',
    ], {
        'Toolchain': lambda ready, version, exe, extra: SimpleNamespace(available=ready, version=version),
        'selected_execution_backend': lambda: backend,
        'backend_capabilities': lambda backend: {'languages': {'py': 'synthetic Python ready', 'java': 'synthetic Java'}},
        'detect_toolchains': refuse_probe,
    })
    result = module.toolchain_status(language)
    assert result.available is available
    assert reason in result.version


def _factory_stream(load_source, rows, tmp_path):
    """Run the production iterator and state transitions over two synthetic rows."""
    class Spec(SimpleNamespace):
        def to_dict(self):
            return vars(self).copy()

    spec = Spec(name="tiny", dataset_id="synthetic/rows", revision="a" * 40,
                max_files=None, max_docs=None, max_download_bytes=128,
                text_field="text", licence_field=None)
    calls = []
    state_paths = []

    def fetcher(spec, work, floor):
        def fetch(spec, filename, target):
            local = target / filename
            local.write_text("synthetic\n", encoding="utf-8")
            return local
        return fetch

    def atomic_write(path, state):
        Path(path).write_text(json.dumps(state), encoding="utf-8")

    ss = load_source("orrery-zero/factory/v5/stream_source.py",
                     ["_load_state", "partial_files", "iter_documents"], {
        "Path": Path, "json": json, "shutil": shutil, "STATE_SCHEMA": 1,
        "DEFAULT_MIN_FREE_BYTES": 0, "hub_lister": lambda spec: None,
        "_require_enabled": lambda spec: None,
        "effective_policy_fingerprint": lambda spec, fingerprint: "synthetic-policy",
        "check_free_space": lambda *args: None,
        "OutDirLock": lambda path: nullcontext(), "checked_path": lambda path: path,
        "plan_files": lambda spec, lister: ["private-source-name.jsonl"] if rows else [],
        "make_default_fetcher": fetcher,
        "_reader_for": lambda path: lambda *args: iter(rows),
        "_path_get": lambda row, field: row.get(field),
        "_normalize": lambda spec, row, filename, index: row,
        "_remove": lambda path: path.unlink(),
        "_check_schema": lambda *args: None,
        "_fm": SimpleNamespace(atomic_write_json=atomic_write),
    })
    real_partial = ss.partial_files

    def partial(state):
        state_paths.append(Path(state))
        assert Path(state).parent.is_dir(), "partial state must be read before temp cleanup"
        calls.append(real_partial(state))
        return calls[-1]

    ss.partial_files = partial
    ss.parse_spec = lambda values: Spec(**values)
    for name in ("SpecError", "StateMismatchError", "SchemaError", "GatedError",
                 "DiskLowError", "LockError", "SourceDisabledError"):
        setattr(ss, name, type(name, (Exception,), {}))
    ss.DEFAULT_MIN_FREE_BYTES = 0
    @contextmanager
    def state_directory():
        path = tmp_path / "temporary-state"
        path.mkdir()
        try:
            yield str(path)
        finally:
            shutil.rmtree(path)

    cli = load_source("orrery-zero/factory/v5/stream_cli.py", ["main"], {
        "__doc__": "Synthetic streaming CLI", "argparse": argparse,
        "json": json, "sys": sys,
        "tempfile": SimpleNamespace(TemporaryDirectory=state_directory), "Path": Path,
        "ss": ss, "_load": lambda *args: spec,
    })
    return cli, calls, state_paths


@pytest.mark.parametrize("cap,rows,expected_partial,expected_docs", [
    (1, [{"text": "first"}, {"text": "second"}], 1, 1),
    (3, [{"text": "first"}, {"text": "second"}], 0, 0),
    (1, [], 0, 0),
], ids=["capped", "exhausted", "empty"])
def test_o3_partial_report(load_source, tmp_path, capsys, cap, rows,
                           expected_partial, expected_docs):
    cli, calls, state_paths = _factory_stream(load_source, rows, tmp_path)
    out = tmp_path / "out"
    assert cli.main(["sample", "tiny", "--out-dir", str(out),
                     "--max-docs", str(cap), "--min-free-gb", "0"]) == 0
    captured = capsys.readouterr()
    expected_rows = rows[:cap]
    expected_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n"
                             for row in expected_rows).encode("utf-8")
    assert (out / "tiny.sample.jsonl").read_bytes() == expected_bytes
    assert len(calls) == 1, "O3 CLI must consume partial_files once"
    assert f"partial files={expected_partial}, emitted docs={expected_docs}" in captured.err
    assert "private-source-name" not in captured.err
    assert "resum" not in captured.err.lower()
    assert captured.out == ""
    assert not state_paths[0].parent.exists()


def _factory_knowledge(load_source, tmp_path, pack, revision=None, source_revision=None):
    pinned = "a" * 40
    src = SimpleNamespace(repo_id="synthetic/wikipedia", revision=pinned,
                          file_globs=("*.parquet",), prefix="", format_kind="wikipedia_parquet",
                          content_kind="text", fixed_licence="cc-by-sa", licence_field=None,
                          filter_mode="all", max_files=None, max_tokens=None,
                          optional_unpinned=False)
    presets = {
        "wikipedia_en_full": SimpleNamespace(key="wikipedia_en_full", out_subdir="wiki", sources=(src,)),
        "other": SimpleNamespace(key="other", out_subdir="other", sources=(src,)),
    }
    args = SimpleNamespace(pack=pack, out_dir=tmp_path / "out", tokenizer_dir=tmp_path / "tokenizer",
                           eval_dir=tmp_path / "eval", allowed_root=tmp_path,
                           stage_dir=tmp_path / "stage", permissive_non_sa_only=True,
                           num_shards=2, val_target_tokens=7, min_free_bytes=0, seed=17,
                           revision=revision,
                           source_revision=[] if source_revision is None else [f"{src.repo_id}={source_revision}"])
    generic_calls = []
    wrapper_calls = []
    module = load_source("orrery-zero/factory/v5/build_knowledge_packs.py",
                         ["validate_hex40_revision", "_resolve_active_sources", "build_wikipedia_pack",
                          "_parse_source_revisions", "main"], {
        "os": os, "Path": Path, "_HEX40": re.compile("[0-9a-f]{40}"),
        "KnowledgeSourceConfig": lambda **kwargs: SimpleNamespace(**kwargs),
        "KNOWLEDGE_PACK_PRESETS": presets, "DEFAULT_ALL_PACK_KEYS": tuple(presets),
        "WIKIPEDIA_EN_REVISION": pinned, "parse_args": lambda argv: args,
        "_json_dumps": json.dumps,
    })

    def generic(preset, **kwargs):
        sources = module._resolve_active_sources(
            preset, revision_override=kwargs.get("revision_override"),
            source_revisions=kwargs.get("source_revisions"), sources_override=None)
        generic_calls.append((preset, kwargs, sources))
        return {"pack_name": preset.key, "licence_class": "attribution", "train_docs": 1,
                "train_tokens": 2, "val_docs": 1, "val_tokens": 2}

    real_wrapper = module.build_wikipedia_pack

    def wrapper(**kwargs):
        wrapper_calls.append(kwargs.copy())
        return real_wrapper(**kwargs)

    module.build_pack_from_preset = generic
    module.build_wikipedia_pack = wrapper
    return module, args, generic_calls, wrapper_calls


@pytest.mark.parametrize("explicit,per_source,expected", [
    ("b" * 40, "c" * 40, "b" * 40),
    (None, "c" * 40, "c" * 40),
    (None, None, "a" * 40),
], ids=["explicit", "source", "pinned"])
def test_o4_wikipedia_dispatch(load_source, tmp_path, explicit, per_source, expected):
    module, args, generic, wrappers = _factory_knowledge(
        load_source, tmp_path, "wikipedia_en_full", explicit, per_source)
    assert module.main([]) == 0
    assert len(wrappers) == 1, "O4 Wikipedia CLI must consume build_wikipedia_pack once"
    assert wrappers[0]["revision"] == expected
    assert "revision_override" not in wrappers[0]
    assert len(generic) == 1
    _, kwargs, sources = generic[0]
    assert sources[0].revision == expected
    assert kwargs["revision_override"] == expected
    for name in ("out_dir", "tokenizer_dir", "eval_dir", "allowed_root", "stage_dir",
                 "permissive_non_sa_only", "num_shards", "val_target_tokens", "min_free_bytes", "seed"):
        assert kwargs[name] == getattr(args, name)


@pytest.mark.parametrize("pack,count", [("other", 1), ("all", 2)])
def test_o4_other_dispatch_control(load_source, tmp_path, pack, count):
    module, args, generic, wrappers = _factory_knowledge(load_source, tmp_path, pack)
    assert module.main([]) == 0
    assert len(generic) == count
    assert wrappers == []
    if pack == "all":
        assert generic[0][1]["out_dir"] == args.out_dir / "wiki"
        assert generic[0][1]["stage_dir"] == args.stage_dir / "wikipedia_en_full"


@pytest.mark.parametrize("explicit,per_source", [("bad", None), (None, "bad")],
                         ids=["explicit", "source"])
def test_o4_invalid_revision_control(load_source, tmp_path, explicit, per_source):
    module, _, generic, wrappers = _factory_knowledge(
        load_source, tmp_path, "wikipedia_en_full", explicit, per_source)
    with pytest.raises(ValueError, match="40-character lowercase hex"):
        module.main([])
    assert generic == []
    assert wrappers == []


def test_o4_all_rejects_explicit_control(load_source, tmp_path):
    module, _, generic, wrappers = _factory_knowledge(load_source, tmp_path, "all", "b" * 40)
    with pytest.raises(ValueError, match="cannot be combined"):
        module.main([])
    assert generic == []
    assert wrappers == []
