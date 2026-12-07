"""Synthetic regressions for verified ladder review findings."""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ladder as L


def _languages(root, names):
    root.mkdir(parents=True, exist_ok=True)
    (root / 'manifest.json').write_text(json.dumps({'languages': names}), encoding='utf-8')
    for name in names:
        (root / f'{name}.jsonl').write_text('{}\n', encoding='utf-8')
    return root


def test_review_language_discovery_uses_manifest_and_rejects_missing_files(tmp_path):
    root = _languages(tmp_path / 'held', ['python'])
    (root / 'rust.jsonl').write_text('{}\n', encoding='utf-8')
    assert list(L.discover_lang_heldout(root)) == ['python']
    (root / 'python.jsonl').unlink()
    with pytest.raises(FileNotFoundError, match='python'):
        L.discover_lang_heldout(root)


def test_review_reuse_hash_tracks_language_bytes_and_evaluator_code(tmp_path, monkeypatch):
    root = _languages(tmp_path / 'held', ['python'])
    spec = {'heldout_lang_dir': str(root)}
    fp = {'manifest_sha256': 'm', 'tokenizer_json_sha256': 't'}
    monkeypatch.setattr(L, 'code_hashes', lambda: {'scorer': 'old'})
    first = L.spec_hash(spec, fp, 'cpu')
    (root / 'python.jsonl').write_text('{"text":"changed"}\n', encoding='utf-8')
    second = L.spec_hash(spec, fp, 'cpu')
    assert second != first
    monkeypatch.setattr(L, 'code_hashes', lambda: {'scorer': 'changed'})
    assert L.spec_hash(spec, fp, 'cpu') != second


def test_review_hashes_include_lazy_hip_backend():
    path = 'orrery/fused_deltanet_hip.py'
    assert L.code_hashes()[path] == hashlib.sha256((L.REPO_ROOT / path).read_bytes()).hexdigest()


@pytest.mark.parametrize('source,has_unknown', [
    ('manifest', False), ('manifest', True),
    ('legacy', False), ('legacy', True), ('sidecar', True),
])
def test_review_disjoint_receipt_reports_training_provenance(tmp_path, monkeypatch, source, has_unknown):
    root = _languages(tmp_path / 'held', ['a', 'b', 'empty'])
    rows = {'a': [('TRAIN/Shared', 3), ('held/only', 5)], 'b': [('held/b', 7)],
            'empty': [('train/shared', 9), ('UnKnOwN', 10), (None, 11), (' ', 12)]}
    for lang, docs in rows.items():
        records = [{'path': str(value), 'text': str(value), **({'repo': repo} if repo is not None else {})}
                   for repo, value in docs]
        (root / f'{lang}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records), encoding='utf-8')
    builder = SimpleNamespace(file_sep_token_id=lambda tok: 15,
        encode_documents=lambda tok, batch, sep: [np.array([15, int(text), 2]) for path, text in batch])
    monkeypatch.setattr(L, '_shard_builder', lambda: builder)
    counts = {
        'docs': 2 if has_unknown else 0, 'utf8_bytes': 19 if has_unknown else 0,
        'per_language': {'a': {'docs': 0, 'utf8_bytes': 0},
                         'train_only': {'docs': 2 if has_unknown else 0, 'utf8_bytes': 19 if has_unknown else 0}},
    }
    repos = ['Train/SHARED', ' UNKNOWN '] if has_unknown else ['Train/SHARED']
    manifest = {'training_repositories': repos, 'mix': {'per_language': {'a': {}, 'train_only': {}}}}
    if source == 'manifest':
        manifest['unknown_training_provenance'] = counts
    if source == 'sidecar':
        # Round-2 manifest already has the repository list; replay supplements it with exact counts.
        path = tmp_path / 'manifest.json'
        path.write_text(json.dumps(manifest), encoding='utf-8')
        (tmp_path / 'training_repositories.json').write_text(json.dumps({
            'manifest_sha256': L._sha256_file(path), 'training_repositories': repos,
            'unknown_training_provenance': counts,
        }), encoding='utf-8')
    ctx = SimpleNamespace(tok=SimpleNamespace(eos_token_id=2, pad_token_id=0),
                          byte_table=torch.ones(16, dtype=torch.long), manifest=manifest, data_dir=tmp_path)
    seen = []
    class Model:
        def __call__(self, *, input_ids, labels, **kwargs):
            valid = labels[:, 1:][labels[:, 1:] != -100]
            seen.extend(int(v) for v in valid)
            return SimpleNamespace(loss=valid.float().mean())
    result = L.eval_lang_heldout(Model(), ctx, lang_dir=root, seq_len=8, tokens_per_lang=100, device=torch.device('cpu'), batch_size=8)
    assert sorted(seen) == [2] * 7 + [3, 5, 7, 9, 10, 11, 12]
    assert result['macro_disjoint_bpb'] == pytest.approx((3.5 + 4.5) / (2 * math.log(2)))
    assert result['disjoint_docs_scored'] == 2 and result['disjoint_utf8_bytes'] == 4
    assert result['langs']['a']['disjoint_docs_scored'] == 1
    assert result['langs']['a']['disjoint_bpb'] == pytest.approx(3.5 / math.log(2))
    assert result['langs']['empty']['disjoint_bpb'] is None
    assert result['langs']['empty']['unknown_repository_docs_scored'] == 3
    assert result['unknown_repository_docs_scored'] == 3
    assert result['disjoint_languages_scored'] == ['a', 'b']
    assert result['training_provenance_complete'] is (not has_unknown)
    expected = (dict(docs=None, utf8_bytes=None, per_language=None)
                if source == 'legacy' and has_unknown else counts)
    assert result['unknown_training_provenance'] == expected


def test_review_empty_languages_are_reported_and_excluded_from_both_macros(tmp_path, monkeypatch):
    root = _languages(tmp_path / 'held', ['go', 'python'])
    go = root / 'go.jsonl'
    python = root / 'python.jsonl'
    go.write_bytes(b'')
    python.write_text(json.dumps({'repo': 'held/python', 'path': 'a.py', 'text': 'x'}) + '\n', encoding='utf-8')
    monkeypatch.setattr(L, '_shard_builder', lambda: SimpleNamespace(
        file_sep_token_id=lambda tok: 15,
        encode_documents=lambda tok, batch, sep: [np.array([15, 3, 2]) for _ in batch],
    ))
    ctx = SimpleNamespace(tok=SimpleNamespace(eos_token_id=2, pad_token_id=0),
                          byte_table=torch.ones(16, dtype=torch.long), manifest={'training_repositories': []})
    scores = []

    def model(**kwargs):
        scores.append(kwargs['labels'])
        return SimpleNamespace(loss=torch.tensor(1.0))

    def evaluate():
        return L.eval_lang_heldout(model, ctx, lang_dir=root, seq_len=8, tokens_per_lang=100, device=torch.device('cpu'))

    result = evaluate()
    assert result['empty_languages'] == {'go': {'sha256': hashlib.sha256(b'').hexdigest(), 'reason': 'empty held-out file'}}
    assert set(result['langs']) == {'python'}
    assert result['macro_bpb'] == result['macro_disjoint_bpb'] == pytest.approx(1 / math.log(2))
    python.write_text(' \n', encoding='utf-8')
    result = evaluate()
    assert not result['langs'] and len(scores) == 1
    assert set(result['empty_languages']) == {'go', 'python'}
    assert result['macro_bpb'] is result['macro_disjoint_bpb'] is result['micro_bpb'] is None
    python.write_text('{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='no scoreable held-out document'):
        evaluate()


def test_review_disjoint_metric_and_cli_accept_new_metric():
    assert L.receipt_metric({'final': {'heldout_lang_macro_disjoint_bpb': 1.25}}, 'lang_macro_disjoint') == 1.25
    assert L.parse_args(['--summarize', '--metric', 'lang_macro_disjoint']).metric == 'lang_macro_disjoint'


def test_review_compile_scope_is_explicit_and_legacy_meaning_preserved():
    assert L.compile_scope('model') == L.compile_scope('blocks') == 'transformer-blocks'
    assert L.compile_scope('none') == 'eager'


def test_review_shard_manifest_selects_declared_filename_over_stale_short_name(tmp_path):
    root = _languages(tmp_path / 'held', ['python'])
    (root / 'manifest.json').write_text(json.dumps({'mix': {'per_language': {'python': {}}},
        'heldout_files_sha256': {'heldout_python.jsonl': 'digest'}}), encoding='utf-8')
    declared = root / 'heldout_python.jsonl'
    declared.write_text('{}\n', encoding='utf-8')
    assert L.discover_lang_heldout(root) == {'python': declared}


def test_review_shard_heldout_readers_follow_published_generation(tmp_path):
    root = _languages(tmp_path / 'shards', ['python'])
    logical_names = ('heldout_clean.jsonl', 'heldout_python.jsonl')
    files = {logical: f"gen-{'a' * 32}-{logical}" for logical in logical_names}
    digests = {}
    for logical, actual in files.items():
        (root / logical).write_text('stale\n', encoding='utf-8')
        (root / actual).write_text('{"text":"published generation"}\n', encoding='utf-8')
        digests[actual] = L._sha256_file(root / actual)
    (root / 'manifest.json').write_text(json.dumps({'languages': ['python'], 'heldout_files': files,
                                                   'heldout_files_sha256': digests}), encoding='utf-8')
    (root / 'tokenizer.json').write_text('{}', encoding='utf-8')
    clean, python = (root / files[name] for name in logical_names)
    assert L.discover_heldout(root) == ({'clean': clean}, 'clean')
    assert L.discover_lang_heldout(root) == {'python': python}
    assert L.data_fingerprint(root, root)['heldout_sha256'] == {'clean': digests[clean.name]}
    identity = L.evaluation_identity({'heldout_lang_dir': str(root)})
    assert identity['heldout_lang_sha256'] == {'python': digests[python.name]}
    python.unlink()
    with pytest.raises(FileNotFoundError, match='python'):
        L.discover_lang_heldout(root)


def test_review_split_heldout_readers_follow_logical_path_without_legacy_directory(tmp_path):
    split = tmp_path / 'split'
    generation = f"gen-{'a' * 32}"
    published = split / generation
    heldout = published / 'heldout'
    heldout.mkdir(parents=True)
    train = published / 'train'
    train.mkdir()
    manifest = json.dumps({'generation_dir': generation, 'languages': {'python': {}}})
    for root in (split, published):
        (root / 'split_manifest.json').write_text(manifest, encoding='utf-8')
    (train / 'python.jsonl').write_text('{}\n', encoding='utf-8')
    python = heldout / 'python.jsonl'
    clean = heldout / 'heldout_clean.jsonl'
    for path in (python, clean):
        path.write_text('{"text":"published split"}\n', encoding='utf-8')
    logical_path = split / 'heldout'
    assert not logical_path.exists()
    assert L.discover_lang_heldout(logical_path) == {'python': python}
    assert L.discover_heldout(tmp_path / 'shards', heldout_dir=logical_path) == ({'clean': clean}, 'clean')


def test_review_disjoint_sidecar_is_bound_to_manifest(tmp_path):
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text('{}', encoding='utf-8')
    sidecar = tmp_path / 'training_repositories.json'
    sidecar.write_text(json.dumps({'manifest_sha256': hashlib.sha256(b'{}').hexdigest(),
                                  'training_repositories': ['shared/repo']}), encoding='utf-8')
    ctx = SimpleNamespace(manifest={}, data_dir=tmp_path)
    assert L.training_repositories(ctx) == {'shared/repo'}
    manifest_path.write_text('{"changed":true}', encoding='utf-8')
    with pytest.raises(ValueError, match='different manifest'):
        L.training_repositories(ctx)


@pytest.mark.parametrize('breakdown', [
    {},
    {'a': {'docs': 0, 'utf8_bytes': 7}, 'b': {'docs': 1, 'utf8_bytes': 1}},
])
def test_disjoint_receipt_rejects_inconsistent_language_coverage(breakdown):
    counts = {key: sum(lang[key] for lang in breakdown.values()) for key in ('docs', 'utf8_bytes')}
    ctx = SimpleNamespace(manifest={
        'training_repositories': ['known/repo'], 'languages': ['a', 'b'],
        'unknown_training_provenance': {**counts, 'per_language': breakdown},
    })
    with pytest.raises(ValueError, match='per-language'):
        L.training_repository_provenance(ctx)


def _add_disjoint_receipt(path):
    rec = json.loads(path.read_text(encoding='utf-8'))
    held = rec['final']['heldout_lang']
    held['training_repositories_sha256'] = 'repos'
    held['training_provenance_complete'] = True
    held['unknown_training_provenance'] = {'docs': 0, 'utf8_bytes': 0, 'per_language': {}}
    held['disjoint_languages_scored'] = sorted(held['langs'])
    for lang in held['langs'].values():
        lang.update(disjoint_bpb=lang['bpb'] + 0.25, disjoint_tokens_scored=10,
                    disjoint_docs_scored=2, disjoint_utf8_bytes=20)
    rec['final']['heldout_lang_macro_disjoint_bpb'] = rec['final']['heldout_lang_macro_bpb'] + 0.25
    path.write_text(json.dumps(rec), encoding='utf-8')


@pytest.fixture
def disjoint_summary(tmp_path):
    from test_run_ladder import _doc, _lang_pair

    doc = _doc()
    out = tmp_path / 'runs'
    _lang_pair(out, doc)
    for path in out.glob('*.json'):
        _add_disjoint_receipt(path)
    rungs = tmp_path / 'rungs.json'
    rungs.write_text(json.dumps({'schema': L.RUNGS_SCHEMA, **doc}), encoding='utf-8')
    return doc, out, ['--rungs', str(rungs), '--out-dir', str(out), '--summarize']


def _mark_incomplete_provenance(out, rung, seed, *, legacy):
    path = L.receipt_path(out, rung, seed)
    rec = json.loads(path.read_text(encoding='utf-8'))
    held = rec['final']['heldout_lang']
    if legacy:
        del held['training_provenance_complete']
        del held['unknown_training_provenance']
    else:
        held['training_provenance_complete'] = False
        held['unknown_training_provenance'] = {
            'docs': 1, 'utf8_bytes': 37, 'per_language': {'python': {'docs': 1, 'utf8_bytes': 37}},
        }
    path.write_text(json.dumps(rec), encoding='utf-8')
    return held.get('unknown_training_provenance')


def test_review_disjoint_summary_compares_matching_subsets_and_prints_deltas(disjoint_summary, capsys):
    doc, out, cli = disjoint_summary
    assert L.main([*cli, '--metric', 'lang_macro_disjoint']) == 0
    text = capsys.readouterr().out
    assert '[lang_macro_disjoint]' in text and 'provisional' not in text.replace('(provisional n=2)', '')
    rows = {r['rung']: r for r in L.summarize(doc, out, metric='lang_macro_disjoint')}
    assert rows['Qa']['decision']['decision'].startswith('KEEP')
    assert rows['Qa']['decision']['lang_deltas']['gains']['python'] == pytest.approx(0.1)
    path = L.receipt_path(out, 'Qa', 1)
    rec = json.loads(path.read_text(encoding='utf-8'))
    rec['final']['heldout_lang']['langs']['python']['disjoint_docs_scored'] = 3
    path.write_text(json.dumps(rec), encoding='utf-8')
    rows = {r['rung']: r for r in L.summarize(doc, out, metric='lang_macro_disjoint')}
    assert rows['Qa']['decision']['decision'] == 'INCOMPARABLE'


@pytest.mark.parametrize('legacy', [False, True], ids=['reported-incomplete', 'legacy'])
def test_review_disjoint_summary_rejects_and_labels_incomplete_baseline(disjoint_summary, capsys, legacy):
    doc, out, cli = disjoint_summary
    counts = _mark_incomplete_provenance(out, 'Q0', 1, legacy=legacy)
    with pytest.raises(ValueError, match='training provenance'):
        L.summarize(doc, out, metric='lang_macro_disjoint')
    selected = [*cli, '--metric', 'lang_macro_disjoint', '--only', 'Qa']
    assert L.main([*selected, '--json']) == 2
    refusal = capsys.readouterr()
    assert not refusal.out
    for needle in ('training provenance', 'Q0 s1', '--allow-incomplete-provenance'):
        assert needle in refusal.err

    selected.append('--allow-incomplete-provenance')
    assert L.main(selected) == 0
    text = capsys.readouterr().out
    for needle in ('KEEP', 'incomplete training provenance', 'provisional', 'Q0 s1', 'python=+0.1000'):
        assert needle in text

    assert L.main([*selected, '--json']) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row['rung'] == 'Qa'
    dec = row['decision']
    assert dec['decision'].startswith('KEEP') and dec['lang_deltas']['gains']['python'] == pytest.approx(0.1)
    assert dec['lang_macro_disjoint_provenance'] == {
        'status': 'incomplete', 'overridden': True,
        'receipts': [{'rung': 'Q0', 'seed': 1, 'unknown_training_provenance': counts}],
    }


def test_review_disjoint_summary_labels_override_without_a_score(disjoint_summary, capsys):
    _, out, cli = disjoint_summary
    _mark_incomplete_provenance(out, 'Q0', 1, legacy=True)
    for seed in (1, 2):
        path = L.receipt_path(out, 'Q0', seed)
        rec = json.loads(path.read_text(encoding='utf-8'))
        rec['final']['heldout_lang_macro_disjoint_bpb'] = None
        path.write_text(json.dumps(rec), encoding='utf-8')
    selected = [*cli, '--metric', 'lang_macro_disjoint', '--only', 'Q0', '--allow-incomplete-provenance']

    assert L.main([*selected, '--json']) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row['lang_macro_disjoint_bpb'] == {'1': None, '2': None} and row['decision'] is None
    assert row['lang_macro_disjoint_provenance'] == {
        'status': 'incomplete', 'overridden': True,
        'receipts': [{'rung': 'Q0', 'seed': 1, 'unknown_training_provenance': None}],
    }

    assert L.main(selected) == 0
    text = capsys.readouterr().out
    assert 'incomplete training provenance' in text and 'Q0 s1' in text


@pytest.mark.parametrize('decision', ['STALE', 'INCOMPARABLE'])
def test_review_disjoint_summary_labels_override_with_blocked_comparison(disjoint_summary, capsys, decision):
    _, out, cli = disjoint_summary
    counts = _mark_incomplete_provenance(out, 'Q0', 1, legacy=False)
    path = L.receipt_path(out, 'Q0', 1)
    rec = json.loads(path.read_text(encoding='utf-8'))
    if decision == 'STALE':
        rec['spec_hash'] = 'stale'
    else:
        rec['env']['runner_sha256'] = 'different-runner'
    path.write_text(json.dumps(rec), encoding='utf-8')
    selected = [*cli, '--metric', 'lang_macro_disjoint', '--only', 'Qa', '--allow-incomplete-provenance']

    assert L.main([*selected, '--json']) == 0
    [row] = json.loads(capsys.readouterr().out)
    dec = row['decision']
    assert dec['decision'] == decision and dec['mean_gain'] is None
    assert dec['lang_macro_disjoint_provenance'] == {
        'status': 'incomplete', 'overridden': True,
        'receipts': [{'rung': 'Q0', 'seed': 1, 'unknown_training_provenance': counts}],
    }

    assert L.main(selected) == 0
    text = capsys.readouterr().out
    assert decision in text and 'incomplete training provenance' in text and 'Q0 s1' in text


@pytest.mark.parametrize('metric', ['auto', 'val', 'heldout', 'lang_macro'])
def test_review_disjoint_summary_hides_incomplete_secondary_scores_and_gains(disjoint_summary, capsys, metric):
    _, out, cli = disjoint_summary
    counts = _mark_incomplete_provenance(out, 'Qa', 1, legacy=False)
    selected = [*cli, '--metric', metric, '--only', 'Qa']
    assert L.main(selected) == 0
    text = capsys.readouterr().out
    assert 'decision: KEEP' in text and 'lang_macro_disjoint bpb' not in text
    assert L.main([*selected, '--json']) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert all(v is None for v in row['lang_macro_disjoint_bpb'].values())
    assert row['decision']['metric_gain'].get('lang_macro_disjoint') is None
    assert row['decision']['lang_deltas']['gains']['python'] == pytest.approx(0.1)

    assert L.main([*selected, '--allow-incomplete-provenance', '--json']) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row['decision']['metric_gain']['lang_macro_disjoint'] == pytest.approx(0.0625)
    assert row['lang_macro_disjoint_provenance'] == {
        'status': 'incomplete', 'overridden': True,
        'receipts': [{'rung': 'Qa', 'seed': 1, 'unknown_training_provenance': counts}],
    }


def test_review_disjoint_summary_only_ignores_unrelated_receipts(disjoint_summary, capsys):
    _, out, cli = disjoint_summary
    _mark_incomplete_provenance(out, 'Qa', 1, legacy=False)
    assert L.main([*cli, '--metric', 'lang_macro_disjoint', '--only', 'Q0', '--json']) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row['rung'] == 'Q0' and row['lang_macro_disjoint_bpb']['1'] == pytest.approx(1.65)


def _historical_receipts(out):
    from test_run_ladder import _pair
    _pair(out)
    for path in out.glob('*.json'):
        rec = json.loads(path.read_text(encoding='utf-8'))
        fp = {key: rec['data'][key] for key in ('manifest_sha256', 'tokenizer_json_sha256')}
        hashed = {k: v for k, v in L._hash_view(rec['spec']).items() if not (k == 'optim_opts' and not v)}
        payload = {'schema': L.RECEIPT_SCHEMA, 'spec': hashed, 'data': fp, 'device_type': 'cuda'}
        rec['spec_hash'] = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode('utf-8')).hexdigest()
        rec.pop('reuse_identity', None)
        path.write_text(json.dumps(rec), encoding='utf-8')


def test_review_historical_receipts_summarize_with_the_original_hash(tmp_path):
    from test_run_ladder import _doc
    out = tmp_path / 'runs'
    _historical_receipts(out)
    rows = {r['rung']: r for r in L.summarize(_doc(), out)}
    assert rows['Qa']['decision']['decision'].startswith('KEEP')


def test_review_cpu_receipt_records_actual_eager_scope_and_hashes_runtime_imports(tmp_path):
    from tokenizers import Tokenizer

    from test_run_ladder import make_data_dir, tiny_rungs_doc, write_lang_dir, SEQ, BATCH
    from orrery.formats import FILE_SEP
    from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir

    tok_dir = tmp_path / 'tokenizer'
    shutil.copytree(tiny_tokenizer_dir(), tok_dir)
    tok_path = tok_dir / 'tokenizer.json'
    tok = Tokenizer.from_file(str(tok_path))
    tok.add_special_tokens([FILE_SEP])
    tok.save(str(tok_path))
    data = make_data_dir(tmp_path, tok_dir)
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf-8'))
    for info in [manifest['shards']['val'], *manifest['shards']['train_shards']]:
        path = data / info['filename']
        tokens = np.fromfile(path, dtype='<u2') % (tok.get_vocab_size() - 1)
        tokens.tofile(path)
        info['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest['vocab_size'] = tok.get_vocab_size()
    (data / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    lang_dir = write_lang_dir(tmp_path, {'python': [{'repo': 'held/python', 'path': 'a.py', 'text': 'def a(): return 1'}]})
    rungs = tmp_path / 'rungs.json'
    rungs.write_text(json.dumps(tiny_rungs_doc({'compile_mode': 'blocks', 'tokens': SEQ * BATCH,
                                               'eval_points': 0, 'val_tokens': SEQ, 'heldout_lang_tokens': 500,
                                               'heldout_lang_dir': str(lang_dir)})), encoding='utf-8')
    out = tmp_path / 'receipts'
    imports = tmp_path / 'imported-sources.json'
    trace_imports = '''
import json
import runpy
import sys
import types
from pathlib import Path

report = Path(sys.argv[1])
sys.argv = sys.argv[2:]
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
finally:
    filenames = {vars(mod).get('__file__') for mod in tuple(sys.modules.values()) if isinstance(mod, types.ModuleType)}
    report.write_text(json.dumps(sorted(str(Path(name).resolve()) for name in filenames if name)), encoding='utf-8')
'''
    proc = subprocess.run([sys.executable, '-c', trace_imports, str(imports), str(L.HERE / 'run_ladder.py'),
                           '--rungs', str(rungs), '--data-dir', str(data), '--tokenizer-dir', str(tok_dir),
                           '--out-dir', str(out), '--device', 'cpu', '--no-verify'],
                          cwd=L.REPO_ROOT, env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                                               'PYTHONDONTWRITEBYTECODE': '1'},
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rec = json.loads(L.receipt_path(out, 'A', 1).read_text(encoding='utf-8'))
    assert rec['status'] == 'MEASURED', rec.get('error')
    assert rec['train']['compile_requested'] == 'blocks'
    assert rec['train']['compile_scope_requested'] == 'transformer-blocks'
    assert rec['train']['compile_scope'] == 'eager'
    assert rec['train']['compiled'] is False
    assert rec['final']['heldout_lang']['langs']['python']['docs_scored'] == 1
    listed = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'],
                                     cwd=L.REPO_ROOT, encoding='utf-8')
    project_sources = set(listed.split('\0'))
    paths = [Path(name) for name in json.loads(imports.read_text(encoding='utf-8'))]
    observed = {p.relative_to(L.REPO_ROOT).as_posix(): p for p in paths
                if p.is_relative_to(L.REPO_ROOT) and p.relative_to(L.REPO_ROOT).as_posix() in project_sources}
    assert {'orrery-zero/eval/run_e1_harness.py', 'orrery-zero/factory/build_multilang_shards.py',
            'orrery/train_lm.py'} <= observed.keys()
    recorded = rec['reuse_identity']['code_sha256']
    assert recorded == rec['git']['code_sha256']
    assert {rel: recorded.get(rel) for rel in observed} == {
        rel: hashlib.sha256(path.read_bytes()).hexdigest() for rel, path in observed.items()
    }


def test_review_reuse_hash_changes_for_code_with_language_eval_off(monkeypatch):
    monkeypatch.setattr(L, 'code_hashes', lambda: {'scorer': 'old'})
    before = L.spec_hash({'heldout_lang_dir': None}, {'manifest_sha256': 'm'}, 'cpu')
    monkeypatch.setattr(L, 'code_hashes', lambda: {'scorer': 'new'})
    assert L.spec_hash({'heldout_lang_dir': None}, {'manifest_sha256': 'm'}, 'cpu') != before


def test_review_heldout_receipt_hash_refreshes_between_contexts(tmp_path):
    from test_run_ladder import make_data_dir
    from orrery.tests.tokenizer_fixture import tiny_tokenizer_dir
    tok_dir = tiny_tokenizer_dir()
    data = make_data_dir(tmp_path, tok_dir)
    before = L.DataContext(data, tok_dir, verify=False).heldout_sha256
    heldout = data / 'heldout_repo_split.jsonl'
    with heldout.open('a', encoding='utf-8') as handle:
        handle.write('{"text":"changed"}\n')
    after = L.DataContext(data, tok_dir, verify=False).heldout_sha256
    assert before != after


def test_review_stale_historical_summary_is_offline(tmp_path, monkeypatch):
    from test_run_ladder import _doc
    out = tmp_path / 'receipts-only'
    _historical_receipts(out)

    def fail_live_access(*args, **kwargs):
        raise AssertionError('summary attempted to read live source or data')

    monkeypatch.setattr(L, 'evaluation_identity', fail_live_access)
    monkeypatch.setattr(L, '_sha256_file', fail_live_access)
    monkeypatch.setattr(L, 'discover_lang_heldout', fail_live_access)
    rows = {r['rung']: r for r in L.summarize(_doc({'Qa': {'muon_lr': 0.0031}}), out)}
    assert rows['Qa']['decision']['decision'] == 'STALE'
    assert 'muon_lr' in rows['Qa']['decision']['reason']
