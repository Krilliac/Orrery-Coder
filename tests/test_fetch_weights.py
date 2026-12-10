import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('fetch_weights', Path(__file__).parents[1] / 'fetch_weights.py')
fw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fw)


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(os.path.realpath(self.temp.name))  # the code resolves the root; Windows TEMP can be an 8.3 name
        self.folder = self.root / 'checkpoints' / 'dense-214m'
        self.folder.mkdir(parents=True)
        self.payload = b'verified shard bytes'
        self.name = 'model-00001-of-00001.safetensors'
        self.manifest = {'repo': 'Krilliac/Orrery-Coder', 'tag': 'weights-v1', 'files': [
            {'name': self.name, 'bytes': len(self.payload), 'sha256': hashlib.sha256(self.payload).hexdigest()}]}
        self.calls = []
        self.save()

    def save(self):
        (self.folder / 'weights.json').write_text(json.dumps(self.manifest), encoding='utf-8')

    def runner(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        self.assertEqual(argv[:5], ['gh', 'release', 'download', 'weights-v1', '--repo'])
        self.assertEqual(argv[5:8], ['Krilliac/Orrery-Coder', '--pattern', self.name])
        self.assertFalse(kwargs.get('shell', False))
        target = Path(argv[argv.index('--dir') + 1])
        self.assertEqual(list(target.iterdir()), [])
        (target / self.name).write_bytes(self.payload)
        return subprocess.CompletedProcess(argv, 0, '', '')

    def fetch(self, runner=None):
        return fw.fetch_weights('dense-214m', root=self.root, runner=runner or self.runner)

    def test_verified_download_and_existing_reuse(self):
        result = self.fetch()
        self.assertEqual(result, [self.folder / self.name])
        self.assertEqual(result[0].read_bytes(), self.payload)
        self.fetch()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), [self.name, 'weights.json'])

    def test_modified_existing_never_clobbered(self):
        dest = self.folder / self.name
        dest.write_bytes(b'user modified')
        with self.assertRaises(fw.FetchError): self.fetch()
        self.assertEqual(dest.read_bytes(), b'user modified')
        self.assertEqual(self.calls, [])

    def test_bad_size_or_hash_never_published(self):
        for key, value in [('bytes', 1), ('sha256', '0' * 64)]:
            with self.subTest(key=key):
                original = self.manifest['files'][0][key]
                self.manifest['files'][0][key] = value
                self.save()
                with self.assertRaises(fw.FetchError): self.fetch()
                self.assertFalse((self.folder / self.name).exists())
                self.assertFalse(any(p.name.startswith('.weights-') for p in self.folder.iterdir()))
                self.manifest['files'][0][key] = original

    def test_reject_unsafe_names_before_cli(self):
        for name in ['../evil.safetensors', '/evil.safetensors', r'C:\evil.safetensors',
                     '--evil.safetensors', '*.safetensors', 'model.bin', 'CON.safetensors',
                     'a:b.safetensors', 'a?.safetensors', '.hidden.safetensors', 'x\n.safetensors']:
            with self.subTest(name=name):
                self.manifest['files'][0]['name'] = name
                self.save()
                with self.assertRaises(fw.FetchError): self.fetch()
        self.assertEqual(self.calls, [])

    def test_reject_repo_name_tag_types_and_duplicates(self):
        for value in ['Other/Repo', 'krilliac/Orrery-Coder', 'Krilliac/Orrery-Coder --help']:
            self.manifest['repo'] = value; self.save()
            with self.assertRaises(fw.FetchError): self.fetch()
        self.manifest['repo'] = fw.REPOSITORY
        for value in ['', '--help', 'tag\nvalue', None]:
            self.manifest['tag'] = value; self.save()
            with self.assertRaises(fw.FetchError): self.fetch()
        self.manifest['tag'] = 'weights-v1'
        self.manifest['files'].append({**self.manifest['files'][0], 'name': self.name.replace('model', 'Model')})
        self.save()
        with self.assertRaises(fw.FetchError): self.fetch()
        self.assertEqual(self.calls, [])

    def test_checkpoint_traversal_rejected(self):
        for name in ['../dense-214m', 'x/y', '--help', 'C:\\x', '.', '']:
            with self.assertRaises(fw.FetchError): fw.fetch_weights(name, root=self.root, runner=self.runner)
        self.assertEqual(self.calls, [])

    def test_concurrent_new_file_preserved(self):
        def race(argv, **kwargs):
            result = self.runner(argv, **kwargs)
            (self.folder / self.name).write_bytes(b'concurrent user file')
            return result
        with self.assertRaises(fw.FetchError): self.fetch(race)
        self.assertEqual((self.folder / self.name).read_bytes(), b'concurrent user file')

    def test_cli_failure_redacts_output(self):
        def fail(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 1, 'SECRET_TOKEN', 'SECRET_TOKEN')
        with self.assertRaises(fw.FetchError) as error: self.fetch(fail)
        self.assertNotIn('SECRET_TOKEN', str(error.exception))
        self.assertFalse((self.folder / self.name).exists())

    def test_cli_timeout_redacts_output(self):
        def fail(argv, **kwargs):
            raise subprocess.TimeoutExpired(argv, 1, output='SECRET_TOKEN')
        with self.assertRaises(fw.FetchError) as error: self.fetch(fail)
        self.assertNotIn('SECRET_TOKEN', str(error.exception))

    def test_invalid_manifest_and_types(self):
        for change in [{'files': []}, {'files': 'bad'}, {'files': [{'name': self.name, 'bytes': True, 'sha256': 'a'*64}]},
                       {'files': [{'name': self.name, 'bytes': 12, 'sha256': 'not-a-hash'}]}]:
            saved = dict(self.manifest)
            self.manifest.update(change); self.save()
            with self.assertRaises(fw.FetchError): self.fetch()
            self.manifest = saved
        (self.folder / 'weights.json').write_text('{"repo":"wrong","repo":"Krilliac/Orrery-Coder"}',encoding='utf-8')
        with self.assertRaises(fw.FetchError): self.fetch()
        self.assertEqual(self.calls, [])

    def test_symlink_existing_refused(self):
        target = self.root / 'external.safetensors'; target.write_bytes(self.payload)
        try: (self.folder / self.name).symlink_to(target)
        except OSError: self.skipTest('symlink creation unavailable')
        with self.assertRaises(fw.FetchError): self.fetch()
        self.assertEqual(self.calls, [])

    def test_all_existing_files_preflight_before_any_download(self):
        second = {**self.manifest['files'][0], 'name': 'model-00002-of-00002.safetensors'}
        self.manifest['files'].append(second); self.save()
        (self.folder / second['name']).write_bytes(b'edited by user')
        with self.assertRaises(fw.FetchError): self.fetch()
        self.assertEqual(self.calls, [])
        self.assertFalse((self.folder / self.name).exists())

    def test_missing_exact_asset_and_no_atomic_publish_fallback(self):
        def empty(argv, **kwargs):
            return subprocess.CompletedProcess(argv, 0, b'', b'')
        with self.assertRaises(fw.FetchError): self.fetch(empty)
        self.assertFalse((self.folder / self.name).exists())
        with patch.object(fw.os, 'link', side_effect=OSError('unsupported')):
            with self.assertRaises(fw.FetchError): self.fetch()
        self.assertFalse((self.folder / self.name).exists())
        self.assertFalse(any(p.name.startswith('.weights-') for p in self.folder.iterdir()))

    def test_symlink_download_refused(self):
        target = self.root / 'external.safetensors'; target.write_bytes(self.payload)
        def linked(argv, **kwargs):
            folder = Path(argv[argv.index('--dir') + 1])
            try: (folder / self.name).symlink_to(target)
            except OSError: self.skipTest('symlink creation unavailable')
            return subprocess.CompletedProcess(argv, 0, b'', b'')
        with self.assertRaises(fw.FetchError): self.fetch(linked)
        self.assertFalse((self.folder / self.name).exists())
        self.assertEqual(target.read_bytes(), self.payload)


if __name__ == '__main__': unittest.main()
