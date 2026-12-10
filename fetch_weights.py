"""Fetch verified release shards using the existing authenticated gh CLI.

Usage: python fetch_weights.py dense-214m
Metadata/config/tokenizer files remain in checkpoints/<name>; downloaded weights
are published beside weights.json for ordinary local Hugging Face loading.
Requires Python 3.9+ and `gh auth login` (the downloader drives `gh release download` for Krilliac/Orrery-Coder).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

REPOSITORY = 'Krilliac/Orrery-Coder'
_CHECKPOINT = re.compile(r'[a-z0-9][a-z0-9-]{0,63}\Z')
_ASSET = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,180}\.safetensors\Z')
_TAG = re.compile(r'[A-Za-z0-9][A-Za-z0-9._/-]{0,127}\Z')
_SHA = re.compile(r'[a-fA-F0-9]{64}\Z')
_RESERVED = {'CON', 'PRN', 'AUX', 'NUL'} | {f'{kind}{n}' for kind in ('COM','LPT') for n in range(1,10)}


class FetchError(Exception):
    """A bounded, credential-free download or validation error."""


def _no_link(path):
    if path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction()):
        raise FetchError('Refusing a symbolic link or junction in the checkpoint layout.')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise FetchError('Duplicate keys in weights.json.')
        result[key] = value
    return result


def _manifest(folder):
    path = folder / 'weights.json'
    _no_link(path)
    try:
        with path.open('rb') as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise FetchError('weights.json exceeds the 1 MiB metadata limit.')
        data = json.loads(raw, object_pairs_hook=_unique_object)
    except (OSError, ValueError, UnicodeError) as exc:
        raise FetchError('Cannot read a valid weights.json for this checkpoint.') from exc
    if not isinstance(data, dict) or data.get('repo') != REPOSITORY:
        raise FetchError(f'Only releases from {REPOSITORY} are accepted.')
    tag = data.get('tag')
    if not isinstance(tag, str) or not _TAG.fullmatch(tag):
        raise FetchError('weights.json contains an invalid release tag.')
    files = data.get('files')
    if not isinstance(files, list) or not 1 <= len(files) <= 512:
        raise FetchError('weights.json must list one to 512 safetensors shards.')
    names, checked = set(), []
    for item in files:
        if not isinstance(item, dict):
            raise FetchError('Invalid shard metadata.')
        name, size, digest = item.get('name'), item.get('bytes'), item.get('sha256')
        if (not isinstance(name, str) or not _ASSET.fullmatch(name)
                or name.split('.')[0].upper() in _RESERVED or name.casefold() in names):
            raise FetchError('Shard names must be unique plain local safetensors filenames.')
        if type(size) is not int or size <= 0 or not isinstance(digest, str) or not _SHA.fullmatch(digest):
            raise FetchError('Each shard requires a positive byte count and a SHA256 digest.')
        names.add(name.casefold())
        checked.append({'name': name, 'bytes': size, 'sha256': digest.lower()})
    return tag, checked


def _verified(path, item):
    _no_link(path)
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != item['bytes']:
            return False
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest() == item['sha256']
    except OSError:
        return False


def fetch_weights(name, *, root=None, runner=None):
    """Return verified local shard paths without replacing any existing file.

    runner is injectable for offline tests; normal operation calls subprocess.run
    with an argument vector, never a shell. Existing authentication stays in gh.
    A same-filesystem hard link publishes the verified temporary file atomically
    and fails if a user file appeared concurrently. No replace/overwrite fallback
    is used on filesystems lacking hard-link support.
    """
    if not isinstance(name, str) or not _CHECKPOINT.fullmatch(name):
        raise FetchError('Checkpoint name must contain lowercase letters, digits and hyphens.')
    root = Path(__file__).resolve().parent if root is None else Path(root).resolve()
    checkpoints = root / 'checkpoints'
    folder = checkpoints / name
    _no_link(checkpoints)
    _no_link(folder)
    if not folder.is_dir():
        raise FetchError('Unknown checkpoint: no local checkpoint directory exists.')
    tag, files = _manifest(folder)
    # Check every existing destination before any download, preserving user work.
    missing = []
    for item in files:
        dest = folder / item['name']
        _no_link(dest)
        if dest.exists():
            if not _verified(dest, item):
                raise FetchError(f"Existing {item['name']} differs from its manifest; preserved unchanged.")
        else:
            missing.append(item)
    execute = subprocess.run if runner is None else runner
    for item in missing:
        _no_link(checkpoints)
        _no_link(folder)
        try:
            with tempfile.TemporaryDirectory(prefix='.weights-', dir=folder) as temporary:
                command = ['gh', 'release', 'download', tag, '--repo', REPOSITORY,
                    '--pattern', item['name'], '--dir', temporary]
                try:
                    result = execute(command, shell=False, capture_output=True,
                        check=False, timeout=900)
                except (OSError, subprocess.SubprocessError) as exc:
                    raise FetchError('GitHub CLI download failed or timed out; check gh installation and authentication.') from exc
                if result.returncode != 0:
                    raise FetchError('GitHub CLI download failed; check authentication, repository access and release availability.')
                downloaded = Path(temporary) / item['name']
                if not _verified(downloaded, item):
                    raise FetchError(f"Downloaded {item['name']} failed byte-count or SHA256 verification.")
                # Unlike replace/rename on POSIX, link never overwrites a destination.
                try:
                    os.link(downloaded, folder / item['name'])
                except FileExistsError as exc:
                    raise FetchError(f"Destination {item['name']} appeared during download; preserved unchanged.") from exc
                except OSError as exc:
                    raise FetchError('Atomic publication failed; existing files were not replaced. A hard-link-capable local filesystem is required.') from exc
        except OSError as exc:
            raise FetchError('Cannot create or clean the private temporary download directory.') from exc
    return [folder / item['name'] for item in files]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', help='Local checkpoint name, e.g. dense-214m or moe-1b')
    args = parser.parse_args(argv)
    try:
        paths = fetch_weights(args.checkpoint)
    except FetchError as exc:
        print(f'Weight download failed: {exc}', file=sys.stderr)
        return 1
    print(f'Verified {len(paths)} shard(s) in checkpoints/{args.checkpoint}.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
