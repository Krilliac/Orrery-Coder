"""Shared fixtures for the HF cloud launcher / ZeroGPU harvester test files.

The launcher refuses to copy files into a volume that does not keep a free-space margin
(``SNAPSHOT_FREE_SPACE_MARGIN_BYTES``).  Tests that are not about disk space must not fail
because the developer's system temp volume happens to be nearly full, so for the cloud test
modules listed below ``shutil.disk_usage`` reports at least ``_ASSUMED_FREE_BYTES`` free.
Tests that exercise the free-space refusal install their own ``disk_usage`` stub with
``monkeypatch``; that later patch wins over this one.
"""

from __future__ import annotations

import shutil
from collections import namedtuple

import pytest

_CLOUD_TEST_MODULES = frozenset(
    {
        "test_audit_cloud",
        "test_hf_cloud_calibration",
        "test_hf_pro_stream",
        "test_sec_data_fixes",
        "test_upload_containment",
        "test_zerogpu_bench",
    }
)
_ASSUMED_FREE_BYTES = 8 * 1024**3
_Usage = namedtuple("_Usage", "total used free")


@pytest.fixture(autouse=True)
def _cloud_tests_do_not_depend_on_the_temp_volume_free_space(request, monkeypatch):
    if request.module.__name__.rsplit(".", 1)[-1] not in _CLOUD_TEST_MODULES:
        yield
        return
    real = shutil.disk_usage

    def disk_usage(path):
        usage = real(path)
        free = max(int(usage.free), _ASSUMED_FREE_BYTES)
        return _Usage(max(int(usage.total), free), int(usage.used), free)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    yield
