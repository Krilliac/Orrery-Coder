"""pytest setup for the multilang eval tests: never read the machine's real exec isolation config.

``executors.run_program`` consults ``trusted_input_batching`` from the isolation config for untrusted input.  Without this
pin, a checkout whose ``exec_isolation.json`` enables VM reuse would make fixture-backend tests fail on that machine.
Tests that exercise the flag monkeypatch ``executors._backend_reuses_vm`` or set the config explicitly.
"""
from __future__ import annotations

import pytest

CONFIG_ENV = "ORRERY_EXEC_CONFIG"


@pytest.fixture(autouse=True)
def _pin_exec_config(monkeypatch, tmp_path_factory):
    monkeypatch.setenv(CONFIG_ENV, str(tmp_path_factory.getbasetemp() / "no-such-exec-isolation.json"))
