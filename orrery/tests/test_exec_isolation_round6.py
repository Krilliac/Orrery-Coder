"""Round 6 of the isolation lane: key-file detection beyond PEM (UTF-16 text, RFC 4716, encrypted PKCS#8 and PKCS#12 in DER), every
``id_*`` name refused except an allowlist, the chunk-tail rule, the not-quiet counter and its summary, the sandbox-disk-volume warning,
and the runner's SeDebugPrivilege log. The quiesce rules themselves are in test_exec_isolation_round5.py. Fake layers only."""
from __future__ import annotations

import io
import json
import logging
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orrery.exec_isolation import mapping, wsb  # noqa: E402
from orrery.exec_isolation.guest import jobcore, winuser  # noqa: E402
from orrery.execution_guard import ExecutionRefused  # noqa: E402
from orrery.tests.exec_isolation_fakes import (ScriptedExecutor, echo_token_script, fake_home)  # noqa: E402,F401
from orrery.tests.test_exec_isolation_hardening import is_untrusted, make_session, run_py  # noqa: E402,F401
from orrery.tests.test_exec_isolation_round4 import CERT, KEY_BLOCK, elsewhere, tree  # noqa: E402
from orrery.tests.test_exec_isolation_round5 import _der  # noqa: E402

pytestmark = pytest.mark.usefixtures("fake_home")

RSA_OID = b"\x06\x09\x2a\x86\x48\x86\xf7\x0d\x01\x01\x01"  # rsaEncryption 1.2.840.113549.1.1.1
PBES2 = b"\x06\x09\x2a\x86\x48\x86\xf7\x0d\x01\x05\x0d"  # 1.2.840.113549.1.5.13
PKCS12_PBE = b"\x06\x0a\x2a\x86\x48\x86\xf7\x0d\x01\x0c\x01\x03"  # 1.2.840.113549.1.12.1.3
PEM_TEXT = "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu\n-----END RSA PRIVATE KEY-----\n"


def refused(root: Path, home: Path) -> None:
    with pytest.raises(ExecutionRefused, match="private key"):
        mapping.check_mapping_path(root, [], home=home)


# ====================================================================================================== S2: content scan
@pytest.mark.parametrize("suffix", [".pem", ".cer", ".crt", ".der", ".asc"])
@pytest.mark.parametrize("encoding,bom", [("utf-16-le", b"\xff\xfe"), ("utf-16-be", b"\xfe\xff"), ("utf-16-le", b""), ("utf-16-be", b"")])
def test_a_utf16_pem_key_is_found(tmp_path, suffix, encoding, bom):
    """PowerShell 5.1 ``Out-File`` and Notepad write UTF-16LE with a BOM; a header in either byte order, with or without BOM."""
    root = tree(tmp_path, {"k/key" + suffix: bom + PEM_TEXT.encode(encoding)})
    refused(root, elsewhere(tmp_path))


def test_a_utf16_key_after_a_long_utf16_chain_and_across_chunks_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(mapping, "SCAN_CHUNK", 300)
    text = ("# filler\n" * 80) + PEM_TEXT
    root = tree(tmp_path, {"k/key.pem": b"\xff\xfe" + text.encode("utf-16-le")})
    refused(root, elsewhere(tmp_path))
    clean = tree(tmp_path / "c", {"k/ok.pem": b"\xff\xfe" + ("# filler\n" * 80).encode("utf-16-le")})
    assert mapping.check_mapping_path(clean, [], home=elsewhere(tmp_path / "c")) == clean.resolve()


@pytest.mark.parametrize("header", [b"---- BEGIN SSH2 ENCRYPTED PRIVATE KEY ----\nSubject: me\n", b"---- BEGIN SSH2 PRIVATE KEY ----\n",
                                    b"----BEGIN SSH2 ENCRYPTED PRIVATE KEY----\n", b"-----BEGIN ENCRYPTED PRIVATE KEY-----\n"])
def test_an_rfc4716_private_key_is_found(tmp_path, header):
    root = tree(tmp_path, {"k/key.pem": b"# notes\n" + header + b"AAAA\n"})
    refused(root, elsewhere(tmp_path))


@pytest.mark.parametrize("rel", ["k/key.der", "k/key.cer", "k/key.crt", "k/key.pem"])
@pytest.mark.parametrize("oid", [PBES2, PKCS12_PBE])
def test_an_encrypted_pkcs8_der_key_is_found_by_its_pbe_oid(tmp_path, rel, oid):
    body = _der(b"\x30\x82\x00\x20" + oid + b"\x30\x00" + b"\x00" * 8)  # EncryptedPrivateKeyInfo { AlgorithmIdentifier { PBE OID ... } ... }
    refused(tree(tmp_path, {rel: body}), elsewhere(tmp_path))


@pytest.mark.parametrize("rel", ["k/store.cer", "k/store.der", "k/store.crt", "k/store.pem"])
def test_a_pkcs12_file_with_a_certificate_suffix_is_found(tmp_path, rel):
    body = _der(b"\x02\x01\x03\x30\x82\x00\x10\x06\x09\x2a\x86\x48\x86\xf7\x0d\x01\x07\x01")  # PFX { version 3, authSafe ... }
    refused(tree(tmp_path, {rel: body}), elsewhere(tmp_path))


def test_a_public_key_and_certificate_in_der_and_text_are_not_flagged(tmp_path):
    spki = _der(b"\x30\x0d" + RSA_OID + b"\x05\x00" + b"\x03\x82\x01\x0f\x00")  # SubjectPublicKeyInfo: SEQUENCE { SEQUENCE { rsaEncryption } ...
    cert = b"\x30\x82\x01\x0a\x30\x82\x00\xf0\xa0\x03\x02\x01\x02" + b"\x00" * 300
    root = tree(tmp_path, {"ssl/pub.der": spki, "ssl/pub.cer": spki, "ssl/ca.der": cert, "ssl/ca.pem": CERT,
                           "ssl/pub16.pem": b"\xff\xfe" + "-----BEGIN PUBLIC KEY-----\nMIIB\n-----END PUBLIC KEY-----\n".encode("utf-16-le"),
                           "ssl/cert16.crt": b"\xff\xfe" + "-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n".encode("utf-16-le")})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


def test_the_overlap_covers_the_longest_header_in_utf16_too():
    longest = len(b"-----BEGIN ") + 40 + len(b"PRIVATE KEY BLOCK -----")  # the pattern's upper bound is about 75 bytes
    assert mapping.SCAN_OVERLAP >= 2 * longest + 2 and mapping.SCAN_CHUNK > mapping.SCAN_OVERLAP


class _ShortReads:
    """A file whose read() returns at most ``step`` bytes, however many are asked for (legal for any file object)."""

    def __init__(self, data: bytes, step: int) -> None:
        self._io, self._step = io.BytesIO(data), step

    def read(self, size: int = -1) -> bytes:
        return self._io.read(min(size, self._step) if size > 0 else self._step)

    def seek(self, *args) -> int:
        return self._io.seek(*args)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


@pytest.mark.parametrize("step", [3, 7, 16])
def test_a_header_is_found_when_every_read_comes_back_short(tmp_path, monkeypatch, step):
    """tail = (tail + chunk)[-SCAN_OVERLAP:]: with ``chunk[-SCAN_OVERLAP:]`` a read shorter than the header would drop its start."""
    data = b"x" * 40 + b"-----BEGIN RSA PRIVATE KEY-----\nMII\n"
    monkeypatch.setattr(mapping, "open", lambda path, mode="r": _ShortReads(data, step), raising=False)
    assert mapping.contains_private_key("ignored") is True
    monkeypatch.setattr(mapping, "open", lambda path, mode="r": _ShortReads(b"x" * 200, step), raising=False)
    assert mapping.contains_private_key("ignored") is False


# ====================================================================================================== NIT: id_* allowlist
@pytest.mark.parametrize("name", ["id_work.2024", "id_corp.ssh", "id_rsa.old", "id_anything", "id_x.txt", "id_deploy.key", "id_ed25519"])
def test_every_id_name_is_refused_unless_allowlisted(tmp_path, name):
    root = tree(tmp_path, {"data/" + name: b"x"})
    with pytest.raises(ExecutionRefused):
        mapping.check_mapping_path(root, [], home=elsewhere(tmp_path))


def test_the_id_allowlist_is_only_the_msg_extension_and_does_not_touch_other_names(tmp_path):
    assert mapping._IDENTITY_ALLOWED_EXTENSIONS == frozenset({".msg"})
    root = tree(tmp_path, {"data/id_id.msg": b"x", "data/idea.txt": b"x", "data/valid_x": b"x", "data/identity.py": b"x"})
    assert mapping.check_mapping_path(root, [], home=elsewhere(tmp_path)) == root.resolve()


# ====================================================================================================== NIT: not-quiet counter
def test_not_quiet_samples_are_counted_in_the_summary_and_logged_at_close(make_session, caplog):
    class NotQuietExecutor(ScriptedExecutor):
        def quiesce(self):
            raise jobcore.NotQuiet()
    session, driver = make_session()
    assert session.summary()["not_quiet_samples"] == 0
    driver.executor = NotQuietExecutor(echo_token_script)
    assert is_untrusted(run_py(session))
    driver.executor = ScriptedExecutor(echo_token_script)
    assert is_untrusted(run_py(session)) is False  # the next sample runs normally: counted, no abort
    summary = session.summary()
    assert summary["not_quiet_samples"] == 1 and summary["boots"] >= 1 and "restarts" in summary
    with caplog.at_level(logging.WARNING, logger="orrery.exec_isolation"):
        session.close()
    assert any("could not be stopped" in r.getMessage() and "1 sample" in r.getMessage().replace("(s)", "") for r in caplog.records)


def test_no_warning_at_close_when_every_job_was_quiet(make_session, caplog):
    session, _ = make_session()
    assert run_py(session)[1].returncode == 0
    with caplog.at_level(logging.WARNING, logger="orrery.exec_isolation"):
        session.close()
    assert not [r for r in caplog.records if "could not be stopped" in r.getMessage()]


# ====================================================================================================== NIT: disk volume warning
def test_an_unknown_sandbox_disk_volume_is_warned_about_once_and_not_refused(make_session, monkeypatch, caplog):
    monkeypatch.setattr(wsb, "sandbox_disk_volume", lambda: None)
    session, _ = make_session()
    with caplog.at_level(logging.WARNING, logger="orrery.exec_isolation"):
        assert run_py(session)[1].returncode == 0
        assert run_py(session)[1].returncode == 0
    warnings = [r for r in caplog.records if "Windows Sandbox disk could not be found" in r.getMessage()]
    assert len(warnings) == 1  # once per session, however many jobs run
    session.close()


def test_a_known_sandbox_disk_volume_logs_no_warning(make_session, monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(wsb, "sandbox_disk_volume", lambda: tmp_path)
    session, _ = make_session()
    with caplog.at_level(logging.WARNING, logger="orrery.exec_isolation"):
        assert run_py(session)[1].returncode == 0
    assert not [r for r in caplog.records if "could not be found" in r.getMessage()]
    session.close()


# ====================================================================================================== B1: SeDebugPrivilege
@pytest.mark.skipif(os.name != "nt", reason="privileges are a Windows API")
def test_enabling_debug_privilege_returns_a_bool_and_never_raises():
    api = winuser.Win32UserApi()
    assert isinstance(api._enable_debug_privilege(), bool) and isinstance(api.debug_privilege, bool)


@pytest.mark.skipif(os.name != "nt", reason="win_runner binds ctypes.WinDLL")
@pytest.mark.parametrize("granted", [True, False])
def test_the_runner_logs_whether_it_got_debug_privilege(tmp_path, monkeypatch, granted):
    from orrery.exec_isolation.guest import win_runner
    exchange_dir = tmp_path / "exchange"
    (exchange_dir / "jobs").mkdir(parents=True)
    (exchange_dir / "stop").write_bytes(b"")  # the loop stops at once
    manager = types.SimpleNamespace(api=types.SimpleNamespace(debug_privilege=granted))
    monkeypatch.setattr(win_runner.exchange, "take_key", lambda path: b"k" * 32)
    monkeypatch.setattr(win_runner, "network_problems", lambda: [])
    monkeypatch.setattr(win_runner, "build_manager", lambda path: (manager, None))
    monkeypatch.setattr(win_runner.subprocess, "run", lambda *a, **k: None)  # the real code shuts the VM down
    assert win_runner.main(["runner", str(exchange_dir)]) == 0
    assert (exchange_dir / "runner.log").read_text() == f"debug_privilege={granted}\n"
    assert json.loads((exchange_dir / "ready.json").read_text())["job_user"] is True


# ====================================================================================================== docs
def test_the_readme_claims_exactly_what_the_scan_detects():
    text = (ROOT / "orrery-zero" / "exec_isolation" / "README.md").read_text(encoding="utf-8")
    for needle in ("UTF-16", "RFC 4716", "SSH2 ENCRYPTED PRIVATE KEY", "PBES2", "1.2.840.113549.1.12.1.1-6", "PKCS#12", "`.msg`",
                   "{pid: owner SID}", "SeDebugPrivilege", "runner.log", "not_quiet_samples", "once per session", "Not done"):
        assert needle in text, needle


@pytest.mark.skipif(os.name != "nt", reason="process tokens are a Windows API")
def test_the_real_owner_lookup_tells_gone_from_unreadable_from_ok():
    api = winuser.Win32UserApi()
    assert api._process_owner(os.getpid())[0] == "ok"
    assert api._process_owner(0x0FFFFFF4) == ("gone", None)  # no such process: OpenProcess says invalid parameter, the only way to be ignored
    assert api._process_owner(4)[0] in ("ok", "unreadable")  # the System process exists whether or not this token may read it: never "gone"
    assert 4 in api.list_processes() or api._process_owner(4)[0] == "gone"  # an existing process whose owner is unreadable stays listed
