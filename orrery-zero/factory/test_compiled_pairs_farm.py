"""Farm sandbox construction, isolation fail-closed behaviour, prototype selection and document building (no compiler needed)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from compiled_pairs import docbuilder as D  # noqa: E402
from compiled_pairs import farm as F  # noqa: E402
from compiled_pairs import prototype as P  # noqa: E402


def _argv(**kw):
    return F.sandbox_prefix(20, 2 << 30, Path("/host/in"), Path("/host/out"), kw.get("rust"))


def test_sandbox_prefix_isolates_everything_and_binds_only_toolchain_stubs_in_and_out():
    a = _argv()
    assert a[0] == "bwrap" and "--unshare-all" in a and "--die-with-parent" in a and "--clearenv" in a
    assert a[a.index("--cap-drop") + 1] == "ALL"
    binds = [(a[i], a[i + 1], a[i + 2]) for i in range(len(a) - 2) if a[i] in ("--ro-bind", "--bind")]
    assert ("--ro-bind", "/usr", "/usr") in binds
    assert ("--ro-bind", str(F.STUBS), "/stubs") in binds
    assert ("--ro-bind", str(Path("/host/in")), "/in") in binds
    assert ("--bind", str(Path("/host/out")), "/out") in binds
    assert len(binds) == 4  # nothing else from the host, in particular no /home, /mnt, /run, /etc
    for forbidden in ("/home", "/mnt", "/run", "/etc", "/root", "/var"):
        assert not any(b[1] == forbidden or b[2] == forbidden for b in binds)
    assert "--tmpfs" in a and a[a.index("--tmpfs") + 1] == "/tmp"
    tail = a[a.index("--") + 1:]
    assert tail[0] == "prlimit" and "--as=2147483648" in tail and tail[-4:] == ["timeout", "-k", "2", "20"]


def test_sandbox_prefix_binds_rust_sysroot_read_only_at_opt_rust():
    a = _argv(rust="/some/sysroot")
    assert ("--ro-bind", "/some/sysroot", "/opt/rust") in [(a[i], a[i + 1], a[i + 2]) for i in range(len(a) - 2)]


def test_check_isolation_fails_closed_without_bwrap(monkeypatch):
    monkeypatch.setattr(F.shutil, "which", lambda name: None)
    with pytest.raises(F.FarmError, match="bwrap is not installed"):
        F.check_isolation()


def _fake_isolation(monkeypatch, replies):
    """replies: successive (rc, stdout, stderr) answers of _spawn: [filtered probe, unfiltered control, network probe]."""
    monkeypatch.setattr(F.shutil, "which", lambda name: "/usr/bin/bwrap")
    monkeypatch.setattr(F, "_seccomp_memfd", lambda: os.open(os.devnull, os.O_RDONLY))
    it = iter(replies)
    monkeypatch.setattr(F, "_spawn", lambda argv, stdin, timeout, pass_fds=(): next(it))


NET_OK = b"Inter-|\n face |\n    lo: 0\n"


def test_check_isolation_fails_when_a_probe_finds_a_host_path_or_a_nic(monkeypatch):
    _fake_isolation(monkeypatch, [(1, b"", b"test failed")])
    with pytest.raises(F.FarmError, match="probe failed"):
        F.check_isolation()
    _fake_isolation(monkeypatch, [(0, b"", b""), (0, b"", b""), (0, b"Inter-|\n face |\n    lo: 0\n  eth0: 5\n", b"")])
    with pytest.raises(F.FarmError, match="not isolated"):
        F.check_isolation()
    _fake_isolation(monkeypatch, [(0, b"", b""), (0, b"", b""), (0, NET_OK, b"")])
    F.check_isolation()  # a clean probe passes


def test_check_isolation_requires_the_seccomp_control_to_work_without_the_filter(monkeypatch):
    # filtered probe passes, but the unfiltered control also fails: the check proves nothing, so it must refuse
    _fake_isolation(monkeypatch, [(0, b"", b""), (1, b"", b"unshare: denied")])
    with pytest.raises(F.FarmError, match="cannot verify the seccomp filter"):
        F.check_isolation()


def test_isolation_probe_asserts_unshare_fails_wsl_dir_empty_and_filter_is_passed():
    assert "/usr/lib/wsl" in F.EMPTY_IN_SANDBOX
    argv = F.sandbox_prefix(20, 2 << 30, Path("/host/in"), Path("/host/out"), None, 7)
    assert argv[argv.index("--seccomp") + 1] == "7"
    assert "--seccomp" not in _argv()


def test_sandbox_sets_source_date_epoch_and_masks_usr_lib_wsl(monkeypatch):
    monkeypatch.setattr(F, "_wsl_dir_present", lambda: True)
    argv = _argv()
    i = argv.index("SOURCE_DATE_EPOCH")
    assert argv[i + 1] == "0"
    assert argv.index("--tmpfs") < len(argv) and argv[argv.index("/usr/lib/wsl") - 1] == "--tmpfs"
    assert argv.index("/usr/lib/wsl") > argv.index("/usr")  # tmpfs goes after the /usr bind
    monkeypatch.setattr(F, "_wsl_dir_present", lambda: False)
    assert "/usr/lib/wsl" not in _argv()


def test_asm_compiles_cap_the_error_count():
    gcc = F.c_cmd("gcc", "x86_64", "c", "O2", "a.c", "o.s", "asm")
    clang = F.c_cmd("clang", "x86_64", "c", "O2", "a.c", "o.s", "asm")
    assert "-fmax-errors=20" in gcc and "-ferror-limit=20" in clang


def test_max_workers_cap_is_configurable():
    assert F.max_workers(14) == 3
    assert F.max_workers(14, 56 << 30) == 14
    assert F.max_workers(0) == 1


def test_bpf_filter_denies_namespace_and_attack_surface_syscalls_and_allows_ordinary_ones():
    from compiled_pairs import bpf_filter as B
    for arch, nums in B.SYSCALLS.items():
        prog = B.build_filter(arch)
        assert len(prog) % 8 == 0
        for name in ("unshare", "setns", "mount", "umount2", "pivot_root", "ptrace", "bpf", "userfaultfd", "keyctl", "add_key",
                     "request_key", "perf_event_open", "io_uring_setup", "io_uring_enter", "io_uring_register"):
            assert B.simulate(prog, arch, nums[name]) == B.RET_ERRNO | B.EPERM, (arch, name)
        assert B.simulate(prog, arch, nums["clone"], (0x11,)) == B.RET_ALLOW          # fork-style clone
        assert B.simulate(prog, arch, nums["clone"], (0x10000000,)) == B.RET_ERRNO | B.EPERM   # CLONE_NEWUSER
        assert B.simulate(prog, arch, nums["clone"], (0x00020000,)) == B.RET_ERRNO | B.EPERM   # CLONE_NEWNS
        assert B.simulate(prog, arch, nums["clone3"]) == B.RET_ERRNO | B.ENOSYS
        assert B.simulate(prog, arch, 0) == B.RET_ALLOW and B.simulate(prog, arch, 1) == B.RET_ALLOW


def test_bpf_filter_kills_x32_abi_numbers_on_x86_64():
    from compiled_pairs import bpf_filter as B
    prog = B.build_filter("x86_64")
    n = B.SYSCALLS["x86_64"]
    for name in ("unshare", "clone", "mount", "bpf", "clone3"):
        assert B.simulate(prog, "x86_64", B.X32_SYSCALL_BIT | n[name], (0x10000000,)) == B.RET_KILL, name
    assert B.simulate(prog, "x86_64", B.X32_SYSCALL_BIT | 39) == B.RET_KILL  # any x32 number, not just listed ones
    assert B.simulate(prog, "x86_64", 39) == B.RET_ALLOW


@pytest.mark.skipif(sys.platform == "win32", reason="farm runs on Linux (selectors on pipes)")
def test_spawn_caps_captured_stderr_and_kills_an_output_bomb():
    py = sys.executable
    rc, out, err = F._spawn([py, "-c", "import sys; sys.stderr.write('e'*1000000)"], None, 30)
    assert rc == 0 and len(err) == F.STDERR_CAP
    rc, out, err = F._spawn([py, "-c", "import sys\nwhile True: sys.stderr.write('e'*65536)"], None, 60)
    assert rc == 125 and len(err) <= F.STDERR_CAP


def test_probe_command_lists_wsl_interop_and_windows_drive_locations():
    assert "/run" in F.FORBIDDEN_IN_SANDBOX and "/mnt" in F.FORBIDDEN_IN_SANDBOX and "/home" in F.FORBIDDEN_IN_SANDBOX


def test_compile_commands_remap_the_sandbox_path_and_use_only_sandbox_paths():
    c = F.c_cmd("gcc", "x86_64", "c", "O2", "a.c", "o.s", "asm")
    assert "-ffile-prefix-map=/in=." in c and "/in/a.c" in c and "/out/o.s" in c and "/stubs" in c
    k = F.c_cmd("clang", "aarch64", "c", "Os", "a.c", None, "check")
    assert "--target=aarch64-linux-gnu" in k and "-fsyntax-only" in k and "-fcf-protection=none" not in k
    r = F.rust_cmd("O2", "a.rs", "o.s", "asm", "lib", legacy_mangling=True)
    assert r[0] == "/opt/rust/bin/rustc" and "--remap-path-prefix" in r and r[r.index("--remap-path-prefix") + 1] == "/in=."
    assert "symbol-mangling-version=legacy" in r and r[-1] == "/in/a.rs"
    for cmd in (c, k, r):
        assert not any(("/tmp/farm_" in x or "/home" in x or "/mnt" in x) for x in cmd)


def test_workers_are_capped_so_total_address_space_stays_under_12_gib():
    biggest = max(v["as_bytes"] for v in F.LIMITS.values())
    for req in (1, 3, 8, 64):
        assert F.max_workers(req) * biggest <= F.MAX_TOTAL_AS or F.max_workers(req) == 1
    assert F.max_workers(3) == 3 and F.max_workers(100) == 3


def test_a_failing_unit_does_not_abort_the_farm(monkeypatch):
    monkeypatch.setattr(F, "process_unit", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    out = F._safe_process({"id": "u1", "lang": "c"}, None, False, {}, 8, 0)
    assert out["reject"] == "farm_error:RuntimeError" and out["id"] == "u1"


def test_demangle_failure_is_contained(monkeypatch):
    def boom(*a, **k):
        raise F.subprocess.TimeoutExpired("c++filt", 1)
    monkeypatch.setattr(F, "run", boom)
    assert F._demangle("call _Z3fooi\n", Path("/i"), Path("/o")) == {}
    monkeypatch.setattr(F, "run", lambda *a, **k: (0, "foo(int)\n", "", 0.0))
    assert F._demangle("call _Z3fooi\n", Path("/i"), Path("/o")) == {"_Z3fooi": "foo(int)"}


# ----------------------------------------------------------------------------- selection and documents


C_OK = "#include <stdio.h>\nint add(int a, int b) {\n    return a + b;\n}\n" + "/* pad */\n" * 40


def test_selection_skips_heldout_repos_and_reads_only_what_it_is_given(tmp_path):
    rows = [{"text": C_OK + f"/* {i} */\n", "repo": r, "path": "x/a.c", "license": "permissive", "sha1": "0" * 40, "source": "t"}
            for i, r in enumerate(["Own/Train", "Held/Out", "held/OUT ", "other/ok"])]
    (tmp_path / "c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    picked, st = P.select_units(tmp_path, 10, 0, 0, 1, set(), frozenset({"held/out"}), min_bytes=100)
    assert sorted(u["repo"] for u in picked) == ["Own/Train", "other/ok"]
    assert st["heldout_repo_skipped"] == 2


def test_heldout_list_is_required(tmp_path):
    with pytest.raises(SystemExit):
        P.load_heldout_repos(tmp_path / "missing.json")
    (tmp_path / "e.json").write_text('{"repos": []}', encoding="utf-8")
    with pytest.raises(SystemExit):
        P.load_heldout_repos(tmp_path / "e.json")


def _result(text, asm_x86, mutations=()):
    return {"id": "c-000", "lang": "c", "repo": "o/r", "path": "a.c", "sha1": "1" * 40, "license": "permissive", "source": "t",
            "reject": None, "_text": text, "mutations": list(mutations),
            "variants": [{"arch": "x86_64", "compiler": "gcc", "opt": "O0", "ok": True, "asm": asm_x86, "demangle": {}},
                         {"arch": "x86_64", "compiler": "gcc", "opt": "O2", "ok": True, "asm": asm_x86, "demangle": {}}]}


SRC = "int add(int a, int b) {\n    return a + b;\n}\n"
ASM = "add:\n\t.cfi_startproc\n\tleal\t(%rdi,%rsi), %eax\n\tmovl\t%eax, %eax\n\tret\n\t.cfi_endproc\n"


def test_build_documents_tags_prototype_split_dedups_asm_and_builds_fix_docs():
    mut = {"kind": "missing_semicolon", "line": 2, "before": "", "after": "", "text": SRC.replace("a + b;", "a + b"),
           "diags": {"gcc": "a.c:2:16: error: expected ';' before '}' token"}, "compiled_anyway": []}
    docs, st = P.build_documents([_result(SRC, ASM, [mut])], lambda t: len(t), 0)
    kinds = sorted((d["meta"]["kind"], d["meta"].get("direction")) for d in docs)
    assert kinds == [("fix", None), ("pair", "source_to_asm")]  # O2 == O0 after cleaning, so no second variant and no reverse doc
    assert all(d["meta"]["split"] == "prototype_train" for d in docs)
    assert st["asm_dups_dropped"] == 1  # O0 and O2 assembly were identical after cleaning
    assert ".cfi" not in "".join(s["text"] for d in docs for s in d["segments"])


def test_build_documents_drops_a_document_that_shows_a_host_path():
    leaky = ASM + '.LC0:\n\t.string\t"/tmp/farm_ab12/in/a.c"\n'
    docs, st = P.build_documents([_result(SRC, leaky)], lambda t: len(t), 0)
    assert docs == [] and st["dropped_doc_error"] == {"host_path:/tmp/": 1}


def test_prototype_documents_cannot_be_sharded_and_train_documents_can():
    d = D.build_pair_doc({"repo": "o/r", "path": "a.c"}, SRC, [{"arch": "x86_64", "compiler": "gcc", "opt": "O2", "asm": "add:\n\tret\n"}],
                         lang="c", split=P.PROTOTYPE_SPLIT)
    assert d is not None
    with pytest.raises(D.ShardRefused):
        D.to_shard_segments(d)
    d["meta"]["split"] = "train"
    segs = D.to_shard_segments(d)
    assert segs[0].special_id == 14 and segs[2].supervised is False


class _FakeTok:
    """Stand-in for tokenizers.Tokenizer: records the encode_special_tokens switch and counts bytes or words."""
    def __init__(self):
        self.encode_special_tokens = False

    def encode(self, text, add_special_tokens=False):
        n = len(text) if self.encode_special_tokens else len(text.split())
        return type("E", (), {"ids": list(range(n))})()


def test_literal_counter_switches_special_matching_off_like_the_trainer():
    tok = _FakeTok()
    count = P.literal_counter(tok)
    assert tok.encode_special_tokens is True and count("ab cd") == 5
    with pytest.raises(TypeError):
        P.literal_counter(object())


@pytest.mark.skipif(not os.environ.get("ORRERY_DATA_DIR"), reason="needs the real tok32k_ml_v2 tokenizer (ORRERY_DATA_DIR)")
def test_real_tokenizer_counts_control_strings_as_bytes():
    count = P.make_token_counter(Path(os.environ["ORRERY_DATA_DIR"]) / "tok32k_ml_v2")
    assert count("<|im_start|>") > 1 and count("<eos>") > 1


def test_sandbox_has_neutral_hostname_no_proc_and_rust_uses_explicit_sysroot():
    a = _argv(rust="/".join(("", "home", "someone", ".rustup", "toolchains", "x")))
    assert a[a.index("--hostname") + 1] == "sandbox"
    assert "--proc" not in a
    assert a[a.index("LD_LIBRARY_PATH") + 1] == "/opt/rust/lib"
    r = F.rust_cmd("O2", "a.rs", "o.s", "asm", "lib")
    assert r[r.index("--sysroot") + 1] == "/opt/rust"
    assert "/opt/rust=/rustc" in r
    assert not any("someone" in x for x in r)


def test_stage_zeroes_source_mtime_and_stub_times(tmp_path):
    indir, _ = F._stage(tmp_path, "a.c", "int x;\n")
    st = (indir / "a.c").stat()
    assert st.st_mtime == 0 and st.st_atime == 0
    F.zero_stub_times()
    stubs = Path(F.__file__).resolve().parent / "stubs"
    assert all(p.stat().st_mtime == 0 for p in stubs.rglob("*") if p.is_file())


def test_output_capped_mutant_compile_is_not_used(monkeypatch):
    calls = {"n": 0}

    def fake_run(cmd, indir, outdir, lang, rs=None, stdin=None):
        calls["n"] += 1
        if indir.parent.name.startswith("m_"):
            return 125, "", "e" * 100 + "\nx.c:1:1: error: boom\n", 0.0
        if "-S" in cmd:
            (outdir / cmd[cmd.index("-o") + 1].rsplit("/", 1)[1]).write_text("\t.text\nf:\n\tret\n")
        return 0, "", "", 0.0

    monkeypatch.setattr(F, "run", fake_run)
    monkeypatch.setattr(F, "tool_path", lambda n: "/usr/bin/" + n)
    u = {"id": "u1", "lang": "c", "repo": "r", "path": "a.c", "sha1": "s", "license": "mit", "source": "t",
         "text": "/* " + "pad " * 80 + "*/\nint add(int a, int b) {\n    int c = a + b;\n    return c;\n}\n"
         "int twice(int a) {\n    int d = add(a, a);\n    return d;\n}\n"}
    res = F.process_unit(u, None, False, {"gcc": True, "clang": False}, 8, 0)
    assert res.get("reject") is None, res.get("reject")
    assert res["mutations"] == [] and res["mutants_rejected_static"] > 0


def test_bpf_filter_denies_syslog_and_non_unix_sockets():
    from compiled_pairs import bpf_filter as B
    for arch, nums in B.SYSCALLS.items():
        prog = B.build_filter(arch)
        assert B.simulate(prog, arch, nums["syslog"]) == B.RET_ERRNO | B.EPERM
        for name in ("socket", "socketpair"):
            assert B.simulate(prog, arch, nums[name], (1,)) == B.RET_ALLOW, (arch, name)  # AF_UNIX
            for fam in (2, 10, 16, 40):  # INET, INET6, NETLINK, VSOCK
                assert B.simulate(prog, arch, nums[name], (fam,)) == B.RET_ERRNO | B.EPERM, (arch, name, fam)
    assert B.SYSCALLS["x86_64"]["syslog"] == 103 and B.SYSCALLS["aarch64"]["syslog"] == 116
