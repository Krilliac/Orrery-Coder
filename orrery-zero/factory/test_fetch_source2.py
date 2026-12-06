"""Offline tests for the codeparrot/github-code-clean second-source adapter (no network)."""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_multilang_corpus as fm  # noqa: E402

SHA1 = "1" * 40
SHA2 = "2" * 40
SHA3 = "3" * 40


def sample_code(tag: int) -> str:
    return (
        f"def compute_{tag}(value):\n"
        f"    total = value + {tag}\n"
        f"    return total * {tag + 3}\n"
    )


def gh_table(rows, *, include_language: bool = True):
    """Build a github-code-clean fixture table.

    rows: (code, language_or_none, license, repo, path).
    """
    cols = {
        "code": [r[0] for r in rows],
        "repo_name": [r[3] for r in rows],
        "path": [r[4] for r in rows],
        "license": [r[2] for r in rows],
        "size": [len(r[0]) for r in rows],
    }
    if include_language:
        cols["language"] = [r[1] for r in rows]
    return pa.table(cols)


def sc_table(rows):
    """Build a starcoderdata fixture table from (content, repo, path) tuples."""
    return pa.table({
        "content": [r[0] for r in rows],
        "max_stars_repo_name": [r[1] for r in rows],
        "max_stars_repo_path": [r[2] for r in rows],
    })


def write_parquet(path: Path, table) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, row_group_size=4)
    return path


def make_local_fetch_factory(src_root: Path, single_parquet: Path | None = None):
    """Offline fetch_factory that copies a local fixture parquet into tmp_dir."""
    def factory(adapter, tmp_dir, out_dir, min_free):
        def fetch(unit):
            _, filename, _ = unit
            dst = fm._download_path(tmp_dir, filename)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = single_parquet if single_parquet is not None else (src_root / filename)
            shutil.copy(src, dst)
            return dst
        return fetch
    return factory


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_source2_schema_docstring_and_adapter_contract():
    assert isinstance(fm.GITHUB, fm.GithubCodeCleanAdapter)
    assert isinstance(fm.GITHUB, fm.Adapter)
    assert fm.GITHUB.name == "github-code-clean"
    assert fm.GITHUB.repo_id == "codeparrot/github-code-clean"
    assert fm.GITHUB.license_filter is True

    doc = fm.GITHUB.__doc__ or ""
    for expected in (
        "codeparrot/github-code-clean",
        "README.md",
        "github-code-clean.py",
        "code",
        "repo_name",
        "path",
        "language",
        "license",
        "880",
        "ALLOWED_LICENSES",
    ):
        assert expected in doc, f"missing {expected!r} in GITHUB schema docstring"

    # Accepts explicit language column AND raw shards where language is derived from path.
    explicit = fm.GITHUB.resolve_columns(["code", "repo_name", "path", "language", "license", "size"])
    assert explicit == {"text": "code", "repo": "repo_name", "path": "path", "language": "language", "license": "license"}
    path_only = fm.GITHUB.resolve_columns(["code", "repo_name", "path", "license", "size"])
    assert path_only["language"] is None and path_only["path"] == "path"

    # Fails closed when license is missing or when both language and path are missing.
    with pytest.raises(fm.SchemaError, match="license"):
        fm.GITHUB.resolve_columns(["code", "repo_name", "path", "language"])
    with pytest.raises(fm.SchemaError, match="language"):
        fm.GITHUB.resolve_columns(["code", "repo_name", "license"])


def test_source2_license_filtering_allowed_disallowed_missing(tmp_path):
    allowed_inputs = [
        "mit",
        " Apache-2.0 ",
        "bsd-2-clause",
        "BSD-3-Clause",
        "isc",
        "unlicense",
        "cc0-1.0",
    ]
    disallowed_inputs = [
        "gpl-3.0",
        "gpl-2.0",
        "lgpl-2.1",
        "agpl-3.0",
        "mpl-2.0",
        "epl-1.0",
        "artistic-2.0",
        "unknown-custom-license",
    ]
    missing_inputs = [None, "", "   "]

    rows = [
        (sample_code(i), "Python", lic, f"org/repo{i}", f"src/f{i}.py")
        for i, lic in enumerate(allowed_inputs + disallowed_inputs + missing_inputs)
    ]
    shard = write_parquet(tmp_path / "fixtures" / "shard.parquet", gh_table(rows))
    qf = tmp_path / "quotas.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 10}}), encoding="utf-8")
    out = tmp_path / "out"
    dl = tmp_path / "dl"

    rc = fm.main(
        [
            "--source", "github-code-clean",
            "--revision", SHA2,
            "--out-dir", str(out),
            "--tmp-dir", str(dl),
            "--quotas", str(qf),
            "--max-shards", "1",
        ],
        fetch_factory=make_local_fetch_factory(tmp_path, single_parquet=shard),
    )
    assert rc == 0

    kept = read_jsonl(out / "python.jsonl")
    assert len(kept) == 7
    assert {r["license"] for r in kept} == set(fm.ALLOWED_LICENSES)
    assert all(r["source"] == "github-code-clean" for r in kept)
    assert all(r["revision"] == SHA2 for r in kept)

    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["stats"]["langs"]["python"]["dropped"]["license"] == len(disallowed_inputs) + len(missing_inputs)


def test_source2_language_mapping_explicit_and_path_fallback_with_unmapped(tmp_path):
    quotas, _ = fm.load_quotas(fm.DEFAULT_QUOTAS, None)
    assert set(quotas) == set(fm.CANONICAL_LANGS) and len(quotas) == 25

    # Part A: explicit language column covering all 25 canonical keys + unmapped labels.
    explicit_labels = [
        (" Python ", "python"), ("C", "c"), ("C++", "cpp"), ("C#", "csharp"),
        ("Java", "java"), ("JavaScript", "javascript"), ("TypeScript", "typescript"),
        ("GO", "go"), ("Rust", "rust"), ("SQL", "sql"), ("HTML", "html"), ("CSS", "css"),
        ("Shell", "shell"), ("PowerShell", "powershell"), ("Batchfile", "batch"),
        ("Makefile", "makefile"), ("Dockerfile", "dockerfile"), ("CMake", "cmake"),
        ("Markdown", "markdown"), ("PHP", "php"), ("Ruby", "ruby"), ("Lua", "lua"),
        ("YAML", "yaml"), ("JSON", "json"), ("Kotlin", "kotlin"),
    ]
    unmapped_labels = ["Haskell", "Assembly", "Visual Basic", None, ""]
    rows_a = [
        (sample_code(i), raw_lang, "mit", f"o/r{i}", f"f{i}.txt")
        for i, (raw_lang, _) in enumerate(explicit_labels)
    ] + [
        (sample_code(100 + i), raw_lang, "mit", f"o/u{i}", f"u{i}.txt")
        for i, raw_lang in enumerate(unmapped_labels)
    ]
    shard_a = write_parquet(tmp_path / "fixtures" / "explicit.parquet", gh_table(rows_a, include_language=True))
    out_a = tmp_path / "out_a"
    rc_a = fm.main(
        [
            "--source", "github-code-clean",
            "--revision", SHA2,
            "--out-dir", str(out_a),
            "--tmp-dir", str(tmp_path / "dl_a"),
            "--quotas", str(fm.DEFAULT_QUOTAS),
            "--max-shards", "1",
        ],
        fetch_factory=make_local_fetch_factory(tmp_path, single_parquet=shard_a),
    )
    assert rc_a == 0
    written_langs = {p.stem for p in out_a.glob("*.jsonl")}
    assert written_langs == set(fm.CANONICAL_LANGS)
    for _, canon in explicit_labels:
        rows = read_jsonl(out_a / f"{canon}.jsonl")
        assert len(rows) == 1
        assert rows[0]["source"] == "github-code-clean"
        assert rows[0]["revision"] == SHA2
        assert rows[0]["license"] == "mit"
    state_a = json.loads((out_a / "state.json").read_text(encoding="utf-8"))
    assert state_a["stats"]["langs"]["_unmapped"]["dropped"]["language_unmapped"] == len(unmapped_labels)

    # Part B: raw parquet without a language column (matching upstream github-code-clean.py).
    path_cases = [
        ("src/app.py", "python"),
        ("src/mod.c", "c"),
        ("src/mod.C", "cpp"),
        ("src/Prog.cs", "csharp"),
        ("cmd/main.go", "go"),
        ("scripts/build.bat", "batch"),
        ("scripts/deploy.ps1", "powershell"),
        ("docker/Dockerfile", "dockerfile"),
        ("Makefile", "makefile"),
        ("web/index.tsx", "typescript"),
    ]
    unmapped_paths = ["src/Main.hs", "src/math.f90", "docs/notes.txt", "", None]
    rows_b = [
        (sample_code(200 + i), None, "apache-2.0", f"o/p{i}", path)
        for i, (path, _) in enumerate(path_cases)
    ] + [
        (sample_code(300 + i), None, "apache-2.0", f"o/up{i}", path)
        for i, path in enumerate(unmapped_paths)
    ]
    shard_b = write_parquet(tmp_path / "fixtures" / "raw.parquet", gh_table(rows_b, include_language=False))
    out_b = tmp_path / "out_b"
    rc_b = fm.main(
        [
            "--source", "github-code-clean",
            "--revision", SHA2,
            "--out-dir", str(out_b),
            "--tmp-dir", str(tmp_path / "dl_b"),
            "--quotas", str(fm.DEFAULT_QUOTAS),
            "--max-shards", "1",
        ],
        fetch_factory=make_local_fetch_factory(tmp_path, single_parquet=shard_b),
    )
    assert rc_b == 0
    assert {p.stem for p in out_b.glob("*.jsonl")} == {canon for _, canon in path_cases}
    for _, canon in path_cases:
        rows = read_jsonl(out_b / f"{canon}.jsonl")
        assert len(rows) == 1 and rows[0]["revision"] == SHA2 and rows[0]["license"] == "apache-2.0"
    state_b = json.loads((out_b / "state.json").read_text(encoding="utf-8"))
    assert state_b["stats"]["langs"]["_unmapped"]["dropped"]["language_unmapped"] == len(unmapped_paths)


def test_source2_cross_source_dedup_loads_and_extends_state(tmp_path, monkeypatch):
    doc_exact = sample_code(10)
    doc_ws = sample_code(20)
    doc_ws_variant = doc_ws.replace("    ", "\t  ")  # collapses to identical whitespace under dedup_digest
    doc_new_1 = sample_code(30)
    doc_new_2 = sample_code(40)

    src_root = tmp_path / "src"
    write_parquet(
        src_root / "python/shard0.parquet",
        sc_table([(doc_exact, "sc/repo1", "a.py"), (doc_ws, "sc/repo2", "b.py")]),
    )
    gh_shard = write_parquet(
        tmp_path / "fixtures" / "gh0.parquet",
        gh_table([
            (doc_exact, "Python", "mit", "gh/dup1", "a.py"),
            (doc_ws_variant, "Python", "bsd-3-clause", "gh/dup2", "b.py"),
            (doc_new_1, "Python", "mit", "gh/new1", "c.py"),
            (doc_new_2, "Python", "apache-2.0", "gh/new2", "d.py"),
        ]),
    )

    qf = tmp_path / "quotas.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 10}}), encoding="utf-8")
    out = tmp_path / "out"
    dl = tmp_path / "dl"

    # Source 1: starcoderdata
    monkeypatch.setattr(fm, "_list_files", lambda adapter: ["python/shard0.parquet"])
    rc1 = fm.main(
        [
            "--source", "starcoderdata",
            "--revision", SHA1,
            "--out-dir", str(out),
            "--tmp-dir", str(dl),
            "--quotas", str(qf),
            "--max-shards", "1",
        ],
        fetch_factory=make_local_fetch_factory(src_root),
    )
    assert rc1 == 0
    assert (out / fm.State.DEDUP_NAME).stat().st_size == 2 * 20

    # Source 2: github-code-clean into the SAME out_dir loads and extends dedup_sha1.bin
    rc2 = fm.main(
        [
            "--source", "github-code-clean",
            "--revision", SHA2,
            "--out-dir", str(out),
            "--tmp-dir", str(dl),
            "--quotas", str(qf),
            "--max-shards", "1",
        ],
        fetch_factory=make_local_fetch_factory(tmp_path, single_parquet=gh_shard),
    )
    assert rc2 == 0

    rows = read_jsonl(out / "python.jsonl")
    assert len(rows) == 4
    sc_rows = [r for r in rows if r["source"] == "starcoderdata"]
    gh_rows = [r for r in rows if r["source"] == "github-code-clean"]
    assert len(sc_rows) == 2 and all(r["revision"] == SHA1 and r["license"] == "permissive" for r in sc_rows)
    assert len(gh_rows) == 2 and all(r["revision"] == SHA2 for r in gh_rows)
    assert {r["license"] for r in gh_rows} == {"mit", "apache-2.0"}
    assert {r["text"] for r in gh_rows} == {doc_new_1, doc_new_2}

    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["stats"]["langs"]["python"]["dropped"]["duplicate"] == 2
    assert state["dedup_committed_bytes"] == 4 * 20
    assert (out / fm.State.DEDUP_NAME).stat().st_size == 4 * 20
    assert state["source_identities"] == {
        "bigcode/starcoderdata": {"repo_id": "bigcode/starcoderdata", "revision": SHA1},
        "codeparrot/github-code-clean": {"repo_id": "codeparrot/github-code-clean", "revision": SHA2},
    }
    assert state["bytes_by_source"]["starcoderdata"] > 0
    assert state["bytes_by_source"]["github-code-clean"] > 0
    assert len(fm.State(out).seen) == 4

    # Resuming source 2 with a mismatched revision is still refused.
    with pytest.raises(ValueError, match="revision|identity"):
        fm.State(out, source_identity={"repo_id": "codeparrot/github-code-clean", "revision": SHA3})


def test_source2_revision_required_and_pinned(tmp_path):
    base = ["--source", "github-code-clean", "--out-dir", str(tmp_path / "o"), "--tmp-dir", str(tmp_path / "t")]
    for bad_args in (
        base,
        base + ["--revision", "main"],
        base + ["--revision", "a" * 39],
        base + ["--revision", "g" * 40],
        base + ["--revision", "A" * 40],
    ):
        with pytest.raises(SystemExit) as ei:
            fm.parse_args(bad_args)
        assert ei.value.code == 2

    parsed = fm.parse_args(base + ["--revision", SHA2])
    assert parsed.source == "github-code-clean"
    assert parsed.revision == SHA2

    pinned = copy.copy(fm.GITHUB)
    pinned.revision = SHA2
    planner = fm.Planner.for_github(0, adapter=pinned)
    assert planner.adapter.revision == SHA2

    unpinned = copy.copy(fm.GITHUB)
    unpinned.revision = None
    with pytest.raises(ValueError, match="40-character"):
        fm.make_hf_fetcher(unpinned, tmp_path / "dl", tmp_path / "out", 0)


def test_default_cli_behaviour_unchanged(tmp_path, monkeypatch):
    # Omitting --source (without --status) still fails argument parsing.
    with pytest.raises(SystemExit) as ei:
        fm.parse_args(["--revision", SHA1, "--out-dir", str(tmp_path / "o"), "--tmp-dir", str(tmp_path / "t")])
    assert ei.value.code == 2

    # --status still succeeds without --source or --revision.
    assert fm.main(["--status", "--out-dir", str(tmp_path / "none")]) == 0

    # Existing --source starcoderdata pipeline still works unchanged and records provenance.
    src_root = tmp_path / "src"
    write_parquet(src_root / "python/s0.parquet", sc_table([(sample_code(77), "sc/orig", "main.py")]))
    qf = tmp_path / "quotas.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 10}}), encoding="utf-8")
    out = tmp_path / "out"
    monkeypatch.setattr(fm, "_list_files", lambda adapter: ["python/s0.parquet"])

    rc = fm.main(
        [
            "--source", "starcoderdata",
            "--revision", SHA1,
            "--out-dir", str(out),
            "--tmp-dir", str(tmp_path / "dl"),
            "--quotas", str(qf),
            "--max-shards", "1",
        ],
        fetch_factory=make_local_fetch_factory(src_root),
    )
    assert rc == 0
    rows = read_jsonl(out / "python.jsonl")
    assert len(rows) == 1
    assert rows[0]["source"] == "starcoderdata"
    assert rows[0]["revision"] == SHA1
    assert rows[0]["license"] == "permissive"


def test_source2_secret_drop_and_pii_redaction(tmp_path):
    secrets = [
        "AWS_KEY = 'AKIA" + "B" * 16 + "'",
        "GH_TOKEN = 'ghp_" + "c2" * 18 + "'",
        "API_KEY = 'sk-" + "d" * 32 + "'",
        "-----BEGIN " + "PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSj",
        "path = '" + "/".join(("", "home", "fixture", "secret.py")) + "'",
    ]
    pii_code = (
        "# author: alice@example.org\n"
        "PUBLIC_V4 = '8.8.8.8'\n"
        "PUBLIC_V6 = '2001:db8:85a3::8a2e:370:7334'\n"
        "LOCAL_V4 = '192.168.1.5'\n"
        + sample_code(99)
    )
    rows = [
        (sample_code(i) + "\n" + sec + "\n", "Python", "mit", f"o/s{i}", f"s{i}.py")
        for i, sec in enumerate(secrets)
    ] + [
        (pii_code, "Python", "mit", "o/pii", "pii.py"),
    ]
    shard = write_parquet(tmp_path / "fixtures" / "sec.parquet", gh_table(rows))
    qf = tmp_path / "quotas.json"
    qf.write_text(json.dumps({"quotas_mb": {"python": 10}}), encoding="utf-8")
    out = tmp_path / "out"

    rc = fm.main(
        [
            "--source", "github-code-clean",
            "--revision", SHA2,
            "--out-dir", str(out),
            "--tmp-dir", str(tmp_path / "dl"),
            "--quotas", str(qf),
            "--max-shards", "1",
        ],
        fetch_factory=make_local_fetch_factory(tmp_path, single_parquet=shard),
    )
    assert rc == 0

    kept = read_jsonl(out / "python.jsonl")
    assert len(kept) == 1
    row = kept[0]
    assert row["source"] == "github-code-clean"
    assert row["revision"] == SHA2
    assert row["license"] == "mit"
    assert "alice@example.org" not in row["text"] and "<EMAIL>" in row["text"]
    assert "8.8.8.8" not in row["text"] and "2001:db8" not in row["text"]
    assert row["text"].count("<IP_ADDRESS>") == 2
    assert "192.168.1.5" in row["text"]

    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    st = state["stats"]["langs"]["python"]
    assert st["dropped"]["secret"] == len(secrets)
    assert st["redactions"] == {"email": 1, "ip": 2}


def test_source2_path_fallback_bounds_oversized_path_before_python(monkeypatch):
    class Column:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, index):
            raise AssertionError(f"over-limit column {self.name!r} reached Python")

    class Table:
        num_rows = 1

        def column(self, name):
            return Column(name)

    monkeypatch.setattr(pc, "cast", lambda column, dtype: column)
    monkeypatch.setattr(
        pc,
        "binary_length",
        lambda column: pa.array([fm.MAX_FILE_BYTES + 1 if column.name == "path" else 8]),
    )
    cols = fm.GITHUB.resolve_columns(["code", "repo_name", "path", "license"])
    assert cols["language"] is None
    rows = list(fm.GITHUB.iter_rows(Table(), cols, None))
    assert len(rows) == 1
    assert rows[0][0] is None
    assert fm.drop_reason(rows[0][1], "python") == "too_large"


def test_github_lang_from_path_matches_upstream_suffix_rule():
    # Upstream lang_from_name: case-sensitive name.endswith(ext) on the full path.
    f = fm.github_lang_from_path
    assert f("Dockerfile") == "Dockerfile"
    assert f("a/b/Dockerfile") == "Dockerfile"
    assert f("a/prod.Dockerfile") == "Dockerfile"
    assert f("a/prod.dockerfile") == "Dockerfile"
    assert f("Makefile") == "Makefile"
    assert f(r"a\Makefile") == "Makefile"
    assert f("a/GNUmakefile") is None
    assert f("a/x.py") == "Python" and f("a/x.C") == "C++" and f("a/x.c") == "C" and f("a/x.txt") is None
    assert "c48d40f9e70f0196f8236901ee35807f7d6c44c0" in (f.__doc__ or "")


def test_docstring_source_links_are_pinned():
    doc = fm.GITHUB.__doc__ or ""
    assert "/raw/main/" not in doc
    assert doc.count("/raw/c48d40f9e70f0196f8236901ee35807f7d6c44c0/") == 2
