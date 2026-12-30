"""End-to-end checks for the E16-E18 offline corpus packers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.corpus import build_e16_jvm_packs as e16
from tools.corpus import build_e17_go_net_packs as e17
from tools.corpus import build_e18_dotnet_win_packs as e18
from tools.corpus import corpus_pack_e16_e18 as core


CORPUS_DIR = Path(core.__file__).resolve().parent
SCRIPTS = {
    "e16": (
        "build_e16_jvm_packs.py",
        "spring-projects/spring-framework",
        "Apache-2.0",
        "spring-core/src/main/java/org/example/Sample.java",
    ),
    "e17": (
        "build_e17_go_net_packs.py",
        "golang/go",
        "BSD-3-Clause",
        "src/net/http/client.go",
    ),
    "e18": (
        "build_e18_dotnet_win_packs.py",
        "dotnet/runtime",
        "MIT",
        "src/libraries/System.Net/src/System/Net/Client.cs",
    ),
}
REVISION = "a" * 40
RECEIPT = "b" * 64
SAFE_TEXT = "// SPDX-License-Identifier: {license}\npublic class SafeSample {{ public int Value = 42; }}\n"


@pytest.fixture
def work(tmp_path: Path) -> Path:
    return tmp_path


def row(expert: str, *, path: str | None = None, license_id: str | None = None, **updates):
    _, source_id, expected_license, default_path = SCRIPTS[expert]
    license_id = license_id or expected_license
    result = {
        "source_id": source_id,
        "source_path": path or default_path,
        "source_revision": REVISION,
        "license": license_id,
        "license_sha256": RECEIPT,
        "attribution": f"Contributors; https://github.com/{source_id}",
        "file_license_evidence": {
            "license": license_id,
            "license_sha256": RECEIPT,
            "reviewed": True,
        },
    }
    result.update(updates)
    return result


def prepare(work: Path, expert: str, records: list[dict], *, texts: dict[str, str] | None = None):
    root = work / "source"
    root.mkdir(parents=True, exist_ok=True)
    for record in records:
        relative = record["source_path"]
        if (
            ".." in Path(relative).parts
            or Path(relative).is_absolute()
            or relative.startswith("/")
            or Path(relative).suffix.lower() in {".pt", ".safetensors", ".gguf"}
        ):
            continue
        source = root / relative
        if texts is None or relative not in texts:
            _, _, expected_license, _ = SCRIPTS[expert]
            content = SAFE_TEXT.format(license=expected_license)
        else:
            content = texts[relative]
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(content, encoding="utf-8")
    manifest = work / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return root, manifest, work / "pack.jsonl"


def invoke(expert: str, root: Path, manifest: Path, output: Path, *extra: str):
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONDONTWRITEBYTECODE="1",
        ORRERY_DISABLE_MMAP="1",
    )
    command = [
        sys.executable, "-B", str(CORPUS_DIR / SCRIPTS[expert][0]),
        "--source-root", str(root), "--manifest", str(manifest),
        "--output", str(output), *extra,
    ]
    completed = subprocess.run(
        command,
        cwd=CORPUS_DIR,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    stats = json.loads(completed.stdout) if completed.stdout.strip().startswith("{") else None
    return completed, stats


@pytest.mark.parametrize("expert", SCRIPTS)
def test_dry_run_checks_files_without_writing(work, expert):
    root, manifest, output = prepare(work, expert, [row(expert)])
    result, stats = invoke(expert, root, manifest, output, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert stats["accepted"] == 1 and stats["rejected"] == 0
    assert stats["dry_run"] is True and stats["output_written"] is False
    assert not output.exists()
    assert not list(work.glob("*.tmp"))


@pytest.mark.parametrize("expert", SCRIPTS)
def test_pack_has_recipe_provenance_fields(work, expert):
    admitted = row(expert)
    root, manifest, output = prepare(work, expert, [admitted])
    result, stats = invoke(expert, root, manifest, output)
    assert result.returncode == 0, result.stderr
    assert stats["accepted"] == 1 and stats["output_written"] is True
    packed = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(packed) == 1
    assert set(packed[0]) == {
        "text", "source_id", "source_path", "source_revision",
        "license", "attribution", "file_license_evidence",
    }
    assert packed[0]["source_path"] == admitted["source_path"]
    assert packed[0]["file_license_evidence"] == admitted["file_license_evidence"]


@pytest.mark.parametrize("expert", SCRIPTS)
def test_copyleft_header_is_filtered(work, expert):
    candidate = row(expert)
    _, _, _, path = SCRIPTS[expert]
    root, manifest, output = prepare(
        work, expert, [candidate],
        texts={path: "// SPDX-License-Identifier: GPL-3.0-only\nclass Sample {}\n"},
    )
    result, stats = invoke(expert, root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1
    assert not output.exists()


def test_manifest_claim_cannot_override_source_license(work):
    candidate = row("e18", license_id="Apache-2.0")
    root, manifest, output = prepare(work, "e18", [candidate])
    result, stats = invoke("e18", root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


def test_secret_in_attribution_is_filtered_before_json_escaping(work):
    candidate = row("e18", attribution='password = "fixture_only_12345"')
    root, manifest, output = prepare(work, "e18", [candidate])
    result, stats = invoke("e18", root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


@pytest.mark.parametrize("bad_text", [
    "api_key = '0123456789abcdef01234567'\n",
    '"api_key": "secret_value_123456"\n',
    '"password": "my_password_1234"\n',
    '"secret": "my_secret_value_1"\n',
    '"access_token": "tok_1234567890"\n',
    "Token " + "hf_" + "a" * 24 + "\n",
    "Key " + "sk-proj-" + "A" * 24 + "\n",
    "-----BEGIN PRIVATE KEY-----\nprivate data\n",
    "-----BEGIN ENCRYPTED PRIVATE KEY-----\nprivate data\n",
    "// SPDX-License-Identifier: MIT\nstring p = \"" + "\\\\".join(("C" + ":", "Users", "alice", "secret")) + "\";\n",
    "// SPDX-License-Identifier: MIT\nstring p = \"" + "/".join(("", "home", "alice", "notes.txt")) + "\";\n",
    "// SPDX-License-Identifier: MIT\nstring p = \"" + "/".join(("", "Users", "bob", "doc.txt")) + "\";\n",
    "// SPDX-License-Identifier: MIT\nstring p = \"" + "/".join(("", "root", "secret.txt")) + "\";\n",
    "// SPDX-License-Identifier: MIT\nstring p = \"" + "\\\\" + "\\".join(("fileserver", "share", "doc.txt")) + "\";\n",
])
def test_secret_or_private_path_is_filtered(work, bad_text):
    candidate = row("e18")
    root, manifest, output = prepare(
        work, "e18", [candidate],
        texts={candidate["source_path"]: bad_text},
    )
    result, stats = invoke("e18", root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


@pytest.mark.parametrize("unsafe", [
    "../outside.cs", "/tmp/outside.cs", "src/libraries/model.gguf",
    "src/libraries/third_party/Bad.cs", "src/libraries/Benchmarks/Bad.cs",
    "src/libraries/Tests/Bad.cs",
])
def test_unsafe_or_excluded_paths_are_filtered_before_open(work, unsafe):
    candidate = row("e18", path=unsafe)
    root, manifest, output = prepare(work, "e18", [candidate])
    result, stats = invoke("e18", root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


def test_root_only_include_globs_reject_nested_subdirectories(work):
    assert core._matches("caddy.go", "*.go")
    assert not core._matches("unapproved/caddy.go", "*.go")
    nested = row("e17", source_id="caddyserver/caddy", license_id="Apache-2.0", path="unapproved/caddy.go")
    root, manifest, output = prepare(work, "e17", [nested])
    result, stats = invoke("e17", root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1
    assert stats["reasons"] == {"source_path_not_allowed": 1}


def test_uppercase_go_test_file_is_filtered(work):
    candidate = row("e17", path="src/net/http/CLIENT_TEST.GO")
    root, manifest, output = prepare(work, "e17", [candidate])
    result, stats = invoke("e17", root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


def test_forbidden_extension_never_reaches_source_open(work, monkeypatch, capsys):
    candidate = row("e18", path="src/libraries/model.gguf")
    root, manifest, output = prepare(work, "e18", [candidate])

    def forbidden_open(*_args, **_kwargs):
        raise AssertionError("forbidden source was opened")

    monkeypatch.setattr(core, "_read_source", forbidden_open)
    code = e18.main(["--source-root", str(root), "--manifest", str(manifest),
                     "--output", str(output), "--dry-run"])
    stats = json.loads(capsys.readouterr().out)
    assert code != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


def test_duplicate_text_is_filtered(work):
    first = row("e16")
    second = row("e16", path="spring-core/src/main/java/org/example/Other.java")
    root, manifest, output = prepare(work, "e16", [first, second])
    result, stats = invoke("e16", root, manifest, output)
    assert result.returncode == 0, result.stderr
    assert stats["accepted"] == 1 and stats["rejected"] == 1
    assert len(output.read_text(encoding="utf-8").splitlines()) == 1


def test_manifest_evidence_must_be_reviewed_and_pinned(work):
    candidate = row("e17", file_license_evidence={
        "license": "BSD-3-Clause", "license_sha256": RECEIPT, "reviewed": False,
    })
    root, manifest, output = prepare(work, "e17", [candidate])
    result, stats = invoke("e17", root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


def test_oversized_file_is_filtered(work):
    candidate = row("e18")
    root, manifest, output = prepare(
        work, "e18", [candidate],
        texts={candidate["source_path"]: "x" * (1_048_576 + 1)},
    )
    result, stats = invoke("e18", root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


def test_jsonl_expansion_does_not_exceed_downstream_record_limit(work):
    candidate = row("e18")
    root, manifest, output = prepare(
        work, "e18", [candidate],
        texts={candidate["source_path"]: "\t" * 1_048_575 + "x"},
    )
    result, stats = invoke("e18", root, manifest, output, "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


def test_eval_13gram_overlap_is_filtered(work):
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"
    candidate = row("e17")
    root, manifest, output = prepare(
        work, "e17", [candidate],
        texts={candidate["source_path"]: "// " + words + "\n"},
    )
    reference = work / "eval.txt"
    reference.write_text("held out " + words + " reference text", encoding="utf-8")
    result, stats = invoke("e17", root, manifest, output, "--eval-reference", str(reference), "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


def test_malformed_eval_jsonl_is_fatal(work):
    candidate = row("e17")
    root, manifest, output = prepare(work, "e17", [candidate])
    reference = work / "eval.jsonl"
    reference.write_text(
        "not JSONL with thirteen ordinary words one two three four five six seven eight\n",
        encoding="utf-8",
    )
    result, stats = invoke("e17", root, manifest, output, "--eval-reference", str(reference), "--dry-run")
    assert result.returncode != 0
    assert stats["complete"] is False and stats["accepted"] == 0


def test_eval_jsonl_escaped_newline_overlap_is_filtered(work):
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"
    candidate = row("e17")
    root, manifest, output = prepare(
        work, "e17", [candidate],
        texts={candidate["source_path"]: "// " + words + "\n"},
    )
    reference = work / "eval.jsonl"
    reference.write_text(
        json.dumps({"text": words.replace("golf hotel", "golf\nhotel")}) + "\n",
        encoding="utf-8",
    )
    result, stats = invoke("e17", root, manifest, output, "--eval-reference", str(reference), "--dry-run")
    assert result.returncode != 0
    assert stats["accepted"] == 0 and stats["rejected"] == 1


def test_malformed_manifest_preserves_existing_output(work):
    candidate = row("e16")
    root, manifest, output = prepare(work, "e16", [candidate])
    manifest.write_text(json.dumps(candidate) + "\nnot-json\n", encoding="utf-8")
    output.write_text("existing good output\n", encoding="utf-8")
    result, stats = invoke("e16", root, manifest, output)
    assert result.returncode != 0
    assert stats["complete"] is False
    assert output.read_text(encoding="utf-8") == "existing good output\n"


def test_preflight_rejects_traversal_unc_weights_symlinks_and_junctions(work, capsys, monkeypatch):
    candidate = row("e18")
    root, manifest, output = prepare(work, "e18", [candidate])
    sub = work / "sub"
    sub.mkdir()

    for bad_manifest in (
        str(sub) + os.sep + ".." + os.sep + "manifest.jsonl",
        "//fileserver/share/manifest.jsonl",
        "\\\\fileserver/share\\manifest.jsonl",
        str(work / "weights.safetensors.jsonl"),
    ):
        assert e18.main(["--source-root", str(root), "--manifest", bad_manifest,
                         "--output", str(output), "--dry-run"]) == 2
        capsys.readouterr()

    weight_dir = work / "dir.gguf"
    weight_dir.mkdir()
    weight_manifest = weight_dir / "manifest.jsonl"
    weight_manifest.write_bytes(manifest.read_bytes())
    assert e18.main(["--source-root", str(root), "--manifest", str(weight_manifest),
                     "--output", str(output), "--dry-run"]) == 2
    capsys.readouterr()

    for bad_out in (
        str(sub) + os.sep + ".." + os.sep + "out.jsonl",
        "//fileserver/share/out.jsonl",
        str(work / "missing_parent" / "pack.jsonl"),
        str(work / "out.safetensors.jsonl"),
        str(weight_dir / "pack.jsonl"),
    ):
        assert e18.main(["--source-root", str(root), "--manifest", str(manifest),
                         "--output", bad_out, "--dry-run"]) == 2
        capsys.readouterr()

    if os.name == "nt":
        junc = work / "junction_dir"
        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junc), str(root)],
            capture_output=True, text=True, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.returncode == 0, proc.stderr
        try:
            assert e18.main(["--source-root", str(junc), "--manifest", str(manifest),
                             "--output", str(output), "--dry-run"]) == 2
            capsys.readouterr()
            assert e18.main(["--source-root", str(root), "--manifest", str(manifest),
                             "--output", str(junc / "pack.jsonl"), "--dry-run"]) == 2
            capsys.readouterr()
        finally:
            os.rmdir(junc)

    sym_dir = work / "sym_dir"
    try:
        os.symlink(root, sym_dir, target_is_directory=True)
        has_sym = True
    except OSError:
        has_sym = False
    if has_sym:
        assert e18.main(["--source-root", str(sym_dir), "--manifest", str(manifest),
                         "--output", str(output), "--dry-run"]) == 2
        capsys.readouterr()
    else:
        orig = core._is_link_or_reparse
        monkeypatch.setattr(core, "_is_link_or_reparse", lambda p: p == sub or orig(p))
        assert e18.main(["--source-root", str(root), "--manifest", str(manifest),
                         "--output", str(sub / "pack.jsonl"), "--dry-run"]) == 2
        capsys.readouterr()


def test_committed_wave3_recipes_wire_cleanly(work, capsys):
    for expert_name, mod in (("e16", e16), ("e17", e17), ("e18", e18)):
        recipe_path = core.default_recipe_path(expert_name)
        assert recipe_path.is_file()
        root, manifest, output = prepare(work / expert_name, expert_name, [row(expert_name)])
        assert mod.main([
            "--source-root", str(root),
            "--manifest", str(manifest),
            "--recipe", str(recipe_path),
            "--output", str(output),
            "--dry-run",
        ]) == 0
        stats = json.loads(capsys.readouterr().out)
        assert stats["accepted"] == 1


def test_cli_help_has_dry_run_option():
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONDONTWRITEBYTECODE="1",
        ORRERY_DISABLE_MMAP="1",
    )
    for script, *_ in SCRIPTS.values():
        result = subprocess.run(
            [sys.executable, "-B", str(CORPUS_DIR / script), "--help"],
            cwd=CORPUS_DIR,
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert result.returncode == 0
        assert "--dry-run" in result.stdout
