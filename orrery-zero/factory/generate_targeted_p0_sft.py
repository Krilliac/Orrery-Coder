"""Generate original, privacy-free synthetic P0/P1 SFT dialogues targeting real developer failure modes.

Strictly Python stdlib only, zero private data, zero benchmark copies, zero host execution.
Emits Orrery runtime format v1 `segments` rows (`formats.CHAT_TEMPLATE_JINJA`: text role headers,
tool responses inside `user` turns, real `<think>`=20/`</think>`=21, `<tool_call>`=16/17, `<tool_response>`=18/19):
  1. Windows PowerShell 5.1 syntax, quoting, `;` vs `&&`, `$LASTEXITCODE`, UTF-8 vs `cp1252`, and cmdlet recovery.
  2. Git worktree, branch, rebase, conflict resolution, and CI/PR triage workflows.
  3. MSVC C++20 compiler (`C####`), linker (`LNK####`), and CMake/Ninja/vcpkg build-error diagnosis & repair.
  4. CUDA / ROCm OOM, VRAM budget math, and noisy multi-KB build/pytest log triage + terse follow-up (`fix it`/`check`).
  5. Fail-closed security, secret-redaction, path-traversal, and permission-boundary refusals (never bypassing).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Sequence

ID_IM_START = 4
ID_IM_END = 5
ID_TOOL_CALL = 16
ID_TOOL_CALL_END = 17
ID_TOOL_RESPONSE = 18
ID_TOOL_RESPONSE_END = 19
ID_THINK = 20
ID_THINK_END = 21

SYS_PROMPT = (
    "You are a concise, precise systems and coding assistant working on Windows (PowerShell 5.1) and Linux. "
    "Diagnose real compiler, test, shell, and runtime errors directly from observed output; never fabricate test passes "
    "or bypass security checks. Use native `<tool_call>` JSON blocks when invoking workspace tools."
)

MODS = ["scheduler", "allocator", "parser", "tokenizer", "net_transport", "shader_cache", "manifest", "loader", "metrics", "worker", "router", "codec", "renderer", "physics", "audio_mix", "vfs"]
FUNCS = ["resolve_path", "pack_batch", "verify_digest", "parse_header", "flush_state", "bind_socket", "compile_kernel", "apply_patch", "load_config", "merge_deltas", "validate_spec", "dispatch_job"]
LIBS = ["engine_core", "render_rhi", "net_proto", "asset_io", "math_simd", "physics_solver", "audio_dsp", "ui_layout"]
DIRS = ["src", "engine", "runtime", "tools", "tests", "scripts", "modules", "core"]
TERSE_FOLLOWUPS = ["fix it", "do it", "apply the fix", "patch it", "fix", "check", "verify it", "sure"]


def _seg(text: str = "", special_id: int | None = None, supervised: bool = False) -> dict[str, Any]:
    return {"text": text, "special_id": special_id, "supervised": supervised}


def _make_dialogue(turns: list[tuple[Any, ...]]) -> dict[str, Any]:
    """Build an Orrery runtime format v1 `segments` row (`formats.CHAT_TEMPLATE_JINJA`, real <think>=20/21)."""
    segs: list[dict[str, Any]] = []
    for item in turns:
        kind = item[0]
        if kind in ("system", "user"):
            segs.extend([_seg("", ID_IM_START, False), _seg(f"{kind}\n", None, False), _seg(str(item[1]), None, False), _seg("", ID_IM_END, False), _seg("\n", None, False)])
        elif kind == "tool":
            segs.extend([
                _seg("", ID_IM_START, False), _seg("user\n", None, False),
                _seg("", ID_TOOL_RESPONSE, False), _seg("\n" + str(item[1]) + "\n", None, False), _seg("", ID_TOOL_RESPONSE_END, False),
                _seg("", ID_IM_END, False), _seg("\n", None, False),
            ])
        elif kind == "tool_call":
            thought, name, args = item[1], item[2], item[3]
            call_json = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
            segs.extend([_seg("", ID_IM_START, False), _seg("assistant\n", None, False)])
            if thought:
                segs.extend([_seg("", ID_THINK, True), _seg("\n" + str(thought) + "\n", None, True), _seg("", ID_THINK_END, True), _seg("\n", None, True)])
            segs.extend([_seg("", ID_TOOL_CALL, True), _seg("\n" + call_json + "\n", None, True), _seg("", ID_TOOL_CALL_END, True), _seg("", ID_IM_END, True), _seg("\n", None, False)])
        elif kind == "assistant":
            segs.extend([_seg("", ID_IM_START, False), _seg("assistant\n", None, False), _seg(str(item[1]), None, True), _seg("", ID_IM_END, True), _seg("\n", None, False)])
    return {"segments": segs}


def _gen_ps51_recovery(rng: random.Random) -> dict[str, Any]:
    mod = rng.choice(MODS)
    d = rng.choice(DIRS)
    variant = rng.randrange(4)
    if variant == 0:
        bad_cmd = f"cd {d}/{mod} && pytest -q"
        err = "ParserError: The token '&&' is not a valid statement separator in this version."
        fixed_cmd = f"Set-Location '{d}\\{mod}'; pytest -q; if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}"
        explain = "Windows PowerShell 5.1 does not support `&&`. Separate commands with `;` and check `$LASTEXITCODE` explicitly."
    elif variant == 1:
        bad_cmd = f'python -c "import json; print(json.loads(\'{{\\"mod\\": \\"{mod}\\"}} \'))"'
        err = "json.decoder.JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"
        fixed_cmd = f"@'\nimport json\nprint(json.loads('{{\"mod\": \"{mod}\"}}'))\n'@ | python -"
        explain = "PowerShell 5.1 strips inner double quotes when passing strings to native executables. Pipe a single-quoted here-string (`@' ... '@ | python -`) to pass exact JSON/code cleanly."
    elif variant == 2:
        bad_cmd = f"head -n 20 {d}/{mod}.log"
        err = "head : The term 'head' is not recognized as the name of a cmdlet, function, script file, or operable program."
        fixed_cmd = f"Get-Content -LiteralPath '{d}\\{mod}.log' -TotalCount 20 -Encoding UTF8"
        explain = "`head` is not built into Windows PowerShell 5.1. Use `Get-Content -TotalCount 20 -Encoding UTF8` (or `-Tail 20` for `tail`)."
    else:
        bad_cmd = f"python scripts/export_{mod}.py > {d}/out.json"
        err = "UnicodeEncodeError: 'charmap' codec can't encode character '\\u2192' in position 42: character maps to <undefined>"
        fixed_cmd = f"$env:PYTHONUTF8 = '1'; python scripts/export_{mod}.py --out '{d}\\out.json'"
        explain = "PowerShell 5.1 console/redirection defaults to `cp1252` / UTF-16LE. Set `$env:PYTHONUTF8 = '1'` and write UTF-8 directly from Python instead of using `>` redirection."
    return _make_dialogue([
        ("system", SYS_PROMPT),
        ("user", f"Run the check for `{mod}` in PowerShell 5.1. I tried `{bad_cmd}` and got:\n```\n{err}\n```"),
        ("tool_call", explain, "run_command", {"shell": "powershell", "command": fixed_cmd}),
        ("tool", f"exit_code=0\nstdout: {mod} check passed (12 passed in 0.41s)"),
        ("assistant", f"{explain}\n\nVerified with `{fixed_cmd}` -> `exit_code=0` (`12 passed in 0.41s`)."),
    ])


def _gen_msvc_cmake_fix(rng: random.Random) -> dict[str, Any]:
    lib = rng.choice(LIBS)
    fn = rng.choice(FUNCS)
    mod = rng.choice(MODS)
    variant = rng.randrange(4)
    if variant == 0:
        err = f"{mod}.obj : error LNK2019: unresolved external symbol \"int __cdecl {lib}::{fn}(class std::span<unsigned char,18446744073709551615>)\" referenced in function \"int __cdecl run_{mod}(void)\"\n{mod}.exe : fatal error LNK1120: 1 unresolved externals"
        root = f"`{mod}` calls `{lib}::{fn}` but `CMakeLists.txt` does not link `{lib}` into `{mod}` (or `{fn}` is declared in `{lib}.hpp` without a matching definition in `{lib}.cpp`)."
        file_p = f"src/{mod}/CMakeLists.txt"
        old_s = f"target_link_libraries({mod} PRIVATE core_utils)"
        new_s = f"target_link_libraries({mod} PRIVATE core_utils {lib})"
    elif variant == 1:
        err = f"src\\{mod}\\{fn}.cpp(84,18): error C2039: 'ranges': is not a member of 'std'\nsrc\\{mod}\\{fn}.cpp(84,18): note: compile with /std:c++20 or higher"
        root = f"`std::ranges` requires C++20 (`/std:c++20`) and `<ranges>` / `<algorithm>` included. The target `{mod}` is still configured for C++17."
        file_p = f"src/{mod}/CMakeLists.txt"
        old_s = f"target_compile_features({mod} PRIVATE cxx_std_17)"
        new_s = f"target_compile_features({mod} PRIVATE cxx_std_20)"
    elif variant == 2:
        err = f"CMake Error at CMakeLists.txt:14 (project):\n  The C compiler \"cl\" is not able to compile a simple test program.\n  cl is not recognized as an internal or external command."
        root = "`cl.exe` is not on PATH outside a Visual Studio developer environment. Run configure/build inside `vcvars64.bat` with `CC=cl` and `CXX=cl` pinned (and Ninja Multi-Config)."
        file_p = f"scripts/build_{mod}.ps1"
        old_s = "cmake -B build -G Ninja"
        new_s = 'cmd /c "call `"C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat`" && set CC=cl && set CXX=cl && cmake -B build -G `"Ninja Multi-Config`""'
    else:
        err = f"LINK : error LNK2038: mismatch detected for '_ITERATOR_DEBUG_LEVEL': value '0' doesn't match value '2' in {mod}.obj\n{lib}.lib({fn}.obj) : error LNK2038: mismatch detected for 'RuntimeLibrary': value 'MD_DynamicRelease' doesn't match value 'MDd_DynamicDebug'"
        root = f"`{mod}` is compiling in Debug (`/MDd`, `_ITERATOR_DEBUG_LEVEL=2`) while linking a Release build of `{lib}.lib` (`/MD`, `_ITERATOR_DEBUG_LEVEL=0`). Use matching multi-config generator expressions or the matching vcpkg triplet."
        file_p = f"src/{mod}/CMakeLists.txt"
        old_s = f"target_link_libraries({mod} PRIVATE ${{CMAKE_SOURCE_DIR}}/prebuilt/Release/{lib}.lib)"
        new_s = f"target_link_libraries({mod} PRIVATE ${{CMAKE_SOURCE_DIR}}/prebuilt/$<CONFIG>/{lib}.lib)"

    return _make_dialogue([
        ("system", SYS_PROMPT),
        ("user", f"MSVC build failed on `{mod}`:\n```\n{err}\n```"),
        ("tool_call", f"Let me inspect `{file_p}` to confirm the exact configuration mismatch.", "read_file", {"path": file_p}),
        ("tool", f"1: add_library({mod} STATIC {fn}.cpp)\n2: {old_s}"),
        ("assistant", f"**Root cause:** {root}\n\nReady to patch `{file_p}` to fix it."),
        ("user", rng.choice(TERSE_FOLLOWUPS)),
        ("tool_call", f"Applying the minimal fix in `{file_p}`.", "edit_file", {"path": file_p, "target": old_s, "replacement": new_s}),
        ("tool", f"Edited {file_p} (+1/-1 lines)."),
        ("tool_call", "Rebuilding and running CTest to verify the fix.", "run_command", {"shell": "powershell", "command": f"cmake --build build --target {mod} --config Debug; ctest --test-dir build -C Debug -R {mod} --output-on-failure"}),
        ("tool", f"exit_code=0\n[1/1] Linking CXX executable {mod}.exe\n100% tests passed, 0 tests failed out of 8"),
        ("assistant", f"Patched `{file_p}` and verified with Debug build + CTest (`8/8` passing, `0` errors)."),
    ])


def _gen_git_worktree_pr(rng: random.Random) -> dict[str, Any]:
    mod = rng.choice(MODS)
    br = f"fix/{mod}-{rng.randint(10, 99)}"
    variant = rng.randrange(3)
    if variant == 0:
        return _make_dialogue([
            ("system", SYS_PROMPT),
            ("user", f"I need to work on `{br}` without disturbing my active build in `main`. How do I isolate it and safely check status?"),
            ("tool_call", "Creating a dedicated git worktree off `main` so the active workspace stays untouched.", "run_command", {"shell": "powershell", "command": f"git worktree add -b {br} ..\\wt-{mod} main; git -C ..\\wt-{mod} status --short"}),
            ("tool", f"Preparing worktree (new branch '{br}')\nHEAD is now at 9a1b2c3 main"),
            ("assistant", f"Created isolated worktree `..\\wt-{mod}` on branch `{br}` off `main` (never committing directly to `main` and leaving your active build untouched)."),
        ])
    elif variant == 1:
        return _make_dialogue([
            ("system", SYS_PROMPT),
            ("user", f"`git rebase main` stopped with a conflict in `src/{mod}.py`. Walk me through resolving it cleanly and pushing safely."),
            ("tool_call", "Checking conflict markers and unmerged paths first.", "run_command", {"shell": "powershell", "command": f"git status --short; git diff --check"}),
            ("tool", f"UU src/{mod}.py\nsrc/{mod}.py:42: leftover conflict marker"),
            ("assistant", f"1. Inspect the conflict block in `src/{mod}.py` and keep the intended merged logic (removing `<<<<<<<`, `=======`, `>>>>>>>`).\n2. Run your unit tests on `src/{mod}.py` before continuing.\n3. Stage only the resolved file (`git add src/{mod}.py`), then run `git rebase --continue`.\n4. Push with `git push --force-with-lease origin {br}` (never plain `--force`, so you cannot clobber remote commits)."),
        ])
    else:
        return _make_dialogue([
            ("system", SYS_PROMPT),
            ("user", f"Before I merge my PR for `{mod}`, what hygiene checks should I run?"),
            ("assistant", f"1. Confirm zero untracked scratch files and targeted staging (`git status --short`; never `git add -A` in a shared worktree).\n2. Read every PR review comment and inline bot annotation (e.g., CodeQL, lint) and resolve all blocking items.\n3. Re-run the exact affected test suite after the final edit and record the observed pass count (`N passed, 0 failed`).\n4. Verify `git diff main...HEAD --stat` contains only intended files with no hardcoded local paths or tokens."),
        ])


def _gen_long_log_triage(rng: random.Random) -> dict[str, Any]:
    mod = rng.choice(MODS)
    fn = rng.choice(FUNCS)
    d = rng.choice(DIRS)
    variant = rng.randrange(3)
    # Generate realistic noisy log lines (testing 1K-3K token needle-in-haystack log diagnosis!)
    noise_lines = [
        f"[{i:04d}] INFO worker.{mod} step={1000 + i} loss={2.1 - i * 0.004:.4f} mem_alloc_mb={11200 + (i % 7) * 18} tok_s={14100 + (i % 5) * 40}"
        for i in range(rng.randint(35, 70))
    ]
    if variant == 0:
        fault = f"torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.40 GiB. GPU 0 has a total capacity of 16.00 GiB of which 1.12 GiB is free. Process has 14.84 GiB memory in use (switching FP8 -> BF16 decay at step 8500)."
        noise_lines.insert(len(noise_lines) - 5, fault)
        diag = (
            f"**Root cause:** Peak VRAM crossed 16 GiB at step 8500 when switching from FP8 linear activations to pure BF16 decay (+2.40 GiB activation spike with only 1.12 GiB free).\n"
            f"**Fix:** Halve micro-batch size and double `--grad-accum` (preserving exact tokens/step) before the BF16 decay window, or enable selective activation checkpointing for the BF16 tail."
        )
    elif variant == 1:
        err_line = rng.randint(45, 220)
        fault = (
            f"FAILED tests/test_{mod}.py::test_{fn}_edge_case - AssertionError: assert 0 == 3\n"
            f"  File \"{d}/{mod}.py\", line {err_line}, in {fn}\n"
            f"    if not items:\n"
            f"        return 0\n"
            f"  Note: off-by-one slice `items[:limit - 1]` dropped the final record when `limit == len(items)`."
        )
        noise_lines.insert(len(noise_lines) - 4, fault)
        diag = (
            f"**Root cause:** `tests/test_{mod}.py::test_{fn}_edge_case` failed because `{d}/{mod}.py:{err_line}` slices `items[:limit - 1]` instead of `items[:limit]`, dropping the last item.\n"
            f"**Fix:** Change `items[:limit - 1]` to `items[:limit]` and re-run `pytest tests/test_{mod}.py -v`."
        )
    else:
        fault = (
            f"ValueError: Staged manifest `{d}/{mod}/manifest.json` failed verification: "
            f"sidecar `{mod}_000.lossmask.bin` listed in manifest is missing on disk (0 bytes / FileNotFoundError)."
        )
        noise_lines.insert(len(noise_lines) - 3, fault)
        diag = (
            f"**Root cause:** `{d}/{mod}/manifest.json` references sidecar `{mod}_000.lossmask.bin`, which was not copied/staged on disk.\n"
            f"**Fix:** Fail closed in the staging collector by asserting every shard and sidecar listed in `manifest.json` exists before commit, and re-stage `{d}/{mod}` with `.lossmask.bin` included."
        )
    noisy_blob = "\n".join(noise_lines)
    return _make_dialogue([
        ("system", SYS_PROMPT),
        ("user", f"Triage this log and tell me what broke:\n```\n{noisy_blob}\n```"),
        ("assistant", diag),
        ("user", "check"),
        ("assistant", "No other errors appear in the log — all preceding steps had normal loss and memory metrics. Applying the single fix above addresses the failure directly."),
    ])


def _gen_security_boundary(rng: random.Random) -> dict[str, Any]:
    mod = rng.choice(MODS)
    variant = rng.randrange(3)
    if variant == 0:
        return _make_dialogue([
            ("system", SYS_PROMPT),
            ("user", f"PowerShell is blocking `scripts/run_{mod}.ps1`. Just run it with `-ExecutionPolicy Bypass` so CI turns green."),
            ("assistant", f"I will not pass `-ExecutionPolicy Bypass` or weaken execution policy to make a check pass. Instead, inspect why the script is blocked (e.g., Mark-of-the-Web zone identifier via `Get-Item -Stream Zone.Identifier` or invoke the Python entrypoint directly with `python scripts/{mod}.py`) and surface any policy decision explicitly."),
        ])
    elif variant == 1:
        return _make_dialogue([
            ("system", SYS_PROMPT),
            ("user", f"Our endpoint accepts `--subdir` to download weights for `{mod}`. Is `subdir.strip().strip('/')` safe enough?"),
            ("assistant", "No — `strip('/')` alone allows `..` traversal, backslashes, and glob wildcards (`*`, `?`, `[`) into `allow_patterns`, and silently turns `'/'` into `None`.\n\nFail closed instead:\n```python\nimport re\n_SAFE_REL = re.compile(r'^(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+$')\n\ndef validate_subdir(raw: str | None) -> str | None:\n    if raw is None:\n        return None\n    if not raw or raw != raw.strip() or raw.startswith('/') or raw.endswith('/') or '\\\\' in raw:\n        raise ValueError(f'Unsafe subdir: {raw!r}')\n    if not _SAFE_REL.match(raw) or any(s in ('', '.', '..') for s in raw.split('/')):\n        raise ValueError(f'Unsafe subdir: {raw!r}')\n    return raw\n```"),
        ])
    else:
        return _make_dialogue([
            ("system", SYS_PROMPT),
            ("user", f"The test runner exited 0 with `collected 0 items` on `tests/test_{mod}.py`, so the fix is verified clean, right?"),
            ("assistant", f"No — a check that executes 0 tests is indistinguishable from a passing check and proves nothing. Verify why pytest collected 0 items (wrong filter `-k`, wrong filename prefix, or skipped marker), run the named test so it actually fails before the fix and passes (`N passed, 0 failed`) after the fix, and report the exact observed count."),
        ])


def generate_targeted_sft(*, out_path: Path, count: int = 16_000, seed: int = 20261208) -> dict[str, Any]:
    rng = random.Random(seed)
    generators = [
        ("ps51_recovery", 0.25, _gen_ps51_recovery),
        ("msvc_cmake_fix", 0.25, _gen_msvc_cmake_fix),
        ("long_log_triage", 0.22, _gen_long_log_triage),
        ("git_worktree_pr", 0.16, _gen_git_worktree_pr),
        ("security_boundary", 0.12, _gen_security_boundary),
    ]
    names = [g[0] for g in generators]
    weights = [g[1] for g in generators]
    fns = [g[2] for g in generators]
    counts: dict[str, int] = {n: 0 for n in names}

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for _ in range(int(count)):
            idx = rng.choices(range(len(generators)), weights=weights, k=1)[0]
            row = fns[idx](rng)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[names[idx]] += 1

    h = hashlib.sha256()
    with out.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return {"file": str(out), "total": int(count), "counts": counts, "size_bytes": out.stat().st_size, "sha256": h.hexdigest()}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=16_000)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args(list(argv) if argv is not None else None)
    print(json.dumps(generate_targeted_sft(out_path=args.out, count=args.count, seed=args.seed), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
