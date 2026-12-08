from __future__ import annotations

import json
import os
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from import_external.dates import (DateGate, DateResolver, UltraDataFileTimestampProvider, parse_timestamp)
from import_external.framework import DateEvidence, Verdict
from import_external.langscope import EnglishScopeGate, LanguageScopeGate
from import_external.parsing import ParseGate, ParserRegistry, TreeSitterParser, calibrate
from import_external.pipeline import GateConfig
from import_external.runner import Job, RunOptions, run_import
from import_external.adapters.tldr_pages import PinError, TldrPagesAdapter

from .helpers import ListAdapter, body, ctx_for, make_spec, mk_row

CFG = GateConfig.load(disabled={"decon"})


def _ts(y, m=1, d=1):
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())


def test_date_provable_pre_cutoff_admitted():
    spec = make_spec()
    row = mk_row(body(1), dated=False)
    row.upstream["file_timestamp"] = _ts(2021, 3, 4)
    ctx = ctx_for(spec, date_resolver=DateResolver([UltraDataFileTimestampProvider()]))
    res = DateGate().check(row, ctx)
    assert res.verdict is Verdict.KEEP and "date:pre_cutoff" in row.tags


def test_date_post_cutoff_quarantined_and_excluded_from_text(tmp_path):
    spec = make_spec()
    row = mk_row(body(2), dated=False)
    row.upstream["file_timestamp"] = _ts(2023, 1, 1)
    res = DateGate().check(row, ctx_for(spec, date_resolver=DateResolver([UltraDataFileTimestampProvider()])))
    assert res.verdict is Verdict.QUARANTINE and res.reason == "post_cutoff"
    rows = [mk_row(body(3), rid="stack_edu:3", dated=False), mk_row(body(4), rid="stack_edu:4")]
    rows[0].upstream["file_timestamp"] = _ts(2023, 1, 1)
    r = run_import([Job(spec, ListAdapter({"u": rows}, providers=[UltraDataFileTimestampProvider()]), tmp_path)], CFG,
                   RunOptions(enforce_required_gates=False, canaries=False, anomaly_min_rows=10 ** 9))
    gen = r.published[0] / json.loads((r.published[0] / "FAMILY-MANIFEST.json").read_text())["generation"]
    kept = (gen / "text" / "python.jsonl").read_text().splitlines()
    quar = (gen / "quarantine" / "python.jsonl").read_text().splitlines()
    assert len(kept) == 1 and len(quar) == 1 and json.loads(quar[0])["reason"] == "date:post_cutoff"


def test_undated_quarantined_not_admitted():
    row = mk_row(body(5), dated=False)
    res = DateGate().check(row, ctx_for(make_spec()))
    assert res.verdict is Verdict.QUARANTINE and res.reason == "undated"


def test_self_reported_header_date_not_evidence():
    row = mk_row("# @create: 2021-07-14\n" + body(6), dated=False)
    assert DateGate().check(row, ctx_for(make_spec())).reason == "undated"


def test_ultradata_timestamp_unit_detection():
    s = _ts(2021, 5, 6)
    assert parse_timestamp(s) == parse_timestamp(s * 1000) == datetime.fromtimestamp(s, tz=timezone.utc)
    assert parse_timestamp(None) is None and parse_timestamp(-5) is None


_TEST_GIT_ENV_STRIP = frozenset({
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR",
    "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT", "GIT_SUPER_PREFIX", "GIT_PREFIX",
})


def _test_git_env(date_iso: str | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in _TEST_GIT_ENV_STRIP and not k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_TERMINAL_PROMPT"] = "0"
    if date_iso is not None:
        env["GIT_AUTHOR_DATE"] = date_iso
        env["GIT_COMMITTER_DATE"] = date_iso
    return env


def _git(repo: Path, *args: str, date_iso: str = "2021-01-01T00:00:00+00:00") -> str:
    env = _test_git_env(date_iso)
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org",
         "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", "-c", "core.fsmonitor=false", *args],
        capture_output=True, text=True, check=True, env=env, timeout=60,
    ).stdout.strip()


def _tldr_repo(tmp_path: Path, date_iso: str) -> tuple[Path, str]:
    repo = tmp_path / "tldr"
    (repo / "pages" / "common").mkdir(parents=True)
    (repo / "pages.de" / "common").mkdir(parents=True)
    (repo / "pages" / "common" / "tar.md").write_text(
        "# tar\n\n> Archiving utility.\n\n- Create an archive from files:\n\n`tar cf {{target.tar}} {{file1 file2}}`\n", encoding="utf-8")
    (repo / "pages.de" / "common" / "tar.md").write_text("# tar\n\n> Archivierung.\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], capture_output=True, text=True, check=True, env=_test_git_env(), timeout=60)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init", date_iso=date_iso)
    return repo, _git(repo, "rev-parse", "HEAD")


def test_tldr_pin_commit_after_cutoff_refused(tmp_path):
    repo, sha = _tldr_repo(tmp_path, "2023-01-01T00:00:00+00:00")
    with pytest.raises(PinError):
        TldrPagesAdapter(repo, sha, date(2023, 1, 1))
    repo2, sha2 = _tldr_repo(tmp_path / "b", "2022-12-31T00:00:00+00:00")
    TldrPagesAdapter(repo2, sha2, date(2023, 1, 1))


@pytest.mark.parametrize("lang", ["swift", "r"])
def test_language_outside_25_dropped(lang):
    res = LanguageScopeGate().check(mk_row(body(1), lang=lang), ctx_for(make_spec()))
    assert res.verdict is Verdict.DROP and res.reason == "lang_outside_25"


def test_stack_edu_markdown_config_excluded():
    row = mk_row("# Title\n\nprose " * 20, lang="markdown", path="a.md", config="Markdown")
    res = LanguageScopeGate().check(row, ctx_for(make_spec()))
    assert res.reason == "config_excluded"
    assert LanguageScopeGate().check(mk_row(body(2), lang="Python", config="Python"), ctx_for(make_spec())).verdict is Verdict.KEEP


ZH = "这个函数用于计算输入列表中所有元素的加权总和并返回结果，处理边界条件时需要特别注意空列表和负数的情况，" * 6
ES = ("Esta función calcula la suma ponderada de los elementos de la lista y devuelve el resultado para que el "
      "llamador pueda usarlo en el cálculo del total, y también se encarga de los casos en los que la lista "
      "está vacía o contiene números negativos, porque eso es lo que los usuarios esperan de la biblioteca. ") * 3
EN = ("This function computes the weighted sum of the elements of the list and returns the result so that the caller "
      "can use it when it calculates the total, and it also handles the cases where the list is empty or contains "
      "negative numbers, because that is what the users of the library expect from it. ") * 3


@pytest.mark.parametrize("comment", [ZH, ES], ids=["zh", "es"])
def test_non_english_comments_dropped(comment):
    row = mk_row(f"# {comment}\n" + body(1))
    res = EnglishScopeGate.from_policy(CFG.language_policy).check(row, ctx_for(make_spec()))
    assert res.verdict is Verdict.DROP and res.reason == "non_english_comments"


def test_english_comments_and_non_english_identifiers_kept():
    text = f"# {EN}\n" + body(1).replace("compute_1", "calcular_función_1").replace("total", "suma")
    res = EnglishScopeGate.from_policy(CFG.language_policy).check(mk_row(text), ctx_for(make_spec()))
    assert res.verdict is Verdict.KEEP and res.detail["judged"] is True


def test_short_comment_below_min_letters_not_judged():
    row = mk_row("# 这是一个短注释\n" + body(1))
    res = EnglishScopeGate.from_policy(CFG.language_policy).check(row, ctx_for(make_spec()))
    assert res.verdict is Verdict.KEEP and "english_unjudged" in row.tags


def _parse(row, mode="require", registry=None, overrides=None):
    spec = make_spec(parse_overrides=overrides or {})
    return ParseGate({"python": mode, "cpp": mode, "javascript": mode}).check(row, ctx_for(spec, parsers=registry or ParserRegistry()))


def test_python_syntax_error_dropped():
    res = _parse(mk_row("def broken(:\n    return 1 +\n"))
    assert res.verdict is Verdict.DROP and res.reason == "syntax_error"
    assert _parse(mk_row(body(1))).verdict is Verdict.KEEP


def test_python2_print_statement_dropped():
    res = _parse(mk_row("def f(x):\n    print 'value', x\n    return x\n"))
    assert res.reason == "syntax_error"


@pytest.mark.parametrize("lang,good,bad", [
    ("javascript", "function f(a) { return a + 1; }\n", "function f(a { return a + ; }\n"),
    ("cpp", "int f(int a) { return a + 1; }\n", "int f(int a { return a + ; }\n"),
])
def test_tree_sitter_error_node_dropped(lang, good, bad):
    reg = ParserRegistry().with_tree_sitter([lang])
    if reg.get(lang) is None:
        pytest.skip(f"no tree-sitter grammar wheel for {lang} in this environment")
    assert isinstance(reg.get(lang), TreeSitterParser)
    assert _parse(mk_row(good, lang=lang, path="a.x"), registry=reg).verdict is Verdict.KEEP
    res = _parse(mk_row(bad, lang=lang, path="a.x"), registry=reg)
    assert res.verdict is Verdict.DROP and res.reason == "syntax_error"


def test_parser_unavailable_follows_language_policy():
    row = mk_row("function f() { return 1; }\n", lang="javascript")
    assert _parse(row, "require").reason == "parser_unavailable"
    row2 = mk_row("function f() { return 1; }\n", lang="javascript")
    res = _parse(row2, "tag_only")
    assert res.verdict is Verdict.KEEP and "parser_unavailable" in row2.tags
    assert _parse(mk_row("function f() { return 1; }\n", lang="javascript"), "require", overrides={"javascript": "tag_only"}).verdict is Verdict.KEEP


def test_parse_policy_calibration_from_v4_sample():
    class Flaky:
        name = "flaky"

        def check(self, text):
            return "syntax_error" if "BAD" in text else None

    reg = ParserRegistry()
    reg.register("ruby", Flaky())
    reg.register("lua", Flaky())
    samples = {"python": [body(i) for i in range(100)],
               "ruby": ["ok"] * 98 + ["BAD", "BAD"],      # 2% failures -> tag_only
               "lua": ["ok"] * 99 + ["BAD"],               # 1% -> require
               "go": ["package main"] * 10}                # no parser -> tag_only
    pol = calibrate(samples, reg)["parse"]
    assert pol == {"python": "require", "ruby": "tag_only", "lua": "require", "go": "tag_only"}


def test_json_strict_parse():
    gate = ParseGate({"json": "require"})
    ctx = ctx_for(make_spec())
    assert gate.check(mk_row('{"a": [1, 2], "b": "x"}', lang="json", path="a.json"), ctx).verdict is Verdict.KEEP
    assert gate.check(mk_row('{"a": [1, 2,], "b": "x"}', lang="json", path="a.json"), ctx).reason == "syntax_error"
    assert gate.check(mk_row('{"a": NaN}', lang="json", path="a.json"), ctx).reason == "syntax_error"
