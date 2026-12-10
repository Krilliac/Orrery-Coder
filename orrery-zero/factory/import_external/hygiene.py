"""Hygiene, path blocklist, exercise, AI-marker and StarPII placeholder gates; the C1 PII finalisation."""
from __future__ import annotations

import re
from typing import Any, Optional

from . import reuse
from .caps import problem_key
from .framework import Gate, GateResult, Row, RunContext
from .langscope import comment_spans

_VENDOR = re.compile(r"(?:^|/)(?:vendor|vendors|third_party|third-party|thirdparty|node_modules|site-packages|"
                     r"bower_components|\.venv|venv)/", re.I)
_GENERATED = re.compile(r"(?:_pb2(?:_grpc)?\.py$|\.pb\.go$|\.generated\.|\.g\.cs$|\.designer\.cs$|"
                        r"(?:^|/)(?:__generated__|generated)/|\.min\.map$)", re.I)
_LOCKFILE = re.compile(r"(?:^|/)(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|cargo\.lock|poetry\.lock|"
                       r"gemfile\.lock|composer\.lock|go\.sum|packages\.lock\.json|pipfile\.lock)$", re.I)
_MINIFIED = re.compile(r"\.min\.(?:js|css)$|[.\-]bundle\.js$", re.I)
_CHECKPOINT = re.compile(r"(?:^|/)(?:\.ipynb_checkpoints|checkpoints?)/", re.I)


class PathBlocklistGate(Gate):
    """Gate 2. ``extra`` = ((regex, reason), ...) from the adapter (for example MidTool's blocked prefixes)."""
    id = "path_blocklist"

    def __init__(self, extra: tuple[tuple[str, str], ...] = ()):
        self.extra = tuple((re.compile(rx, re.I), reason) for rx, reason in extra)
        self._spec_blocklist: dict[tuple[tuple[str, str, str], ...], tuple[tuple[str, Any, str], ...]] = {}

    def _compiled_blocklist(self, spec: Any) -> tuple[tuple[str, Any, str], ...]:
        """The source's ``decon_blocklist`` (recent-code sources), compiled once per distinct list."""
        raw = getattr(spec, "decon_blocklist", ())
        if not raw:
            return ()
        got = self._spec_blocklist.get(raw)
        if got is None:
            got = tuple((name, re.compile(rx, re.I), scope) for name, rx, scope in raw)
            self._spec_blocklist[raw] = got
        return got

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        p = (row.path or "").replace("\\", "/")
        for name, rx, scope in self._compiled_blocklist(ctx.spec):
            if (scope != "path" and rx.search((row.repo or "").replace("\\", "/"))) or (scope != "repo" and rx.search(p)):
                return self.drop(f"decon_blocklist:{name}")
        if row.upstream.get("blocked_reason"):
            return self.drop(str(row.upstream["blocked_reason"]))
        if row.upstream.get("is_vendor") is True or _VENDOR.search(p):
            return self.drop("vendor")
        for rx, reason in self.extra:
            if rx.search(p):
                return self.drop(reason)
        if _LOCKFILE.search(p):
            return self.drop("lockfile")
        if _MINIFIED.search(p):
            return self.drop("minified")
        if _GENERATED.search(p):
            return self.drop("generated")
        if _CHECKPOINT.search(p):
            return self.drop("checkpoint")
        return self.keep()


_EXERCISE = re.compile(
    r"(?:leetcode|lintcode|力扣|剑指offer|hackerrank|codewars|exercism|rustlings|advent[-_]?of[-_]?code|"
    r"codeforces|atcoder|(?:^|/)\d{3,4}\.[^/]*$|(?:^|/)no_\d+|assignment|homework|exercicio|(?:^|/)day\d+_)", re.I)


class ExerciseGate(Gate):
    """Gate 3. Profile ``drop``: exercise paths are dropped. ``cap_not_drop``: tag ``problem_key`` for the B2 cap."""
    id = "exercise"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        p = (row.path or "").replace("\\", "/")
        if ctx.spec.exercise_profile == "drop":
            if _EXERCISE.search(p) or _EXERCISE.search(row.repo or ""):
                return self.drop("exercise_path")
            return self.keep()
        key = problem_key(p, row.text)
        if key:
            row.upstream["problem_key"] = key
        return self.keep(problem_key=key)


class HygieneGate(Gate):
    """Gate 9: strip the StarCoder metadata line, then ``fetch_multilang_corpus.drop_reason`` unchanged."""
    id = "hygiene"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        bms = reuse.build_multilang_shards()
        text, stripped = bms.strip_metadata_line(row.text)
        if stripped:
            row.text = text
            row.tags.add("metadata_line_stripped")
        reason = reuse.drop_reason(row.text, row.lang or "")
        if reason:
            return self.drop(reason)
        return self.keep(metadata_stripped=stripped)


_AI = re.compile(
    r"generated\s{1,8}(?:by|with|using)\s{1,8}(?:\[?\s{0,4})(?:chatgpt|copilot|github\s{1,4}copilot|claude(?:\s{1,4}code)?|gpt-?\d[\w.\-]{0,8}|"
    r"gemini|cursor|codex)\b|as\s{1,8}an\s{1,8}ai\s{1,8}(?:language\s{1,8})?model|"
    r"co-authored-by:\s{0,8}(?:claude|copilot|chatgpt|gemini|cursor)|\bgenerated\s{1,8}by\s{1,8}an?\s{1,8}(?:ai|llm)\b",
    re.I)
_CHAT = re.compile(r"(?m)^(?:user|assistant|human|system):[ \t]{0,4}\S|<tool_call>|<\|im_start\|>|\[/?INST\]")
_PLACEHOLDER = re.compile(
    r"YOUR\s{1,4}CODE\s{1,4}HERE|(?:#|//)\s{0,4}\.\.\.\s{0,4}\((?:rest|remaining|other)[^)\n]{0,40}\)|"
    r"(?:#|//)\s{0,4}\.\.\.\s{0,4}(?:rest|remaining)\s{1,4}of\s{1,4}(?:the\s{1,4})?(?:code|file|implementation)", re.I)


class AiMarkerGate(Gate):
    """Gate 11, human mode of audit S3."""
    id = "ai_marker"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        t = row.text
        if _AI.search(t):
            return self.drop("ai_marker")
        if len(_CHAT.findall(t)) >= 2 or "<tool_call>" in t:
            return self.drop("chat_scaffold")
        if _PLACEHOLDER.search(t):
            return self.drop("placeholder_body")
        if row.lang == "python":
            n_def = len(re.findall(r"(?m)^[ \t]*(?:async[ \t]+)?def[ \t]", t))
            n_nie = t.count("NotImplementedError")
            if n_def and n_nie >= n_def:
                return self.drop("placeholder_body", detail="only NotImplementedError bodies")
        return self.keep()


STARPII = re.compile(r"<(?:NAME|EMAIL|KEY|PASSWORD)>")


class PlaceholderGate(Gate):
    """Gate 18. StarPII placeholders in code or a literal drop the file; comment-only ones are tagged for C1."""
    id = "placeholder"

    def check(self, row: Row, ctx: RunContext) -> GateResult:
        if row.text is None:
            return self.skip("no_text")
        if "<" not in row.text or not STARPII.search(row.text):
            return self.keep(count=0)
        spans = comment_spans(row.lang or "", row.text, ctx.parsers)
        code_parts: list[str] = []
        last = 0
        for a, b in sorted(spans):
            code_parts.append(row.text[last:a])
            last = max(last, b)
        code_parts.append(row.text[last:])
        if STARPII.search("".join(code_parts)):
            return self.drop("pii_placeholder_in_code")
        row.tags.add("pii_placeholder_comment")
        return self.keep(count=len(STARPII.findall(row.text)), comment_only=True)


def finalize_pii(text: str, comment_map: Optional[dict[str, str]] = None) -> tuple[str, dict[str, int]]:
    """C1: ``redact_pii`` (emails and public IPs to the v4 tokens), then comment-only StarPII placeholders to
    the v4 tokens. These are the only text mutations."""
    cmap = comment_map or {"<NAME>": "<EMAIL>", "<EMAIL>": "<EMAIL>", "<KEY>": "<EMAIL>", "<PASSWORD>": "<EMAIL>"}
    out, n_email, n_ip = reuse.redact_pii(text)
    norm = 0
    if "<" in out:
        def sub(m: "re.Match[str]") -> str:
            nonlocal norm
            tok = m.group(0)
            if cmap.get(tok, tok) != tok:
                norm += 1
            return cmap.get(tok, tok)
        out = STARPII.sub(sub, out)
    return out, {"email": n_email, "ip": n_ip, "placeholders_normalised": norm}
