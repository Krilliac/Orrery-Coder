"""Problem-identity cap (<= N per problem across sources) and per-repo cap (reuses solve_repo_cap/apply_repo_cap)."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable, Optional, Sequence

from . import reuse

_LEETCODE_URL = re.compile(r"leetcode(?:-cn)?\.(?:com|cn)/problems/([a-z0-9][a-z0-9\-]{1,100})", re.I)
_NUMBERED_NAME = re.compile(r"(?:^|[/_\-\s.])(?:no_?|problem_?|lc_?|leetcode_?)?0*(\d{1,5})(?:[_\-.]|\b)", re.I)
_LEETCODE_PATH = re.compile(r"(?:leetcode|lintcode|力扣|剑指)", re.I)
_SLUG = re.compile(r"(?:^|/)(?:\d{1,5}[._\-])?([a-z][a-z0-9]*(?:-[a-z0-9]+){1,10})(?:\.[a-z]+)?$", re.I)


def problem_key(path: str, text: Optional[str] = None) -> Optional[str]:
    """Stable identity of an algorithm-problem file, or None when the file does not look like one.

    Sources, in order: a leetcode(-cn) URL in the text, a numbered file name (``_724``, ``0724-``, ``No_724``)
    under a problem-set-looking path, or a hyphenated slug name under such a path.
    """
    if text:
        m = _LEETCODE_URL.search(text[:4000])
        if m:
            return "slug:" + m.group(1).lower()
    p = (path or "").replace("\\", "/")
    looks = bool(_LEETCODE_PATH.search(p)) or bool(re.search(r"(?:^|/)(?:problems?|solutions?|algorithms?)/", p, re.I))
    base = p.rsplit("/", 1)[-1]
    if looks or re.match(r"^\d{3,4}[._\-]", base) or re.match(r"(?i)^no_?\d+", base):
        m = _NUMBERED_NAME.search(base)
        if m:
            return "num:" + str(int(m.group(1)))
        m = _SLUG.search(p)
        if m:
            return "slug:" + m.group(1).lower()
    return None


def apply_problem_cap(items: Iterable[tuple[int, Optional[str], str]], cap: int, *, seed: int) -> set[int]:
    """``items`` = (index, problem_key, stable_id). Returns indices to DROP so each key keeps at most ``cap``."""
    bms = reuse.build_multilang_shards()
    groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for idx, key, sid in items:
        if key:
            groups[key].append((idx, sid))
    drop: set[int] = set()
    for key, members in groups.items():
        if len(members) <= cap:
            continue
        members.sort(key=lambda t: (bms._seeded_key(seed, "problem", key, t[1]), t[0]))
        drop.update(i for i, _ in members[cap:])
    return drop


def repo_cap_drops(docs: Sequence[tuple[int, str, int, str]], *, frac: float, seed: int, lang: str) -> set[int]:
    """``docs`` = (index, repo, nbytes, sha1) for one (source, language). Same arithmetic as the v4 split."""
    bms = reuse.build_multilang_shards()
    by_repo: dict[str, int] = defaultdict(int)
    for _i, repo, nb, _s in docs:
        by_repo[repo] += nb
    cap = bms.solve_repo_cap(by_repo.values(), frac)
    if cap is None:
        return set()
    return bms.apply_repo_cap(docs, cap, seed=seed, lang=lang)
