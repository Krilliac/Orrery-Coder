"""Original, execution-checked Python seed curriculum. Stdlib only.

This module deliberately never reads evaluation suites, downloaded code, model
output, or other training corpora. Only trusted code templates in this file are
executed. ``build`` writes independent task-family train/development partitions.
The examples are synthetic seed supervision, not a measure of model quality.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import random
from typing import Callable


VERSION = "original-python-curriculum-v1"


@dataclass(frozen=True)
class Stage:
    key: str
    description: str
    body: str
    oracle: Callable[[list[int]], list[int]]
    parameterized: bool = True


@dataclass(frozen=True)
class Exercise:
    family: str
    description: str
    code: str
    cases: tuple[tuple[tuple, object], ...]
    name: str = "solve"


def stages(variant: int) -> dict[str, Stage]:
    """Vary actual behavioral parameters, never merely identifier spelling."""
    low = variant - 4
    high = low + 5 + variant % 3
    modulus = variant % 4 + 2
    residue = variant % modulus
    factor = (variant % 4 + 2) * (-1 if variant % 2 else 1)
    offset = variant - 3
    count = variant + 1
    stride = variant % 4 + 2
    width = variant % 4 + 2

    def filter_oracle(xs):
        out = []
        for value in xs:
            if value >= low:
                out.append(value)
        return out

    def mod_oracle(xs):
        out = []
        for value in xs:
            if value % modulus == residue:
                out.append(value)
        return out

    def affine_oracle(xs):
        out = []
        for value in xs:
            out.append(factor * value + offset)
        return out

    def clamp_oracle(xs):
        out = []
        for value in xs:
            if value < low:
                value = low
            elif value > high:
                value = high
            out.append(value)
        return out

    def rotate_oracle(xs):
        out = deque(xs)
        out.rotate(-count)
        return list(out)

    def window_oracle(xs):
        return [sum(xs[start:start + width])
                for start in range(len(xs) - width + 1)]

    def runs_oracle(xs):
        return [key for key, _ in itertools.groupby(xs)]

    definitions = [
        Stage("filter_ge", f"keep only numbers greater than or equal to {low}",
              f"xs = [x for x in xs if x >= {low}]", filter_oracle),
        Stage("congruence", f"keep numbers whose remainder modulo {modulus} is {residue} (Python's modulo rule)",
              f"xs = [x for x in xs if x % {modulus} == {residue}]", mod_oracle),
        Stage("affine", f"replace every x by ({factor}) * x + ({offset})",
              f"xs = [({factor}) * x + ({offset}) for x in xs]", affine_oracle),
        Stage("clamp", f"clamp each number into the inclusive interval [{low}, {high}]",
              f"xs = [min({high}, max({low}, x)) for x in xs]", clamp_oracle),
        Stage("take", f"retain at most the first {count} numbers",
              f"xs = xs[:{count}]", lambda xs: [x for i, x in enumerate(xs) if i < count]),
        Stage("stride", f"retain indices 0, {stride}, {2 * stride}, and so on",
              f"xs = xs[::{stride}]", lambda xs: [x for i, x in enumerate(xs) if i % stride == 0]),
        Stage("rotate", f"rotate left by {count} positions, wrapping modulo the current length; an empty list stays empty",
              f"if xs:\n    k = {count} % len(xs)\n    xs = xs[k:] + xs[:k]", rotate_oracle),
        Stage("windows", f"replace the list with sums of all consecutive full windows of width {width}; if too short return an empty list",
              f"prefix = [0]\nfor x in xs:\n    prefix.append(prefix[-1] + x)\nxs = [prefix[i + {width}] - prefix[i] for i in range(len(xs) - {width} + 1)]", window_oracle),
        Stage("differences", "replace the list by consecutive differences next minus previous",
              "xs = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]",
              lambda xs: [b - a for a, b in zip(xs, xs[1:])], False),
        Stage("sort", "sort numbers in ascending order", "xs = sorted(xs)",
              lambda xs: sorted(xs), False),
        Stage("absolute", "replace each number with its absolute value", "xs = [abs(x) for x in xs]",
              lambda xs: [x if x >= 0 else -x for x in xs], False),
        Stage("unique", "remove all duplicates, retaining each value's first occurrence",
              "seen = set()\nresult = []\nfor x in xs:\n    if x not in seen:\n        seen.add(x)\n        result.append(x)\nxs = result",
              lambda xs: list(dict.fromkeys(xs)), False),
        Stage("reverse", "reverse the list order", "xs = xs[::-1]",
              lambda xs: list(reversed(xs)), False),
        Stage("run_heads", "collapse each run of adjacent equal numbers to one number",
              "xs = [x for i, x in enumerate(xs) if i == 0 or x != xs[i - 1]]",
              runs_oracle, False),
        Stage("prefix_sums", "replace numbers by their inclusive running sums",
              "running = 0\nresult = []\nfor x in xs:\n    running += x\n    result.append(running)\nxs = result",
              lambda xs: list(itertools.accumulate(xs)), False),
        Stage("repeat", f"repeat each number consecutively {variant % 3 + 2} times",
              f"xs = [x for x in xs for _ in range({variant % 3 + 2})]",
              lambda xs: list(itertools.chain.from_iterable(itertools.repeat(x, variant % 3 + 2) for x in xs))),
    ]
    return {stage.key: stage for stage in definitions}


def indent(body: str) -> str:
    return "\n".join("    " + line for line in body.splitlines())


def pipeline_code(first: Stage, second: Stage, omit: int | None = None) -> str:
    body = ["xs = list(numbers)"]
    if omit != 0:
        body.append(first.body)
    if omit != 1:
        body.append(second.body)
    body.append("return xs")
    return "def solve(numbers):\n" + indent("\n".join(body)) + "\n"


def pipeline_exercises(variants: int = 8, compositions: int = 150):
    definitions = stages(0)
    pairs = [(a, b) for a in definitions for b in definitions
             if a != b and (definitions[a].parameterized or definitions[b].parameterized)]
    # Keep whole compositions together. Random selection is fixed and reproducible.
    random.Random(78123).shuffle(pairs)
    rng = random.Random(94017)
    inputs = [[], [0], [1, 1], [-3, -3, 0, 4, -3, 2],
              list(range(-8, 9)), [5, -1, 5, -1, 0, 9, 2],
              [2] * 12, list(range(16, -5, -1))]
    inputs += [[rng.randrange(-12, 13) for _ in range(rng.randrange(0, 22))]
               for _ in range(20)]
    for a, b in pairs[:compositions]:
        for variant in range(variants):
            current = stages(variant)
            first, second = current[a], current[b]
            cases = tuple(((xs,), second.oracle(first.oracle(xs))) for xs in inputs)
            exercise = Exercise(
                "pipeline/" + a + "_then_" + b,
                f"Accept a list of integers. First, {first.description}. Then, on that result, {second.description}. "
                "Return a new list without changing the input. Operations run in exactly this order.",
                pipeline_code(first, second), cases)
            broken = pipeline_code(first, second, omit=variant % 2)
            yield exercise, broken if variant % 3 == 1 else None


def standalone_exercises(variants: int = 8):
    """Separate text, mapping, number, matrix and structured-data exercises."""
    def make(family, description, body, cases):
        return Exercise("standalone/" + family, description,
                        "def solve(value):\n" + indent(body) + "\n", tuple(cases))

    for variant in range(variants):
        n = variant + 2
        limit = variant - 3
        separator = ["-", ":", "|", "/", "::", ",", "_", ";"][variant]
        words = ["", "one one TWO three", " a\tbb\nccc a bb ", "naïve café naïve", "x" * (n + 1)]
        yield make("word_counts", f"Given text, split on whitespace and lowercase words. Count only words of at least {n} characters. Return a dictionary of counts.",
                   f"counts = {{}}\nfor word in value.lower().split():\n    if len(word) >= {n}:\n        counts[word] = counts.get(word, 0) + 1\nreturn counts",
                   [((s,), dict(Counter(w for w in s.lower().split() if len(w) >= n))) for s in words]), None
        yield make("long_word_runs", f"Split text on whitespace. Return the longest consecutive run of words having length at least {n}; ties favor the first run. Return a list of original words, or [] if none.",
                   f"best = []\ncurrent = []\nfor word in value.split():\n    if len(word) >= {n}:\n        current.append(word)\n        if len(current) > len(best):\n            best = current[:]\n    else:\n        current = []\nreturn best",
                   [((s,), max((list(group) for good, group in itertools.groupby(s.split(), key=lambda w: len(w) >= n) if good), key=len, default=[])) for s in words]), None
        yield make("joined_chunks", f"Split a string into consecutive chunks of {n} characters, including the final short chunk. Join chunks with the literal separator {separator!r}. Empty input produces an empty string.",
                   f"return {separator!r}.join(value[i:i + {n}] for i in range(0, len(value), {n}))",
                   [((s,), separator.join(''.join(group) for group in itertools.zip_longest(*[iter(s)] * n, fillvalue=''))) for s in ["", "abcdefghijk", "é😀abc def", "xy"]]), None
        yield make("rotate_words", f"Split text into whitespace-separated words, rotate the words right by {n} positions modulo the word count, and rejoin with one space. Return '' for all-whitespace input.",
                   f"words = value.split()\nif not words:\n    return ''\nk = {n} % len(words)\nreturn ' '.join(words[-k:] + words[:-k])",
                   [((s,), _rotate_words_oracle(s, n)) for s in words]), None
        yield make("ascii_digit_replacement", f"Preserve every character of the input string, except replace each ASCII digit 0 through 9 by {separator!r}. A replacement may contain multiple characters; non-ASCII numerals are unchanged.",
                   f"return ''.join({separator!r} if '0' <= char <= '9' else char for char in value)",
                   [((s,), s.translate(str.maketrans({str(i): separator for i in range(10)}))) for s in ["", "a12 b0!", "1234567890", "é²٣😀4"]]), None

        lists = [[], [-4, 0, 1, 3, 3, 9], [2, 2, 2], list(range(-5, 10)), [9, -9]]
        yield make("runs_at_least", f"Given a list of integers, return (value, count) tuples for adjacent equal-value runs whose count is at least {n}. Keep run order; do not combine separated runs.",
                   f"result = []\ni = 0\nwhile i < len(value):\n    j = i + 1\n    while j < len(value) and value[j] == value[i]:\n        j += 1\n    if j - i >= {n}:\n        result.append((value[i], j - i))\n    i = j\nreturn result",
                   [((xs,), [(k, len(group)) for k, group in [(k, list(g)) for k, g in itertools.groupby(xs)] if len(group) >= n]) for xs in lists + [[1] * n + [2] + [1] * (n + 1)]]), None
        yield make("bounded_chunks", f"Given a list, partition it into consecutive chunks of size {n}, keeping a final partial chunk. Return a list of lists, with [] for empty input. Do not mutate the input.",
                   f"result = []\nfor start in range(0, len(value), {n}):\n    result.append(value[start:start + {n}])\nreturn result",
                   [((xs,), _chunks_oracle(xs, n)) for xs in lists]), None
        yield make("histogram_buckets", f"Given integers, return a dictionary counting bins of width {n}. Each number x belongs to key x // {n}; floor division applies to negatives.",
                   f"result = {{}}\nfor x in value:\n    bucket = x // {n}\n    result[bucket] = result.get(bucket, 0) + 1\nreturn result",
                   [((xs,), dict(Counter(x // n for x in xs))) for xs in lists]), None
        yield make("sum_between_markers", f"Given integers, sum the numbers strictly between the first two occurrences of marker {n}. Return None when there are fewer than two markers. Adjacent markers produce 0.",
                   f"started = False\ntotal = 0\nfor x in value:\n    if x == {n}:\n        if started:\n            return total\n        started = True\n    elif started:\n        total += x\nreturn None",
                   [((xs,), _between_oracle(xs, n)) for xs in lists + [[n, n], [0, n, 4, -1, n, 99], [n, 2, n, n]]]), None
        yield make("stable_partition", f"Given integers, return a tuple of two lists: values below {limit}, followed by values greater than or equal to {limit}. Preserve the original order within each list.",
                   f"lower = []\nupper = []\nfor x in value:\n    if x < {limit}:\n        lower.append(x)\n    else:\n        upper.append(x)\nreturn lower, upper",
                   [((xs,), ([x for x in xs if x < limit], [x for x in xs if x >= limit])) for xs in lists]), None
        yield make("nearest_value", f"Given a list of integers, return the value closest to {limit}. For equal distances choose the smaller numeric value. Empty input returns None.",
                   f"if not value:\n    return None\nreturn min(value, key=lambda x: (abs(x - ({limit})), x))",
                   [((xs,), _nearest_oracle(xs, limit)) for xs in lists + [[limit - 2, limit + 2]]]), None
        yield make("pair_count", f"Given a list of integers, count index pairs i < j whose values sum to {n}. Duplicates contribute distinct index pairs.",
                   f"seen = {{}}\ncount = 0\nfor x in value:\n    count += seen.get({n} - x, 0)\n    seen[x] = seen.get(x, 0) + 1\nreturn count",
                   [((xs,), sum(a + b == n for a, b in itertools.combinations(xs, 2))) for xs in lists + [[n, 0, n, 0]]]), None

        records = [[], [{"team": "a", "score": 2}, {"team": "b", "score": -1}, {"team": "a", "score": 9}], [{"team": "é", "score": n}, {"team": "é", "score": n}],
                   [{"team": chr(97 + i % 4), "score": (i * 7) % 11 - 3} for i in range(14)]]
        yield make("group_threshold_totals", f"Given records with string 'team' and integer 'score', retain scores at least {limit} and return total retained score per team. Omit teams with no retained records; keep a zero total if qualifying records sum to zero.",
                   f"totals = {{}}\nfor row in value:\n    if row['score'] >= {limit}:\n        key = row['team']\n        totals[key] = totals.get(key, 0) + row['score']\nreturn totals",
                   [((rows,), _group_oracle(rows, limit)) for rows in records]), None
        yield make("rank_records", f"Given records with 'team' string and 'score' integer, return at most {n} records ranked by descending score, then ascending team. Exact ties retain input order. Return a new list.",
                   f"return sorted(value, key=lambda row: (-row['score'], row['team']))[:{n}]",
                   [((rows,), _rank_oracle(rows, n)) for rows in records + [[{"team": "b", "score": 2}, {"team": "a", "score": 2}, {"team": "a", "score": 2}]]]), None
        mappings = [{}, {"a": [1, 2], "b": [2, 3, 3], "c": []}, {"x": [n, n, n], "z": [0]}]
        yield make("invert_memberships", f"Given a dictionary mapping strings to lists of integers, invert memberships for integer values at least {limit}. Return integer keys mapped to sorted unique lists of original string keys. Repeated membership in the same list counts once.",
                   f"result = {{}}\nfor key, members in value.items():\n    for member in set(members):\n        if member >= {limit}:\n            result.setdefault(member, []).append(key)\nreturn {{member: sorted(keys) for member, keys in result.items()}}",
                   [((m,), {v: sorted(k for k, vs in m.items() if v in vs) for v in set(itertools.chain.from_iterable(m.values())) if v >= limit}) for m in mappings]), None
        yield make("mapping_merge", f"Given a list of string-to-integer dictionaries, add values for matching keys. Return only keys whose final total is at least {limit}, including any qualifying zero or negative total.",
                   f"result = {{}}\nfor mapping in value:\n    for key, amount in mapping.items():\n        result[key] = result.get(key, 0) + amount\nreturn {{key: amount for key, amount in result.items() if amount >= {limit}}}",
                   [((ms,), _merge_oracle(ms, limit)) for ms in [[], [{"a": 2}, {"a": -2, "b": 8}], [{"x": -9}, {"x": 6}], [{}]]]), None

        integers = [0, 1, -1, n, n ** 4 + 3, -12345, 1024]
        yield make("digit_sum", f"Given any integer, return the sum of the digits of its absolute value in base {n}. The digit sum of zero is 0.",
                   f"number = abs(value)\ntotal = 0\nwhile number:\n    number, digit = divmod(number, {n})\n    total += digit\nreturn total",
                   [((x,), _digits_oracle(x, n)) for x in integers]), None
        yield make("valuation", f"Given a positive integer, return how many times it can be divided exactly by {n} before it ceases to be divisible. For input 1 return 0. The divisor need not be prime.",
                   f"count = 0\nwhile value % {n} == 0:\n    value //= {n}\n    count += 1\nreturn count",
                   [((x,), _valuation_oracle(x, n)) for x in [1, n, n ** 2, n ** 4, n ** 3 * (n + 1), n + 1]]), None
        yield make("divisors_above", f"Given a positive integer, return all positive divisors greater than or equal to {n} in ascending order.",
                   f"small = []\nlarge = []\nd = 1\nwhile d * d <= value:\n    if value % d == 0:\n        if d >= {n}:\n            small.append(d)\n        other = value // d\n        if other != d and other >= {n}:\n            large.append(other)\n    d += 1\nreturn small + large[::-1]",
                   [((x,), [d for d in range(n, x + 1) if x % d == 0]) for x in [1, 12, 36, 49, 97, n * n]]), None
        yield make("round_up_multiple", f"Given any integer, return the smallest integer greater than or equal to it that is divisible by positive divisor {n}. Handle negative values using mathematical ceiling.",
                   f"return -((-value) // {n}) * {n}",
                   [((x,), next(i for i in range(x, x + n) if i % n == 0)) for x in integers]), None
        matrices = [[], [[]], [[1, 2], [3]], [[], [4, 5, 6], [7]], [[1], [2], [3]]]
        yield make("ragged_transpose", f"Transpose a ragged list of rows. Pad missing entries with integer {limit} up to the longest row's length; return lists, not tuples. No columns means [].",
                   f"width = max((len(row) for row in value), default=0)\nreturn [[row[column] if column < len(row) else {limit} for row in value] for column in range(width)]",
                   [((m,), [list(col) for col in itertools.zip_longest(*m, fillvalue=limit)]) for m in matrices]), None
        yield make("matrix_bounded_rows", f"Given a rectangular or ragged numeric matrix, return the indices of rows whose sum is at least {limit}. Empty rows have sum zero; keep index order.",
                   f"return [i for i, row in enumerate(value) if sum(row) >= {limit}]",
                   [((m,), _row_indices_oracle(m, limit)) for m in matrices + [[[-9], [3, 5], []]]]), None
        intervals = [[], [(1, 3), (2, 6), (12, 13)], [(5, 5), (1, 2), (3, 4)], [(-8, -5), (-3, 0), (0, 0)]]
        yield make("merge_near_intervals", f"Given (start, end) integer tuples with start <= end, sort and merge intervals whenever the next start is at most the current end + {n}. Return merged tuples in order. Do not mutate input.",
                   f"result = []\nfor start, end in sorted(value):\n    if result and start <= result[-1][1] + {n}:\n        result[-1] = (result[-1][0], max(result[-1][1], end))\n    else:\n        result.append((start, end))\nreturn result",
                   [((xs,), _interval_oracle(xs, n)) for xs in intervals]), None
        yield make("subsequence_indices", f"Given text, return the starting indices of all occurrences of literal pattern {separator!r}, including overlapping occurrences. The pattern is nonempty. Matching is case-sensitive.",
                   f"pattern = {separator!r}\nresult = []\nstart = 0\nwhile True:\n    index = value.find(pattern, start)\n    if index < 0:\n        return result\n    result.append(index)\n    start = index + 1",
                   [((s,), [i for i in range(len(s)) if s.startswith(separator, i)]) for s in ["", separator * 5, "a" + separator + "b" + separator, "abcdef"]]), None


def _rotate_words_oracle(text, count):
    words = deque(text.split())
    words.rotate(count)
    return " ".join(words)


def _chunks_oracle(xs, size):
    result = []
    current = []
    for x in xs:
        current.append(x)
        if len(current) == size:
            result.append(current)
            current = []
    if current:
        result.append(current)
    return result


def _between_oracle(xs, marker):
    positions = [i for i, x in enumerate(xs) if x == marker]
    return sum(xs[positions[0] + 1:positions[1]]) if len(positions) >= 2 else None


def _nearest_oracle(xs, target):
    if not xs:
        return None
    distance = min(abs(x - target) for x in xs)
    return min(x for x in xs if abs(x - target) == distance)


def _group_oracle(rows, limit):
    teams = {r["team"] for r in rows if r["score"] >= limit}
    return {team: sum(r["score"] for r in rows if r["team"] == team and r["score"] >= limit) for team in teams}


def _rank_oracle(rows, count):
    by_team = sorted(rows, key=lambda r: r["team"])
    return sorted(by_team, key=lambda r: r["score"], reverse=True)[:count]


def _merge_oracle(mappings, limit):
    keys = set(itertools.chain.from_iterable(mappings))
    totals = {key: sum(m.get(key, 0) for m in mappings) for key in keys}
    return {key: total for key, total in totals.items() if total >= limit}


def _digits_oracle(number, base):
    number = abs(number)
    power = 1
    result = 0
    while power <= number:
        result += number // power % base
        power *= base
    return result


def _valuation_oracle(number, divisor):
    power = divisor
    result = 0
    while number % power == 0:
        result += 1
        power *= divisor
    return result


def _row_indices_oracle(matrix, limit):
    result = []
    for index, row in enumerate(matrix):
        total = 0
        for item in row:
            total += item
        if total >= limit:
            result.append(index)
    return result


def _interval_oracle(intervals, gap):
    # Build connected components of the interval proximity graph; unlike the
    # answer's greedy sweep this checks every pair until transitive closure.
    components = [[pair] for pair in intervals]
    changed = True
    while changed:
        changed = False
        for i in range(len(components)):
            for j in range(i + 1, len(components)):
                if any(a <= d + gap and c <= b + gap for a, b in components[i] for c, d in components[j]):
                    components[i].extend(components.pop(j))
                    changed = True
                    break
            if changed:
                break
    return sorted((min(a for a, _ in group), max(b for _, b in group)) for group in components)


def compile_trusted_template(code: str, name: str = "solve"):
    """Only call with this module's own authored templates, never external text.

    Restricted builtins are defense in depth, NOT a security sandbox. There is
    intentionally no CLI option that accepts code or a preexisting JSONL file.
    """
    allowed = {name: globals().get(name, getattr(__import__("builtins"), name, None))
               for name in ("abs", "dict", "divmod", "enumerate", "len", "list", "max", "min", "range", "set", "sorted", "sum")}
    namespace = {"__builtins__": allowed}
    exec(compile(code, "<trusted-original-curriculum>", "exec"), namespace)
    return namespace[name]


def check(exercise: Exercise, code: str | None = None) -> tuple[int, list[int]]:
    """Verify outputs and input preservation on independently computed cases."""
    import copy
    function = compile_trusted_template(code or exercise.code, exercise.name)
    failures = []
    for i, (args, expected) in enumerate(exercise.cases):
        inputs = copy.deepcopy(args)
        before = copy.deepcopy(inputs)
        try:
            actual = function(*inputs)
            if actual != expected or inputs != before:
                failures.append(i)
        except Exception:
            failures.append(i)
    return len(exercise.cases), failures


class _EraseConstants(ast.NodeTransformer):
    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant(value=f"<{type(node.value).__name__}>"), node)


def structure_hash(code: str) -> str:
    normalized = ast.dump(_EraseConstants().visit(ast.parse(code)), include_attributes=False)
    return hashlib.sha256(normalized.encode()).hexdigest()


def family_split(family: str) -> str:
    return "development" if int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) % 8 == 0 else "train"


def render(exercise: Exercise, variant: int, broken: str | None) -> tuple[dict, int]:
    checked, failures = check(exercise)
    if failures:
        raise AssertionError(f"Trusted template failed: {exercise.family}, cases={failures}")
    counterexample = None
    if broken:
        _, broken_failures = check(exercise, broken)
        counterexample = broken_failures[0] if broken_failures else None
    example_indices = [0, len(exercise.cases) - 1]
    if counterexample is not None:
        example_indices.append(counterexample)
    else:
        example_indices.append(min(3, len(exercise.cases) - 1))
    examples = []
    for index in dict.fromkeys(example_indices):
        args, expected = exercise.cases[index]
        examples.append(f"solve({', '.join(repr(a) for a in args)}) == {expected!r}")
    introductions = [
        "Write a Python function solve for this specification.",
        "Implement solve in Python; use only the standard language and builtins.",
        "Please return a complete Python definition named solve.",
        "I need a reusable Python function solve with the following behavior.",
    ]
    if counterexample is not None:
        prompt = ("Fix this Python function so that it meets the specification. Return the complete corrected code.\n\n"
                  + exercise.description + "\n\nBroken implementation:\n```python\n" + broken.rstrip() + "\n```")
    else:
        prompt = introductions[variant % len(introductions)] + "\n\n" + exercise.description
    prompt += "\n\nExamples (all must hold):\n" + "\n".join(examples)
    return {"prompt": prompt, "response": "```python\n" + exercise.code.rstrip() + "\n```",
            "source": f"{VERSION}/{family_split(exercise.family)}/{exercise.family}"}, checked


def build(output: Path, variants: int = 8, compositions: int = 150) -> dict:
    if not 1 <= variants <= 8 or not 1 <= compositions <= 200:
        raise ValueError("variants must be 1..8 and compositions must be 1..200")
    output.mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "development": []}
    preference_rows = {"train": [], "development": []}
    families = {"train": set(), "development": set()}
    structures = set()
    seen_code = set()
    seen_prompts = set()
    checks = 0
    duplicates = 0
    bugfixes = 0
    per_family = Counter()
    examples = itertools.chain(pipeline_exercises(variants, compositions), standalone_exercises(variants))
    for index, (exercise, broken) in enumerate(examples):
        # Deduplicate identical code, even when incidental prompt examples differ.
        code_hash = hashlib.sha256(ast.dump(ast.parse(exercise.code)).encode()).hexdigest()
        if code_hash in seen_code:
            duplicates += 1
            continue
        row, case_count = render(exercise, index, broken)
        if row["prompt"] in seen_prompts:
            duplicates += 1
            continue
        seen_code.add(code_hash)
        seen_prompts.add(row["prompt"])
        split = family_split(exercise.family)
        rows[split].append(row)
        families[split].add(exercise.family)
        per_family[exercise.family] += 1
        structures.add(structure_hash(exercise.code))
        checks += case_count
        bugfixes += "Broken implementation:" in row["prompt"]
        if "Broken implementation:" in row["prompt"]:
            preference_rows[split].append({
                "prompt": row["prompt"],
                "chosen": row["response"],
                "rejected": "```python\n" + broken.rstrip() + "\n```",
                "source": row["source"],
            })
    assert not families["train"] & families["development"]
    file_info = {}
    for split, split_rows in rows.items():
        path = output / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in split_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        file_info[split] = {"path": str(path), "examples": len(split_rows),
                            "families": len(families[split]), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    preference_file_info = {}
    for split, split_rows in preference_rows.items():
        filename = "prefs_train.jsonl" if split == "train" else "prefs_dev.jsonl"
        path = output / filename
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in split_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        preference_file_info[split] = {
            "path": str(path), "examples": len(split_rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest = {
        "version": VERSION,
        "provenance": "Original hand-authored generic Python templates and their parameterized compositions; no benchmark or held-out evaluation data read.",
        "verification": "Executed only this module's trusted authored templates against independent reference computations; checked input preservation. Every included bug-fix has a failing counterexample for its broken snippet.",
        "split_policy": "Entire ordered operation composition or standalone task family assigned by stable family hash; no family crosses train/development. Primitive operations can recur in different compositions.",
        "dedup_policy": "Exact AST code dedup across the entire dataset and exact prompt dedup. No identifier-renaming expansion.",
        "source_file_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parameters": {"variants": variants, "requested_compositions": compositions},
        "examples": sum(len(v) for v in rows.values()),
        "named_task_families": len(per_family),
        "standalone_task_families": sum(k.startswith("standalone/") for k in per_family),
        "ordered_composition_families": sum(k.startswith("pipeline/") for k in per_family),
        "constant_erased_ast_structures": len(structures),
        "behavioral_parameter_variants_note": "Rows sharing a structure vary actual constants affecting behavior, not independent algorithm families; do not report the row count as structural diversity.",
        "verified_case_executions": checks,
        "bugfix_examples": bugfixes,
        "preference_examples": sum(len(v) for v in preference_rows.values()),
        "preference_policy": "Each preference pair reuses an included bug-fix instruction. Chosen code passes all oracle cases; rejected code omits a required stage and demonstrably fails at least one displayed counterexample. Both answers use identical fenced-code presentation without tests. The SFT family split also controls preference splits.",
        "preference_files": preference_file_info,
        "duplicates_removed": duplicates,
        "files": file_info,
        "families": {key: sorted(value) for key, value in families.items()},
        "examples_per_family": dict(sorted(per_family.items())),
        "limitations": "Synthetic seed supervision with limited template diversity; verification covers finite examples, not a correctness proof. Not benchmark performance evidence. Development measures held-out compositions/families, not wholly unseen primitive operations.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--variants", type=int, default=8)
    parser.add_argument("--compositions", type=int, default=150)
    args = parser.parse_args()
    result = build(args.output_dir, args.variants, args.compositions)
    print(json.dumps({k: result[k] for k in ("examples", "named_task_families", "constant_erased_ast_structures", "verified_case_executions", "bugfix_examples", "duplicates_removed", "files", "preference_files")}, indent=2))


if __name__ == "__main__":
    main()
