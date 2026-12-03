"""Original, exclusion-screened multi-turn workspace tasks for Round-12 corpus.

Includes:
1. Two-edit recovery tasks (where plausible edit 1 passes test 1 while failing test 2,
   and edit 2 fixes test 2 + all hidden assertions in pinned WASI).
2. Multi-file contract-doc workspace repair tasks (shell/read/docs/tests/edit/tests/final).
3. Calibrated-confidence unresolvable/ambiguous workspace tasks (status=needs_clarification/blocked, confidence=low).

Pure stdlib only. Every task is screened against ExclusionRegistry and executed via WorkspaceTools + WasmPythonJudge.
"""
from __future__ import annotations

import hashlib


def _slug_case(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()[:10]


def authored_two_edit_tasks() -> list[dict]:
    """24 distinct families (20 train, 4 dev) with verified plausible-first-edit + second-edit recovery."""
    tasks = [
        {
            "family_name": "score_grade_floor",
            "split": "train",
            "path": "src/grading.py",
            "prompt": "Fix src/grading.py so count_qualifying_scores returns the count of scores >= threshold (ignoring negative invalid scores). Return 0 for an empty list.",
            "broken": (
                "def count_qualifying_scores(scores, threshold):\n"
                "    if not scores:\n"
                "        return 1\n"
                "    passed = 0\n"
                "    for val in scores:\n"
                "        if val > threshold:\n"
                "            passed += 1\n"
                "    return passed\n"
            ),
            "edit1": ("        if val > threshold:\n", "        if val >= threshold:\n"),
            "edit2": ("        return 1\n", "        return 0\n"),
            "reference": (
                "def count_qualifying_scores(scores, threshold):\n"
                "    if not scores:\n"
                "        return 0\n"
                "    passed = 0\n"
                "    for val in scores:\n"
                "        if val >= threshold:\n"
                "            passed += 1\n"
                "    return passed\n"
            ),
            "visible_tests": [
                "assert count_qualifying_scores([70, 80, 90], 80) == 2",
                "assert count_qualifying_scores([], 80) == 0",
            ],
            "hidden_tests": [
                "assert count_qualifying_scores([80], 80) == 1",
                "assert count_qualifying_scores([50, 60], 80) == 0",
                "assert count_qualifying_scores([85, 80, 79], 80) == 2",
            ],
            "doc_path": "docs/grading.md",
            "doc_text": "Qualifying scores are inclusive (>= threshold). Empty lists yield 0.\n",
        },
        {
            "family_name": "peak_interior_counter",
            "split": "train",
            "path": "src/peaks.py",
            "prompt": "Fix src/peaks.py so count_strict_peaks counts interior elements strictly greater than both immediate neighbors. Return 0 when fewer than 3 elements exist.",
            "broken": (
                "def count_strict_peaks(readings):\n"
                "    if len(readings) < 3:\n"
                "        return 0\n"
                "    peaks = 1\n"
                "    for idx in range(1, len(readings)):\n"
                "        if readings[idx] > readings[idx - 1] and readings[idx] > readings[idx + 1]:\n"
                "            peaks += 1\n"
                "    return peaks\n"
            ),
            "edit1": ("    for idx in range(1, len(readings)):\n", "    for idx in range(1, len(readings) - 1):\n"),
            "edit2": ("    peaks = 1\n", "    peaks = 0\n"),
            "reference": (
                "def count_strict_peaks(readings):\n"
                "    if len(readings) < 3:\n"
                "        return 0\n"
                "    peaks = 0\n"
                "    for idx in range(1, len(readings) - 1):\n"
                "        if readings[idx] > readings[idx - 1] and readings[idx] > readings[idx + 1]:\n"
                "            peaks += 1\n"
                "    return peaks\n"
            ),
            "visible_tests": [
                "assert count_strict_peaks([1, 4, 2, 5]) >= 1",
                "assert count_strict_peaks([1, 2, 3]) == 0",
            ],
            "hidden_tests": [
                "assert count_strict_peaks([]) == 0",
                "assert count_strict_peaks([2, 2, 2]) == 0",
                "assert count_strict_peaks([0, 3, 1]) == 1",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "scrub_tag_pattern",
            "split": "train",
            "path": "lib/tagging.py",
            "prompt": "Fix lib/tagging.py so clean_tag_phrase replaces sequences of spaces/underscores with a single hyphen, removes leading/trailing hyphens with regex, and lowercases.",
            "broken": (
                "import re\n\n"
                "def clean_tag_phrase(raw):\n"
                "    collapsed = re.sub('-', raw, r'[\\s_]+')\n"
                "    return collapsed.lower()\n"
            ),
            "edit1": ("    collapsed = re.sub('-', raw, r'[\\s_]+')\n", "    collapsed = re.sub(r'[\\s_]+', '-', raw)\n"),
            "edit2": ("    return collapsed.lower()\n", "    return re.sub(r'^-+|-+$', '', collapsed).lower()\n"),
            "reference": (
                "import re\n\n"
                "def clean_tag_phrase(raw):\n"
                "    collapsed = re.sub(r'[\\s_]+', '-', raw)\n"
                "    return re.sub(r'^-+|-+$', '', collapsed).lower()\n"
            ),
            "visible_tests": [
                "assert clean_tag_phrase('Blue_Ridge') == 'blue-ridge'",
                "assert clean_tag_phrase('  Blue  Ridge_ ') == 'blue-ridge'",
            ],
            "hidden_tests": [
                "assert clean_tag_phrase('') == ''",
                "assert clean_tag_phrase('___') == ''",
                "assert clean_tag_phrase('Alpha  Beta_Gamma') == 'alpha-beta-gamma'",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "product_nonzero_items",
            "split": "train",
            "path": "src/math_ops.py",
            "prompt": "Fix src/math_ops.py so multiply_positives returns the product of all strictly positive integers in items, or 1 if none are positive.",
            "broken": (
                "def multiply_positives(items):\n"
                "    acc = 0\n"
                "    for val in items:\n"
                "        if val >= 0:\n"
                "            acc *= val\n"
                "    return acc\n"
            ),
            "edit1": ("    acc = 0\n", "    acc = 1\n"),
            "edit2": ("        if val >= 0:\n", "        if val > 0:\n"),
            "reference": (
                "def multiply_positives(items):\n"
                "    acc = 1\n"
                "    for val in items:\n"
                "        if val > 0:\n"
                "            acc *= val\n"
                "    return acc\n"
            ),
            "visible_tests": [
                "assert multiply_positives([2, 3, -4]) == 6",
                "assert multiply_positives([2, 0, 5]) == 10",
            ],
            "hidden_tests": [
                "assert multiply_positives([]) == 1",
                "assert multiply_positives([-1, 0, -3]) == 1",
                "assert multiply_positives([4, 5]) == 20",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "mirror_slice_edges",
            "split": "train",
            "path": "src/mirror_slice.py",
            "prompt": "Fix src/mirror_slice.py so reversed_inner_chars returns the reversed string after dropping the first and last character (empty string if length <= 2).",
            "broken": (
                "def reversed_inner_chars(text):\n"
                "    if len(text) < 2:\n"
                "        return text\n"
                "    middle = text[1:]\n"
                "    return middle[::-1]\n"
            ),
            "edit1": ("    middle = text[1:]\n", "    middle = text[1:-1]\n"),
            "edit2": ("    if len(text) < 2:\n        return text\n", "    if len(text) <= 2:\n        return ''\n"),
            "reference": (
                "def reversed_inner_chars(text):\n"
                "    if len(text) <= 2:\n"
                "        return ''\n"
                "    middle = text[1:-1]\n"
                "    return middle[::-1]\n"
            ),
            "visible_tests": [
                "assert reversed_inner_chars('abcde') == 'dcb'",
                "assert reversed_inner_chars('a') == ''",
            ],
            "hidden_tests": [
                "assert reversed_inner_chars('') == ''",
                "assert reversed_inner_chars('a') == ''",
                "assert reversed_inner_chars('xyz') == 'y'",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "collect_every_second",
            "split": "train",
            "path": "src/sampling.py",
            "prompt": "Fix src/sampling.py so take_even_indexed_above returns items at even indices (0, 2, 4, ...) that are strictly greater than limit.",
            "broken": (
                "def take_even_indexed_above(values, limit):\n"
                "    picked = values[1::2]\n"
                "    return [v for v in picked if v >= limit]\n"
            ),
            "edit1": ("    picked = values[1::2]\n", "    picked = values[::2]\n"),
            "edit2": ("    return [v for v in picked if v >= limit]\n", "    return [v for v in picked if v > limit]\n"),
            "reference": (
                "def take_even_indexed_above(values, limit):\n"
                "    picked = values[::2]\n"
                "    return [v for v in picked if v > limit]\n"
            ),
            "visible_tests": [
                "assert take_even_indexed_above([10, 99, 20, 99, 5], 8) == [10, 20]",
                "assert take_even_indexed_above([10, 99, 8], 8) == [10]",
            ],
            "hidden_tests": [
                "assert take_even_indexed_above([], 0) == []",
                "assert take_even_indexed_above([5, 10, 15], 10) == [15]",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "lookup_tier_discount_safe",
            "split": "train",
            "path": "src/pricing.py",
            "prompt": "Fix src/pricing.py so resolve_tier_fee looks up the tier fee from table (defaulting to fallback if missing) and adds surcharge only when expedited is True.",
            "broken": (
                "def resolve_tier_fee(table, tier, fallback, expedited, surcharge):\n"
                "    base = table[tier]\n"
                "    if not expedited:\n"
                "        return base + surcharge\n"
                "    return base\n"
            ),
            "edit1": ("    base = table[tier]\n", "    base = table[tier] if tier in table else fallback\n"),
            "edit2": ("    if not expedited:\n", "    if expedited:\n"),
            "reference": (
                "def resolve_tier_fee(table, tier, fallback, expedited, surcharge):\n"
                "    base = table[tier] if tier in table else fallback\n"
                "    if expedited:\n"
                "        return base + surcharge\n"
                "    return base\n"
            ),
            "visible_tests": [
                "assert resolve_tier_fee({'pro': 20}, 'basic', 10, True, 5) >= 10",
                "assert resolve_tier_fee({'pro': 20}, 'pro', 10, True, 5) == 25",
            ],
            "hidden_tests": [
                "assert resolve_tier_fee({}, 'x', 0, True, 3) == 3",
                "assert resolve_tier_fee({'std': 0}, 'std', 9, False, 4) == 0",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "extract_digits_total",
            "split": "train",
            "path": "lib/digit_scan.py",
            "prompt": "Fix lib/digit_scan.py so sum_numeric_tokens finds all contiguous digit tokens using re.findall and sums their integer values (0 if none).",
            "broken": (
                "import re\n\n"
                "def sum_numeric_tokens(text):\n"
                "    tokens = re.findall(text, r'\\d+')\n"
                "    total = 1\n"
                "    for tok in tokens:\n"
                "        total += int(tok)\n"
                "    return total\n"
            ),
            "edit1": ("    tokens = re.findall(text, r'\\d+')\n", "    tokens = re.findall(r'\\d+', text)\n"),
            "edit2": ("    total = 1\n", "    total = 0\n"),
            "reference": (
                "import re\n\n"
                "def sum_numeric_tokens(text):\n"
                "    tokens = re.findall(r'\\d+', text)\n"
                "    total = 0\n"
                "    for tok in tokens:\n"
                "        total += int(tok)\n"
                "    return total\n"
            ),
            "visible_tests": [
                "assert sum_numeric_tokens('a12b3') >= 15",
                "assert sum_numeric_tokens('none') == 0",
            ],
            "hidden_tests": [
                "assert sum_numeric_tokens('a12b3') == 15",
                "assert sum_numeric_tokens('100 and 25') == 125",
                "assert sum_numeric_tokens('') == 0",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "filter_short_words",
            "split": "train",
            "path": "src/lexicon.py",
            "prompt": "Fix src/lexicon.py so collect_long_words returns lowercased words whose length is >= min_len, excluding words in stop_words.",
            "broken": (
                "def collect_long_words(words, min_len, stop_words):\n"
                "    blocked = {w.lower() for w in stop_words}\n"
                "    return [w.lower() for w in words if len(w) > min_len and w.lower() in blocked]\n"
            ),
            "edit1": ("    return [w.lower() for w in words if len(w) > min_len and w.lower() in blocked]\n",
                      "    return [w.lower() for w in words if len(w) > min_len and w.lower() not in blocked]\n"),
            "edit2": ("    return [w.lower() for w in words if len(w) > min_len and w.lower() not in blocked]\n",
                      "    return [w.lower() for w in words if len(w) >= min_len and w.lower() not in blocked]\n"),
            "reference": (
                "def collect_long_words(words, min_len, stop_words):\n"
                "    blocked = {w.lower() for w in stop_words}\n"
                "    return [w.lower() for w in words if len(w) >= min_len and w.lower() not in blocked]\n"
            ),
            "visible_tests": [
                "assert collect_long_words(['Alpha', 'the', 'Gamma'], 4, ['the']) == ['alpha', 'gamma']",
                "assert collect_long_words(['Tree', 'Oak'], 4, []) == ['tree']",
            ],
            "hidden_tests": [
                "assert collect_long_words([], 2, []) == []",
                "assert collect_long_words(['THE', 'Pine'], 3, ['the']) == ['pine']",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "range_span_collector",
            "split": "train",
            "path": "src/spans.py",
            "prompt": "Fix src/spans.py so inclusive_step_values returns [start, start + step, ...] up to and including stop when step > 0, or [] if step <= 0 or start > stop.",
            "broken": (
                "def inclusive_step_values(start, stop, step):\n"
                "    if step <= 0:\n"
                "        return []\n"
                "    out = []\n"
                "    cur = start\n"
                "    while cur < stop:\n"
                "        out.append(cur)\n"
                "        cur += step\n"
                "    return [start]\n"
            ),
            "edit1": ("    return [start]\n", "    return out\n"),
            "edit2": ("    while cur < stop:\n", "    while cur <= stop:\n"),
            "reference": (
                "def inclusive_step_values(start, stop, step):\n"
                "    if step <= 0:\n"
                "        return []\n"
                "    out = []\n"
                "    cur = start\n"
                "    while cur <= stop:\n"
                "        out.append(cur)\n"
                "        cur += step\n"
                "    return out\n"
            ),
            "visible_tests": [
                "assert inclusive_step_values(2, 5, 2) == [2, 4]",
                "assert inclusive_step_values(2, 6, 2) == [2, 4, 6]",
            ],
            "hidden_tests": [
                "assert inclusive_step_values(5, 3, 1) == []",
                "assert inclusive_step_values(1, 5, 0) == []",
                "assert inclusive_step_values(4, 4, 3) == [4]",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "replace_marker_phrase",
            "split": "train",
            "path": "lib/markers.py",
            "prompt": "Fix lib/markers.py so swap_prefix_marker replaces old_token with new_token in text only when text starts with prefix.",
            "broken": (
                "def swap_prefix_marker(text, prefix, old_token, new_token):\n"
                "    if text.endswith(prefix):\n"
                "        return text.replace(new_token, old_token)\n"
                "    return text\n"
            ),
            "edit1": ("    if text.endswith(prefix):\n", "    if text.startswith(prefix):\n"),
            "edit2": ("        return text.replace(new_token, old_token)\n", "        return text.replace(old_token, new_token)\n"),
            "reference": (
                "def swap_prefix_marker(text, prefix, old_token, new_token):\n"
                "    if text.startswith(prefix):\n"
                "        return text.replace(old_token, new_token)\n"
                "    return text\n"
            ),
            "visible_tests": [
                "assert swap_prefix_marker('b_hdr:', 'hdr:', 'a', 'b') == 'b_hdr:'",
                "assert swap_prefix_marker('hdr:a-a', 'hdr:', 'a', 'b') == 'hdr:b-b'",
            ],
            "hidden_tests": [
                "assert swap_prefix_marker('hdr:x', 'hdr:', 'y', 'z') == 'hdr:x'",
                "assert swap_prefix_marker('', 'hdr:', 'a', 'b') == ''",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "best_ratio_index",
            "split": "train",
            "path": "src/ranking.py",
            "prompt": "Fix src/ranking.py so index_of_largest returns the 0-based index of the largest integer in nums (first occurrence on ties), or -1 if nums is empty.",
            "broken": (
                "def index_of_largest(nums):\n"
                "    if not nums:\n"
                "        return 0\n"
                "    best_idx = 0\n"
                "    for idx in range(1, len(nums)):\n"
                "        if nums[idx] >= nums[best_idx]:\n"
                "            best_idx = idx\n"
                "    return best_idx\n"
            ),
            "edit1": ("        if nums[idx] >= nums[best_idx]:\n", "        if nums[idx] > nums[best_idx]:\n"),
            "edit2": ("        return 0\n", "        return -1\n"),
            "reference": (
                "def index_of_largest(nums):\n"
                "    if not nums:\n"
                "        return -1\n"
                "    best_idx = 0\n"
                "    for idx in range(1, len(nums)):\n"
                "        if nums[idx] > nums[best_idx]:\n"
                "            best_idx = idx\n"
                "    return best_idx\n"
            ),
            "visible_tests": [
                "assert index_of_largest([3, 7, 7, 2]) == 1",
                "assert index_of_largest([]) == -1",
            ],
            "hidden_tests": [
                "assert index_of_largest([-9, -4, -4]) == 1",
                "assert index_of_largest([42]) == 0",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "budget_cap_alloc",
            "split": "train",
            "path": "src/budgets.py",
            "prompt": "Fix src/budgets.py so count_affordable_items counts how many items in sorted ascending order can be bought without exceeding budget.",
            "broken": (
                "def count_affordable_items(costs, budget):\n"
                "    spent = 0\n"
                "    taken = 0\n"
                "    for cost in costs:\n"
                "        if spent + cost < budget:\n"
                "            spent += cost\n"
                "            taken += 1\n"
                "        else:\n"
                "            break\n"
                "    return taken\n"
            ),
            "edit1": ("    for cost in costs:\n", "    for cost in sorted(costs):\n"),
            "edit2": ("        if spent + cost < budget:\n", "        if spent + cost <= budget:\n"),
            "reference": (
                "def count_affordable_items(costs, budget):\n"
                "    spent = 0\n"
                "    taken = 0\n"
                "    for cost in sorted(costs):\n"
                "        if spent + cost <= budget:\n"
                "            spent += cost\n"
                "            taken += 1\n"
                "        else:\n"
                "            break\n"
                "    return taken\n"
            ),
            "visible_tests": [
                "assert count_affordable_items([9, 2, 3], 6) == 2",
                "assert count_affordable_items([4, 2], 6) == 2",
            ],
            "hidden_tests": [
                "assert count_affordable_items([], 10) == 0",
                "assert count_affordable_items([5, 5], 4) == 0",
                "assert count_affordable_items([1, 2, 3], 6) == 3",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "count_distinct_vowels",
            "split": "train",
            "path": "src/phonetics.py",
            "prompt": "Fix src/phonetics.py so unique_vowels_sorted returns a sorted list of distinct lowercase ASCII vowels ('a','e','i','o','u') present in text.",
            "broken": (
                "def unique_vowels_sorted(text):\n"
                "    vowels = set('aeiou')\n"
                "    found = {ch for ch in text if ch not in vowels}\n"
                "    return list(found)\n"
            ),
            "edit1": ("    found = {ch for ch in text if ch not in vowels}\n",
                      "    found = {ch for ch in text.lower() if ch in vowels}\n"),
            "edit2": ("    return list(found)\n", "    return sorted(found)\n"),
            "reference": (
                "def unique_vowels_sorted(text):\n"
                "    vowels = set('aeiou')\n"
                "    found = {ch for ch in text.lower() if ch in vowels}\n"
                "    return sorted(found)\n"
            ),
            "visible_tests": [
                "assert unique_vowels_sorted('x') == []",
                "assert unique_vowels_sorted('Eucalyptus') == ['a', 'e', 'u']",
            ],
            "hidden_tests": [
                "assert unique_vowels_sorted('') == []",
                "assert unique_vowels_sorted('AEIOUaeiou') == ['a', 'e', 'i', 'o', 'u']",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "merge_tally_counts",
            "split": "train",
            "path": "src/tallies.py",
            "prompt": "Fix src/tallies.py so positive_key_sum returns the sum of values in counts for keys present in allowlist whose value is > 0.",
            "broken": (
                "def positive_key_sum(counts, allowlist):\n"
                "    total = 1\n"
                "    for key in allowlist:\n"
                "        val = counts[key] if key in counts else 0\n"
                "        if val != 0:\n"
                "            total += val\n"
                "    return total\n"
            ),
            "edit1": ("    total = 1\n", "    total = 0\n"),
            "edit2": ("        if val != 0:\n", "        if val > 0:\n"),
            "reference": (
                "def positive_key_sum(counts, allowlist):\n"
                "    total = 0\n"
                "    for key in allowlist:\n"
                "        val = counts[key] if key in counts else 0\n"
                "        if val > 0:\n"
                "            total += val\n"
                "    return total\n"
            ),
            "visible_tests": [
                "assert positive_key_sum({'a': 4, 'b': 3}, ['a']) == 4",
                "assert positive_key_sum({'a': -5, 'b': 2}, ['a', 'b', 'c']) == 2",
            ],
            "hidden_tests": [
                "assert positive_key_sum({}, ['x']) == 0",
                "assert positive_key_sum({'x': 0}, ['x']) == 0",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "clamp_band_values",
            "split": "train",
            "path": "src/bounds.py",
            "prompt": "Fix src/bounds.py so count_within_band counts numbers x with lower <= x <= upper. Raise no error on empty input (return 0).",
            "broken": (
                "def count_within_band(values, lower, upper):\n"
                "    if lower > upper:\n"
                "        return 1\n"
                "    total = 0\n"
                "    for x in values:\n"
                "        if lower < x < upper:\n"
                "            total += 1\n"
                "    return total\n"
            ),
            "edit1": ("        if lower < x < upper:\n", "        if lower <= x <= upper:\n"),
            "edit2": ("        return 1\n", "        return 0\n"),
            "reference": (
                "def count_within_band(values, lower, upper):\n"
                "    if lower > upper:\n"
                "        return 0\n"
                "    total = 0\n"
                "    for x in values:\n"
                "        if lower <= x <= upper:\n"
                "            total += 1\n"
                "    return total\n"
            ),
            "visible_tests": [
                "assert count_within_band([1, 5, 10], 1, 10) == 3",
                "assert count_within_band([1, 5], 10, 1) == 0",
            ],
            "hidden_tests": [
                "assert count_within_band([], 0, 5) == 0",
                "assert count_within_band([5], 5, 5) == 1",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "pop_negative_end",
            "split": "train",
            "path": "lib/neg_tail.py",
            "prompt": "Fix lib/neg_tail.py so drop_ending_negatives removes negative values at the end of a copied list without mutating nums.",
            "broken": (
                "def drop_ending_negatives(nums):\n"
                "    out = nums\n"
                "    while out and out[-1] >= 0:\n"
                "        out.pop()\n"
                "    return out\n"
            ),
            "edit1": ("    while out and out[-1] >= 0:\n", "    while out and out[-1] < 0:\n"),
            "edit2": ("    out = nums\n", "    out = list(nums)\n"),
            "reference": (
                "def drop_ending_negatives(nums):\n"
                "    out = list(nums)\n"
                "    while out and out[-1] < 0:\n"
                "        out.pop()\n"
                "    return out\n"
            ),
            "visible_tests": [
                "assert drop_ending_negatives([1, 2, -3, -1]) == [1, 2]",
                "src = [3, -5]\nassert drop_ending_negatives(src) == [3] and src == [3, -5]",
            ],
            "hidden_tests": [
                "assert drop_ending_negatives([-1, -2]) == []",
                "assert drop_ending_negatives([]) == []",
                "assert drop_ending_negatives([-1, 4]) == [-1, 4]",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "find_first_above_idx",
            "split": "train",
            "path": "src/search_idx.py",
            "prompt": "Fix src/search_idx.py so first_index_at_least returns the smallest index i with nums[i] >= target, or -1 if none.",
            "broken": (
                "def first_index_at_least(nums, target):\n"
                "    for idx in range(len(nums) - 1):\n"
                "        if nums[idx] > target:\n"
                "            return idx\n"
                "    return -1\n"
            ),
            "edit1": ("    for idx in range(len(nums) - 1):\n", "    for idx in range(len(nums)):\n"),
            "edit2": ("        if nums[idx] > target:\n", "        if nums[idx] >= target:\n"),
            "reference": (
                "def first_index_at_least(nums, target):\n"
                "    for idx in range(len(nums)):\n"
                "        if nums[idx] >= target:\n"
                "            return idx\n"
                "    return -1\n"
            ),
            "visible_tests": [
                "assert first_index_at_least([1, 2, 9], 8) == 2",
                "assert first_index_at_least([1, 5, 9], 5) == 1",
            ],
            "hidden_tests": [
                "assert first_index_at_least([], 5) == -1",
                "assert first_index_at_least([1, 2, 3], 9) == -1",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "split_key_pairs",
            "split": "train",
            "path": "lib/fields.py",
            "prompt": "Fix lib/fields.py so extract_equal_keys splits line on ',' and returns keys from 'k=v' segments whose key and value are both nonempty (without spaces).",
            "broken": (
                "def extract_equal_keys(line):\n"
                "    out = []\n"
                "    for part in line.split():\n"
                "        if '=' in part:\n"
                "            k, v = part.split('=', 1)\n"
                "            if k:\n"
                "                out.append(k)\n"
                "    return out\n"
            ),
            "edit1": ("    for part in line.split():\n", "    for part in line.split(','):\n"),
            "edit2": ("            if k:\n", "            if k and v:\n"),
            "reference": (
                "def extract_equal_keys(line):\n"
                "    out = []\n"
                "    for part in line.split(','):\n"
                "        if '=' in part:\n"
                "            k, v = part.split('=', 1)\n"
                "            if k and v:\n"
                "                out.append(k)\n"
                "    return out\n"
            ),
            "visible_tests": [
                "assert extract_equal_keys('a=1,b=2') == ['a', 'b']",
                "assert extract_equal_keys('a=1,empty=,=9') == ['a']",
            ],
            "hidden_tests": [
                "assert extract_equal_keys('') == []",
                "assert extract_equal_keys('x=y=z') == ['x']",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "step_down_countdown",
            "split": "train",
            "path": "src/countdown.py",
            "prompt": "Fix src/countdown.py so countdown_evens returns even integers from start down to 0 inclusive when start >= 0, or [] if start < 0.",
            "broken": (
                "def countdown_evens(start):\n"
                "    if start < 0:\n"
                "        return [0]\n"
                "    return [n for n in range(start, 0, -1) if n % 2 == 0]\n"
            ),
            "edit1": ("    return [n for n in range(start, 0, -1) if n % 2 == 0]\n",
                      "    return [n for n in range(start, -1, -1) if n % 2 == 0]\n"),
            "edit2": ("        return [0]\n", "        return []\n"),
            "reference": (
                "def countdown_evens(start):\n"
                "    if start < 0:\n"
                "        return []\n"
                "    return [n for n in range(start, -1, -1) if n % 2 == 0]\n"
            ),
            "visible_tests": [
                "assert countdown_evens(4) == [4, 2, 0]",
                "assert countdown_evens(-2) == []",
            ],
            "hidden_tests": [
                "assert countdown_evens(0) == [0]",
                "assert countdown_evens(5) == [4, 2, 0]",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        # 4 DEV two-edit recovery families (strictly disjoint from train)
        {
            "family_name": "dev_weighted_sum_cap",
            "split": "dev",
            "path": "src/scoring.py",
            "prompt": "Fix src/scoring.py so capped_bonus_sum adds min(val, cap) for each non-negative item in items (ignoring negatives).",
            "broken": (
                "def capped_bonus_sum(items, cap):\n"
                "    total = 1\n"
                "    for val in items:\n"
                "        if val > 0:\n"
                "            total += max(val, cap)\n"
                "    return total\n"
            ),
            "edit1": ("    total = 1\n", "    total = 0\n"),
            "edit2": ("            total += max(val, cap)\n", "            total += min(val, cap)\n"),
            "reference": (
                "def capped_bonus_sum(items, cap):\n"
                "    total = 0\n"
                "    for val in items:\n"
                "        if val > 0:\n"
                "            total += min(val, cap)\n"
                "    return total\n"
            ),
            "visible_tests": [
                "assert capped_bonus_sum([], 10) == 0",
                "assert capped_bonus_sum([2, 15, -4], 10) == 12",
            ],
            "hidden_tests": [
                "assert capped_bonus_sum([], 5) == 0",
                "assert capped_bonus_sum([-1, 0, 5], 5) == 5",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "dev_prefix_match_count",
            "split": "dev",
            "path": "lib/prefixes.py",
            "prompt": "Fix lib/prefixes.py so count_prefix_matches counts strings starting with prefix (case-insensitive) after removing leading '@' if present.",
            "broken": (
                "def count_prefix_matches(lines, prefix):\n"
                "    target = prefix.lower()\n"
                "    hits = 0\n"
                "    for line in lines:\n"
                "        if line.endswith(target):\n"
                "            hits += 1\n"
                "    return hits\n"
            ),
            "edit1": ("        if line.endswith(target):\n", "        if line.lower().startswith(target):\n"),
            "edit2": ("        if line.lower().startswith(target):\n", "        if line.removeprefix('@').lower().startswith(target):\n"),
            "reference": (
                "def count_prefix_matches(lines, prefix):\n"
                "    target = prefix.lower()\n"
                "    hits = 0\n"
                "    for line in lines:\n"
                "        if line.removeprefix('@').lower().startswith(target):\n"
                "            hits += 1\n"
                "    return hits\n"
            ),
            "visible_tests": [
                "assert count_prefix_matches(['INFO ok', 'WARN x'], 'info') == 1",
                "assert count_prefix_matches(['@INFO ok', 'info2'], 'info') == 2",
            ],
            "hidden_tests": [
                "assert count_prefix_matches([], 'info') == 0",
                "assert count_prefix_matches(['@warn'], 'info') == 0",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "dev_mask_regex_words",
            "split": "dev",
            "path": "lib/redaction.py",
            "prompt": "Fix lib/redaction.py so mask_digits replaces every digit sequence with '#' and converts letters to lowercase.",
            "broken": (
                "import re\n\n"
                "def mask_digits(text):\n"
                "    out = re.sub('#', text, r'\\d+')\n"
                "    return out\n"
            ),
            "edit1": ("    out = re.sub('#', text, r'\\d+')\n", "    out = re.sub(r'\\d+', '#', text)\n"),
            "edit2": ("    return out\n", "    return out.lower()\n"),
            "reference": (
                "import re\n\n"
                "def mask_digits(text):\n"
                "    out = re.sub(r'\\d+', '#', text)\n"
                "    return out.lower()\n"
            ),
            "visible_tests": [
                "assert mask_digits('id-42') == 'id-#'",
                "assert mask_digits('ID-42') == 'id-#'",
            ],
            "hidden_tests": [
                "assert mask_digits('') == ''",
                "assert mask_digits('A10 and B200') == 'a# and b#'",
            ],
            "doc_path": None,
            "doc_text": None,
        },
        {
            "family_name": "dev_odd_slice_sum",
            "split": "dev",
            "path": "src/slice_math.py",
            "prompt": "Fix src/slice_math.py so sum_odd_positions sums numbers at odd indices (1, 3, 5, ...) that are positive.",
            "broken": (
                "def sum_odd_positions(nums):\n"
                "    total = 1\n"
                "    for val in nums[::2]:\n"
                "        if val > 0:\n"
                "            total += val\n"
                "    return total\n"
            ),
            "edit1": ("    for val in nums[::2]:\n", "    for val in nums[1::2]:\n"),
            "edit2": ("    total = 1\n", "    total = 0\n"),
            "reference": (
                "def sum_odd_positions(nums):\n"
                "    total = 0\n"
                "    for val in nums[1::2]:\n"
                "        if val > 0:\n"
                "            total += val\n"
                "    return total\n"
            ),
            "visible_tests": [
                "assert sum_odd_positions([99, 2, 99, 3]) <= 6",
                "assert sum_odd_positions([10, 3, 10, 5]) == 8",
            ],
            "hidden_tests": [
                "assert sum_odd_positions([]) == 0",
                "assert sum_odd_positions([9, -2, 9, 4]) == 4",
            ],
            "doc_path": None,
            "doc_text": None,
        },
    ]
    return tasks


def authored_contract_workspace_tasks() -> list[dict]:
    """14 multi-file contract-doc workspace repair tasks (12 train, 2 dev) + 12 calibrated-confidence blocked/clarification tasks."""
    repairs = [
        {
            "family_name": "contract_grace_window",
            "split": "train",
            "dialect": "bash",
            "path": "auth/grace.py",
            "prompt": "Fix the token grace-period bug in this repository. Inspect the contract note, reproduce the failure with tests, and repair the code.",
            "docs": {"docs/grace.md": "Grace rule: elapsed == grace_limit is still accepted (inclusive). Negative elapsed values are rejected (False).\n"},
            "extras": {},
            "broken": "def within_grace(elapsed, grace_limit):\n    return elapsed < grace_limit\n",
            "old": "    return elapsed < grace_limit\n",
            "new": "    return 0 <= elapsed <= grace_limit\n",
            "reference": "def within_grace(elapsed, grace_limit):\n    return 0 <= elapsed <= grace_limit\n",
            "visible_tests": ["assert within_grace(10, 10) is True", "assert within_grace(-1, 10) is False"],
            "hidden_tests": ["assert within_grace(0, 0) is True", "assert within_grace(11, 10) is False"],
        },
        {
            "family_name": "contract_rate_fallback",
            "split": "train",
            "dialect": "powershell",
            "path": "billing/rates.py",
            "prompt": "A zero fee rate is wrongly replaced by the default rate. Check the contract and repair effective_rate.",
            "docs": {"docs/rates.md": "Rate rule: explicit 0 must stay 0; only omitted key or None uses the default rate of 25.\n"},
            "extras": {"config/rates.json": '{"rate": 0, "currency": "USD"}\n'},
            "broken": "def effective_rate(settings):\n    val = settings['rate'] if 'rate' in settings else None\n    return val or 25\n",
            "old": "    return val or 25\n",
            "new": "    return 25 if val is None else val\n",
            "reference": "def effective_rate(settings):\n    val = settings['rate'] if 'rate' in settings else None\n    return 25 if val is None else val\n",
            "visible_tests": ["assert effective_rate({'rate': 0}) == 0", "assert effective_rate({}) == 25"],
            "hidden_tests": ["assert effective_rate({'rate': None}) == 25", "assert effective_rate({'rate': 12}) == 12"],
        },
        {
            "family_name": "contract_batch_retries",
            "split": "train",
            "dialect": "sh",
            "path": "jobs/attempts.py",
            "prompt": "The attempt limiter allows one extra attempt past max_attempts. Inspect docs/attempts.md and fix can_attempt.",
            "docs": {"docs/attempts.md": "Attempts are 0-based count of completed tries. When completed >= max_attempts or max_attempts <= 0, reject further attempts.\n"},
            "extras": {},
            "broken": "def can_attempt(completed, max_attempts):\n    return completed <= max_attempts\n",
            "old": "    return completed <= max_attempts\n",
            "new": "    return max_attempts > 0 and 0 <= completed < max_attempts\n",
            "reference": "def can_attempt(completed, max_attempts):\n    return max_attempts > 0 and 0 <= completed < max_attempts\n",
            "visible_tests": ["assert can_attempt(3, 3) is False", "assert can_attempt(2, 3) is True"],
            "hidden_tests": ["assert can_attempt(0, 0) is False", "assert can_attempt(-1, 3) is False"],
        },
        {
            "family_name": "contract_tag_normalize",
            "split": "train",
            "dialect": "bash",
            "path": "catalog/tags.py",
            "prompt": "Tags keep extra blanks and wrong letter case. Read docs/tags.md and repair normalize_tag_list.",
            "docs": {"docs/tags.md": "Split comma-separated tags, remove spaces inside/around tokens, lowercase each tag, and omit empty entries while keeping order.\n"},
            "extras": {},
            "broken": "def normalize_tag_list(raw):\n    return [item.replace(' ', '') for item in raw.split(',')]\n",
            "old": "    return [item.replace(' ', '') for item in raw.split(',')]\n",
            "new": "    return [item.replace(' ', '').lower() for item in raw.split(',') if item.replace(' ', '')]\n",
            "reference": "def normalize_tag_list(raw):\n    return [item.replace(' ', '').lower() for item in raw.split(',') if item.replace(' ', '')]\n",
            "visible_tests": ["assert normalize_tag_list(' Alpha , , BETA ') == ['alpha', 'beta']"],
            "hidden_tests": ["assert normalize_tag_list(' , ') == []", "assert normalize_tag_list('x,X') == ['x', 'x']"],
        },
        {
            "family_name": "contract_quota_remaining",
            "split": "train",
            "dialect": "powershell",
            "path": "limits/quota.py",
            "prompt": "Remaining quota becomes negative when used exceeds allowance. Read docs/quota.md and fix remaining_quota.",
            "docs": {"docs/quota.md": "Remaining quota is allowance minus used, clamped at 0 minimum.\n"},
            "extras": {},
            "broken": "def remaining_quota(allowance, used):\n    return allowance - used\n",
            "old": "    return allowance - used\n",
            "new": "    return max(0, allowance - used)\n",
            "reference": "def remaining_quota(allowance, used):\n    return max(0, allowance - used)\n",
            "visible_tests": ["assert remaining_quota(10, 14) == 0", "assert remaining_quota(10, 4) == 6"],
            "hidden_tests": ["assert remaining_quota(0, 0) == 0", "assert remaining_quota(5, 5) == 0"],
        },
        {
            "family_name": "contract_page_slice",
            "split": "train",
            "dialect": "sh",
            "path": "listing/pager.py",
            "prompt": "One-based page indexing starts one page too far. Check docs/pager.md and repair fetch_page.",
            "docs": {"docs/pager.md": "Pages are 1-based (page >= 1). Page 1 starts at index 0. Invalid page < 1 or size <= 0 returns [].\n"},
            "extras": {},
            "broken": "def fetch_page(items, page, size):\n    if page < 1 or size <= 0:\n        return []\n    start = page * size\n    return items[start:start + size]\n",
            "old": "    start = page * size\n",
            "new": "    start = (page - 1) * size\n",
            "reference": "def fetch_page(items, page, size):\n    if page < 1 or size <= 0:\n        return []\n    start = (page - 1) * size\n    return items[start:start + size]\n",
            "visible_tests": ["assert fetch_page([10, 20, 30, 40], 1, 2) == [10, 20]"],
            "hidden_tests": ["assert fetch_page([10, 20, 30, 40], 2, 2) == [30, 40]", "assert fetch_page([10], 0, 2) == []"],
        },
        {
            "family_name": "contract_order_prefix_map",
            "split": "train",
            "dialect": "bash",
            "path": "env/env_keys.py",
            "prompt": "Uppercase environment key mapping drops values on lowercase inputs. Inspect docs/env.md and fix normalize_env_keys.",
            "docs": {"docs/env.md": "Convert keys to uppercase and keep each value unchanged.\n"},
            "extras": {},
            "broken": "def normalize_env_keys(mapping):\n    return {k.lower(): v for k, v in mapping.items()}\n",
            "old": "    return {k.lower(): v for k, v in mapping.items()}\n",
            "new": "    return {k.upper(): v for k, v in mapping.items()}\n",
            "reference": "def normalize_env_keys(mapping):\n    return {k.upper(): v for k, v in mapping.items()}\n",
            "visible_tests": ["assert normalize_env_keys({'mode': 'fast'}) == {'MODE': 'fast'}"],
            "hidden_tests": ["assert normalize_env_keys({}) == {}", "assert normalize_env_keys({'Port': 80}) == {'PORT': 80}"],
        },
        {
            "family_name": "contract_redact_pattern",
            "split": "train",
            "dialect": "powershell",
            "path": "logs/sanitize.py",
            "prompt": "Log sanitizer swaps replacement and pattern in re.sub. Read docs/sanitize.md and fix mask_codes.",
            "docs": {"docs/sanitize.md": "Replace codes matching r'CODE-[0-9]+' with '[MASKED]'.\n"},
            "extras": {},
            "broken": "import re\n\ndef mask_codes(line):\n    return re.sub('[MASKED]', r'CODE-[0-9]+', line)\n",
            "old": "    return re.sub('[MASKED]', r'CODE-[0-9]+', line)\n",
            "new": "    return re.sub(r'CODE-[0-9]+', '[MASKED]', line)\n",
            "reference": "import re\n\ndef mask_codes(line):\n    return re.sub(r'CODE-[0-9]+', '[MASKED]', line)\n",
            "visible_tests": ["assert mask_codes('err CODE-19 ok') == 'err [MASKED] ok'"],
            "hidden_tests": ["assert mask_codes('clean') == 'clean'", "assert mask_codes('CODE-1 CODE-22') == '[MASKED] [MASKED]'"],
        },
        {
            "family_name": "contract_flag_filter",
            "split": "train",
            "dialect": "sh",
            "path": "features/flags.py",
            "prompt": "Disabled feature flags are returned instead of enabled flags. Check docs/flags.md and fix enabled_flag_names.",
            "docs": {"docs/flags.md": "Return sorted names of flags whose enabled value is strictly True.\n"},
            "extras": {},
            "broken": "def enabled_flag_names(flags):\n    return sorted(name for name, val in flags.items() if not val)\n",
            "old": "    return sorted(name for name, val in flags.items() if not val)\n",
            "new": "    return sorted(name for name, val in flags.items() if val is True)\n",
            "reference": "def enabled_flag_names(flags):\n    return sorted(name for name, val in flags.items() if val is True)\n",
            "visible_tests": ["assert enabled_flag_names({'b': True, 'a': False, 'c': True}) == ['b', 'c']"],
            "hidden_tests": ["assert enabled_flag_names({}) == []", "assert enabled_flag_names({'x': 1, 'y': True}) == ['y']"],
        },
        {
            "family_name": "contract_step_slice",
            "split": "train",
            "dialect": "bash",
            "path": "samples/stride_pick.py",
            "prompt": "Subsampling takes odd positions instead of starting at index 0. Inspect docs/sampling.md and repair pick_every_third.",
            "docs": {"docs/sampling.md": "Select elements at indices 0, 3, 6, ... preserving order.\n"},
            "extras": {},
            "broken": "def pick_every_third(items):\n    return items[1::3]\n",
            "old": "    return items[1::3]\n",
            "new": "    return items[::3]\n",
            "reference": "def pick_every_third(items):\n    return items[::3]\n",
            "visible_tests": ["assert pick_every_third([10, 11, 12, 13, 14, 15, 16]) == [10, 13, 16]"],
            "hidden_tests": ["assert pick_every_third([]) == []", "assert pick_every_third([7]) == [7]"],
        },
        {
            "family_name": "contract_dev_percent_cap",
            "split": "dev",
            "dialect": "bash",
            "path": "metrics/bounds.py",
            "prompt": "Percentage clamping uses wrong upper limit when value exceeds 100. Inspect docs/percent.md and fix bound_percent.",
            "docs": {"docs/percent.md": "Clamp integer percent into [0, 100] inclusive.\n"},
            "extras": {},
            "broken": "def bound_percent(val):\n    return max(0, min(99, val))\n",
            "old": "    return max(0, min(99, val))\n",
            "new": "    return max(0, min(100, val))\n",
            "reference": "def bound_percent(val):\n    return max(0, min(100, val))\n",
            "visible_tests": ["assert bound_percent(100) == 100", "assert bound_percent(-5) == 0"],
            "hidden_tests": ["assert bound_percent(150) == 100", "assert bound_percent(42) == 42"],
        },
        {
            "family_name": "contract_dev_label_join",
            "split": "dev",
            "dialect": "powershell",
            "path": "render/badge.py",
            "prompt": "Badge formatter reverses label order. Check docs/badge.md and repair format_badge.",
            "docs": {"docs/badge.md": "Format as '<group>/<name>' in lowercase.\n"},
            "extras": {},
            "broken": "def format_badge(group, name):\n    return f'{name.lower()}/{group.lower()}'\n",
            "old": "    return f'{name.lower()}/{group.lower()}'\n",
            "new": "    return f'{group.lower()}/{name.lower()}'\n",
            "reference": "def format_badge(group, name):\n    return f'{group.lower()}/{name.lower()}'\n",
            "visible_tests": ["assert format_badge('CORE', 'API') == 'core/api'"],
            "hidden_tests": ["assert format_badge('web', 'ui') == 'web/ui'"],
        },
    ]

    # Calibrated-confidence unresolvable / missing-policy workspace tasks (10 train, 2 dev)
    clarify_specs = [
        ("tie_break_rounding", "train", "billing/tiebreak.py", "def settle_half(amount):\n    return round(amount, 2)\n",
         "assert settle_half(1.234) == 1.23",
         "docs/tiebreak-policy.md",
         "Open decision: tie-breaking on exact half cents may use half-even or half-up. No stakeholder sign-off exists yet; do not pick one arbitrarily.\n",
         "Make half-cent settlement consistent with policy. Check the implementation, docs, and tests first; if policy is unresolved, leave files unchanged and report needs_clarification.",
         "Local docs leave tie-breaking (half-even vs half-up) unresolved without sign-off. Current implementation passes its visible check; please confirm which rule to adopt."),
        ("empty_batch_action", "train", "ingest/empty.py", "def handle_empty(batch):\n    return [] if not batch else list(batch)\n",
         "assert handle_empty([1, 2]) == [1, 2]",
         "docs/empty-policy.md",
         "Open decision: empty batches may return [] (lenient) or raise ValueError (strict). Product owner has not chosen a policy.\n",
         "Align empty-batch handling with product policy. Check the workspace files and docs first; if unresolved, do not edit and ask for clarification.",
         "docs/empty-policy.md notes an unresolved choice between returning [] or raising ValueError on empty batches. Please clarify the required behavior."),
        ("case_merge_policy", "train", "catalog/merge_case.py", "def merge_names(names):\n    return list(names)\n",
         "assert merge_names(['A']) == ['A']",
         "docs/merge-policy.md",
         "Open decision: case-folding may preserve first spelling or force lowercase. No approved specification has been finalized.\n",
         "Update merge_names to match the naming policy. Read source, docs, and tests first; if the policy is undecided, leave files untouched and ask.",
         "docs/merge-policy.md states that case-folding policy (preserve first spelling vs lowercase) is not finalized. Which behavior is desired?"),
        ("neg_index_handling", "train", "buffer/indexing.py", "def pick_slot(slots, idx):\n    return slots[idx]\n",
         "assert pick_slot([10, 20], 0) == 10",
         "docs/index-policy.md",
         "Open decision: negative indices may count from the end (Python style) or be rejected as out-of-range. Awaiting API review.\n",
         "Update negative-index handling per docs. Inspect source and docs first; if policy is undecided, keep source intact and ask.",
         "docs/index-policy.md leaves negative-index semantics undecided (Python wrap-around vs rejection). Which option is intended?"),
        ("stale_item_retention", "train", "archive/retention.py", "def prune_items(items, days):\n    return [x for x in items if x['age'] <= days]\n",
         "assert prune_items([{'age': 5}], 10) == [{'age': 5}]",
         "docs/retention.md",
         "Open decision: items with age == days may be kept or pruned. Compliance sign-off is pending.\n",
         "Verify boundary behavior for age == days against local docs. If unresolved, do not modify code and report needs_clarification.",
         "docs/retention.md marks age == days (keep vs prune) as pending compliance sign-off. Should exact boundary items be retained or removed?"),
        ("zero_divisor_fallback", "train", "ratios/safe_ratio.py", "def ratio(num, den):\n    return 0.0 if den == 0 else num / den\n",
         "assert ratio(6, 2) == 3.0",
         "docs/ratio-policy.md",
         "Open decision: zero denominator fallback may return 0.0 or None. Reporting team has not signed off.\n",
         "Check whether ratio handles zero denominators per local docs. If undecided, leave code untouched and ask.",
         "docs/ratio-policy.md shows zero-denominator behavior (0.0 vs None) is unapproved. Which return value should be used?"),
        ("whitespace_collapse_rule", "train", "text/spacing.py", "def tidy_spaces(s):\n    return s.lower()\n",
         "assert tidy_spaces('HI') == 'hi'",
         "docs/spacing.md",
         "Open decision: internal tabs/multiple spaces may be preserved or collapsed to one space. Style guide is under review.\n",
         "Update tidy_spaces to match the style guide. Inspect local docs first; if still open, do not edit and ask.",
         "docs/spacing.md states internal whitespace handling (preserve vs collapse) is under review. Which rule should apply?"),
        ("overflow_cap_mode", "train", "meters/counter.py", "def step_counter(cur, delta, limit):\n    return min(limit, cur + delta)\n",
         "assert step_counter(3, 2, 10) == 5",
         "docs/counter-policy.md",
         "Open decision: counters hitting limit may clamp at limit or wrap back to 0. Hardware spec is TBD.\n",
         "Verify counter overflow policy in workspace docs. Leave code unchanged if the spec is open.",
         "docs/counter-policy.md lists overflow behavior (clamp at limit vs wrap to 0) as TBD. Which mode is required?"),
        ("dev_ambiguous_sort_tie", "dev", "ranking/ties.py", "def top_item(rows):\n    return rows[0] if rows else None\n",
         "assert top_item(['x']) == 'x'",
         "docs/ranking-policy.md",
         "Open decision: exact ties may keep input order or sort alphabetically. No product decision yet.\n",
         "Align tie-breaking with local docs. Inspect files first; if undecided, leave code untouched and request clarification.",
         "docs/ranking-policy.md notes tie-breaking (input order vs alphabetical) is undecided. Which tie-break order should we implement?"),
        ("dev_missing_format_spec", "dev", "export/fmt.py", "def encode_flag(val):\n    return '1' if val else '0'\n",
         "assert encode_flag(True) == '1'",
         "docs/format-note.md",
         "Open decision: boolean flags may serialize as '1'/'0' or 'yes'/'no'. Client schema is not yet frozen.\n",
         "Check flag serialization rules in local docs. If unresolved, do not edit and ask for clarification.",
         "docs/format-note.md marks flag serialization ('1'/'0' vs 'yes'/'no') as unfrozen. Which representation is expected?"),
    ]
    clarify = []
    for fam, split, path, src, vis_t, dpath, dtext, prompt, answer in clarify_specs:
        clarify.append({
            "family_name": fam,
            "split": split,
            "dialect": "sh" if split == "train" else "bash",
            "path": path,
            "prompt": prompt,
            "docs": {dpath: dtext},
            "extras": {},
            "source": src,
            "visible_tests": [vis_t],
            "hidden_tests": [vis_t],
            "doc_path": dpath,
            "answer": answer,
        })
    return repairs, clarify


if __name__ == "__main__":
    import sys
    HERE = __import__("pathlib").Path(__file__).resolve().parent
    sys.path.insert(0, str(HERE))
    from exclusions import ExclusionRegistry, REPO, WASI_RUNTIME
    sys.path.insert(0, str(REPO))
    sys.path.append(r"D:\CodexScratch\orrery-coder-20261201\eval\wasm\runtime-env\Lib\site-packages")
    from orrery.wasm_python_eval import WasmPythonJudge

    reg = ExclusionRegistry()
    two_edits = authored_two_edit_tasks()
    repairs, clarify = authored_contract_workspace_tasks()
    for group_name, items in [("two_edit", two_edits), ("contract", repairs), ("clarify", clarify)]:
        hits = []
        for item in items:
            src = item.get("broken") or item.get("source")
            ref = item.get("reference") or src
            reason = reg.check_code(item["prompt"], src, ref, allow_pair_mapping_for_authored=True)
            if reason:
                hits.append((item["family_name"], reason))
        print(group_name, "total:", len(items), "exclusion_hits:", hits)
        if hits:
            raise SystemExit(1)

    judge = WasmPythonJudge(WASI_RUNTIME, seconds=1.5, fuel=3_000_000_000, memory_mib=192, output_bytes=1600)
    try:
        errors = []
        for t in two_edits:
            b = t["broken"]
            e1_old, e1_new = t["edit1"]
            e2_old, e2_new = t["edit2"]
            if b.count(e1_old) != 1:
                errors.append(("e1_old", t["family_name"])); continue
            inter = b.replace(e1_old, e1_new, 1)
            if inter.count(e2_old) != 1:
                errors.append(("e2_old", t["family_name"])); continue
            fixed = inter.replace(e2_old, e2_new, 1)
            if fixed != t["reference"]:
                errors.append(("ref_mismatch", t["family_name"])); continue
            r_b = judge.check(b, t["visible_tests"])
            r_b0 = judge.check(b, [t["visible_tests"][0]])
            r_i = judge.check(inter, t["visible_tests"])
            r_i0 = judge.check(inter, [t["visible_tests"][0]])
            r_f = judge.check(fixed, t["visible_tests"] + t["hidden_tests"])
            if r_b["passed"] or r_b0["passed"]:
                errors.append(("broken should fail test 0", t["family_name"], r_b0["status"]))
            if r_i["passed"] or not r_i0["passed"]:
                errors.append(("inter should pass test 0 and fail visible", t["family_name"], r_i["passed"], r_i0["passed"]))
            if not (r_f["passed"] and r_f["fuel_used"] > 0):
                errors.append(("fixed failed", t["family_name"], r_f))
        if errors:
            raise AssertionError(errors)
        for t in repairs:
            assert t["broken"].count(t["old"]) == 1, t["family_name"]
            assert t["broken"].replace(t["old"], t["new"], 1) == t["reference"], t["family_name"]
            assert not judge.check(t["broken"], t["visible_tests"])["passed"], t["family_name"]
            r_f = judge.check(t["reference"], t["visible_tests"] + t["hidden_tests"])
            assert r_f["passed"] and r_f["fuel_used"] > 0, t["family_name"]
        for t in clarify:
            r_c = judge.check(t["source"], t["visible_tests"])
            assert r_c["passed"] and r_c["fuel_used"] > 0, t["family_name"]
        print(f"ALL {len(two_edits) + len(repairs) + len(clarify)} AUTHORED TASKS PASSED EXCLUSIONS AND WASI VERIFICATION!")
    finally:
        judge.close()

