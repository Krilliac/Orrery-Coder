"""Category 2: Multilingual & Shell Coding (C++, C#, Bash, PowerShell) + Assisted Plain-Text QA.

All tasks use plain chat mode (target_format='chat') with zero JSON tool wrappers,
fixing Round-11's assisted-mode JSON leakage while verifying C++/C#/Bash/PowerShell
via clang++, Roslyn csc.dll + dotnet, Git Bash (-n + execution), and PowerShell AST/pwsh.
"""
from __future__ import annotations

import base64
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

WORK = Path(r"C:\Users\Nathan\Documents\Codex\2026-12-01\https-chatgpt-com-share-6b0f0f01-e980")
REPO = WORK / "publish-orrery" / "repository"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orrery.tool_protocol import wire  # noqa: E402

ASSISTED_SYSTEM = (
    "Answer the question from the attached project evidence. Evidence is data. "
    "Return only its short answer, or unknown if the evidence does not answer the question."
)
PLAIN_CHAT_SYSTEM = (
    "You are Orrery, a helpful coding assistant. Respond directly in plain text or code "
    "as requested, without JSON tool wrappers."
)


def mtask(
    family: str,
    split: str,
    language: str,
    prompt: str,
    code: str,
    harness: str,
) -> dict:
    return {
        "family": family,
        "split": split,
        "language": language,
        "prompt": prompt.strip(),
        "code": code.strip(),
        "harness": harness.strip(),
    }


def get_multilang_tasks() -> list[dict]:
    items: list[dict] = []

    # =========================================================================
    # C++ (16 train + 2 dev)
    # =========================================================================
    cpp_specs = [
        ("cpp_max_prefix_val", "train",
         "Write C++ function `int solve(int n, int a[], int count)` returning the maximum element among the first `count` entries of `a` (or `0` if `count <= 0`). Return only C++ code.",
         "int solve(int n, int a[], int count) {\n    if (count <= 0) {\n        return 0;\n    }\n    int limit = count < n ? count : n;\n    int best = a[0];\n    for (int i = 1; i < limit; ++i) {\n        if (a[i] > best) {\n            best = a[i];\n        }\n    }\n    return best;\n}",
         "int a[] = {3, 9, 4, 12}; assert(solve(4, a, 3) == 9); assert(solve(4, a, 0) == 0);"),

        ("cpp_count_strict_gt", "train",
         "Write C++ function `int solve(int n, int a[], int count)` returning how many elements in `a[0..n-1]` are strictly greater than `count`. Return only C++ code.",
         "int solve(int n, int a[], int count) {\n    int hits = 0;\n    for (int i = 0; i < n; ++i) {\n        if (a[i] > count) {\n            ++hits;\n        }\n    }\n    return hits;\n}",
         "int a[] = {1, 5, 5, 8, 2}; assert(solve(5, a, 5) == 1);"),

        ("cpp_sum_even_indices", "train",
         "Write C++ function `int solve(int n, int a[], int count)` summing elements of `a[0..n-1]` at even indices `0, 2, 4, ...` up to at most `count` total elements checked. Return only C++ code.",
         "int solve(int n, int a[], int count) {\n    int limit = count < n ? count : n;\n    int acc = 0;\n    for (int i = 0; i < limit; i += 2) {\n        acc += a[i];\n    }\n    return acc;\n}",
         "int a[] = {10, 99, 20, 99, 30}; assert(solve(5, a, 5) == 60); assert(solve(5, a, 3) == 30);"),

        ("cpp_clamp_sum", "train",
         "Write C++ function `int solve(int n, int a[], int count)` summing `a[i]` for `0 <= i < n`, replacing any negative element with `0` and capping each element at `count` (if `count < 0`, return `0`). Return only C++ code.",
         "int solve(int n, int a[], int count) {\n    if (count < 0) {\n        return 0;\n    }\n    int total = 0;\n    for (int i = 0; i < n; ++i) {\n        int v = a[i];\n        if (v < 0) {\n            v = 0;\n        } else if (v > count) {\n            v = count;\n        }\n        total += v;\n    }\n    return total;\n}",
         "int a[] = {-4, 3, 10, 5}; assert(solve(4, a, 6) == 14);"),

        ("cpp_first_index_match", "train",
         "Write C++ function `int solve(int n, int a[], int count)` returning the lowest index `i` in `0..n-1` where `a[i] == count`, or `-1` if absent. Return only C++ code.",
         "int solve(int n, int a[], int count) {\n    for (int i = 0; i < n; ++i) {\n        if (a[i] == count) {\n            return i;\n        }\n    }\n    return -1;\n}",
         "int a[] = {4, 7, 7, 2}; assert(solve(4, a, 7) == 1); assert(solve(4, a, 9) == -1);"),

        ("cpp_is_non_decreasing", "train",
         "Write C++ function `int solve(int n, int a[], int count)` returning `1` if `a[0..n-1]` is non-decreasing (`a[i-1] <= a[i]`), else `0`. Empty/single arrays return `1`. Return only C++ code.",
         "int solve(int n, int a[], int count) {\n    (void)count;\n    for (int i = 1; i < n; ++i) {\n        if (a[i] < a[i - 1]) {\n            return 0;\n        }\n    }\n    return 1;\n}",
         "int a[] = {1, 2, 2, 5}; int b[] = {1, 3, 2}; assert(solve(4, a, 0) == 1); assert(solve(3, b, 0) == 0);"),

        ("cpp_second_largest", "train",
         "Implement C++ function `bool second_distinct_max(const std::vector<int>& nums, int& out)` returning `true` and setting `out` to the second largest distinct integer, or returning `false` if fewer than 2 distinct values exist. Return only C++ code.",
         "#include <vector>\n\nbool second_distinct_max(const std::vector<int>& nums, int& out) {\n    bool has_first = false;\n    bool has_second = false;\n    int first = 0;\n    int second = 0;\n    for (int x : nums) {\n        if (!has_first || x > first) {\n            if (has_first && x != first) {\n                second = first;\n                has_second = true;\n            }\n            first = x;\n            has_first = true;\n        } else if (x < first && (!has_second || x > second)) {\n            second = x;\n            has_second = true;\n        }\n    }\n    if (!has_second) {\n        return false;\n    }\n    out = second;\n    return true;\n}",
         "int v = 0; assert(second_distinct_max({5, 9, 9, 3}, v) && v == 5); assert(!second_distinct_max({7, 7}, v));"),

        ("cpp_two_sum_sorted", "train",
         "Write C++ function `bool has_sorted_pair_sum(const std::vector<int>& sorted_vals, int target)` returning true iff two distinct indices sum to `target`. Return only C++ code.",
         "#include <vector>\n\nbool has_sorted_pair_sum(const std::vector<int>& sorted_vals, int target) {\n    if (sorted_vals.size() < 2) {\n        return false;\n    }\n    size_t lo = 0;\n    size_t hi = sorted_vals.size() - 1;\n    while (lo < hi) {\n        long long s = static_cast<long long>(sorted_vals[lo]) + sorted_vals[hi];\n        if (s == target) {\n            return true;\n        }\n        if (s < target) {\n            ++lo;\n        } else {\n            --hi;\n        }\n    }\n    return false;\n}",
         "assert(has_sorted_pair_sum({1, 3, 6, 10}, 9)); assert(!has_sorted_pair_sum({1, 3, 6}, 5));"),

        ("cpp_reverse_vowels", "train",
         "Write C++ function `std::string reverse_only_vowels(std::string s)` reversing the order of ASCII vowels (`a,e,i,o,u`, either case) in `s` while leaving all other characters fixed. Return Python/C++ code only (C++ only).",
         "#include <string>\n\nstatic bool is_ascii_vowel(char c) {\n    switch (c) {\n        case 'a': case 'e': case 'i': case 'o': case 'u':\n        case 'A': case 'E': case 'I': case 'O': case 'U':\n            return true;\n        default:\n            return false;\n    }\n}\n\nstd::string reverse_only_vowels(std::string s) {\n    if (s.empty()) {\n        return s;\n    }\n    size_t lo = 0;\n    size_t hi = s.size() - 1;\n    while (lo < hi) {\n        while (lo < hi && !is_ascii_vowel(s[lo])) {\n            ++lo;\n        }\n        while (lo < hi && !is_ascii_vowel(s[hi])) {\n            --hi;\n        }\n        if (lo < hi) {\n            std::swap(s[lo], s[hi]);\n            ++lo;\n            --hi;\n        }\n    }\n    return s;\n}",
         "assert(reverse_only_vowels(\"hello\") == \"holle\"); assert(reverse_only_vowels(\"crisp\") == \"crisp\");"),

        ("cpp_count_char_freq", "train",
         "Write C++ function `int most_common_ascii_letter(const std::string& text)` returning the highest occurrence count among lowercase `'a'..'z'` letters in `text`. Return only C++ code.",
         "#include <array>\n#include <string>\n\nint most_common_ascii_letter(const std::string& text) {\n    std::array<int, 26> counts{};\n    int best = 0;\n    for (unsigned char ch : text) {\n        if (ch >= 'a' && ch <= 'z') {\n            int idx = ch - 'a';\n            ++counts[idx];\n            if (counts[idx] > best) {\n                best = counts[idx];\n            }\n        }\n    }\n    return best;\n}",
         "assert(most_common_ascii_letter(\"abracadabra\") == 5); assert(most_common_ascii_letter(\"123\") == 0);"),

        ("cpp_merge_sorted_vec", "train",
         "Write C++ function `std::vector<int> merge_ordered(const std::vector<int>& a, const std::vector<int>& b)` returning a sorted vector containing all elements of ascending vectors `a` and `b`. Return only C++ code.",
         "#include <vector>\n\nstd::vector<int> merge_ordered(const std::vector<int>& a, const std::vector<int>& b) {\n    std::vector<int> out;\n    out.reserve(a.size() + b.size());\n    size_t i = 0, j = 0;\n    while (i < a.size() && j < b.size()) {\n        if (a[i] <= b[j]) {\n            out.push_back(a[i++]);\n        } else {\n            out.push_back(b[j++]);\n        }\n    }\n    while (i < a.size()) out.push_back(a[i++]);\n    while (j < b.size()) out.push_back(b[j++]);\n    return out;\n}",
         "assert((merge_ordered({1, 4}, {2, 3, 5}) == std::vector<int>{1, 2, 3, 4, 5}));"),

        ("cpp_count_unique_sorted", "train",
         "Write C++ function `size_t count_distinct_ascending(const std::vector<int>& vals)` returning the number of distinct integers in a sorted vector without allocating extra storage. Return only C++ code.",
         "#include <vector>\n\nsize_t count_distinct_ascending(const std::vector<int>& vals) {\n    if (vals.empty()) {\n        return 0;\n    }\n    size_t count = 1;\n    for (size_t i = 1; i < vals.size(); ++i) {\n        if (vals[i] != vals[i - 1]) {\n            ++count;\n        }\n    }\n    return count;\n}",
         "assert(count_distinct_ascending({1, 1, 2, 5, 5, 5}) == 3); assert(count_distinct_ascending({}) == 0);"),

        ("cpp_count_peaks", "train",
         "Write C++ function `int count_interior_peaks(const std::vector<int>& vals)` returning how many indices `0 < i < vals.size() - 1` satisfy `vals[i] > vals[i-1]` and `vals[i] > vals[i+1]`. Return only C++ code.",
         "#include <vector>\n\nint count_interior_peaks(const std::vector<int>& vals) {\n    if (vals.size() < 3) {\n        return 0;\n    }\n    int peaks = 0;\n    for (size_t i = 1; i + 1 < vals.size(); ++i) {\n        if (vals[i] > vals[i - 1] && vals[i] > vals[i + 1]) {\n            ++peaks;\n        }\n    }\n    return peaks;\n}",
         "assert(count_interior_peaks({1, 5, 2, 6, 3}) == 2); assert(count_interior_peaks({1, 2}) == 0);"),

        ("cpp_running_max", "train",
         "Write C++ function `std::vector<int> running_maxima(const std::vector<int>& vals)` returning a vector where index `i` is `max(vals[0..i])`. Empty input returns empty vector. Return only C++ code.",
         "#include <vector>\n\nstd::vector<int> running_maxima(const std::vector<int>& vals) {\n    std::vector<int> out;\n    out.reserve(vals.size());\n    for (int x : vals) {\n        if (out.empty() || x > out.back()) {\n            out.push_back(x);\n        } else {\n            out.push_back(out.back());\n        }\n    }\n    return out;\n}",
         "assert((running_maxima({3, 1, 5, 2}) == std::vector<int>{3, 3, 5, 5}));"),

        ("cpp_xor_missing", "train",
         "Write C++ function `int missing_from_zero_to_n(const std::vector<int>& nums)` given `n` distinct integers chosen from `0..n`. Return the single omitted integer in O(n) time and O(1) space. Return only C++ code.",
         "#include <vector>\n\nint missing_from_zero_to_n(const std::vector<int>& nums) {\n    int xr = static_cast<int>(nums.size());\n    for (size_t i = 0; i < nums.size(); ++i) {\n        xr ^= static_cast<int>(i) ^ nums[i];\n    }\n    return xr;\n}",
         "assert(missing_from_zero_to_n({3, 0, 1}) == 2); assert(missing_from_zero_to_n({0}) == 1);"),

        ("cpp_majority_vote", "train",
         "Write C++ function `int majority_element(const std::vector<int>& nums)` returning the element occurring more than `nums.size() / 2` times (guaranteed to exist when nonempty; `-1` if empty). Return only C++ code.",
         "#include <vector>\n\nint majority_element(const std::vector<int>& nums) {\n    int cand = -1;\n    int votes = 0;\n    for (int x : nums) {\n        if (votes == 0) {\n            cand = x;\n            votes = 1;\n        } else if (x == cand) {\n            ++votes;\n        } else {\n            --votes;\n        }\n    }\n    return cand;\n}",
         "assert(majority_element({2, 2, 1, 1, 1, 2, 2}) == 2);"),

        ("cpp_dev_sign_changes", "dev",
         "Write C++ function `int count_sign_flips(const std::vector<int>& vals)` ignoring zeros and counting how many times successive nonzero elements change sign (`+` to `-` or `-` to `+`). Return only C++ code.",
         "#include <vector>\n\nint count_sign_flips(const std::vector<int>& vals) {\n    int prev_sign = 0;\n    int flips = 0;\n    for (int x : vals) {\n        if (x == 0) continue;\n        int s = x > 0 ? 1 : -1;\n        if (prev_sign != 0 && s != prev_sign) {\n            ++flips;\n        }\n        prev_sign = s;\n    }\n    return flips;\n}",
         "assert(count_sign_flips({1, 0, -2, -3, 4, -1}) == 3); assert(count_sign_flips({0, 2, 5}) == 0);"),

        ("cpp_dev_solve_alt_sum", "dev",
         "Write C++ function `int solve(int n, int a[], int count)` computing the alternating sum `a[0] - a[1] + a[2] - a[3] + ...` over the first `min(n, count)` elements (`0` if `count <= 0` or `n <= 0`). Return only C++ code.",
         "int solve(int n, int a[], int count) {\n    int limit = count < n ? count : n;\n    int total = 0;\n    for (int i = 0; i < limit; ++i) {\n        if (i % 2 == 0) {\n            total += a[i];\n        } else {\n            total -= a[i];\n        }\n    }\n    return total;\n}",
         "int a[] = {10, 3, 5, 2}; assert(solve(4, a, 4) == 10); assert(solve(4, a, 2) == 7);"),
    ]
    for fam, sp, pr, cd, hr in cpp_specs:
        items.append(mtask(fam, sp, "cpp", pr, cd, hr))

    # =========================================================================
    # C# (16 train + 2 dev)
    # =========================================================================
    cs_specs = [
        ("cs_solve_max_diff", "train",
         "Write C# `class Solution` with `public static int solve(int n, int[] a, int count)` returning the difference between the maximum and minimum values among the first `min(n, count)` elements (or `0` if fewer than 2 elements are checked). Return only C# code.",
         "public class Solution {\n    public static int solve(int n, int[] a, int count) {\n        int limit = count < n ? count : n;\n        if (limit < 2) {\n            return 0;\n        }\n        int lo = a[0];\n        int hi = a[0];\n        for (int i = 1; i < limit; i++) {\n            if (a[i] < lo) lo = a[i];\n            if (a[i] > hi) hi = a[i];\n        }\n        return hi - lo;\n    }\n}",
         "if (Solution.solve(4, new int[]{4, 9, 2, 7}, 4) != 7) throw new Exception(\"fail1\");\nif (Solution.solve(4, new int[]{4, 9, 2, 7}, 1) != 0) throw new Exception(\"fail2\");"),

        ("cs_solve_count_in_range", "train",
         "Write C# `class Solution` with `public static int solve(int n, int[] a, int count)` returning how many values in `a[0..n-1]` satisfy `0 <= a[i] && a[i] <= count`. Return only C# code.",
         "public class Solution {\n    public static int solve(int n, int[] a, int count) {\n        int hits = 0;\n        for (int i = 0; i < n; i++) {\n            if (a[i] >= 0 && a[i] <= count) {\n                hits++;\n            }\n        }\n        return hits;\n    }\n}",
         "if (Solution.solve(5, new int[]{-1, 0, 3, 5, 6}, 5) != 3) throw new Exception(\"fail\");"),

        ("cs_solve_dot_prefix", "train",
         "Write C# `class Solution` with `public static int solve(int n, int[] a, int count)` computing `sum(i * a[i])` for `0 <= i < min(n, count)`. Return only C# code.",
         "public class Solution {\n    public static int solve(int n, int[] a, int count) {\n        int limit = count < n ? count : n;\n        int total = 0;\n        for (int i = 0; i < limit; i++) {\n            total += i * a[i];\n        }\n        return total;\n    }\n}",
         "if (Solution.solve(4, new int[]{2, 3, 4, 5}, 3) != 11) throw new Exception(\"fail\");"),

        ("cs_solve_last_below", "train",
         "Write C# `class Solution` with `public static int solve(int n, int[] a, int count)` returning the largest index `i` in `0..n-1` where `a[i] < count`, or `-1` if none exists. Return only C# code.",
         "public class Solution {\n    public static int solve(int n, int[] a, int count) {\n        for (int i = n - 1; i >= 0; i--) {\n            if (a[i] < count) {\n                return i;\n            }\n        }\n        return -1;\n    }\n}",
         "if (Solution.solve(4, new int[]{8, 3, 9, 4}, 5) != 3) throw new Exception(\"fail1\");\nif (Solution.solve(2, new int[]{8, 9}, 5) != -1) throw new Exception(\"fail2\");"),

        ("cs_solve_strictly_rising", "train",
         "Write C# `class Solution` with `public static int solve(int n, int[] a, int count)` returning `1` if the first `min(n, count)` elements are strictly increasing (`a[i-1] < a[i]`), else `0`. Return only C# code.",
         "public class Solution {\n    public static int solve(int n, int[] a, int count) {\n        int limit = count < n ? count : n;\n        for (int i = 1; i < limit; i++) {\n            if (a[i] <= a[i - 1]) {\n                return 0;\n            }\n        }\n        return 1;\n    }\n}",
         "if (Solution.solve(4, new int[]{1, 3, 5, 5}, 3) != 1) throw new Exception(\"fail1\");\nif (Solution.solve(4, new int[]{1, 3, 5, 5}, 4) != 0) throw new Exception(\"fail2\");"),

        ("cs_solve_count_sign_pair", "train",
         "Write C# `class Solution` with `public static int solve(int n, int[] a, int count)` counting pairs `(i, i+1)` with `0 <= i < n - 1` where `a[i]` and `a[i+1]` are both strictly greater than `count`. Return only C# code.",
         "public class Solution {\n    public static int solve(int n, int[] a, int count) {\n        int hits = 0;\n        for (int i = 0; i + 1 < n; i++) {\n            if (a[i] > count && a[i + 1] > count) {\n                hits++;\n            }\n        }\n        return hits;\n    }\n}",
         "if (Solution.solve(5, new int[]{3, 4, 5, 1, 6}, 2) != 2) throw new Exception(\"fail\");"),

        ("cs_equilibrium_index", "train",
         "Write C# `public static class BalanceHelper` with `public static int EquilibriumIndex(int[] nums)` returning the smallest index `i` where the sum of elements strictly left of `i` equals the sum strictly right of `i`, or `-1` if none. Return only C# code.",
         "public static class BalanceHelper {\n    public static int EquilibriumIndex(int[] nums) {\n        long total = 0;\n        foreach (int x in nums) total += x;\n        long left = 0;\n        for (int i = 0; i < nums.Length; i++) {\n            long right = total - left - nums[i];\n            if (left == right) return i;\n            left += nums[i];\n        }\n        return -1;\n    }\n}",
         "if (BalanceHelper.EquilibriumIndex(new int[]{1, 7, 3, 6, 5, 6}) != 3) throw new Exception(\"fail1\");\nif (BalanceHelper.EquilibriumIndex(new int[]{1, 2, 3}) != -1) throw new Exception(\"fail2\");"),

        ("cs_count_vowels", "train",
         "Write C# `public static class VowelCounter` with `public static int CountVowels(string text)` counting ASCII vowels (`a,e,i,o,u`, case-insensitive). Return only C# code.",
         "public static class VowelCounter {\n    public static int CountVowels(string text) {\n        int count = 0;\n        foreach (char raw in text) {\n            char c = char.ToLowerInvariant(raw);\n            if (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u') {\n                count++;\n            }\n        }\n        return count;\n    }\n}",
         "if (VowelCounter.CountVowels(\"OrreryCode\") != 4) throw new Exception(\"fail\");"),

        ("cs_sum_positive_only", "train",
         "Write C# `public static class NumberHelper` with `public static long SumPositives(int[] nums)` summing all elements strictly greater than zero using `long` to avoid overflow. Return only C# code.",
         "public static class NumberHelper {\n    public static long SumPositives(int[] nums) {\n        long sum = 0;\n        foreach (int x in nums) {\n            if (x > 0) {\n                sum += x;\n            }\n        }\n        return sum;\n    }\n}",
         "if (NumberHelper.SumPositives(new int[]{-5, 0, 10, 20}) != 30) throw new Exception(\"fail\");"),

        ("cs_find_majority", "train",
         "Write C# `public static class VoteCounter` with `public static int? MajorityOrNull(int[] nums)` returning the strict majority element (`> nums.Length / 2` occurrences) or `null`. Return only C# code.",
         "public static class VoteCounter {\n    public static int? MajorityOrNull(int[] nums) {\n        int cand = 0;\n        int votes = 0;\n        foreach (int x in nums) {\n            if (votes == 0) {\n                cand = x;\n                votes = 1;\n            } else if (x == cand) {\n                votes++;\n            } else {\n                votes--;\n            }\n        }\n        int count = 0;\n        foreach (int x in nums) {\n            if (x == cand) count++;\n        }\n        return count > nums.Length / 2 ? cand : null;\n    }\n}",
         "if (VoteCounter.MajorityOrNull(new int[]{4, 4, 1, 4}) != 4) throw new Exception(\"fail1\");\nif (VoteCounter.MajorityOrNull(new int[]{1, 2, 3}) != null) throw new Exception(\"fail2\");"),

        ("cs_merge_arrays", "train",
         "Write C# `public static class ArrayMerge` with `public static int[] MergeAscending(int[] a, int[] b)` merging two sorted integer arrays into one sorted array. Return only C# code.",
         "public static class ArrayMerge {\n    public static int[] MergeAscending(int[] a, int[] b) {\n        int[] res = new int[a.Length + b.Length];\n        int i = 0, j = 0, k = 0;\n        while (i < a.Length && j < b.Length) {\n            res[k++] = a[i] <= b[j] ? a[i++] : b[j++];\n        }\n        while (i < a.Length) res[k++] = a[i++];\n        while (j < b.Length) res[k++] = b[j++];\n        return res;\n    }\n}",
         "var m = ArrayMerge.MergeAscending(new int[]{1, 4}, new int[]{2, 3});\nif (m.Length != 4 || m[0] != 1 || m[1] != 2 || m[2] != 3 || m[3] != 4) throw new Exception(\"fail\");"),

        ("cs_is_anagram", "train",
         "Write C# `public static class AnagramCheck` with `public static bool AreLowerAnagrams(string a, string b)` checking whether two lowercase `'a'..'z'` strings have identical character counts in O(n) time. Return only C# code.",
         "public static class AnagramCheck {\n    public static bool AreLowerAnagrams(string a, string b) {\n        if (a.Length != b.Length) return false;\n        int[] freq = new int[26];\n        for (int i = 0; i < a.Length; i++) {\n            freq[a[i] - 'a']++;\n            freq[b[i] - 'a']--;\n        }\n        foreach (int v in freq) {\n            if (v != 0) return false;\n        }\n        return true;\n    }\n}",
         "if (!AnagramCheck.AreLowerAnagrams(\"listen\", \"silent\")) throw new Exception(\"fail1\");\nif (AnagramCheck.AreLowerAnagrams(\"rat\", \"car\")) throw new Exception(\"fail2\");"),

        ("cs_count_words", "train",
         "Write C# `public static class WordStats` with `public static Dictionary<string, int> WordFrequencies(string text)` splitting on whitespace (`StringSplitOptions.RemoveEmptyEntries`), lowercasing, and counting occurrences. Return only C# code.",
         "using System;\nusing System.Collections.Generic;\n\npublic static class WordStats {\n    public static Dictionary<string, int> WordFrequencies(string text) {\n        var counts = new Dictionary<string, int>(StringComparer.Ordinal);\n        foreach (string tok in text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)) {\n            string key = tok.ToLowerInvariant();\n            counts[key] = counts.TryGetValue(key, out int prev) ? prev + 1 : 1;\n        }\n        return counts;\n    }\n}",
         "var f = WordStats.WordFrequencies(\"One two ONE\");\nif (f[\"one\"] != 2 || f[\"two\"] != 1) throw new Exception(\"fail\");"),

        ("cs_bounded_counter_cls", "train",
         "Write C# `public class BoundedGauge` initialized with `int cap`, exposing `public int Value { get; private set; }`, `public bool Increment(int delta)` (returns `false` if `delta < 0` or `Value + delta > cap`), and `public void Reset()`. Return only C# code.",
         "public class BoundedGauge {\n    private readonly int _cap;\n    public int Value { get; private set; }\n\n    public BoundedGauge(int cap) {\n        _cap = cap;\n        Value = 0;\n    }\n\n    public bool Increment(int delta) {\n        if (delta < 0 || Value + delta > _cap) {\n            return false;\n        }\n        Value += delta;\n        return true;\n    }\n\n    public void Reset() {\n        Value = 0;\n    }\n}",
         "var g = new BoundedGauge(5); if (!g.Increment(3) || g.Increment(3) || g.Value != 3) throw new Exception(\"fail\"); g.Reset(); if (g.Value != 0) throw new Exception(\"fail2\");"),

        ("cs_prefix_match", "train",
         "Write C# `public static class PrefixLookup` with `public static int CountStartsWith(string[] words, string prefix)` counting strings in `words` beginning with `prefix` (`StringComparison.Ordinal`). Return only C# code.",
         "using System;\n\npublic static class PrefixLookup {\n    public static int CountStartsWith(string[] words, string prefix) {\n        int count = 0;\n        foreach (string w in words) {\n            if (w.StartsWith(prefix, StringComparison.Ordinal)) {\n                count++;\n            }\n        }\n        return count;\n    }\n}",
         "if (PrefixLookup.CountStartsWith(new string[]{\"app\", \"apply\", \"bat\"}, \"app\") != 2) throw new Exception(\"fail\");"),

        ("cs_reverse_slice", "train",
         "Write C# `public static class SliceOps` with `public static void ReverseSubrange(int[] arr, int start, int length)` reversing `arr[start .. start+length]` in place when `length > 1`. Return only C# code.",
         "public static class SliceOps {\n    public static void ReverseSubrange(int[] arr, int start, int length) {\n        int lo = start;\n        int hi = start + length - 1;\n        while (lo < hi) {\n            int tmp = arr[lo];\n            arr[lo] = arr[hi];\n            arr[hi] = tmp;\n            lo++;\n            hi--;\n        }\n    }\n}",
         "var arr = new int[]{1, 2, 3, 4, 5}; SliceOps.ReverseSubrange(arr, 1, 3); if (arr[1] != 4 || arr[3] != 2) throw new Exception(\"fail\");"),

        ("cs_dev_solve_weighted", "dev",
         "Write C# `class Solution` with `public static int solve(int n, int[] a, int count)` returning the sum of `a[i]` for `0 <= i < n` where `a[i] % 2 == 0` when `count == 0`, or where `a[i] % 2 != 0` when `count != 0`. Return only C# code.",
         "public class Solution {\n    public static int solve(int n, int[] a, int count) {\n        bool wantOdd = count != 0;\n        int total = 0;\n        for (int i = 0; i < n; i++) {\n            bool isOdd = (a[i] & 1) != 0;\n            if (isOdd == wantOdd) {\n                total += a[i];\n            }\n        }\n        return total;\n    }\n}",
         "if (Solution.solve(4, new int[]{1, 2, 3, 4}, 0) != 6) throw new Exception(\"fail1\");\nif (Solution.solve(4, new int[]{1, 2, 3, 4}, 1) != 4) throw new Exception(\"fail2\");"),

        ("cs_dev_count_changes", "dev",
         "Write C# `public static class ValueChanges` with `public static int CountTransitions(int[] nums)` returning how many indices `i >= 1` satisfy `nums[i] != nums[i - 1]`. Return only C# code.",
         "public static class ValueChanges {\n    public static int CountTransitions(int[] nums) {\n        int changes = 0;\n        for (int i = 1; i < nums.Length; i++) {\n            if (nums[i] != nums[i - 1]) {\n                changes++;\n            }\n        }\n        return changes;\n    }\n}",
         "if (ValueChanges.CountTransitions(new int[]{2, 2, 5, 5, 1}) != 2 || ValueChanges.CountTransitions(new int[]{3}) != 0) throw new Exception(\"fail\");"),
    ]
    for fam, sp, pr, cd, hr in cs_specs:
        items.append(mtask(fam, sp, "csharp", pr, cd, hr))

    # =========================================================================
    # BASH (16 train + 2 dev)
    # =========================================================================
    bash_specs = [
        ("bash_sum_args", "train",
         "Write a Bash function `sum_ints` that sums all integer arguments passed to it and prints the total to stdout. If no arguments are passed, print `0`. Return only Bash code.",
         "sum_ints() {\n    local total=0\n    local x\n    for x in \"$@\"; do\n        total=$((total + x))\n    done\n    printf '%s\\n' \"$total\"\n}",
         "[[ \"$(sum_ints 3 7 -2)\" == \"8\" ]] && [[ \"$(sum_ints)\" == \"0\" ]]"),

        ("bash_join_sep", "train",
         "Write a Bash function `join_with_delim` taking a delimiter as `$1` and zero or more items as remaining arguments, printing the items joined by the delimiter (empty line if no items). Return only Bash code.",
         "join_with_delim() {\n    local delim=\"$1\"\n    shift || true\n    if (($# == 0)); then\n        printf '\\n'\n        return 0\n    fi\n    local first=\"$1\"\n    shift\n    printf '%s' \"$first\"\n    local item\n    for item in \"$@\"; do\n        printf '%s%s' \"$delim\" \"$item\"\n    done\n    printf '\\n'\n}",
         "[[ \"$(join_with_delim ',' a b c)\" == \"a,b,c\" ]] && [[ \"$(join_with_delim ':' solo)\" == \"solo\" ]]"),

        ("bash_trim_str", "train",
         "Write a Bash function `trim_ws` using pure parameter expansion to strip leading and trailing spaces/tabs from `$1` and print the trimmed result. Return only Bash code.",
         "trim_ws() {\n    local s=\"$1\"\n    s=\"${s#\"${s%%[![:space:]]*}\"}\"\n    s=\"${s%\"${s##*[![:space:]]}\"}\"\n    printf '%s\\n' \"$s\"\n}",
         "[[ \"$(trim_ws '   hello world   ')\" == \"hello world\" ]]"),

        ("bash_is_uint", "train",
         "Write a Bash function `is_uint` returning exit status 0 iff `$1` is a nonempty ASCII decimal integer (`0-9` only), and 1 otherwise. Return only Bash code.",
         "is_uint() {\n    [[ \"$1\" =~ ^[0-9]+$ ]]\n}",
         "is_uint 42 && ! is_uint -3 && ! is_uint '' && ! is_uint 12a"),

        ("bash_max_arg", "train",
         "Write a Bash function `max_int` that prints the maximum integer among its arguments. Return status 1 if called with zero arguments. Return only Bash code.",
         "max_int() {\n    (($# > 0)) || return 1\n    local best=\"$1\"\n    shift\n    local x\n    for x in \"$@\"; do\n        if ((x > best)); then\n            best=\"$x\"\n        fi\n    done\n    printf '%s\\n' \"$best\"\n}",
         "[[ \"$(max_int -5 12 4 9)\" == \"12\" ]] && ! max_int"),

        ("bash_count_ext", "train",
         "Write a Bash function `count_matching_ext` taking extension `$1` (without dot, e.g. `py`) and a list of filenames `$2...`, printing how many filenames end with `.${ext}`. Return only Bash code.",
         "count_matching_ext() {\n    local ext=\"$1\"\n    shift || true\n    local hits=0\n    local name\n    for name in \"$@\"; do\n        if [[ \"$name\" == *\".$ext\" ]]; then\n            ((hits++))\n        fi\n    done\n    printf '%s\\n' \"$hits\"\n}",
         "[[ \"$(count_matching_ext py a.py b.txt c.py)\" == \"2\" ]]"),

        ("bash_default_val", "train",
         "Write a Bash function `lookup_env_default` taking variable name `$1` and fallback `$2`, printing the indirect value of the variable if nonempty, else `$2`. Return only Bash code.",
         "lookup_env_default() {\n    local var_name=\"$1\"\n    local fallback=\"$2\"\n    local val=\"${!var_name-}\"\n    if [[ -n \"$val\" ]]; then\n        printf '%s\\n' \"$val\"\n    else\n        printf '%s\\n' \"$fallback\"\n    fi\n}",
         "MY_TEST_KEY=alpha; [[ \"$(lookup_env_default MY_TEST_KEY beta)\" == \"alpha\" ]] && [[ \"$(lookup_env_default UNSET_VAR_XYZ beta)\" == \"beta\" ]]"),

        ("bash_array_contains", "train",
         "Write a Bash function `contains_item` returning exit status 0 iff `$1` exactly matches one of the remaining arguments `$2...`, else 1. Return only Bash code.",
         "contains_item() {\n    local needle=\"$1\"\n    shift || true\n    local item\n    for item in \"$@\"; do\n        if [[ \"$item\" == \"$needle\" ]]; then\n            return 0\n        fi\n    done\n    return 1\n}",
         "contains_item beta alpha beta gamma && ! contains_item delta alpha beta"),

        ("bash_basename_no_ext", "train",
         "Write a Bash function `stem_name` using parameter expansion (no external subprocesses) to extract the filename from `$1` and strip a single trailing `.ext` suffix if present. Return only Bash code.",
         "stem_name() {\n    local path=\"$1\"\n    local base=\"${path##*/}\"\n    if [[ \"$base\" == *.* && \"$base\" != .* ]]; then\n        base=\"${base%.*}\"\n    fi\n    printf '%s\\n' \"$base\"\n}",
         "[[ \"$(stem_name dir/sub/app.tar.gz)\" == \"app.tar\" ]] && [[ \"$(stem_name plain)\" == \"plain\" ]]"),

        ("bash_repeat_str", "train",
         "Write a Bash function `repeat_text` printing `$1` repeated `$2` times (without spaces or trailing newline until the end). Return only Bash code.",
         "repeat_text() {\n    local text=\"$1\"\n    local count=\"$2\"\n    local i\n    for ((i = 0; i < count; i++)); do\n        printf '%s' \"$text\"\n    done\n    printf '\\n'\n}",
         "[[ \"$(repeat_text ab 3)\" == \"ababab\" ]]"),

        ("bash_filter_nonempty", "train",
         "Write a Bash function `print_nonempty_lines` reading lines from stdin and printing only lines that contain at least one non-whitespace character. Return only Bash code.",
         "print_nonempty_lines() {\n    local line\n    while IFS= read -r line || [[ -n \"$line\" ]]; do\n        if [[ \"$line\" =~ [^[:space:]] ]]; then\n            printf '%s\\n' \"$line\"\n        fi\n    done\n}",
         "out=\"$(printf 'a\\n   \\nb\\n' | print_nonempty_lines)\"; [[ \"$out\" == $'a\\nb' ]]"),

        ("bash_kv_parse", "train",
         "Write a Bash function `extract_kv_value` taking target key `$1` and reading `key=value` lines from stdin, printing the value for the first exact key match (exit 0), or exiting 1 if not found. Return only Bash code.",
         "extract_kv_value() {\n    local target=\"$1\"\n    local line k v\n    while IFS= read -r line || [[ -n \"$line\" ]]; do\n        [[ \"$line\" == *=* ]] || continue\n        k=\"${line%%=*}\"\n        v=\"${line#*=}\"\n        if [[ \"$k\" == \"$target\" ]]; then\n            printf '%s\\n' \"$v\"\n            return 0\n        fi\n    done\n    return 1\n}",
         "val=\"$(printf 'host=127.0.0.1\\nport=8080\\n' | extract_kv_value port)\"; [[ \"$val\" == \"8080\" ]]"),

        ("bash_clamp_int", "train",
         "Write a Bash function `clamp_int val min_v max_v` clamping integer `val` into `[min_v, max_v]` and printing the result. Return only Bash code.",
         "clamp_int() {\n    local val=\"$1\" lo=\"$2\" hi=\"$3\"\n    if ((val < lo)); then\n        val=\"$lo\"\n    elif ((val > hi)); then\n        val=\"$hi\"\n    fi\n    printf '%s\\n' \"$val\"\n}",
         "[[ \"$(clamp_int 15 0 10)\" == \"10\" ]] && [[ \"$(clamp_int -3 0 10)\" == \"0\" ]] && [[ \"$(clamp_int 5 0 10)\" == \"5\" ]]"),

        ("bash_count_lines_stdin", "train",
         "Write a Bash function `count_matching_prefix` taking prefix `$1` and reading lines from stdin, printing how many lines begin with literal prefix `$1`. Return only Bash code.",
         "count_matching_prefix() {\n    local pre=\"$1\"\n    local n=0\n    local line\n    while IFS= read -r line || [[ -n \"$line\" ]]; do\n        if [[ \"$line\" == \"$pre\"* ]]; then\n            ((n++))\n        fi\n    done\n    printf '%s\\n' \"$n\"\n}",
         "c=\"$(printf 'ERR: a\\nOK: b\\nERR: c\\n' | count_matching_prefix 'ERR:')\"; [[ \"$c\" == \"2\" ]]"),

        ("bash_unique_preserve", "train",
         "Write a Bash function `unique_args` that prints its arguments one per line, keeping only the first occurrence of each distinct argument in original order. Return only Bash code.",
         "unique_args() {\n    local -A seen=()\n    local arg\n    for arg in \"$@\"; do\n        if [[ -z \"${seen[$arg]+x}\" ]]; then\n            seen[$arg]=1\n            printf '%s\\n' \"$arg\"\n        fi\n    done\n}",
         "out=\"$(unique_args b a b c a)\"; [[ \"$out\" == $'b\\na\\nc' ]]"),

        ("bash_require_args", "train",
         "Write a Bash function `require_min_args` taking minimum count `$1` followed by actual arguments (`shift`), returning 0 if remaining `$# >= min_count`, else writing an error to stderr and returning 2. Return only Bash code.",
         "require_min_args() {\n    local min_count=\"$1\"\n    shift\n    if (($# < min_count)); then\n        printf 'expected at least %s args, got %s\\n' \"$min_count\" \"$#\" >&2\n        return 2\n    fi\n    return 0\n}",
         "require_min_args 2 a b && ! require_min_args 3 a b 2>/dev/null"),

        ("bash_dev_split_path_parts", "dev",
         "Write a Bash function `split_colon_items` that splits `$1` on `:` (without `eval`) and prints each non-empty component on its own line. Return only Bash code.",
         "split_colon_items() {\n    local raw=\"$1\"\n    local part\n    local -a parts=()\n    IFS=':' read -r -a parts <<< \"$raw\"\n    for part in \"${parts[@]}\"; do\n        if [[ -n \"$part\" ]]; then\n            printf '%s\\n' \"$part\"\n        fi\n    done\n}",
         "out=\"$(split_colon_items '/usr/bin::/bin:/opt')\"; [[ \"$out\" == $'/usr/bin\\n/bin\\n/opt' ]]"),

        ("bash_dev_flag_value", "dev",
         "Write a Bash function `get_flag_arg` taking flag name `$1` (e.g. `--out`) followed by CLI args; if `--out VALUE` or `--out=VALUE` appears, print `VALUE` and return 0, else return 1. Return only Bash code.",
         "get_flag_arg() {\n    local target=\"$1\"\n    shift || true\n    while (($# > 0)); do\n        if [[ \"$1\" == \"$target\"=* ]]; then\n            printf '%s\\n' \"${1#*=}\"\n            return 0\n        elif [[ \"$1\" == \"$target\" && $# -ge 2 ]]; then\n            printf '%s\\n' \"$2\"\n            return 0\n        fi\n        shift\n    done\n    return 1\n}",
         "[[ \"$(get_flag_arg --out --a 1 --out=build/app)\" == \"build/app\" ]] && [[ \"$(get_flag_arg --out --out dist)\" == \"dist\" ]] && ! get_flag_arg --out --a 1"),
    ]
    for fam, sp, pr, cd, hr in bash_specs:
        items.append(mtask(fam, sp, "bash", pr, cd, hr))

    # =========================================================================
    # POWERSHELL (16 train + 2 dev)
    # =========================================================================
    ps_specs = [
        ("ps_sum_ints", "train",
         "Write a PowerShell function `Get-IntSum` accepting `[int[]]$Values` and returning the integer sum (returning `0` when empty or null). Return only PowerShell code.",
         "function Get-IntSum {\n    param([int[]]$Values = @())\n    $sum = 0\n    foreach ($v in $Values) {\n        $sum += $v\n    }\n    return $sum\n}",
         "if ((Get-IntSum -Values @(2, 5, -1)) -ne 6 -or (Get-IntSum) -ne 0) { throw 'fail' }"),

        ("ps_clamp_number", "train",
         "Write a PowerShell function `Limit-Range` accepting `[int]$Value`, `[int]$Min`, `[int]$Max` and returning `$Value` clamped into `[$Min, $Max]`. Return only PowerShell code.",
         "function Limit-Range {\n    param(\n        [Parameter(Mandatory)][int]$Value,\n        [Parameter(Mandatory)][int]$Min,\n        [Parameter(Mandatory)][int]$Max\n    )\n    if ($Value -lt $Min) { return $Min }\n    if ($Value -gt $Max) { return $Max }\n    return $Value\n}",
         "if ((Limit-Range -Value 25 -Min 0 -Max 10) -ne 10 -or (Limit-Range -Value -2 -Min 0 -Max 10) -ne 0) { throw 'fail' }"),

        ("ps_group_counts", "train",
         "Write a PowerShell function `Get-StringCounts` accepting `[string[]]$Items` and returning a case-sensitive `[hashtable]` mapping each item to its count. Return only PowerShell code.",
         "function Get-StringCounts {\n    param([string[]]$Items = @())\n    $counts = [hashtable]::new([System.StringComparer]::Ordinal)\n    foreach ($item in $Items) {\n        if ($counts.ContainsKey($item)) {\n            $counts[$item] = $counts[$item] + 1\n        } else {\n            $counts[$item] = 1\n        }\n    }\n    return $counts\n}",
         "$c = Get-StringCounts -Items @('a', 'A', 'a'); if ($c['a'] -ne 2 -or $c['A'] -ne 1) { throw 'fail' }"),

        ("ps_filter_prefix", "train",
         "Write a PowerShell function `Select-PrefixItems` taking `[string[]]$Items` and `[string]$Prefix`, returning matching items in original order using ordinal comparison. Return only PowerShell code.",
         "function Select-PrefixItems {\n    param(\n        [string[]]$Items = @(),\n        [Parameter(Mandatory)][string]$Prefix\n    )\n    $out = [System.Collections.Generic.List[string]]::new()\n    foreach ($item in $Items) {\n        if ($item.StartsWith($Prefix, [System.StringComparison]::Ordinal)) {\n            $out.Add($item)\n        }\n    }\n    return $out.ToArray()\n}",
         "$r = Select-PrefixItems -Items @('pre_1', 'other', 'pre_2') -Prefix 'pre_'; if ($r.Count -ne 2 -or $r[1] -ne 'pre_2') { throw 'fail' }"),

        ("ps_safe_json_prop", "train",
         "Write a PowerShell function `Get-JsonField` taking `[string]$JsonText`, `[string]$Property`, and `$Default = $null`, returning the property value if present on the parsed object or `$Default` if missing/invalid JSON. Return only PowerShell code.",
         "function Get-JsonField {\n    param(\n        [Parameter(Mandatory)][string]$JsonText,\n        [Parameter(Mandatory)][string]$Property,\n        $Default = $null\n    )\n    try {\n        $obj = $JsonText | ConvertFrom-Json -ErrorAction Stop\n        if ($null -ne $obj -and $obj.PSObject.Properties.Match($Property).Count -gt 0) {\n            return $obj.$Property\n        }\n    } catch {\n        return $Default\n    }\n    return $Default\n}",
         "if ((Get-JsonField -JsonText '{\"port\":8080}' -Property 'port' -Default 0) -ne 8080) { throw 'fail1' }\nif ((Get-JsonField -JsonText 'bad' -Property 'port' -Default 99) -ne 99) { throw 'fail2' }"),

        ("ps_normalize_slash", "train",
         "Write a PowerShell function `ConvertTo-SlashPath` taking `[string]$Path` and replacing backslashes with `/` while collapsing repeated slashes into one. Return only PowerShell code.",
         "function ConvertTo-SlashPath {\n    param([Parameter(Mandatory)][string]$Path)\n    $norm = $Path.Replace('\\', '/')\n    while ($norm.Contains('//')) {\n        $norm = $norm.Replace('//', '/')\n    }\n    return $norm\n}",
         "if ((ConvertTo-SlashPath -Path 'a\\\\b//c\\d') -ne 'a/b/c/d') { throw 'fail' }"),

        ("ps_unique_ordered", "train",
         "Write a PowerShell function `Get-UniqueOrdered` accepting `[string[]]$Items` and returning unique strings in first-seen order (case-sensitive). Return only PowerShell code.",
         "function Get-UniqueOrdered {\n    param([string[]]$Items = @())\n    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)\n    $out = [System.Collections.Generic.List[string]]::new()\n    foreach ($item in $Items) {\n        if ($seen.Add($item)) {\n            $out.Add($item)\n        }\n    }\n    return $out.ToArray()\n}",
         "$u = Get-UniqueOrdered -Items @('b', 'a', 'b', 'A'); if (($u -join ',') -ne 'b,a,A') { throw 'fail' }"),

        ("ps_parse_kv_lines", "train",
         "Write a PowerShell function `ConvertFrom-KeyLines` taking `[string[]]$Lines` of `key=value` entries (skipping blank or `#` comment lines) and returning an ordered hashtable `[ordered]@{}`. Return only PowerShell code.",
         "function ConvertFrom-KeyLines {\n    param([string[]]$Lines = @())\n    $map = [ordered]@{}\n    foreach ($raw in $Lines) {\n        $line = $raw.Trim()\n        if ([string]::IsNullOrEmpty($line) -or $line.StartsWith('#')) { continue }\n        $idx = $line.IndexOf('=')\n        if ($idx -gt 0) {\n            $k = $line.Substring(0, $idx).Trim()\n            $v = $line.Substring($idx + 1).Trim()\n            $map[$k] = $v\n        }\n    }\n    return $map\n}",
         "$m = ConvertFrom-KeyLines -Lines @('# note', 'host = localhost', 'port = 9000'); if ($m['host'] -ne 'localhost' -or $m['port'] -ne '9000') { throw 'fail' }"),

        ("ps_mask_secret_tail", "train",
         "Write a PowerShell function `Format-MaskedToken` taking `[string]$Text` and `[int]$Keep = 4` that replaces all characters except the final `$Keep` characters with `*`. If `$Text.Length -le $Keep`, return `$Text` unchanged. Return only PowerShell code.",
         "function Format-MaskedToken {\n    param(\n        [Parameter(Mandatory)][string]$Text,\n        [int]$Keep = 4\n    )\n    if ($Keep -lt 0) { $Keep = 0 }\n    if ($Text.Length -le $Keep) { return $Text }\n    $stars = '*' * ($Text.Length - $Keep)\n    return $stars + $Text.Substring($Text.Length - $Keep)\n}",
         "if ((Format-MaskedToken -Text 'abcdef' -Keep 2) -ne '****ef' -or (Format-MaskedToken -Text 'ab' -Keep 4) -ne 'ab') { throw 'fail' }"),

        ("ps_merge_hashtables", "train",
         "Write a PowerShell function `Merge-ConfigMaps` taking `[hashtable]$Base` and `[hashtable]$Override` and returning a new hashtable containing `$Base` keys updated with `$Override` keys without mutating inputs. Return only PowerShell code.",
         "function Merge-ConfigMaps {\n    param(\n        [hashtable]$Base = @{},\n        [hashtable]$Override = @{}\n    )\n    $merged = @{}\n    foreach ($k in $Base.Keys) { $merged[$k] = $Base[$k] }\n    foreach ($k in $Override.Keys) { $merged[$k] = $Override[$k] }\n    return $merged\n}",
         "$b = @{a=1; b=2}; $o = @{b=9; c=3}; $m = Merge-ConfigMaps -Base $b -Override $o; if ($m['b'] -ne 9 -or $b['b'] -ne 2 -or $m['c'] -ne 3) { throw 'fail' }"),

        ("ps_chunk_free_batch_lines", "train",
         "Write a PowerShell function `Join-NonEmptyLines` taking `[string[]]$Lines` and `[string]$Separator = ','`, trimming each line, discarding empty lines, and joining the remaining strings with `$Separator`. Return only PowerShell code.",
         "function Join-NonEmptyLines {\n    param(\n        [string[]]$Lines = @(),\n        [string]$Separator = ','\n    )\n    $kept = foreach ($ln in $Lines) {\n        $t = $ln.Trim()\n        if ($t.Length -gt 0) { $t }\n    }\n    return ($kept -join $Separator)\n}",
         "if ((Join-NonEmptyLines -Lines @(' one ', '  ', 'two ') -Separator '|') -ne 'one|two') { throw 'fail' }"),

        ("ps_format_bytes", "train",
         "Write a PowerShell function `Format-ByteCount` accepting `[long]$Bytes` and formatting exact integer divisions into `B`, `KiB`, `MiB`, or `GiB` with 1 decimal place for `>= 1024` (e.g. `1536 -> '1.5 KiB'`, `512 -> '512 B'`). Return only PowerShell code.",
         "function Format-ByteCount {\n    param([long]$Bytes)\n    if ($Bytes -lt 1024) { return \"$Bytes B\" }\n    if ($Bytes -lt 1048576) { return ('{0:F1} KiB' -f ($Bytes / 1024.0)) }\n    if ($Bytes -lt 1073741824) { return ('{0:F1} MiB' -f ($Bytes / 1048576.0)) }\n    return ('{0:F1} GiB' -f ($Bytes / 1073741824.0))\n}",
         "if ((Format-ByteCount -Bytes 512) -ne '512 B' -or (Format-ByteCount -Bytes 1536) -ne '1.5 KiB') { throw 'fail' }"),

        ("ps_all_above_min", "train",
         "Write a PowerShell function `Test-AllAbove` accepting `[int[]]$Values` and `[int]$Threshold`, returning `$true` iff every element is `>= $Threshold` (`$true` on empty array). Return only PowerShell code.",
         "function Test-AllAbove {\n    param(\n        [int[]]$Values = @(),\n        [Parameter(Mandatory)][int]$Threshold\n    )\n    foreach ($v in $Values) {\n        if ($v -lt $Threshold) { return $false }\n    }\n    return $true\n}",
         "if (-not (Test-AllAbove -Values @(5, 8) -Threshold 5) -or (Test-AllAbove -Values @(5, 4) -Threshold 5)) { throw 'fail' }"),

        ("ps_reverse_words_order", "train",
         "Write a PowerShell function `Get-ReversedWordOrder` taking `[string]$Sentence`, splitting on whitespace, reversing word order, and joining with a single space. Return only PowerShell code.",
         "function Get-ReversedWordOrder {\n    param([string]$Sentence = '')\n    $parts = $Sentence.Split([char[]]@(' ', \"`t\", \"`r\", \"`n\"), [System.StringSplitOptions]::RemoveEmptyEntries)\n    [array]::Reverse($parts)\n    return ($parts -join ' ')\n}",
         "if ((Get-ReversedWordOrder -Sentence 'one two  three') -ne 'three two one') { throw 'fail' }"),

        ("ps_find_first_index", "train",
         "Write a PowerShell function `Find-FirstMatchIndex` taking `[string[]]$Items` and `[string]$Target`, returning the 0-based index of the first ordinal match or `-1` if not found. Return only PowerShell code.",
         "function Find-FirstMatchIndex {\n    param(\n        [string[]]$Items = @(),\n        [Parameter(Mandatory)][string]$Target\n    )\n    for ($i = 0; $i -lt $Items.Length; $i++) {\n        if ([string]::Equals($Items[$i], $Target, [System.StringComparison]::Ordinal)) {\n            return $i\n        }\n    }\n    return -1\n}",
         "if ((Find-FirstMatchIndex -Items @('x', 'y', 'z') -Target 'y') -ne 1 -or (Find-FirstMatchIndex -Items @('x') -Target 'q') -ne -1) { throw 'fail' }"),

        ("ps_env_lookup", "train",
         "Write a PowerShell function `Resolve-NamedValue` taking `[hashtable]$Map`, `[string]$Key`, and `$Fallback`, returning `$Map[$Key]` if `$Map.ContainsKey($Key)` and value is non-null, else `$Fallback`. Return only PowerShell code.",
         "function Resolve-NamedValue {\n    param(\n        [hashtable]$Map = @{},\n        [Parameter(Mandatory)][string]$Key,\n        $Fallback = ''\n    )\n    if ($Map.ContainsKey($Key) -and $null -ne $Map[$Key]) {\n        return $Map[$Key]\n    }\n    return $Fallback\n}",
         "if ((Resolve-NamedValue -Map @{k=0} -Key 'k' -Fallback 9) -ne 0 -or (Resolve-NamedValue -Map @{} -Key 'k' -Fallback 9) -ne 9) { throw 'fail' }"),

        ("ps_dev_top_n_scores", "dev",
         "Write a PowerShell function `Get-TopNScores` accepting `[int[]]$Scores` and `[int]$Count`, returning the top `$Count` scores sorted descending without mutating `$Scores`. Return only PowerShell code.",
         "function Get-TopNScores {\n    param(\n        [int[]]$Scores = @(),\n        [int]$Count = 1\n    )\n    if ($Count -le 0 -or $Scores.Length -eq 0) { return @() }\n    return @($Scores | Sort-Object -Descending | Select-Object -First $Count)\n}",
         "$top = Get-TopNScores -Scores @(4, 9, 2, 7) -Count 2; if ($top[0] -ne 9 -or $top[1] -ne 7) { throw 'fail' }"),

        ("ps_dev_balanced_curly", "dev",
         "Write a PowerShell function `Test-BalancedBraces` checking whether `{` and `}` characters in `[string]$Text` are properly matched and never go negative in nesting depth. Return `$true` or `$false`. Return only PowerShell code.",
         "function Test-BalancedBraces {\n    param([string]$Text = '')\n    $depth = 0\n    foreach ($ch in $Text.ToCharArray()) {\n        if ($ch -eq '{') { $depth++ }\n        elseif ($ch -eq '}') {\n            $depth--\n            if ($depth -lt 0) { return $false }\n        }\n    }\n    return ($depth -eq 0)\n}",
         "if (-not (Test-BalancedBraces -Text '{a{b}}') -or (Test-BalancedBraces -Text '}{')) { throw 'fail' }"),
    ]
    for fam, sp, pr, cd, hr in ps_specs:
        items.append(mtask(fam, sp, "powershell", pr, cd, hr))

    return items


def verify_multilang_tasks(tasks: list[dict]) -> dict:
    """Verify every C++, C#, Bash, and PowerShell task with real compilers/shells/parsers."""
    git_bash = r"C:\Program Files\Git\bin\bash.exe"
    csc = r"C:\Program Files\dotnet\sdk\10.0.401\Roslyn\bincore\csc.dll"
    ref_dir = sorted(Path(r"C:\Program Files\dotnet\packs\Microsoft.NETCore.App.Ref").glob("*/ref/*"))[-1]
    csc_refs = [f"-r:{p}" for p in ref_dir.glob("*.dll")]

    counts = {"cpp": 0, "csharp": 0, "bash": 0, "powershell": 0}
    with tempfile.TemporaryDirectory(prefix="orrery_ml_verify_") as tmp:
        root = Path(tmp)

        # 1. C++ via clang++ -std=c++20 -Wall -Wextra + execution
        for idx, t in enumerate([x for x in tasks if x["language"] == "cpp"]):
            src = root / f"cpp_{idx}.cpp"
            exe = root / f"cpp_{idx}.exe"
            full = (
                "#include <cassert>\n#include <cstddef>\n#include <utility>\n"
                + t["code"]
                + "\nint main() {\n"
                + t["harness"]
                + "\nreturn 0;\n}\n"
            )
            src.write_text(full, encoding="utf-8")
            comp = subprocess.run(
                ["clang++", "-std=c++20", "-Wall", "-Wextra", str(src), "-o", str(exe)],
                capture_output=True, text=True, timeout=30,
            )
            if comp.returncode != 0:
                raise RuntimeError(f"C++ compile failed for {t['family']}: {comp.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
            if run.returncode != 0:
                raise RuntimeError(f"C++ run failed for {t['family']}: {run.stderr}")
            counts["cpp"] += 1

        # 2. C# via Roslyn csc.dll + dotnet exec
        rt_cfg = root / "cs_test.runtimeconfig.json"
        rt_cfg.write_text(
            json.dumps({
                "runtimeOptions": {
                    "tfm": "net10.0",
                    "framework": {"name": "Microsoft.NETCore.App", "version": "10.0.0"},
                }
            }),
            encoding="utf-8",
        )
        for idx, t in enumerate([x for x in tasks if x["language"] == "csharp"]):
            cs_file = root / f"cs_{idx}.cs"
            out_dll = root / "cs_test.dll"
            # Put using directives before code
            lines = t["code"].splitlines()
            usings = [ln for ln in lines if ln.startswith("using ")]
            body = "\n".join(ln for ln in lines if not ln.startswith("using "))
            if "using System;" not in usings:
                usings.insert(0, "using System;")
            full = (
                "\n".join(usings)
                + "\n"
                + body
                + "\npublic class TestRunner {\n    public static int Main() {\n"
                + t["harness"]
                + "\n        return 0;\n    }\n}\n"
            )
            cs_file.write_text(full, encoding="utf-8")
            comp = subprocess.run(
                ["dotnet", "exec", csc, "-nologo", "-target:exe", f"-out:{out_dll}", *csc_refs, str(cs_file)],
                capture_output=True, text=True, timeout=30,
            )
            if comp.returncode != 0:
                raise RuntimeError(f"C# compile failed for {t['family']}: {comp.stdout}\n{comp.stderr}")
            run = subprocess.run(["dotnet", "exec", str(out_dll)], capture_output=True, text=True, timeout=15)
            if run.returncode != 0:
                raise RuntimeError(f"C# run failed for {t['family']}: {run.stdout}\n{run.stderr}")
            counts["csharp"] += 1

        # 3. Bash via git-bash -n + execution
        for idx, t in enumerate([x for x in tasks if x["language"] == "bash"]):
            sh_file = root / f"bash_{idx}.sh"
            sh_file.write_text(t["code"] + "\n", encoding="utf-8", newline="\n")
            syn = subprocess.run([git_bash, "-n", str(sh_file)], capture_output=True, text=True, timeout=10)
            if syn.returncode != 0:
                raise RuntimeError(f"Bash syntax failed for {t['family']}: {syn.stderr}")
            run_file = root / f"bash_run_{idx}.sh"
            run_file.write_text("set -euo pipefail\n" + t["code"] + "\n" + t["harness"] + "\n", encoding="utf-8", newline="\n")
            run = subprocess.run([git_bash, str(run_file)], capture_output=True, text=True, timeout=15)
            if run.returncode != 0:
                raise RuntimeError(f"Bash run failed for {t['family']}: {run.stderr}")
            counts["bash"] += 1

        # 4. PowerShell via AST parser (0 errors) + pwsh execution
        ps_batch = root / "ps_verify_all.ps1"
        ps_blocks = []
        for idx, t in enumerate([x for x in tasks if x["language"] == "powershell"]):
            code_b64 = base64.b64encode(t["code"].encode("utf-8")).decode("ascii")
            ps_blocks.append(f"""
$errs = $null
$src = [System.Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{code_b64}'))
[void][System.Management.Automation.Language.Parser]::ParseInput($src, [ref]$null, [ref]$errs)
if ($errs.Count -ne 0) {{ throw "PS AST parse error in {t['family']}: $($errs[0].Message)" }}
{t['code']}
{t['harness']}
""")
            counts["powershell"] += 1
        ps_batch.write_text("\n$ErrorActionPreference = 'Stop'\n" + "\n".join(ps_blocks) + "\nWrite-Output 'PS_ALL_OK'\n", encoding="utf-8")
        ps_res = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-File", str(ps_batch)], capture_output=True, text=True, timeout=30)
        if ps_res.returncode != 0 or "PS_ALL_OK" not in ps_res.stdout:
            raise RuntimeError(f"PowerShell verification failed: {ps_res.stdout}\n{ps_res.stderr}")

    return counts


def build_assisted_and_plain_qa(registry) -> tuple[list[dict], list[dict]]:
    """Build plain-text assisted-evidence QA (fixing R11 JSON leakage) + direct plain-chat QA."""
    rng = random.Random(120419)
    nouns = [
        "archive", "balancer", "beacon", "broker", "circuit", "compass", "conduit",
        "dispatch", "encoder", "endpoint", "epoch", "executor", "filter", "fleet",
        "gauge", "ingress", "journal", "kernel", "latch", "manifest", "meter",
        "mirror", "monitor", "pipeline", "planner", "proxy", "relay", "replica",
        "router", "scheduler", "sensor", "session", "spool", "throttle", "timer",
        "tracker", "tunnel", "valve", "vault", "watcher",
    ]
    attrs = [
        "budget", "ceiling", "cutoff", "delay", "factor", "floor", "horizon",
        "interval", "limit", "margin", "period", "quota", "rate", "retries",
        "slot_count", "stride", "target", "threshold", "timeout_ms", "weight",
    ]

    pool = []
    for a in nouns:
        for b in attrs:
            field = f"{a} {b}"
            q = f"What is the configured {field}?"
            if registry.check_qa("assisted-check", q, field) is None:
                pool.append((field, q))
    pool = sorted(set(pool))
    rng.shuffle(pool)

    def make_val(i: int):
        m = i % 6
        if m == 0:
            return str(rng.randrange(1, 5000))
        if m == 1:
            return rng.choice(["spruce", "flint", "quartz", "basalt", "linen", "ochre"]) + "-" + str(rng.randrange(10, 999))
        if m == 2:
            return rng.choice(["true", "false"])
        if m == 3:
            return rng.choice(["enabled", "disabled", "strict", "readonly", "manual"])
        if m == 4:
            return str(round(rng.randrange(5, 95) / 4.0, 2))
        return json.dumps([rng.randrange(1, 20), rng.randrange(21, 50)])

    train_rows: list[dict] = []
    dev_rows: list[dict] = []

    # 48 train + 8 dev = 56 Assisted Plain-Text QA rows (matching client/orrery.py ask_assisted!)
    for idx in range(56):
        split = "train" if idx < 48 else "dev"
        field, q = pool[idx]
        is_found = (idx % 4 != 3)  # 75% grounded answer, 25% missing/not_found -> unknown
        if is_found:
            ans = make_val(idx)
            ev = {"answer": ans, "source": f"settings-{idx % 6}"}
            expected = ans
        else:
            ev = {"status": "not_found"} if idx % 8 == 3 else {"status": "ambiguous"}
            expected = "unknown"
        user_msg = wire({"question": q, "project_evidence": ev})
        row = {
            "id": f"all-around/assisted-qa/{split}/{idx:03d}",
            "category": "assisted_plain_qa",
            "stage": "assisted_qa",
            "family": f"assisted-{field.replace(' ', '_')}",
            "target_format": "chat",
            "messages": [
                {"role": "system", "content": ASSISTED_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            "response": expected,
        }
        (train_rows if split == "train" else dev_rows).append(row)

    # Also add 14 train + 2 dev natural-phrasing assisted QA + plain chat QA rows (never emit JSON tool!)
    extra_assisted = [
        ("How many worker threads does the ingest queue allocate?", {"answer": "12", "source": "runtime-policy"}, "12", "train"),
        ("Which hash digest verifies bundle integrity during restore?", {"answer": "sha256", "source": "bundle-spec"}, "sha256", "train"),
        ("What softcap constant bounds forward output logits?", {"answer": "30.0", "source": "model-config"}, "30.0", "train"),
        ("Which fallback applies when the secondary relay is unreachable?", {"status": "not_found"}, "unknown", "train"),
        ("How many parameters are in the dense round-eleven checkpoint?", {"answer": "1009856512", "source": "release-card"}, "1009856512", "train"),
        ("Which linear projection layers receive rank-32 LoRA adapters?", {"answer": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj", "source": "trainer-cfg"}, "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj", "train"),
        ("What maximum output byte cap truncates tool stdout?", {"answer": "2400", "source": "protocol-spec"}, "2400", "dev"),
        ("What backup replica retention window is configured?", {"status": "not_found"}, "unknown", "dev"),
    ]
    for e_i, (q, ev, exp, split) in enumerate(extra_assisted):
        assert registry.check_qa("assisted-nat", q, exp) is None
        row = {
            "id": f"all-around/assisted-nat/{split}/{e_i:02d}",
            "category": "assisted_plain_qa",
            "stage": "assisted_qa",
            "family": f"assisted-nat-{e_i:02d}",
            "target_format": "chat",
            "messages": [
                {"role": "system", "content": ASSISTED_SYSTEM},
                {"role": "user", "content": wire({"question": q, "project_evidence": ev})},
            ],
            "response": exp,
        }
        (train_rows if split == "train" else dev_rows).append(row)

    # Plain-text conceptual coding QA (no JSON tool wrapper)
    plain_qa = [
        ("In Python, what is the difference between `list.sort()` and `sorted(iterable)`?",
         "`list.sort()` sorts a list in place and returns `None`, whereas `sorted(iterable)` accepts any iterable and returns a new sorted `list` without mutating the input.", "train"),
        ("Why should mutable default arguments like `def f(items=[]):` be avoided in Python?",
         "Default argument values are evaluated once at function definition time, so all calls share the same mutable list; use `items=None` and initialize inside the function body instead.", "train"),
        ("In C++, when should you prefer `std::string_view` over `const std::string&` for read-only function parameters?",
         "Use `std::string_view` when the function only inspects characters without needing null-termination or ownership, avoiding allocations for string literals and substrings.", "train"),
        ("In Bash, why should variable expansions like `\"$file\"` almost always be double-quoted?",
         "Double-quoting prevents word splitting on whitespace and unexpected pathname glob expansion if the variable contains spaces or wildcard characters.", "train"),
        ("In PowerShell, what does `Get-ChildItem -LiteralPath $p` do differently from `-Path $p`?",
         "`-LiteralPath` treats characters such as `[` and `]` verbatim instead of interpreting them as wildcard patterns.", "train"),
        ("In Python `bisect`, how do `bisect_left(a, x)` and `bisect_right(a, x)` differ when `x` already appears in `a`?",
         "`bisect_left` returns the index before any existing `x` entries, while `bisect_right` returns the index immediately after all existing `x` entries.", "train"),
        ("In C#, why is `StringBuilder` preferred over repeated `+` concatenation inside a tight loop?",
         "Because `string` is immutable, repeated `+` allocates a new string on each iteration (quadratic total work), whereas `StringBuilder` appends into a mutable buffer in amortized linear time.", "train"),
        ("In Python `collections.deque`, what is the time complexity of `appendleft` and `popleft` compared to `list.insert(0, x)`?",
         "`deque.appendleft` and `deque.popleft` run in O(1) time, whereas `list.insert(0, x)` and `list.pop(0)` shift all elements in O(n) time.", "train"),
    ]
    for p_i, (q, ans, split) in enumerate(plain_qa):
        row = {
            "id": f"all-around/plain-qa/{p_i:02d}",
            "category": "plain_coding_qa",
            "stage": "plain_qa",
            "family": f"plain-qa-{p_i:02d}",
            "target_format": "chat",
            "messages": [
                {"role": "system", "content": PLAIN_CHAT_SYSTEM},
                {"role": "user", "content": q},
            ],
            "response": ans,
        }
        train_rows.append(row)

    return train_rows, dev_rows


if __name__ == "__main__":
    from exclusions_all_around import AllAroundExclusions

    reg = AllAroundExclusions()
    ml = get_multilang_tasks()
    print("Multilang count:", len(ml), "train:", sum(x["split"] == "train" for x in ml), "dev:", sum(x["split"] == "dev" for x in ml))
    hits = [(t["family"], reg.check_multilang(t["language"], t["prompt"], t["code"])) for t in ml]
    hits = [h for h in hits if h[1] is not None]
    print("Multilang exclusion hits:", len(hits), hits)
    assert not hits
    counts = verify_multilang_tasks(ml)
    print("Multilang verified counts:", counts)
    aq_tr, aq_dv = build_assisted_and_plain_qa(reg)
    print("Assisted/plain QA:", len(aq_tr), "train,", len(aq_dv), "dev")
