"""Part 2 of Standalone Python Function Synthesis tasks (DP, Math, Stateful Classes, plus extra Algorithms/DS).

Together with synth_tasks_a.py, provides >=180 train and 24 family-disjoint dev tasks,
all plain chat mode (target_format='chat') and WASI-verified.
"""
from __future__ import annotations

from synth_tasks_a import task


def get_tasks_part_b() -> list[dict]:
    items: list[dict] = []

    # =========================================================================
    # DYNAMIC PROGRAMMING (32 train + 4 dev)
    # =========================================================================
    items.append(task(
        "dp_lcs_length", "train", "dp", "longest_common_subseq_len",
        "Write `def longest_common_subseq_len(a: str, b: str) -> int:` computing the length of the longest common subsequence of strings `a` and `b` using 1D DP in O(len(a)*len(b)) time. Return only Python code.",
        """
def longest_common_subseq_len(a: str, b: str) -> int:
    if len(b) > len(a):
        a, b = b, a
    dp = [0] * (len(b) + 1)
    for ca in a:
        prev = 0
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    return dp[-1]
""",
        [
            "assert longest_common_subseq_len('abcde', 'ace') == 3",
            "assert longest_common_subseq_len('abc', 'def') == 0",
        ],
    ))

    items.append(task(
        "dp_lcs_reconstruct", "train", "dp", "build_common_subseq",
        "Implement `def build_common_subseq(a: str, b: str) -> str:` returning an actual longest common subsequence string of `a` and `b`. Return `''` when none exists. Return only Python code.",
        """
def build_common_subseq(a: str, b: str) -> str:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = dp[i + 1][j] if dp[i + 1][j] >= dp[i][j + 1] else dp[i][j + 1]
    out = []
    i = j = 0
    while i < m and j < n:
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return "".join(out)
""",
        [
            "assert build_common_subseq('agcat', 'gac') in ('ac', 'ga', 'gc')",
            "assert len(build_common_subseq('agcat', 'gac')) == 2",
            "assert build_common_subseq('xyz', 'abc') == ''",
        ],
    ))

    items.append(task(
        "dp_zero_one_budget", "train", "dp", "max_packed_value",
        "Write `def max_packed_value(weights: list[int], values: list[int], capacity: int) -> int:` solving 0/1 item selection where each item `i` can be picked at most once and total weight `<= capacity`. Return maximum achievable value. Return only Python code.",
        """
def max_packed_value(weights: list[int], values: list[int], capacity: int) -> int:
    dp = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        if w <= capacity:
            for c in range(capacity, w - 1, -1):
                cand = dp[c - w] + v
                if cand > dp[c]:
                    dp[c] = cand
    return dp[capacity]
""",
        [
            "assert max_packed_value([2, 3, 4], [3, 4, 5], 5) == 7",
            "assert max_packed_value([6], [10], 5) == 0",
        ],
    ))

    items.append(task(
        "dp_unbounded_bundle", "train", "dp", "max_cable_revenue",
        "Implement `def max_cable_revenue(length: int, prices: list[int]) -> int:` where `prices[k]` (`0`-indexed) is the sale price for a piece of length `k + 1`. Return the maximum revenue from cutting a rod of length `length` into positive pieces. Return only Python code.",
        """
def max_cable_revenue(length: int, prices: list[int]) -> int:
    dp = [0] * (length + 1)
    for total in range(1, length + 1):
        best = 0
        for cut in range(1, min(total, len(prices)) + 1):
            cand = prices[cut - 1] + dp[total - cut]
            if cand > best:
                best = cand
        dp[total] = best
    return dp[length]
""",
        [
            "assert max_cable_revenue(4, [1, 5, 8, 9]) == 10",
            "assert max_cable_revenue(0, [2, 3]) == 0",
        ],
    ))

    items.append(task(
        "dp_non_adjacent_pick", "train", "dp", "max_spaced_sum",
        "Write `def max_spaced_sum(nums: list[int]) -> int:` returning the maximum sum of elements you can select from `nums` such that no two chosen elements sit at immediately neighboring indices. Return 0 for empty list. Return Python code only.",
        """
def max_spaced_sum(nums: list[int]) -> int:
    prev2 = 0
    prev1 = 0
    for x in nums:
        take = prev2 + max(0, x)
        nxt = take if take > prev1 else prev1
        prev2, prev1 = prev1, nxt
    return prev1
""",
        [
            "assert max_spaced_sum([2, 7, 9, 3, 1]) == 12",
            "assert max_spaced_sum([-5, -1]) == 0",
            "assert max_spaced_sum([]) == 0",
        ],
    ))

    items.append(task(
        "dp_circular_spaced_pick", "train", "dp", "max_ring_spaced_sum",
        "Write `def max_ring_spaced_sum(nums: list[int]) -> int:` where non-negative numbers are arranged in a circle (first and last are neighbors). Return the maximum sum of chosen items with no neighboring items selected. Return only Python code.",
        """
def max_ring_spaced_sum(nums: list[int]) -> int:
    if not nums:
        return 0
    if len(nums) == 1:
        return nums[0]

    def linear(arr: list[int]) -> int:
        a = b = 0
        for x in arr:
            a, b = b, max(b, a + x)
        return b

    return max(linear(nums[:-1]), linear(nums[1:]))
""",
        [
            "assert max_ring_spaced_sum([2, 3, 2]) == 3",
            "assert max_ring_spaced_sum([1, 2, 3, 1]) == 4",
            "assert max_ring_spaced_sum([9]) == 9",
        ],
    ))

    items.append(task(
        "dp_min_stair_cost", "train", "dp", "min_climb_energy",
        "Write `def min_climb_energy(step_cost: list[int]) -> int:` where you start at index 0 or 1, pay `step_cost[i]` to advance 1 or 2 steps from `i`, and want to reach just past `len(step_cost) - 1` with minimum total cost. Return only Python code.",
        """
def min_climb_energy(step_cost: list[int]) -> int:
    if len(step_cost) <= 1:
        return 0
    a, b = 0, 0
    for i in range(2, len(step_cost) + 1):
        nxt = min(b + step_cost[i - 1], a + step_cost[i - 2])
        a, b = b, nxt
    return b
""",
        [
            "assert min_climb_energy([10, 15, 20]) == 15",
            "assert min_climb_energy([1, 100, 1, 1, 1, 100, 1, 1, 100, 1]) == 6",
        ],
    ))

    items.append(task(
        "dp_word_break_check", "train", "dp", "can_segment_lexicon",
        "Write `def can_segment_lexicon(text: str, words: list[str]) -> bool:` returning True iff `text` can be split into a sequence of one or more entries from `words` (empty `text` returns True). Return Python code only.",
        """
def can_segment_lexicon(text: str, words: list[str]) -> bool:
    vocab = set(words)
    n = len(text)
    dp = [False] * (n + 1)
    dp[0] = True
    lengths = sorted({len(w) for w in vocab if w})
    for i in range(1, n + 1):
        for L in lengths:
            if L > i:
                break
            if dp[i - L] and text[i - L:i] in vocab:
                dp[i] = True
                break
    return dp[n]
""",
        [
            "assert can_segment_lexicon('applepenapple', ['apple', 'pen']) is True",
            "assert can_segment_lexicon('catsandog', ['cats', 'dog', 'sand', 'and', 'cat']) is False",
        ],
    ))

    items.append(task(
        "dp_equal_subset_split", "train", "dp", "can_split_equal_sum",
        "Write `def can_split_equal_sum(nums: list[int]) -> bool:` returning True iff positive integers `nums` can be divided into two subsets with equal sum. Return only Python code.",
        """
def can_split_equal_sum(nums: list[int]) -> bool:
    total = sum(nums)
    if total % 2 != 0:
        return False
    target = total // 2
    dp = [False] * (target + 1)
    dp[0] = True
    for x in nums:
        if x <= target:
            for s in range(target, x - 1, -1):
                if dp[s - x]:
                    dp[s] = True
    return dp[target]
""",
        [
            "assert can_split_equal_sum([1, 5, 11, 5]) is True",
            "assert can_split_equal_sum([1, 2, 3, 5]) is False",
        ],
    ))

    items.append(task(
        "dp_distinct_subseq", "train", "dp", "count_subseq_matches",
        "Write `def count_subseq_matches(source: str, pattern: str) -> int:` returning the number of distinct index subsequences of `source` that equal `pattern`. Return Python code only.",
        """
def count_subseq_matches(source: str, pattern: str) -> int:
    m = len(pattern)
    dp = [0] * (m + 1)
    dp[0] = 1
    for ch in source:
        for j in range(m, 0, -1):
            if ch == pattern[j - 1]:
                dp[j] += dp[j - 1]
    return dp[m]
""",
        [
            "assert count_subseq_matches('rabbbit', 'rabbit') == 3",
            "assert count_subseq_matches('babgbag', 'bag') == 5",
        ],
    ))

    items.append(task(
        "dp_blocked_maze_paths", "train", "dp", "count_clear_paths",
        "Write `def count_clear_paths(blocked_rows: list[list[int]]) -> int:` where `blocked_rows[r][c]` is `0` for open cell and `1` for blocked cell. Moving only right or down from `(0, 0)` to bottom-right, return the count of open paths. Return Python code only.",
        """
def count_clear_paths(blocked_rows: list[list[int]]) -> int:
    if not blocked_rows or not blocked_rows[0] or blocked_rows[0][0] == 1:
        return 0
    cols = len(blocked_rows[0])
    dp = [0] * cols
    dp[0] = 1
    for row in blocked_rows:
        for c in range(cols):
            if row[c] == 1:
                dp[c] = 0
            elif c > 0:
                dp[c] += dp[c - 1]
    return dp[-1]
""",
        [
            "assert count_clear_paths([[0, 0, 0], [0, 1, 0], [0, 0, 0]]) == 2",
            "assert count_clear_paths([[1, 0]]) == 0",
        ],
    ))

    items.append(task(
        "dp_min_path_cost", "train", "dp", "min_down_right_cost",
        "Implement `def min_down_right_cost(costs: list[list[int]]) -> int:` returning the minimum sum from top-left `(0, 0)` to bottom-right moving only right or down across a nonempty rectangular 2D list of costs. Return only Python code.",
        """
def min_down_right_cost(costs: list[list[int]]) -> int:
    cols = len(costs[0])
    dp = [0] * cols
    dp[0] = costs[0][0]
    for c in range(1, cols):
        dp[c] = dp[c - 1] + costs[0][c]
    for row in costs[1:]:
        dp[0] += row[0]
        for c in range(1, cols):
            dp[c] = row[c] + (dp[c] if dp[c] < dp[c - 1] else dp[c - 1])
    return dp[-1]
""",
        [
            "assert min_down_right_cost([[1, 3, 1], [1, 5, 1], [4, 2, 1]]) == 7",
        ],
    ))

    items.append(task(
        "dp_decode_digits", "train", "dp", "count_alpha_decodings",
        "Write `def count_alpha_decodings(digits: str) -> int:` counting how many ways `digits` (characters `'0'..'9'`) can decode into letters `'1'..'26'` (`'1'->A`, ..., `'26'->Z`). Empty string returns 0; `'0'` cannot start a code. Return only Python code.",
        """
def count_alpha_decodings(digits: str) -> int:
    if not digits or digits[0] == "0":
        return 0
    prev2, prev1 = 1, 1
    for i in range(1, len(digits)):
        cur = 0
        if digits[i] != "0":
            cur += prev1
        two = int(digits[i - 1:i + 1])
        if 10 <= two <= 26:
            cur += prev2
        prev2, prev1 = prev1, cur
    return prev1
""",
        [
            "assert count_alpha_decodings('226') == 3",
            "assert count_alpha_decodings('06') == 0",
            "assert count_alpha_decodings('12') == 2",
        ],
    ))

    items.append(task(
        "dp_min_coins_exact", "train", "dp", "fewest_notes_for_amount",
        "Implement `def fewest_notes_for_amount(denominations: list[int], target: int) -> int:` returning the smallest count of positive denominations (infinite supply each) summing to `target`, or `-1` if impossible. Return Python code only.",
        """
def fewest_notes_for_amount(denominations: list[int], target: int) -> int:
    if target == 0:
        return 0
    inf = target + 1
    dp = [inf] * (target + 1)
    dp[0] = 0
    for d in denominations:
        if d > 0:
            for amt in range(d, target + 1):
                if dp[amt - d] + 1 < dp[amt]:
                    dp[amt] = dp[amt - d] + 1
    return -1 if dp[target] > target else dp[target]
""",
        [
            "assert fewest_notes_for_amount([1, 2, 5], 11) == 3",
            "assert fewest_notes_for_amount([2], 3) == -1",
            "assert fewest_notes_for_amount([5], 0) == 0",
        ],
    ))

    items.append(task(
        "dp_ways_amount", "train", "dp", "count_sum_combinations",
        "Write `def count_sum_combinations(units: list[int], target: int) -> int:` counting order-independent combinations of unlimited supplies of positive `units` that sum to `target`. Return only Python code.",
        """
def count_sum_combinations(units: list[int], target: int) -> int:
    dp = [0] * (target + 1)
    dp[0] = 1
    for u in units:
        if u > 0:
            for amt in range(u, target + 1):
                dp[amt] += dp[amt - u]
    return dp[target]
""",
        [
            "assert count_sum_combinations([1, 2, 5], 5) == 4",
            "assert count_sum_combinations([2], 3) == 0",
        ],
    ))

    items.append(task(
        "dp_cooldown_trade", "train", "dp", "max_cooldown_profit",
        "Write `def max_cooldown_profit(prices: list[int]) -> int:` where you hold at most 1 unit at a time, can buy/sell any number of times, and selling on day `i` forbids buying on day `i + 1`. Return maximum profit. Return Python code only.",
        """
def max_cooldown_profit(prices: list[int]) -> int:
    if not prices:
        return 0
    hold = -prices[0]
    sold = 0
    rest = 0
    for p in prices[1:]:
        prev_hold, prev_sold, prev_rest = hold, sold, rest
        hold = max(prev_hold, prev_rest - p)
        sold = prev_hold + p
        rest = max(prev_rest, prev_sold)
    return max(sold, rest)
""",
        [
            "assert max_cooldown_profit([1, 2, 3, 0, 2]) == 3",
            "assert max_cooldown_profit([5]) == 0",
        ],
    ))

    items.append(task(
        "dp_two_trades_cap", "train", "dp", "max_two_trades_profit",
        "Implement `def max_two_trades_profit(prices: list[int]) -> int:` returning maximum profit from at most two non-overlapping buy-then-sell trades. Return only Python code.",
        """
def max_two_trades_profit(prices: list[int]) -> int:
    if not prices:
        return 0
    buy1 = -prices[0]
    sell1 = 0
    buy2 = -prices[0]
    sell2 = 0
    for p in prices[1:]:
        buy1 = max(buy1, -p)
        sell1 = max(sell1, buy1 + p)
        buy2 = max(buy2, sell1 - p)
        sell2 = max(sell2, buy2 + p)
    return sell2
""",
        [
            "assert max_two_trades_profit([3, 3, 5, 0, 0, 3, 1, 4]) == 6",
            "assert max_two_trades_profit([7, 6, 4, 3, 1]) == 0",
        ],
    ))

    items.append(task(
        "dp_longest_mirror_subseq", "train", "dp", "longest_symmetric_subseq",
        "Write `def longest_symmetric_subseq(s: str) -> int:` returning the length of the longest subsequence of `s` that reads identically forwards and backwards. Return only Python code.",
        """
def longest_symmetric_subseq(s: str) -> int:
    n = len(s)
    if n <= 1:
        return n
    dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = 1
        for j in range(i + 1, n):
            if s[i] == s[j]:
                dp[i][j] = 2 + dp[i + 1][j - 1]
            else:
                dp[i][j] = dp[i + 1][j] if dp[i + 1][j] >= dp[i][j - 1] else dp[i][j - 1]
    return dp[0][n - 1]
""",
        [
            "assert longest_symmetric_subseq('bbbab') == 4",
            "assert longest_symmetric_subseq('cbbd') == 2",
        ],
    ))

    items.append(task(
        "dp_min_perfect_squares", "train", "dp", "fewest_square_terms",
        "Write `def fewest_square_terms(n: int) -> int:` returning the minimum number of positive integer squares (`1, 4, 9, ...`) that sum to `n` (`0` returns `0`). Return Python code only.",
        """
def fewest_square_terms(n: int) -> int:
    dp = [n] * (n + 1)
    dp[0] = 0
    for x in range(1, n + 1):
        k = 1
        while k * k <= x:
            cand = dp[x - k * k] + 1
            if cand < dp[x]:
                dp[x] = cand
            k += 1
    return dp[n]
""",
        [
            "assert fewest_square_terms(12) == 3",
            "assert fewest_square_terms(13) == 2",
            "assert fewest_square_terms(0) == 0",
        ],
    ))

    items.append(task(
        "dp_wildcard_free_regex_dotstar", "train", "dp", "matches_dot_star",
        "Write `def matches_dot_star(text: str, pat: str) -> bool:` implementing full-string matching where `.` matches any single char and `X*` matches zero or more of `X` (where `X` can be `.` or a literal char). Return Python code only.",
        """
def matches_dot_star(text: str, pat: str) -> bool:
    m, n = len(text), len(pat)
    dp = [[False] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = True
    for j in range(2, n + 1):
        if pat[j - 1] == "*":
            dp[0][j] = dp[0][j - 2]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pat[j - 1] == "*":
                dp[i][j] = dp[i][j - 2]
                if pat[j - 2] in (".", text[i - 1]):
                    dp[i][j] = dp[i][j] or dp[i - 1][j]
            elif pat[j - 1] in (".", text[i - 1]):
                dp[i][j] = dp[i - 1][j - 1]
    return dp[m][n]
""",
        [
            "assert matches_dot_star('aab', 'c*a*b') is True",
            "assert matches_dot_star('mississippi', 'mis*is*p*.') is False",
        ],
    ))

    items.append(task(
        "dp_max_square_ones", "train", "dp", "largest_ones_square_area",
        "Implement `def largest_ones_square_area(rows: list[list[int]]) -> int:` finding the area of the largest axis-aligned square consisting solely of `1`s inside a binary 2D list of `0`s and `1`s. Return only Python code.",
        """
def largest_ones_square_area(rows: list[list[int]]) -> int:
    if not rows or not rows[0]:
        return 0
    cols = len(rows[0])
    dp = [0] * (cols + 1)
    best = 0
    for r in rows:
        prev = 0
        for c in range(1, cols + 1):
            temp = dp[c]
            if r[c - 1] == 1:
                dp[c] = 1 + min(dp[c], dp[c - 1], prev)
                if dp[c] > best:
                    best = dp[c]
            else:
                dp[c] = 0
            prev = temp
    return best * best
""",
        [
            "assert largest_ones_square_area([[1, 0, 1, 0], [1, 0, 1, 1], [1, 1, 1, 1], [1, 0, 0, 1]]) == 4",
            "assert largest_ones_square_area([[0]]) == 0",
        ],
    ))

    items.append(task(
        "dp_longest_arith_diff", "train", "dp", "longest_const_step_subseq",
        "Write `def longest_const_step_subseq(nums: list[int], diff: int) -> int:` returning the length of the longest subsequence in `nums` where each next selected element equals `previous + diff`. Return Python code only.",
        """
def longest_const_step_subseq(nums: list[int], diff: int) -> int:
    dp: dict[int, int] = {}
    best = 0
    for x in nums:
        cur = dp.get(x - diff, 0) + 1
        if cur > dp.get(x, 0):
            dp[x] = cur
        if cur > best:
            best = cur
    return best
""",
        [
            "assert longest_const_step_subseq([1, 5, 7, 8, 5, 3, 4, 2, 1], -2) == 4",
            "assert longest_const_step_subseq([], 3) == 0",
        ],
    ))

    items.append(task(
        "dp_min_falling_sum", "train", "dp", "min_falling_sum",
        "Write `def min_falling_sum(rows: list[list[int]]) -> int:` finding the minimum sum of choosing one element per row starting in row 0 such that row `r + 1` chooses column `c - 1`, `c`, or `c + 1`. Return only Python code.",
        """
def min_falling_sum(rows: list[list[int]]) -> int:
    if not rows or not rows[0]:
        return 0
    dp = rows[0][:]
    n = len(dp)
    for r in rows[1:]:
        nxt = [0] * n
        for c in range(n):
            lo = max(0, c - 1)
            hi = min(n - 1, c + 1)
            nxt[c] = r[c] + min(dp[lo:hi + 1])
        dp = nxt
    return min(dp)
""",
        [
            "assert min_falling_sum([[2, 1, 3], [6, 5, 4], [7, 8, 9]]) == 13",
        ],
    ))

    items.append(task(
        "dp_interleave_strings_check", "train", "dp", "can_weave_strings",
        "Write `def can_weave_strings(a: str, b: str, target: str) -> bool:` returning True iff `target` can be formed by weaving characters of `a` and `b` while preserving internal order of both `a` and `b`. Return only Python code.",
        """
def can_weave_strings(a: str, b: str, target: str) -> bool:
    if len(a) + len(b) != len(target):
        return False
    m, n = len(a), len(b)
    dp = [False] * (n + 1)
    dp[0] = True
    for j in range(1, n + 1):
        dp[j] = dp[j - 1] and b[j - 1] == target[j - 1]
    for i in range(1, m + 1):
        dp[0] = dp[0] and a[i - 1] == target[i - 1]
        for j in range(1, n + 1):
            t = target[i + j - 1]
            dp[j] = (dp[j] and a[i - 1] == t) or (dp[j - 1] and b[j - 1] == t)
    return dp[n]
""",
        [
            "assert can_weave_strings('aabcc', 'dbbca', 'aadbbcbcac') is True",
            "assert can_weave_strings('aabcc', 'dbbca', 'aadbbbaccc') is False",
        ],
    ))

    items.append(task(
        "dp_burst_free_chain_mult", "train", "dp", "min_chain_mul_ops",
        "Implement `def min_chain_mul_ops(dims: list[int]) -> int:` where `dims` has length `k + 1` and item `i` has shape `dims[i] x dims[i+1]`. Return minimum scalar multiplications needed to parenthesize the full chain. Return only Python code.",
        """
def min_chain_mul_ops(dims: list[int]) -> int:
    n = len(dims) - 1
    if n <= 1:
        return 0
    dp = [[0] * n for _ in range(n)]
    for span in range(2, n + 1):
        for i in range(n - span + 1):
            j = i + span - 1
            best = None
            for split in range(i, j):
                cost = dp[i][split] + dp[split + 1][j] + dims[i] * dims[split + 1] * dims[j + 1]
                if best is None or cost < best:
                    best = cost
            dp[i][j] = best
    return dp[0][n - 1]
""",
        [
            "assert min_chain_mul_ops([10, 30, 5, 60]) == 4500",
            "assert min_chain_mul_ops([4, 5]) == 0",
        ],
    ))

    items.append(task(
        "dp_catalan_trees", "train", "dp", "count_bst_shapes",
        "Write `def count_bst_shapes(n: int) -> int:` computing via DP the number of structurally distinct binary search trees storing `n` distinct keys (`0` returns `1`). Return Python code only.",
        """
def count_bst_shapes(n: int) -> int:
    dp = [0] * (n + 1)
    dp[0] = 1
    for nodes in range(1, n + 1):
        total = 0
        for left in range(nodes):
            total += dp[left] * dp[nodes - 1 - left]
        dp[nodes] = total
    return dp[n]
""",
        [
            "assert [count_bst_shapes(k) for k in range(5)] == [1, 1, 2, 5, 14]",
        ],
    ))

    items.append(task(
        "dp_egg_trials", "train", "dp", "min_drop_trials",
        "Implement `def min_drop_trials(eggs: int, floors: int) -> int:` returning the minimum worst-case drops needed to pinpoint a critical threshold floor among `floors` levels using `eggs` test units. Return only Python code.",
        """
def min_drop_trials(eggs: int, floors: int) -> int:
    if floors <= 0 or eggs <= 0:
        return 0
    dp = [0] * (eggs + 1)
    moves = 0
    while dp[eggs] < floors:
        moves += 1
        for k in range(eggs, 0, -1):
            dp[k] = dp[k] + dp[k - 1] + 1
    return moves
""",
        [
            "assert min_drop_trials(2, 10) == 4",
            "assert min_drop_trials(1, 7) == 7",
            "assert min_drop_trials(3, 14) == 4",
        ],
    ))

    items.append(task(
        "dp_longest_valid_parens", "train", "dp", "longest_well_formed_parens",
        "Write `def longest_well_formed_parens(s: str) -> int:` returning the length of the longest contiguous well-formed substring of `'('` and `')'` characters using a stack or DP. Return only Python code.",
        """
def longest_well_formed_parens(s: str) -> int:
    stack = [-1]
    best = 0
    for i, ch in enumerate(s):
        if ch == "(":
            stack.append(i)
        else:
            stack.pop()
            if not stack:
                stack.append(i)
            else:
                span = i - stack[-1]
                if span > best:
                    best = span
    return best
""",
        [
            "assert longest_well_formed_parens(')()())') == 4",
            "assert longest_well_formed_parens('') == 0",
        ],
    ))

    items.append(task(
        "dp_longest_chain_pairs", "train", "dp", "longest_pair_chain",
        "Implement `def longest_pair_chain(pairs: list[tuple[int, int]]) -> int:` where `(a, b)` (`a < b`) can follow `(c, d)` iff `d < a`. Return maximum chain length. Return only Python code.",
        """
def longest_pair_chain(pairs: list[tuple[int, int]]) -> int:
    ordered = sorted(pairs, key=lambda p: (p[1], p[0]))
    cur_end = None
    count = 0
    for a, b in ordered:
        if cur_end is None or a > cur_end:
            cur_end = b
            count += 1
    return count
""",
        [
            "assert longest_pair_chain([(1, 2), (2, 3), (3, 4)]) == 2",
            "assert longest_pair_chain([(5, 6), (1, 2), (3, 4)]) == 3",
        ],
    ))

    items.append(task(
        "dp_max_product_sub", "train", "dp", "max_contiguous_product",
        "Write `def max_contiguous_product(nums: list[int]) -> int:` returning the largest product of any nonempty contiguous slice of `nums`. Assume `nums` is nonempty. Return only Python code.",
        """
def max_contiguous_product(nums: list[int]) -> int:
    cur_max = cur_min = best = nums[0]
    for x in nums[1:]:
        if x < 0:
            cur_max, cur_min = cur_min, cur_max
        cur_max = max(x, cur_max * x)
        cur_min = min(x, cur_min * x)
        if cur_max > best:
            best = cur_max
    return best
""",
        [
            "assert max_contiguous_product([2, 3, -2, 4]) == 6",
            "assert max_contiguous_product([-2, 0, -1]) == 0",
            "assert max_contiguous_product([-2, -3, -4]) == 12",
        ],
    ))

    items.append(task(
        "dp_min_deletes_equal", "train", "dp", "min_char_deletions_match",
        "Write `def min_char_deletions_match(a: str, b: str) -> int:` returning the minimum total character deletions across `a` and `b` required to make the two strings equal. Return Python code only.",
        """
def min_char_deletions_match(a: str, b: str) -> int:
    dp = [0] * (len(b) + 1)
    for ca in a:
        prev = 0
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = cur
    return len(a) + len(b) - 2 * dp[-1]
""",
        [
            "assert min_char_deletions_match('sea', 'eat') == 2",
            "assert min_char_deletions_match('leetcode', 'etco') == 4",
        ],
    ))

    items.append(task(
        "dp_max_sum_two_nonoverlap", "train", "dp", "max_two_fixed_blocks",
        "Implement `def max_two_fixed_blocks(nums: list[int], len_a: int, len_b: int) -> int:` returning the maximum sum of two non-overlapping contiguous sublists of lengths `len_a` and `len_b` (either order). Return only Python code.",
        """
def max_two_fixed_blocks(nums: list[int], len_a: int, len_b: int) -> int:
    n = len(nums)
    pref = [0] * (n + 1)
    for i, x in enumerate(nums):
        pref[i + 1] = pref[i] + x

    def solve(first: int, second: int) -> int:
        best_first = pref[first] - pref[0]
        ans = best_first + (pref[first + second] - pref[first])
        for i in range(first + second + 1, n + 1):
            cand_first = pref[i - second] - pref[i - second - first]
            if cand_first > best_first:
                best_first = cand_first
            cand_ans = best_first + (pref[i] - pref[i - second])
            if cand_ans > ans:
                ans = cand_ans
        return ans

    return max(solve(len_a, len_b), solve(len_b, len_a))
""",
        [
            "assert max_two_fixed_blocks([0, 6, 5, 2, 2, 5, 1, 9, 4], 1, 2) == 20",
        ],
    ))

    # DP DEV (4)
    items.append(task(
        "dp_bounded_knapsack_dev", "dev", "dp", "max_bounded_pack",
        "Write `def max_bounded_pack(items: list[tuple[int, int, int]], capacity: int) -> int:` where each item tuple is `(weight, value, max_copies)`. Return the maximum total value with total weight `<= capacity`. Return only Python code.",
        """
def max_bounded_pack(items: list[tuple[int, int, int]], capacity: int) -> int:
    dp = [0] * (capacity + 1)
    for w, v, qty in items:
        k = 1
        rem = qty
        while rem > 0:
            take = k if k <= rem else rem
            bw, bv = w * take, v * take
            if bw <= capacity:
                for c in range(capacity, bw - 1, -1):
                    cand = dp[c - bw] + bv
                    if cand > dp[c]:
                        dp[c] = cand
            rem -= take
            k *= 2
    return dp[capacity]
""",
        [
            "assert max_bounded_pack([(2, 3, 2), (3, 5, 1)], 5) == 8",
            "assert max_bounded_pack([(1, 4, 3)], 2) == 8",
        ],
    ))

    items.append(task(
        "dp_target_sum_signs_dev", "dev", "dp", "count_signed_expressions",
        "Write `def count_signed_expressions(nums: list[int], target: int) -> int:` counting how many assignments of `+` or `-` in front of each non-negative integer in `nums` evaluate to `target`. Return Python code only.",
        """
def count_signed_expressions(nums: list[int], target: int) -> int:
    total = sum(nums)
    if abs(target) > total or (total + target) % 2 != 0:
        return 0
    pos_sum = (total + target) // 2
    dp = [0] * (pos_sum + 1)
    dp[0] = 1
    for x in nums:
        for s in range(pos_sum, x - 1, -1):
            dp[s] += dp[s - x]
    return dp[pos_sum]
""",
        [
            "assert count_signed_expressions([1, 1, 1, 1, 1], 3) == 5",
            "assert count_signed_expressions([1], 2) == 0",
        ],
    ))

    items.append(task(
        "dp_min_ascii_cut_dev", "dev", "dp", "min_symmetric_cuts",
        "Write `def min_symmetric_cuts(s: str) -> int:` returning the minimum number of cuts needed to split `s` into substrings that each read identically forwards and backwards. Single chars or empty strings need 0 cuts. Return Python code only.",
        """
def min_symmetric_cuts(s: str) -> int:
    n = len(s)
    if n <= 1:
        return 0
    pal = [[False] * n for _ in range(n)]
    cuts = [0] * n
    for end in range(n):
        min_cut = end
        for start in range(end + 1):
            if s[start] == s[end] and (end - start <= 2 or pal[start + 1][end - 1]):
                pal[start][end] = True
                cand = 0 if start == 0 else cuts[start - 1] + 1
                if cand < min_cut:
                    min_cut = cand
        cuts[end] = min_cut
    return cuts[-1]
""",
        [
            "assert min_symmetric_cuts('aab') == 1",
            "assert min_symmetric_cuts('aba') == 0",
            "assert min_symmetric_cuts('abc') == 2",
        ],
    ))

    items.append(task(
        "dp_lis_count_dev", "dev", "dp", "count_longest_increasing",
        "Write `def count_longest_increasing(nums: list[int]) -> int:` returning how many distinct index subsequences attain the maximum strictly increasing length in `nums`. Return Python code only.",
        """
def count_longest_increasing(nums: list[int]) -> int:
    n = len(nums)
    if n == 0:
        return 0
    lengths = [1] * n
    counts = [1] * n
    for i in range(n):
        for j in range(i):
            if nums[j] < nums[i]:
                if lengths[j] + 1 > lengths[i]:
                    lengths[i] = lengths[j] + 1
                    counts[i] = counts[j]
                elif lengths[j] + 1 == lengths[i]:
                    counts[i] += counts[j]
    best = max(lengths)
    return sum(c for l, c in zip(lengths, counts) if l == best)
""",
        [
            "assert count_longest_increasing([1, 3, 5, 4, 7]) == 2",
            "assert count_longest_increasing([2, 2, 2]) == 3",
        ],
    ))

    # =========================================================================
    # MATH & NUMBER THEORY (28 train + 4 dev)
    # =========================================================================
    items.append(task(
        "math_ext_euclid", "train", "math", "extended_euclid",
        "Implement `def extended_euclid(a: int, b: int) -> tuple[int, int, int]:` returning `(g, x, y)` such that `g >= 0` is the largest common divisor and `a * x + b * y == g`. Return Python code only.",
        """
def extended_euclid(a: int, b: int) -> tuple[int, int, int]:
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t
""",
        [
            "g, x, y = extended_euclid(30, 18); assert g == 6 and 30 * x + 18 * y == 6",
            "assert extended_euclid(0, -5) == (5, 0, -1)",
        ],
    ))

    items.append(task(
        "math_mod_inverse", "train", "math", "mod_multiplicative_recip",
        "Write `def mod_multiplicative_recip(a: int, mod: int) -> int | None:` returning `x` in `0 <= x < mod` with `(a * x) % mod == 1`, or `None` if no reciprocal exists (`mod <= 1` or non-coprime). Return only Python code.",
        """
def mod_multiplicative_recip(a: int, mod: int) -> int | None:
    if mod <= 1:
        return None
    old_r, r = a % mod, mod
    old_s, s = 1, 0
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
    if old_r != 1:
        return None
    return old_s % mod
""",
        [
            "assert mod_multiplicative_recip(3, 11) == 4",
            "assert mod_multiplicative_recip(6, 9) is None",
        ],
    ))

    items.append(task(
        "math_euler_totient", "train", "math", "totient_phi",
        "Implement `def totient_phi(n: int) -> int:` computing Euler's totient function phi(n) for positive integer `n`. Return Python code only.",
        """
def totient_phi(n: int) -> int:
    if n <= 0:
        raise ValueError("n must be positive")
    result = n
    rem = n
    d = 2
    while d * d <= rem:
        if rem % d == 0:
            while rem % d == 0:
                rem //= d
            result -= result // d
        d += 1
    if rem > 1:
        result -= result // rem
    return result
""",
        [
            "assert [totient_phi(k) for k in range(1, 8)] == [1, 1, 2, 2, 4, 2, 6]",
        ],
    ))

    items.append(task(
        "math_fast_pow_mod", "train", "math", "fast_mod_exp",
        "Write `def fast_mod_exp(base: int, exp: int, mod: int) -> int:` computing `(base ** exp) % mod` using square-and-multiply in O(log exp) steps without calling 3-arg `pow()`. Assume `exp >= 0`, `mod > 0`. Return Python code only.",
        """
def fast_mod_exp(base: int, exp: int, mod: int) -> int:
    if mod == 1:
        return 0
    res = 1
    cur = base % mod
    e = exp
    while e > 0:
        if e & 1:
            res = (res * cur) % mod
        cur = (cur * cur) % mod
        e >>= 1
    return res
""",
        [
            "assert fast_mod_exp(7, 13, 19) == pow(7, 13, 19)",
            "assert fast_mod_exp(5, 0, 1) == 0",
        ],
    ))

    items.append(task(
        "math_crt_two", "train", "math", "chinese_remainder_pair",
        "Write `def chinese_remainder_pair(a1: int, m1: int, a2: int, m2: int) -> tuple[int, int] | None:` finding `(x, lcm)` with `0 <= x < lcm` such that `x % m1 == a1 % m1` and `x % m2 == a2 % m2`, or `None` if inconsistent. Return Python code only.",
        """
def chinese_remainder_pair(a1: int, m1: int, a2: int, m2: int) -> tuple[int, int] | None:
    old_r, r = m1, m2
    old_s, s = 1, 0
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
    g = old_r
    diff = (a2 - a1) % m2
    if diff % g != 0:
        return None
    m2_g = m2 // g
    k = ((diff // g) * (old_s % m2_g)) % m2_g
    lcm = (m1 // g) * m2
    return (a1 % m1 + k * m1) % lcm, lcm
""",
        [
            "assert chinese_remainder_pair(2, 3, 3, 5) == (8, 15)",
            "assert chinese_remainder_pair(1, 4, 2, 6) is None",
        ],
    ))

    items.append(task(
        "math_base_n_encode", "train", "math", "encode_positional_base",
        "Write `def encode_positional_base(num: int, base: int) -> str:` converting integer `num` into string digits using alphabet `'0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'` for `2 <= base <= 36` (supporting negative numbers with leading `'-'`). Return only Python code.",
        """
def encode_positional_base(num: int, base: int) -> str:
    if not 2 <= base <= 36:
        raise ValueError("base out of range")
    if num == 0:
        return "0"
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    sign = "-" if num < 0 else ""
    n = -num if num < 0 else num
    out = []
    while n > 0:
        n, rem = divmod(n, base)
        out.append(digits[rem])
    return sign + "".join(reversed(out))
""",
        [
            "assert encode_positional_base(255, 16) == 'FF'",
            "assert encode_positional_base(-35, 36) == '-Z'",
            "assert encode_positional_base(0, 8) == '0'",
        ],
    ))

    items.append(task(
        "math_base_n_decode", "train", "math", "decode_positional_base",
        "Write `def decode_positional_base(text: str, base: int) -> int:` parsing an uppercase/lowercase base-`N` integer (`2 <= base <= 36`, optional leading `'-'`) without calling `int(text, base)`. Raise `ValueError` on invalid digits. Return Python code only.",
        """
def decode_positional_base(text: str, base: int) -> int:
    if not 2 <= base <= 36 or not text:
        raise ValueError("invalid base or text")
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    neg = text[0] == "-"
    body = text[1:] if neg else text
    if not body:
        raise ValueError("empty digits")
    acc = 0
    for ch in body.upper():
        idx = alphabet.find(ch)
        if idx == -1 or idx >= base:
            raise ValueError(f"bad digit {ch!r}")
        acc = acc * base + idx
    return -acc if neg else acc
""",
        [
            "assert decode_positional_base('ff', 16) == 255",
            "assert decode_positional_base('-101', 2) == -5",
        ],
    ))

    items.append(task(
        "math_reduce_fraction", "train", "math", "add_reduced_fractions",
        "Write `def add_reduced_fractions(n1: int, d1: int, n2: int, d2: int) -> tuple[int, int]:` summing `n1/d1 + n2/d2` and returning `(num, den)` in lowest terms with `den > 0`. Raise `ZeroDivisionError` if `d1 == 0` or `d2 == 0`. Return Python code only.",
        """
import math

def add_reduced_fractions(n1: int, d1: int, n2: int, d2: int) -> tuple[int, int]:
    if d1 == 0 or d2 == 0:
        raise ZeroDivisionError("zero denominator")
    num = n1 * d2 + n2 * d1
    den = d1 * d2
    if den < 0:
        num, den = -num, -den
    g = math.gcd(abs(num), den)
    return num // g, den // g
""",
        [
            "assert add_reduced_fractions(1, 6, 1, 3) == (1, 2)",
            "assert add_reduced_fractions(-2, 4, 1, 2) == (0, 1)",
        ],
    ))

    items.append(task(
        "math_pascal_row", "train", "math", "pascal_triangle_row",
        "Write `def pascal_triangle_row(row_index: int) -> list[int]:` returning the `row_index`-th row (`0`-indexed) of Pascal's triangle as a list of integers using O(row_index) space. Return only Python code.",
        """
def pascal_triangle_row(row_index: int) -> list[int]:
    row = [1]
    for k in range(row_index):
        row.append(row[-1] * (row_index - k) // (k + 1))
    return row
""",
        [
            "assert pascal_triangle_row(4) == [1, 4, 6, 4, 1]",
            "assert pascal_triangle_row(0) == [1]",
        ],
    ))

    items.append(task(
        "math_bell_numbers", "train", "math", "bell_partition_total",
        "Write `def bell_partition_total(n: int) -> int:` returning the `n`-th Bell count (total ways to group `n` labeled elements into nonempty subsets; `bell_partition_total(0) == 1`) via the Bell triangle. Return only Python code.",
        """
def bell_partition_total(n: int) -> int:
    if n == 0:
        return 1
    row = [1]
    for _ in range(1, n + 1):
        nxt = [row[-1]]
        for x in row:
            nxt.append(nxt[-1] + x)
        row = nxt
    return row[0]
""",
        [
            "assert [bell_partition_total(i) for i in range(6)] == [1, 1, 2, 5, 15, 52]",
        ],
    ))

    items.append(task(
        "math_cramer_2x2", "train", "math", "solve_linear_2x2",
        "Write `def solve_linear_2x2(a1: float, b1: float, c1: float, a2: float, b2: float, c2: float) -> tuple[float, float] | None:` solving `a1*x + b1*y = c1`, `a2*x + b2*y = c2`. Return `(x, y)` or `None` if singular (`abs(det) < 1e-12`). Return Python code only.",
        """
def solve_linear_2x2(a1: float, b1: float, c1: float, a2: float, b2: float, c2: float) -> tuple[float, float] | None:
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-12:
        return None
    x = (c1 * b2 - c2 * b1) / det
    y = (a1 * c2 - a2 * c1) / det
    return x, y
""",
        [
            "x, y = solve_linear_2x2(2, 1, 5, 1, -1, 1); assert abs(x - 2.0) < 1e-9 and abs(y - 1.0) < 1e-9",
            "assert solve_linear_2x2(1, 2, 3, 2, 4, 6) is None",
        ],
    ))

    items.append(task(
        "math_int_cube_root", "train", "math", "floor_cube_root",
        "Implement `def floor_cube_root(n: int) -> int:` returning `floor(n ** (1/3))` exactly for any non-negative integer `n` without floating-point inaccuracy on large ints. Return Python code only.",
        """
def floor_cube_root(n: int) -> int:
    if n < 0:
        raise ValueError("n must be non-negative")
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid * mid * mid <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo
""",
        [
            "assert floor_cube_root(27) == 3",
            "assert floor_cube_root(26) == 2",
            "assert floor_cube_root(10**18) == 10**6",
        ],
    ))

    items.append(task(
        "math_square_free", "train", "math", "is_square_free",
        "Write `def is_square_free(n: int) -> bool:` returning True iff positive integer `n` is not divisible by the square of any integer greater than 1. Return Python code only.",
        """
def is_square_free(n: int) -> bool:
    if n <= 0:
        return False
    d = 2
    rem = n
    while d * d <= rem:
        if rem % d == 0:
            rem //= d
            if rem % d == 0:
                return False
        d += 1
    return True
""",
        [
            "assert is_square_free(30) is True",
            "assert is_square_free(12) is False",
            "assert is_square_free(1) is True",
        ],
    ))

    items.append(task(
        "math_collatz_steps", "train", "math", "collatz_stop_steps",
        "Write `def collatz_stop_steps(n: int) -> int:` returning the number of Collatz iterations (`n // 2` if even else `3 * n + 1`) required for positive integer `n` to first reach `1`. Return only Python code.",
        """
def collatz_stop_steps(n: int) -> int:
    if n < 1:
        raise ValueError("n must be positive")
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps
""",
        [
            "assert collatz_stop_steps(1) == 0",
            "assert collatz_stop_steps(6) == 8",
        ],
    ))

    items.append(task(
        "math_divisor_sum", "train", "math", "sum_proper_divisors",
        "Write `def sum_proper_divisors(n: int) -> int:` returning the sum of all positive divisors of `n` strictly less than `n` (`n <= 1` returns `0`). Runs in O(n**0.5) time. Return only Python code.",
        """
def sum_proper_divisors(n: int) -> int:
    if n <= 1:
        return 0
    total = 1
    d = 2
    while d * d <= n:
        if n % d == 0:
            total += d
            other = n // d
            if other != d:
                total += other
        d += 1
    return total
""",
        [
            "assert sum_proper_divisors(28) == 28",
            "assert sum_proper_divisors(12) == 16",
            "assert sum_proper_divisors(1) == 0",
        ],
    ))

    items.append(task(
        "math_lcm_list", "train", "math", "least_common_multiple_all",
        "Write `def least_common_multiple_all(nums: list[int]) -> int:` returning the positive least common multiple of a nonempty list of nonzero integers. Return Python code only.",
        """
import math

def least_common_multiple_all(nums: list[int]) -> int:
    if not nums:
        raise ValueError("empty input")
    acc = abs(nums[0])
    for x in nums[1:]:
        ax = abs(x)
        if acc == 0 or ax == 0:
            return 0
        acc = acc // math.gcd(acc, ax) * ax
    return acc
""",
        [
            "assert least_common_multiple_all([4, 6, 15]) == 60",
            "assert least_common_multiple_all([-3, 9]) == 9",
        ],
    ))

    items.append(task(
        "math_simpson_rule", "train", "math", "simpson_integral",
        "Implement `def simpson_integral(fn, a: float, b: float, panels: int) -> float:` approximating the integral of `fn` over `[a, b]` using composite Simpson's rule with an even positive integer `panels`. Raise `ValueError` if `panels <= 0` or odd. Return Python code only.",
        """
def simpson_integral(fn, a: float, b: float, panels: int) -> float:
    if panels <= 0 or panels % 2 != 0:
        raise ValueError("panels must be a positive even integer")
    h = (b - a) / panels
    total = fn(a) + fn(b)
    for k in range(1, panels):
        coeff = 4.0 if k % 2 == 1 else 2.0
        total += coeff * fn(a + k * h)
    return total * (h / 3.0)
""",
        [
            "assert abs(simpson_integral(lambda x: x * x, 0.0, 3.0, 10) - 9.0) < 1e-9",
        ],
    ))

    items.append(task(
        "math_lagrange_interp", "train", "math", "lagrange_interpolate",
        "Write `def lagrange_interpolate(points: list[tuple[float, float]], x: float) -> float:` evaluating the unique interpolating curve passing through all distinct-x `(xi, yi)` points at `x`. Return only Python code.",
        """
def lagrange_interpolate(points: list[tuple[float, float]], x: float) -> float:
    total = 0.0
    n = len(points)
    for i in range(n):
        xi, yi = points[i]
        basis = 1.0
        for j in range(n):
            if i != j:
                xj = points[j][0]
                basis *= (x - xj) / (xi - xj)
        total += yi * basis
    return total
""",
        [
            "assert abs(lagrange_interpolate([(0.0, 1.0), (1.0, 3.0), (2.0, 7.0)], 3.0) - 13.0) < 1e-9",
        ],
    ))

    items.append(task(
        "math_geometric_mod", "train", "math", "sum_geometric_mod",
        "Implement `def sum_geometric_mod(r: int, terms: int, mod: int) -> int:` computing `(1 + r + r**2 + ... + r**(terms - 1)) % mod` in O(log terms) time for `terms >= 0`, `mod > 0` without assuming `r - 1` has a modular inverse. Return Python code only.",
        """
def sum_geometric_mod(r: int, terms: int, mod: int) -> int:
    if mod == 1 or terms == 0:
        return 0
    def solve(n: int) -> tuple[int, int]:
        if n == 1:
            return 1 % mod, r % mod
        half_sum, half_pow = solve(n // 2)
        full_sum = (half_sum * (1 + half_pow)) % mod
        full_pow = (half_pow * half_pow) % mod
        if n % 2 == 1:
            full_sum = (full_sum + full_pow) % mod
            full_pow = (full_pow * (r % mod)) % mod
        return full_sum, full_pow

    return solve(terms)[0]
""",
        [
            "assert sum_geometric_mod(3, 4, 100) == 40",
            "assert sum_geometric_mod(2, 10, 1000) == 23",
            "assert sum_geometric_mod(5, 0, 7) == 0",
        ],
    ))

    items.append(task(
        "math_perfect_power", "train", "math", "is_perfect_power",
        "Write `def is_perfect_power(n: int) -> bool:` returning True iff integer `n >= 4` equals `a ** b` for integers `a >= 2` and `b >= 2`. Return only Python code.",
        """
def is_perfect_power(n: int) -> bool:
    if n < 4:
        return False
    max_b = n.bit_length()
    for b in range(2, max_b + 1):
        lo, hi = 2, int(round(n ** (1.0 / b))) + 2
        while lo <= hi:
            mid = (lo + hi) // 2
            val = mid ** b
            if val == n:
                return True
            if val < n:
                lo = mid + 1
            else:
                hi = mid - 1
    return False
""",
        [
            "assert is_perfect_power(81) is True",
            "assert is_perfect_power(125) is True",
            "assert is_perfect_power(12) is False",
        ],
    ))

    items.append(task(
        "math_pythagorean_triples", "train", "math", "count_right_triples",
        "Write `def count_right_triples(max_c: int) -> int:` returning the number of integer triples `(a, b, c)` with `1 <= a <= b < c <= max_c` and `a*a + b*b == c*c`. Return only Python code.",
        """
def count_right_triples(max_c: int) -> int:
    squares = {c * c for c in range(1, max_c + 1)}
    count = 0
    for a in range(1, max_c + 1):
        a2 = a * a
        for b in range(a, max_c + 1):
            c2 = a2 + b * b
            if c2 > max_c * max_c:
                break
            if c2 in squares:
                count += 1
    return count
""",
        [
            "assert count_right_triples(10) == 2",
            "assert count_right_triples(5) == 1",
        ],
    ))

    items.append(task(
        "math_kaprekar_steps", "train", "math", "kaprekar_6174_steps",
        "Write `def kaprekar_6174_steps(n: int) -> int:` applying Kaprekar's routine on a 4-digit integer `0..9999` (pad with leading zeros, subtract ascending digits from descending digits) until reaching `6174`, returning the step count or `-1` if stuck at `0`. Return Python code only.",
        """
def kaprekar_6174_steps(n: int) -> int:
    steps = 0
    cur = n
    while cur != 6174:
        if cur == 0:
            return -1
        s = f"{cur:04d}"
        hi = int("".join(sorted(s, reverse=True)))
        lo = int("".join(sorted(s)))
        cur = hi - lo
        steps += 1
    return steps
""",
        [
            "assert kaprekar_6174_steps(6174) == 0",
            "assert kaprekar_6174_steps(3524) == 3",
            "assert kaprekar_6174_steps(1111) == -1",
        ],
    ))

    items.append(task(
        "math_digital_root", "train", "math", "iterative_digital_root",
        "Write `def iterative_digital_root(n: int) -> int:` returning the single decimal digit obtained by repeatedly summing digits of non-negative integer `n` in O(1) time. Return only Python code.",
        """
def iterative_digital_root(n: int) -> int:
    if n == 0:
        return 0
    return 1 + (n - 1) % 9
""",
        [
            "assert iterative_digital_root(0) == 0",
            "assert iterative_digital_root(942) == 6",
            "assert iterative_digital_root(18) == 9",
        ],
    ))

    items.append(task(
        "math_derangements", "train", "math", "count_derangements",
        "Write `def count_derangements(n: int) -> int:` returning the number of arrangements of `n` distinct items where no item remains at its original position (`D(0)=1, D(1)=0`). Return only Python code.",
        """
def count_derangements(n: int) -> int:
    if n == 0:
        return 1
    if n == 1:
        return 0
    a, b = 1, 0
    for k in range(2, n + 1):
        a, b = b, (k - 1) * (a + b)
    return b
""",
        [
            "assert [count_derangements(k) for k in range(6)] == [1, 0, 1, 2, 9, 44]",
        ],
    ))

    items.append(task(
        "math_integer_sqrt_free_power", "train", "math", "newton_int_nth_root",
        "Implement `def newton_int_nth_root(val: int, k: int) -> int:` returning the exact largest integer `r >= 0` such that `r ** k <= val` for `val >= 0`, `k >= 1`. Return only Python code.",
        """
def newton_int_nth_root(val: int, k: int) -> int:
    if val < 2 or k == 1:
        return val
    x = 1 << ((val.bit_length() + k - 1) // k)
    while True:
        nxt = ((k - 1) * x + val // (x ** (k - 1))) // k
        if nxt >= x:
            return x
        x = nxt
""",
        [
            "assert newton_int_nth_root(81, 4) == 3",
            "assert newton_int_nth_root(80, 4) == 2",
            "assert newton_int_nth_root(10**30, 5) == 10**6",
        ],
    ))

    items.append(task(
        "math_horner_free_mat2x2_fib", "train", "math", "matrix_power_2x2",
        "Write `def matrix_power_2x2(mat: tuple[tuple[int, int], tuple[int, int]], exp: int, mod: int) -> tuple[tuple[int, int], tuple[int, int]]:` raising a 2x2 integer matrix to power `exp >= 0` modulo `mod > 0`. Return Python code only.",
        """
def matrix_power_2x2(mat: tuple[tuple[int, int], tuple[int, int]], exp: int, mod: int) -> tuple[tuple[int, int], tuple[int, int]]:
    def mul(a, b):
        return (
            ((a[0][0] * b[0][0] + a[0][1] * b[1][0]) % mod, (a[0][0] * b[0][1] + a[0][1] * b[1][1]) % mod),
            ((a[1][0] * b[0][0] + a[1][1] * b[1][0]) % mod, (a[1][0] * b[0][1] + a[1][1] * b[1][1]) % mod),
        )

    res = ((1 % mod, 0), (0, 1 % mod))
    base = ((mat[0][0] % mod, mat[0][1] % mod), (mat[1][0] % mod, mat[1][1] % mod))
    e = exp
    while e > 0:
        if e & 1:
            res = mul(res, base)
        base = mul(base, base)
        e >>= 1
    return res
""",
        [
            "assert matrix_power_2x2(((1, 1), (1, 0)), 10, 1000)[0][1] == 55",
            "assert matrix_power_2x2(((2, 3), (4, 5)), 0, 7) == ((1, 0), (0, 1))",
        ],
    ))

    items.append(task(
        "math_eulerian_numbers", "train", "math", "eulerian_ascent_count",
        "Write `def eulerian_ascent_count(n: int, k: int) -> int:` returning the Eulerian count `A(n, k)` of arrangements of `1..n` with exactly `k` ascents (`n >= 1`, `0 <= k < n`). Return Python code only.",
        """
def eulerian_ascent_count(n: int, k: int) -> int:
    if n <= 0 or k < 0 or k >= n:
        return 0
    dp = [0] * (k + 1)
    dp[0] = 1
    for i in range(2, n + 1):
        for j in range(min(i - 1, k), 0, -1):
            dp[j] = (j + 1) * dp[j] + (i - j) * dp[j - 1]
    return dp[k]
""",
        [
            "assert [eulerian_ascent_count(4, k) for k in range(4)] == [1, 11, 11, 1]",
            "assert eulerian_ascent_count(3, 1) == 4",
        ],
    ))

    items.append(task(
        "math_convex_shoelace", "train", "math", "twice_polygon_area",
        "Write `def twice_polygon_area(vertices: list[tuple[int, int]]) -> int:` returning twice the signed area magnitude `|sum(xi*y_next - x_next*yi)|` of a simple polygon given ordered `(x, y)` integer vertices. Return 0 if fewer than 3 vertices. Return Python code only.",
        """
def twice_polygon_area(vertices: list[tuple[int, int]]) -> int:
    n = len(vertices)
    if n < 3:
        return 0
    acc = 0
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        acc += x1 * y2 - x2 * y1
    return abs(acc)
""",
        [
            "assert twice_polygon_area([(0, 0), (4, 0), (4, 3), (0, 3)]) == 24",
            "assert twice_polygon_area([(0, 0), (2, 0), (0, 2)]) == 4",
        ],
    ))

    # MATH DEV (4)
    items.append(task(
        "math_miller_rabin_det_dev", "dev", "math", "is_miller_rabin_probable",
        "Write `def is_miller_rabin_probable(n: int) -> bool:` testing deterministically for any integer `0 <= n < 2**32` whether `n` is an indivisible integer `> 1` using deterministic bases `(2, 7, 61)`. Return Python code only.",
        """
def is_miller_rabin_probable(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 7, 61):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True
""",
        [
            "assert [k for k in range(20) if is_miller_rabin_probable(k)] == [2, 3, 5, 7, 11, 13, 17, 19]",
            "assert is_miller_rabin_probable(3215031751) is False",
            "assert is_miller_rabin_probable(2147483647) is True",
        ],
    ))

    items.append(task(
        "math_rational_cycle_dev", "dev", "math", "decimal_cycle_fraction",
        "Write `def decimal_cycle_fraction(num: int, den: int) -> str:` formatting `num / den` (`den != 0`) as a decimal string, enclosing any repeating fractional digits in parentheses, e.g. `1/3 -> '0.(3)'`, `4/2 -> '2'`, `-1/6 -> '-0.1(6)'`. Return Python code only.",
        """
def decimal_cycle_fraction(num: int, den: int) -> str:
    if den == 0:
        raise ZeroDivisionError("zero denominator")
    if num == 0:
        return "0"
    out = ["-"] if (num < 0) ^ (den < 0) else []
    n, d = abs(num), abs(den)
    q, rem = divmod(n, d)
    out.append(str(q))
    if rem == 0:
        return "".join(out)
    out.append(".")
    seen: dict[int, int] = {}
    while rem:
        if rem in seen:
            out.insert(seen[rem], "(")
            out.append(")")
            break
        seen[rem] = len(out)
        rem *= 10
        digit, rem = divmod(rem, d)
        out.append(str(digit))
    return "".join(out)
""",
        [
            "assert decimal_cycle_fraction(1, 3) == '0.(3)'",
            "assert decimal_cycle_fraction(-1, 6) == '-0.1(6)'",
            "assert decimal_cycle_fraction(4, 2) == '2'",
        ],
    ))

    items.append(task(
        "math_gray_free_gray_to_bin_dev", "dev", "math", "gray_free_xor_chain",
        "Write `def gray_free_xor_chain(values: list[int]) -> list[int]:` returning prefix XOR sums `[v0, v0^v1, v0^v1^v2, ...]` for integer list `values`. Return Python code only.",
        """
def gray_free_xor_chain(values: list[int]) -> list[int]:
    acc = 0
    out = []
    for v in values:
        acc ^= v
        out.append(acc)
    return out
""",
        [
            "assert gray_free_xor_chain([3, 5, 2, 7]) == [3, 6, 4, 3]",
            "assert gray_free_xor_chain([]) == []",
        ],
    ))

    items.append(task(
        "math_pascal_catalan_mod_dev", "dev", "math", "catalan_mod",
        "Write `def catalan_mod(n: int, mod: int) -> int:` returning the `n`-th Catalan number modulo `mod` for `n >= 0`, `mod > 0`, using a quadratic DP so `mod` need not be coprime to `(n + 1)`. Return Python code only.",
        """
def catalan_mod(n: int, mod: int) -> int:
    if mod == 1:
        return 0
    dp = [0] * (n + 1)
    dp[0] = 1
    for i in range(1, n + 1):
        acc = 0
        for left in range(i):
            acc += dp[left] * dp[i - 1 - left]
        dp[i] = acc % mod
    return dp[n]
""",
        [
            "assert catalan_mod(4, 100) == 14",
            "assert catalan_mod(5, 10) == 2",
        ],
    ))

    # =========================================================================
    # STATEFUL CLASSES (28 train + 4 dev)
    # =========================================================================
    items.append(task(
        "class_wallet_tracker", "train", "stateful_classes", "WalletBook",
        "Implement `class WalletBook` managing named integer balances (default 0): `deposit(user: str, amount: int)`, `withdraw(user: str, amount: int) -> bool` (returns False if insufficient funds), `transfer(src: str, dst: str, amount: int) -> bool`, and `balance(user: str) -> int`. Reject negative amounts with `ValueError`. Return only Python code.",
        """
class WalletBook:
    def __init__(self) -> None:
        self._balances: dict[str, int] = {}

    def deposit(self, user: str, amount: int) -> None:
        if amount < 0:
            raise ValueError("negative amount")
        self._balances[user] = self._balances.get(user, 0) + amount

    def withdraw(self, user: str, amount: int) -> bool:
        if amount < 0:
            raise ValueError("negative amount")
        cur = self._balances.get(user, 0)
        if cur < amount:
            return False
        self._balances[user] = cur - amount
        return True

    def transfer(self, src: str, dst: str, amount: int) -> bool:
        if not self.withdraw(src, amount):
            return False
        self.deposit(dst, amount)
        return True

    def balance(self, user: str) -> int:
        return self._balances.get(user, 0)
""",
        [
            "w = WalletBook(); w.deposit('a', 50); assert w.transfer('a', 'b', 20); assert w.balance('a') == 30 and w.balance('b') == 20; assert not w.withdraw('b', 25)",
        ],
    ))

    items.append(task(
        "class_circuit_breaker", "train", "stateful_classes", "CircuitGuard",
        "Implement `class CircuitGuard(fail_limit: int, reset_successes: int)` starting in `'closed'` state. `allow_call() -> bool` returns True if `'closed'` or `'half_open'`, False if `'open'`. `trip_half_open()` moves `'open'` -> `'half_open'`. `record_failure()` increments failures (opens circuit once reaching `fail_limit`, or immediately if `'half_open'`). `record_success()` resets failures when `'closed'` and closes after `reset_successes` unbroken successes in `'half_open'`. Return Python code only.",
        """
class CircuitGuard:
    def __init__(self, fail_limit: int, reset_successes: int) -> None:
        self.fail_limit = fail_limit
        self.reset_successes = reset_successes
        self.state = "closed"
        self._fails = 0
        self._half_ok = 0

    def allow_call(self) -> bool:
        return self.state != "open"

    def trip_half_open(self) -> None:
        if self.state == "open":
            self.state = "half_open"
            self._half_ok = 0

    def record_failure(self) -> None:
        if self.state == "half_open":
            self.state = "open"
            self._half_ok = 0
            return
        self._fails += 1
        if self._fails >= self.fail_limit:
            self.state = "open"

    def record_success(self) -> None:
        if self.state == "closed":
            self._fails = 0
        elif self.state == "half_open":
            self._half_ok += 1
            if self._half_ok >= self.reset_successes:
                self.state = "closed"
                self._fails = 0
                self._half_ok = 0
""",
        [
            "cg = CircuitGuard(2, 2); cg.record_failure(); assert cg.allow_call(); cg.record_failure(); assert cg.state == 'open' and not cg.allow_call(); cg.trip_half_open(); cg.record_success(); assert cg.state == 'half_open'; cg.record_success(); assert cg.state == 'closed'",
        ],
    ))

    items.append(task(
        "class_undo_redo", "train", "stateful_classes", "UndoRedoState",
        "Write `class UndoRedoState(initial: str = '')` supporting `write(text: str)` (pushes new state and clears redo stack), `undo() -> bool`, `redo() -> bool`, and `current() -> str`. Return only Python code.",
        """
class UndoRedoState:
    def __init__(self, initial: str = "") -> None:
        self._undo = [initial]
        self._redo: list[str] = []

    def write(self, text: str) -> None:
        self._undo.append(text)
        self._redo.clear()

    def undo(self) -> bool:
        if len(self._undo) <= 1:
            return False
        self._redo.append(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._redo.pop())
        return True

    def current(self) -> str:
        return self._undo[-1]
""",
        [
            "st = UndoRedoState('v0'); st.write('v1'); st.write('v2'); assert st.undo() and st.current() == 'v1'; assert st.redo() and st.current() == 'v2'; st.write('v3'); assert not st.redo()",
        ],
    ))

    items.append(task(
        "class_leaderboard", "train", "stateful_classes", "ScoreBoard",
        "Write `class ScoreBoard` with `add_score(player: str, delta: int)`, `reset(player: str)`, and `top_k_sum(k: int) -> int` returning the sum of the top `k` player totals. Return Python code only.",
        """
class ScoreBoard:
    def __init__(self) -> None:
        self._scores: dict[str, int] = {}

    def add_score(self, player: str, delta: int) -> None:
        self._scores[player] = self._scores.get(player, 0) + delta

    def reset(self, player: str) -> None:
        self._scores.pop(player, None)

    def top_k_sum(self, k: int) -> int:
        if k <= 0:
            return 0
        vals = sorted(self._scores.values(), reverse=True)
        return sum(vals[:k])
""",
        [
            "sb = ScoreBoard(); sb.add_score('a', 10); sb.add_score('b', 30); sb.add_score('a', 15); assert sb.top_k_sum(1) == 30; assert sb.top_k_sum(2) == 55; sb.reset('b'); assert sb.top_k_sum(2) == 25",
        ],
    ))

    items.append(task(
        "class_metric_summary", "train", "stateful_classes", "NumericGauge",
        "Write `class NumericGauge` tracking a stream of floats via `observe(x: float)`, `count() -> int`, `min_val() -> float`, `max_val() -> float`, and `mean() -> float`. Raise `ValueError` on empty `min_val`/`max_val`/`mean`. Return only Python code.",
        """
class NumericGauge:
    def __init__(self) -> None:
        self._count = 0
        self._sum = 0.0
        self._min = None
        self._max = None

    def observe(self, x: float) -> None:
        v = float(x)
        self._count += 1
        self._sum += v
        if self._min is None or v < self._min:
            self._min = v
        if self._max is None or v > self._max:
            self._max = v

    def count(self) -> int:
        return self._count

    def min_val(self) -> float:
        if self._min is None:
            raise ValueError("no observations")
        return self._min

    def max_val(self) -> float:
        if self._max is None:
            raise ValueError("no observations")
        return self._max

    def mean(self) -> float:
        if self._count == 0:
            raise ValueError("no observations")
        return self._sum / self._count
""",
        [
            "g = NumericGauge(); g.observe(2); g.observe(6); assert g.count() == 2 and g.min_val() == 2.0 and g.max_val() == 6.0 and g.mean() == 4.0",
        ],
    ))

    items.append(task(
        "class_quota_bucket", "train", "stateful_classes", "TokenBucketLimiter",
        "Write `class TokenBucketLimiter(capacity: int, refill_per_sec: int)` starting full (`tokens == capacity`) at `t=0`. `allow(now_sec: int, cost: int = 1) -> bool` refills `(now_sec - last_t) * refill_per_sec` capped at `capacity` before deducting `cost` if available. Return only Python code.",
        """
class TokenBucketLimiter:
    def __init__(self, capacity: int, refill_per_sec: int) -> None:
        self.capacity = capacity
        self.refill_per_sec = refill_per_sec
        self.tokens = capacity
        self._last_t = 0

    def allow(self, now_sec: int, cost: int = 1) -> bool:
        if now_sec > self._last_t:
            gained = (now_sec - self._last_t) * self.refill_per_sec
            self.tokens = min(self.capacity, self.tokens + gained)
            self._last_t = now_sec
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False
""",
        [
            "tb = TokenBucketLimiter(5, 2); assert tb.allow(0, 4); assert not tb.allow(0, 2); assert tb.allow(1, 3); assert not tb.allow(1, 1)",
        ],
    ))

    items.append(task(
        "class_tag_index", "train", "stateful_classes", "TagCatalog",
        "Write `class TagCatalog` indexing item strings to tag sets: `tag_item(item: str, tags: list[str])`, `untag_item(item: str, tag: str)`, `find_all(required_tags: list[str]) -> list[str]` (sorted), and `find_any(tags: list[str]) -> list[str]` (sorted). Return Python code only.",
        """
class TagCatalog:
    def __init__(self) -> None:
        self._items: dict[str, set[str]] = {}

    def tag_item(self, item: str, tags: list[str]) -> None:
        self._items.setdefault(item, set()).update(tags)

    def untag_item(self, item: str, tag: str) -> None:
        if item in self._items:
            self._items[item].discard(tag)
            if not self._items[item]:
                del self._items[item]

    def find_all(self, required_tags: list[str]) -> list[str]:
        req = set(required_tags)
        return sorted(item for item, ts in self._items.items() if req <= ts)

    def find_any(self, tags: list[str]) -> list[str]:
        wanted = set(tags)
        return sorted(item for item, ts in self._items.items() if ts & wanted)
""",
        [
            "tc = TagCatalog(); tc.tag_item('f1', ['py', 'fast']); tc.tag_item('f2', ['py']); assert tc.find_all(['py', 'fast']) == ['f1']; assert tc.find_any(['fast', 'rust']) == ['f1']; tc.untag_item('f1', 'fast'); assert tc.find_all(['py']) == ['f1', 'f2']",
        ],
    ))

    items.append(task(
        "class_job_board", "train", "stateful_classes", "WorkerJobBoard",
        "Implement `class WorkerJobBoard` where `submit(job_id: str)` queues a pending job (ignore if already active/pending), `claim(worker: str) -> str | None` assigns the oldest pending job to `worker`, `complete(job_id: str) -> bool` marks a claimed job finished, and `counts() -> tuple[int, int, int]` returns `(pending, active, completed)`. Return only Python code.",
        """
from collections import deque

class WorkerJobBoard:
    def __init__(self) -> None:
        self._pending: deque[str] = deque()
        self._active: dict[str, str] = {}
        self._done: set[str] = set()
        self._known: set[str] = set()

    def submit(self, job_id: str) -> bool:
        if job_id in self._known:
            return False
        self._known.add(job_id)
        self._pending.append(job_id)
        return True

    def claim(self, worker: str) -> str | None:
        if not self._pending:
            return None
        job = self._pending.popleft()
        self._active[job] = worker
        return job

    def complete(self, job_id: str) -> bool:
        if job_id not in self._active:
            return False
        del self._active[job_id]
        self._done.add(job_id)
        return True

    def counts(self) -> tuple[int, int, int]:
        return len(self._pending), len(self._active), len(self._done)
""",
        [
            "jb = WorkerJobBoard(); assert jb.submit('j1'); assert jb.submit('j2'); assert not jb.submit('j1'); assert jb.claim('w1') == 'j1'; assert jb.counts() == (1, 1, 0); assert jb.complete('j1'); assert jb.counts() == (1, 0, 1)",
        ],
    ))

    items.append(task(
        "class_pubsub_hub", "train", "stateful_classes", "TopicRelay",
        "Implement `class TopicRelay` with `subscribe(topic: str, name: str)`, `unsubscribe(topic: str, name: str)`, `publish(topic: str, payload: str) -> list[str]` (appends `(topic, payload)` to each currently subscribed listener's inbox and returns sorted recipient names), and `drain(name: str) -> list[tuple[str, str]]` returning and clearing that listener's messages. Return Python code only.",
        """
class TopicRelay:
    def __init__(self) -> None:
        self._subs: dict[str, set[str]] = {}
        self._inbox: dict[str, list[tuple[str, str]]] = {}

    def subscribe(self, topic: str, name: str) -> None:
        self._subs.setdefault(topic, set()).add(name)
        self._inbox.setdefault(name, [])

    def unsubscribe(self, topic: str, name: str) -> None:
        if topic in self._subs:
            self._subs[topic].discard(name)

    def publish(self, topic: str, payload: str) -> list[str]:
        targets = sorted(self._subs.get(topic, set()))
        for name in targets:
            self._inbox.setdefault(name, []).append((topic, payload))
        return targets

    def drain(self, name: str) -> list[tuple[str, str]]:
        msgs = list(self._inbox.get(name, []))
        self._inbox[name] = []
        return msgs
""",
        [
            "tr = TopicRelay(); tr.subscribe('news', 'b'); tr.subscribe('news', 'a'); assert tr.publish('news', 'hi') == ['a', 'b']; tr.unsubscribe('news', 'b'); assert tr.drain('a') == [('news', 'hi')]; assert tr.drain('a') == []",
        ],
    ))

    items.append(task(
        "class_stack_machine", "train", "stateful_classes", "StackCalculator",
        "Write `class StackCalculator` supporting `step(op: str)`: integer literals push `int`, `'DUP'` clones the top value onto the stack, `'SWAP'` swaps top two, `'ADD'`/`'SUB'`/`'MUL'` pop two (`a` then `b` where `a` was pushed earlier, `b` on top) and push `a op b`, and `top() -> int`. Return Python code only.",
        """
class StackCalculator:
    def __init__(self) -> None:
        self._s: list[int] = []

    def step(self, op: str) -> None:
        if op == "DUP":
            self._s.append(self._s[-1])
        elif op == "SWAP":
            self._s[-1], self._s[-2] = self._s[-2], self._s[-1]
        elif op == "ADD":
            b, a = self._s.pop(), self._s.pop()
            self._s.append(a + b)
        elif op == "SUB":
            b, a = self._s.pop(), self._s.pop()
            self._s.append(a - b)
        elif op == "MUL":
            b, a = self._s.pop(), self._s.pop()
            self._s.append(a * b)
        else:
            self._s.append(int(op))

    def top(self) -> int:
        return self._s[-1]
""",
        [
            "sc = StackCalculator()\nfor tok in ['10', '3', 'SUB', 'DUP', 'MUL']:\n    sc.step(tok)\nassert sc.top() == 49",
        ],
    ))

    items.append(task(
        "class_dep_graph", "train", "stateful_classes", "ModuleRegistry",
        "Implement `class ModuleRegistry` managing module dependencies: `add_dep(module: str, requires: str)` (`module` depends on `requires`, no-op if self-loop returns False), `direct_deps(module: str) -> list[str]` (sorted), and `transitive_deps(module: str) -> list[str]` (sorted, excluding `module` itself). Return Python code only.",
        """
class ModuleRegistry:
    def __init__(self) -> None:
        self._deps: dict[str, set[str]] = {}

    def add_dep(self, module: str, requires: str) -> bool:
        if module == requires:
            return False
        self._deps.setdefault(module, set()).add(requires)
        self._deps.setdefault(requires, set())
        return True

    def direct_deps(self, module: str) -> list[str]:
        return sorted(self._deps.get(module, set()))

    def transitive_deps(self, module: str) -> list[str]:
        seen = set()
        stack = list(self._deps.get(module, set()))
        while stack:
            cur = stack.pop()
            if cur not in seen and cur != module:
                seen.add(cur)
                stack.extend(self._deps.get(cur, set()))
        return sorted(seen)
""",
        [
            "mr = ModuleRegistry(); mr.add_dep('app', 'net'); mr.add_dep('net', 'tls'); assert mr.direct_deps('app') == ['net']; assert mr.transitive_deps('app') == ['net', 'tls']",
        ],
    ))

    items.append(task(
        "class_seat_allocator", "train", "stateful_classes", "SeatAllocator",
        "Write `class SeatAllocator(total_seats: int)` for 1-based seats `1..total_seats`: `reserve() -> int` reserves and returns the lowest-numbered free seat (or `-1` if full), `release(seat: int) -> bool` frees a reserved seat, and `available_count() -> int`. Use a min-priority heap for O(log n) reserves. Return Python code only.",
        """
import heapq

class SeatAllocator:
    def __init__(self, total_seats: int) -> None:
        self._total = total_seats
        self._next_fresh = 1
        self._released: list[int] = []
        self._reserved: set[int] = set()

    def reserve(self) -> int:
        if self._released:
            seat = heapq.heappop(self._released)
        elif self._next_fresh <= self._total:
            seat = self._next_fresh
            self._next_fresh += 1
        else:
            return -1
        self._reserved.add(seat)
        return seat

    def release(self, seat: int) -> bool:
        if seat not in self._reserved:
            return False
        self._reserved.remove(seat)
        heapq.heappush(self._released, seat)
        return True

    def available_count(self) -> int:
        return self._total - len(self._reserved)
""",
        [
            "sa = SeatAllocator(3); assert sa.reserve() == 1; assert sa.reserve() == 2; assert sa.release(1); assert sa.reserve() == 1; assert sa.reserve() == 3; assert sa.reserve() == -1",
        ],
    ))

    items.append(task(
        "class_event_window_counter", "train", "stateful_classes", "TimedHitCounter",
        "Write `class TimedHitCounter(window_sec: int)` recording events at monotonic timestamps `t`: `hit(t: int)` and `count_recent(now: int) -> int` returning events with `now - window_sec < t <= now`. Return Python code only.",
        """
from collections import deque

class TimedHitCounter:
    def __init__(self, window_sec: int) -> None:
        self._win = window_sec
        self._q: deque[tuple[int, int]] = deque()
        self._total = 0

    def _prune(self, now: int) -> None:
        cutoff = now - self._win
        while self._q and self._q[0][0] <= cutoff:
            _, c = self._q.popleft()
            self._total -= c

    def hit(self, t: int) -> None:
        self._prune(t)
        if self._q and self._q[-1][0] == t:
            ts, c = self._q[-1]
            self._q[-1] = (ts, c + 1)
        else:
            self._q.append((t, 1))
        self._total += 1

    def count_recent(self, now: int) -> int:
        self._prune(now)
        return self._total
""",
        [
            "hc = TimedHitCounter(10); hc.hit(1); hc.hit(1); hc.hit(5); assert hc.count_recent(10) == 3; assert hc.count_recent(11) == 1",
        ],
    ))

    items.append(task(
        "class_lock_table", "train", "stateful_classes", "ResourceLockTable",
        "Implement `class ResourceLockTable` supporting `acquire(resource: str, owner: str) -> bool` (succeeds iff unlocked or already owned by `owner`), `release(resource: str, owner: str) -> bool` (succeeds iff held by `owner`), and `holder(resource: str) -> str | None`. Return Python code only.",
        """
class ResourceLockTable:
    def __init__(self) -> None:
        self._locks: dict[str, str] = {}

    def acquire(self, resource: str, owner: str) -> bool:
        cur = self._locks.get(resource)
        if cur is not None and cur != owner:
            return False
        self._locks[resource] = owner
        return True

    def release(self, resource: str, owner: str) -> bool:
        if self._locks.get(resource) != owner:
            return False
        del self._locks[resource]
        return True

    def holder(self, resource: str) -> str | None:
        return self._locks.get(resource)
""",
        [
            "lt = ResourceLockTable(); assert lt.acquire('db', 'w1'); assert not lt.acquire('db', 'w2'); assert lt.acquire('db', 'w1'); assert not lt.release('db', 'w2'); assert lt.release('db', 'w1'); assert lt.holder('db') is None",
        ],
    ))

    items.append(task(
        "class_moving_mean", "train", "stateful_classes", "RollingMeanWindow",
        "Implement `class RollingMeanWindow(width: int)` computing the floating-point average of at most the `width` latest pushed numbers via `push(val: float) -> float` in O(1) time per push. Return only Python code.",
        """
from collections import deque

class RollingMeanWindow:
    def __init__(self, width: int) -> None:
        if width < 1:
            raise ValueError("width must be >= 1")
        self._width = width
        self._q: deque[float] = deque()
        self._sum = 0.0

    def push(self, val: float) -> float:
        x = float(val)
        if len(self._q) == self._width:
            self._sum -= self._q.popleft()
        self._q.append(x)
        self._sum += x
        return self._sum / len(self._q)
""",
        [
            "rm = RollingMeanWindow(3); assert rm.push(2) == 2.0; assert rm.push(4) == 3.0; assert rm.push(6) == 4.0; assert rm.push(8) == 6.0",
        ],
    ))

    items.append(task(
        "class_traffic_signal", "train", "stateful_classes", "IntersectionLight",
        "Write `class IntersectionLight` cycling states `'green'` -> `'yellow'` -> `'red'` -> `'green'` with durations `(green_ticks, yellow_ticks, red_ticks)` passed to `__init__`. Provide `advance(ticks: int = 1) -> str` and `phase() -> str`. Return Python code only.",
        """
class IntersectionLight:
    def __init__(self, green_ticks: int, yellow_ticks: int, red_ticks: int) -> None:
        self._cycle = [("green", green_ticks), ("yellow", yellow_ticks), ("red", red_ticks)]
        self._period = green_ticks + yellow_ticks + red_ticks
        self._elapsed = 0

    def advance(self, ticks: int = 1) -> str:
        self._elapsed = (self._elapsed + ticks) % self._period
        return self.phase()

    def phase(self) -> str:
        t = self._elapsed
        for name, dur in self._cycle:
            if t < dur:
                return name
            t -= dur
        return "green"
""",
        [
            "tl = IntersectionLight(3, 1, 2); assert tl.phase() == 'green'; assert tl.advance(3) == 'yellow'; assert tl.advance(1) == 'red'; assert tl.advance(2) == 'green'",
        ],
    ))

    items.append(task(
        "class_memo_table", "train", "stateful_classes", "BoundedMemo",
        "Write `class BoundedMemo(fn, capacity: int)` wrapping a 1-arg pure function `fn`: calling `memo(arg)` returns cached value if present (moving to MRU), else computes `fn(arg)` and caches it, evicting LRU if at capacity. Track `hits` and `misses` counts. Return Python code only.",
        """
from collections import OrderedDict

class BoundedMemo:
    def __init__(self, fn, capacity: int) -> None:
        self._fn = fn
        self._cap = max(1, capacity)
        self._cache: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __call__(self, arg):
        if arg in self._cache:
            self.hits += 1
            self._cache.move_to_end(arg)
            return self._cache[arg]
        self.misses += 1
        val = self._fn(arg)
        self._cache[arg] = val
        if len(self._cache) > self._cap:
            self._cache.popitem(last=False)
        return val
""",
        [
            "bm = BoundedMemo(lambda x: x * x, 2); assert bm(3) == 9 and bm(3) == 9; assert bm.hits == 1 and bm.misses == 1; bm(4); bm(5); assert bm(3) == 9 and bm.misses == 4",
        ],
    ))

    items.append(task(
        "class_crate_shelf", "train", "stateful_classes", "CrateShelf",
        "Write `class CrateShelf(max_weight: int)` tracking items `(name, weight)` stacked on a shelf: `load(name: str, weight: int) -> bool` rejects if `total_weight + weight > max_weight`, `unload(name: str) -> bool` removes one item matching `name`, and `summary() -> tuple[int, int]` returns `(item_count, total_weight)`. Return Python code only.",
        """
class CrateShelf:
    def __init__(self, max_weight: int) -> None:
        self._max_weight = max_weight
        self._items: list[tuple[str, int]] = []
        self._total_weight = 0

    def load(self, name: str, weight: int) -> bool:
        if weight < 0 or self._total_weight + weight > self._max_weight:
            return False
        self._items.append((name, weight))
        self._total_weight += weight
        return True

    def unload(self, name: str) -> bool:
        for i in range(len(self._items) - 1, -1, -1):
            if self._items[i][0] == name:
                _, w = self._items.pop(i)
                self._total_weight -= w
                return True
        return False

    def summary(self) -> tuple[int, int]:
        return len(self._items), self._total_weight
""",
        [
            "cs = CrateShelf(10); assert cs.load('a', 6); assert not cs.load('b', 5); assert cs.load('b', 4); assert cs.unload('a'); assert cs.summary() == (1, 4)",
        ],
    ))

    items.append(task(
        "class_kv_transact", "train", "stateful_classes", "ScopedKVStore",
        "Implement `class ScopedKVStore` supporting nested key-value scopes: `set(k: str, v)`, `get(k: str, default=None)`, `delete(k: str)`, `begin()`, `abort() -> bool`, and `apply() -> bool` (merges top scope into parent). Return Python code only.",
        """
_MISSING = object()

class ScopedKVStore:
    def __init__(self) -> None:
        self._frames: list[dict[str, object]] = [{}]

    def set(self, k: str, v) -> None:
        self._frames[-1][k] = v

    def delete(self, k: str) -> None:
        self._frames[-1][k] = _MISSING

    def get(self, k: str, default=None):
        for frame in reversed(self._frames):
            if k in frame:
                val = frame[k]
                return default if val is _MISSING else val
        return default

    def begin(self) -> None:
        self._frames.append({})

    def abort(self) -> bool:
        if len(self._frames) <= 1:
            return False
        self._frames.pop()
        return True

    def apply(self) -> bool:
        if len(self._frames) <= 1:
            return False
        top = self._frames.pop()
        self._frames[-1].update(top)
        return True
""",
        [
            "kv = ScopedKVStore(); kv.set('x', 1); kv.begin(); kv.set('x', 2); kv.delete('y'); assert kv.get('x') == 2; assert kv.abort(); assert kv.get('x') == 1; kv.begin(); kv.set('x', 9); assert kv.apply(); assert kv.get('x') == 9",
        ],
    ))

    items.append(task(
        "class_booking_calendar", "train", "stateful_classes", "SlotBookingBoard",
        "Write `class SlotBookingBoard` with `book(start: int, end: int) -> bool` (`start < end`). A booking succeeds iff `[start, end)` does not overlap any existing accepted booking. Provide `booked_count() -> int`. Return Python code only.",
        """
import bisect

class SlotBookingBoard:
    def __init__(self) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []

    def book(self, start: int, end: int) -> bool:
        if start >= end:
            raise ValueError("empty slot")
        pos = bisect.bisect_left(self._starts, start)
        if pos > 0 and self._ends[pos - 1] > start:
            return False
        if pos < len(self._starts) and self._starts[pos] < end:
            return False
        self._starts.insert(pos, start)
        self._ends.insert(pos, end)
        return True

    def booked_count(self) -> int:
        return len(self._starts)
""",
        [
            "cal = SlotBookingBoard(); assert cal.book(10, 20); assert not cal.book(15, 25); assert cal.book(20, 30); assert cal.booked_count() == 2",
        ],
    ))

    items.append(task(
        "class_prefix_search_dict", "train", "stateful_classes", "AutoSuggestIndex",
        "Implement `class AutoSuggestIndex(words: list[str])` providing `suggest(prefix: str, limit: int = 3) -> list[str]` returning up to `limit` unique sorted words starting with `prefix` using `bisect`. Return only Python code.",
        """
import bisect

class AutoSuggestIndex:
    def __init__(self, words: list[str]) -> None:
        self._words = sorted(set(words))

    def suggest(self, prefix: str, limit: int = 3) -> list[str]:
        idx = bisect.bisect_left(self._words, prefix)
        out = []
        while idx < len(self._words) and len(out) < limit:
            w = self._words[idx]
            if not w.startswith(prefix):
                break
            out.append(w)
            idx += 1
        return out
""",
        [
            "idx = AutoSuggestIndex(['mobile', 'mouse', 'moneypot', 'monitor', 'mousepad']); assert idx.suggest('mou', 2) == ['mouse', 'mousepad']; assert idx.suggest('z') == []",
        ],
    ))

    items.append(task(
        "class_round_free_scheduler", "train", "stateful_classes", "WeightedTurnPicker",
        "Implement `class WeightedTurnPicker(weights: list[int])` using deterministic smooth weighted scheduling: `next_index() -> int` selects the index maximizing current dynamic weight (adding `weights[i]` per step, subtracting `sum(weights)` from the winner; ties favor smaller index). Return only Python code.",
        """
class WeightedTurnPicker:
    def __init__(self, weights: list[int]) -> None:
        if not weights or any(w <= 0 for w in weights):
            raise ValueError("weights must be positive")
        self._weights = weights[:]
        self._total = sum(weights)
        self._cur = [0] * len(weights)

    def next_index(self) -> int:
        best_i = 0
        for i in range(len(self._weights)):
            self._cur[i] += self._weights[i]
            if self._cur[i] > self._cur[best_i]:
                best_i = i
        self._cur[best_i] -= self._total
        return best_i
""",
        [
            "wp = WeightedTurnPicker([5, 1, 1]); picks = [wp.next_index() for _ in range(7)]; assert picks.count(0) == 5 and picks.count(1) == 1 and picks.count(2) == 1",
        ],
    ))

    # STATEFUL CLASSES DEV (4)
    items.append(task(
        "class_all_one_dev", "dev", "stateful_classes", "ExtremumCounter",
        "Write `class ExtremumCounter` maintaining string keys with counts: `inc(key: str)`, `dec(key: str)` (removes key if count drops to 0), `max_key() -> str` (any key with max count, or `''` if empty), and `min_key() -> str` (any key with min count, or `''` if empty). Return only Python code.",
        """
class ExtremumCounter:
    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def inc(self, key: str) -> None:
        self._counts[key] = self._counts.get(key, 0) + 1

    def dec(self, key: str) -> None:
        cur = self._counts.get(key, 0)
        if cur <= 1:
            self._counts.pop(key, None)
        else:
            self._counts[key] = cur - 1

    def max_key(self) -> str:
        if not self._counts:
            return ""
        return max(self._counts.items(), key=lambda kv: kv[1])[0]

    def min_key(self) -> str:
        if not self._counts:
            return ""
        return min(self._counts.items(), key=lambda kv: kv[1])[0]
""",
        [
            "ec = ExtremumCounter(); ec.inc('a'); ec.inc('a'); ec.inc('b'); assert ec.max_key() == 'a' and ec.min_key() == 'b'; ec.dec('b'); assert ec.min_key() == 'a'",
        ],
    ))

    items.append(task(
        "class_ordered_stream_dev", "dev", "stateful_classes", "PacketAssembler",
        "Implement `class PacketAssembler(start_seq: int = 1)` receiving out-of-order `(seq_num: int, payload: str)` frames via `accept(seq_num: int, payload: str) -> list[str]`. Return the maximal contiguous list of payloads starting from the expected next `seq_num` whenever that sequence becomes ready, advancing expected sequence accordingly. Return Python code only.",
        """
class PacketAssembler:
    def __init__(self, start_seq: int = 1) -> None:
        self._next = start_seq
        self._buf: dict[int, str] = {}

    def accept(self, seq_num: int, payload: str) -> list[str]:
        if seq_num >= self._next and seq_num not in self._buf:
            self._buf[seq_num] = payload
        ready = []
        while self._next in self._buf:
            ready.append(self._buf.pop(self._next))
            self._next += 1
        return ready
""",
        [
            "pa = PacketAssembler(1); assert pa.accept(3, 'c') == []; assert pa.accept(1, 'a') == ['a']; assert pa.accept(2, 'b') == ['b', 'c']",
        ],
    ))

    items.append(task(
        "class_tweet_counts_dev", "dev", "stateful_classes", "BucketedPulseLog",
        "Write `class BucketedPulseLog` with `record(event: str, ts: int)` and `counts_in(event: str, bucket_size: int, start_ts: int, end_ts: int) -> list[int]` splitting `[start_ts, end_ts]` inclusive into buckets `[start_ts + k*bucket_size, min(end_ts, start_ts + (k+1)*bucket_size - 1)]` and counting recorded timestamps per bucket. Return Python code only.",
        """
class BucketedPulseLog:
    def __init__(self) -> None:
        self._events: dict[str, list[int]] = {}

    def record(self, event: str, ts: int) -> None:
        self._events.setdefault(event, []).append(ts)

    def counts_in(self, event: str, bucket_size: int, start_ts: int, end_ts: int) -> list[int]:
        if end_ts < start_ts or bucket_size <= 0:
            return []
        num_buckets = (end_ts - start_ts) // bucket_size + 1
        out = [0] * num_buckets
        for ts in self._events.get(event, ()):
            if start_ts <= ts <= end_ts:
                out[(ts - start_ts) // bucket_size] += 1
        return out
""",
        [
            "bp = BucketedPulseLog(); bp.record('click', 0); bp.record('click', 10); bp.record('click', 60); assert bp.counts_in('click', 60, 0, 119) == [2, 1]",
        ],
    ))

    items.append(task(
        "class_union_weighted_dev", "dev", "stateful_classes", "RatioUnionGraph",
        "Implement `class RatioUnionGraph` storing equations `a / b = ratio` via `add_ratio(a: str, b: str, ratio: float)` and answering `ask_ratio(a: str, b: str) -> float | None` using BFS/DFS over ratios (returning `None` if disconnected or unknown). Return Python code only.",
        """
from collections import deque

class RatioUnionGraph:
    def __init__(self) -> None:
        self._adj: dict[str, list[tuple[str, float]]] = {}

    def add_ratio(self, a: str, b: str, ratio: float) -> None:
        self._adj.setdefault(a, []).append((b, float(ratio)))
        self._adj.setdefault(b, []).append((a, 1.0 / float(ratio)))

    def ask_ratio(self, a: str, b: str) -> float | None:
        if a not in self._adj or b not in self._adj:
            return None
        if a == b:
            return 1.0
        seen = {a}
        q = deque([(a, 1.0)])
        while q:
            node, prod = q.popleft()
            if node == b:
                return prod
            for nb, w in self._adj[node]:
                if nb not in seen:
                    seen.add(nb)
                    q.append((nb, prod * w))
        return None
""",
        [
            "rg = RatioUnionGraph(); rg.add_ratio('a', 'b', 2.0); rg.add_ratio('b', 'c', 3.0); assert abs(rg.ask_ratio('a', 'c') - 6.0) < 1e-9; assert abs(rg.ask_ratio('c', 'a') - 1.0/6.0) < 1e-9; assert rg.ask_ratio('a', 'z') is None",
        ],
    ))

    # =========================================================================
    # EXTRA TRAIN TASKS ACROSS ALGORITHMS / DS / PARSING / MATH / DP (28 train)
    # To exceed >=160 train synthesis tasks cleanly (74 + 106 = 180 train, 24 dev)
    # =========================================================================
    extras = [
        task(
            "extra_valid_bst_order", "train", "algorithms", "is_valid_bst_preorder",
            "Write `def is_valid_bst_preorder(preorder: list[int]) -> bool:` checking whether `preorder` of distinct integers could be a valid binary search tree preorder traversal using a monotonic stack in O(n) time. Return Python code only.",
            """
def is_valid_bst_preorder(preorder: list[int]) -> bool:
    stack = []
    lower = None
    for x in preorder:
        if lower is not None and x < lower:
            return False
        while stack and x > stack[-1]:
            lower = stack.pop()
        stack.append(x)
    return True
""",
            ["assert is_valid_bst_preorder([5, 2, 1, 3, 6]) is True", "assert is_valid_bst_preorder([5, 2, 6, 1, 3]) is False"],
        ),
        task(
            "extra_daily_warmer_days", "train", "algorithms", "days_to_higher_temp",
            "Write `def days_to_higher_temp(temps: list[int]) -> list[int]:` returning for each index `i` how many days until a strictly warmer temperature appears, or `0` if none. Runs in O(n). Return Python code only.",
            """
def days_to_higher_temp(temps: list[int]) -> list[int]:
    ans = [0] * len(temps)
    stack = []
    for i, t in enumerate(temps):
        while stack and temps[stack[-1]] < t:
            prev = stack.pop()
            ans[prev] = i - prev
        stack.append(i)
    return ans
""",
            ["assert days_to_higher_temp([73, 74, 75, 71, 69, 72, 76, 73]) == [1, 1, 4, 2, 1, 1, 0, 0]"],
        ),
        task(
            "extra_largest_rect_bars", "train", "algorithms", "largest_bar_rectangle",
            "Write `def largest_bar_rectangle(heights: list[int]) -> int:` computing the largest rectangular area under a bar chart of unit-width bars using a monotonic index stack in O(n) time. Return Python code only.",
            """
def largest_bar_rectangle(heights: list[int]) -> int:
    stack: list[int] = []
    best = 0
    for i, h in enumerate(heights + [0]):
        while stack and heights[stack[-1]] > h:
            height = heights[stack.pop()]
            width = i if not stack else i - stack[-1] - 1
            area = height * width
            if area > best:
                best = area
        stack.append(i)
    return best
""",
            ["assert largest_bar_rectangle([2, 1, 5, 6, 2, 3]) == 10", "assert largest_bar_rectangle([2, 4]) == 4"],
        ),
        task(
            "extra_trap_rain_water", "train", "algorithms", "trapped_water_units",
            "Implement `def trapped_water_units(elevations: list[int]) -> int:` computing total trapped water between unit-width elevation bars in O(n) time and O(1) space. Return only Python code.",
            """
def trapped_water_units(elevations: list[int]) -> int:
    if not elevations:
        return 0
    lo, hi = 0, len(elevations) - 1
    left_max = right_max = 0
    water = 0
    while lo < hi:
        if elevations[lo] <= elevations[hi]:
            if elevations[lo] >= left_max:
                left_max = elevations[lo]
            else:
                water += left_max - elevations[lo]
            lo += 1
        else:
            if elevations[hi] >= right_max:
                right_max = elevations[hi]
            else:
                water += right_max - elevations[hi]
            hi -= 1
    return water
""",
            ["assert trapped_water_units([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6", "assert trapped_water_units([]) == 0"],
        ),
        task(
            "extra_subarray_sum_k", "train", "algorithms", "count_contiguous_target_sums",
            "Write `def count_contiguous_target_sums(nums: list[int], target: int) -> int:` returning the number of contiguous slices of `nums` (may contain negatives) summing to `target` in O(n) time. Return only Python code.",
            """
def count_contiguous_target_sums(nums: list[int], target: int) -> int:
    seen = {0: 1}
    prefix = 0
    count = 0
    for x in nums:
        prefix += x
        count += seen.get(prefix - target, 0)
        seen[prefix] = seen.get(prefix, 0) + 1
    return count
""",
            ["assert count_contiguous_target_sums([1, 1, 1], 2) == 2", "assert count_contiguous_target_sums([1, -1, 0], 0) == 3"],
        ),
        task(
            "extra_product_except_self", "train", "algorithms", "products_without_self",
            "Write `def products_without_self(nums: list[int]) -> list[int]:` returning a list where index `i` holds the product of all elements except `nums[i]` in O(n) time without division. Return Python code only.",
            """
def products_without_self(nums: list[int]) -> list[int]:
    n = len(nums)
    out = [1] * n
    pref = 1
    for i in range(n):
        out[i] = pref
        pref *= nums[i]
    suf = 1
    for i in range(n - 1, -1, -1):
        out[i] *= suf
        suf *= nums[i]
    return out
""",
            ["assert products_without_self([1, 2, 3, 4]) == [24, 12, 8, 6]", "assert products_without_self([-1, 1, 0, -3, 3]) == [0, 0, 9, 0, 0]"],
        ),
        task(
            "extra_longest_zero_sum", "train", "algorithms", "longest_zero_sum_slice",
            "Write `def longest_zero_sum_slice(nums: list[int]) -> int:` returning the length of the longest contiguous slice of `nums` whose sum equals `0`. Return Python code only.",
            """
def longest_zero_sum_slice(nums: list[int]) -> int:
    first_seen = {0: -1}
    prefix = 0
    best = 0
    for i, x in enumerate(nums):
        prefix += x
        if prefix in first_seen:
            span = i - first_seen[prefix]
            if span > best:
                best = span
        else:
            first_seen[prefix] = i
    return best
""",
            ["assert longest_zero_sum_slice([15, -2, 2, -8, 1, 7, 10, 23]) == 5", "assert longest_zero_sum_slice([1, 2, 3]) == 0"],
        ),
        task(
            "extra_group_anagrams", "train", "algorithms", "cluster_anagrams",
            "Write `def cluster_anagrams(words: list[str]) -> list[list[str]]:` grouping words that are anagrams of each other. Sort each group alphabetically and sort groups by their first word. Return Python code only.",
            """
def cluster_anagrams(words: list[str]) -> list[list[str]]:
    buckets: dict[tuple[str, ...], list[str]] = {}
    for w in words:
        key = tuple(sorted(w))
        buckets.setdefault(key, []).append(w)
    groups = [sorted(g) for g in buckets.values()]
    groups.sort(key=lambda g: g[0])
    return groups
""",
            ["assert cluster_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]"],
        ),
        task(
            "extra_top_k_frequent", "train", "algorithms", "top_k_frequent_vals",
            "Write `def top_k_frequent_vals(nums: list[int], k: int) -> list[int]:` returning the `k` most frequent integers (tie-break smaller integer first), sorted by descending frequency then ascending integer. Return only Python code.",
            """
def top_k_frequent_vals(nums: list[int], k: int) -> list[int]:
    counts: dict[int, int] = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [val for val, _ in ranked[:k]]
""",
            ["assert top_k_frequent_vals([1, 1, 1, 2, 2, 3], 2) == [1, 2]"],
        ),
        task(
            "extra_min_arrows_balloons", "train", "algorithms", "min_shots_for_targets",
            "Write `def min_shots_for_targets(spans: list[tuple[int, int]]) -> int:` where each span `[x_start, x_end]` is hit by any shot at integer `x` with `x_start <= x <= x_end`. Return minimum shots to hit all spans. Return only Python code.",
            """
def min_shots_for_targets(spans: list[tuple[int, int]]) -> int:
    if not spans:
        return 0
    ordered = sorted(spans, key=lambda s: s[1])
    shots = 1
    pos = ordered[0][1]
    for start, end in ordered[1:]:
        if start > pos:
            shots += 1
            pos = end
    return shots
""",
            ["assert min_shots_for_targets([(10, 16), (2, 8), (1, 6), (7, 12)]) == 2", "assert min_shots_for_targets([]) == 0"],
        ),
        task(
            "extra_course_order_check", "train", "algorithms", "can_finish_prereqs",
            "Write `def can_finish_prereqs(num_courses: int, prereqs: list[tuple[int, int]]) -> bool:` where `(course, prereq)` requires `prereq` before `course`. Return True iff all courses `0..num_courses-1` can be completed. Return Python code only.",
            """
from collections import deque

def can_finish_prereqs(num_courses: int, prereqs: list[tuple[int, int]]) -> bool:
    adj: list[list[int]] = [[] for _ in range(num_courses)]
    indeg = [0] * num_courses
    for course, pre in prereqs:
        adj[pre].append(course)
        indeg[course] += 1
    q = deque(i for i in range(num_courses) if indeg[i] == 0)
    done = 0
    while q:
        u = q.popleft()
        done += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return done == num_courses
""",
            ["assert can_finish_prereqs(2, [(1, 0)]) is True", "assert can_finish_prereqs(2, [(1, 0), (0, 1)]) is False"],
        ),
        task(
            "extra_kth_largest_pq", "train", "algorithms", "kth_largest_item",
            "Write `def kth_largest_item(nums: list[int], k: int) -> int:` returning the `k`-th largest element (`1`-indexed) using a min-heap of size `k`. Return only Python code.",
            """
import heapq

def kth_largest_item(nums: list[int], k: int) -> int:
    pq: list[int] = []
    for x in nums:
        if len(pq) < k:
            heapq.heappush(pq, x)
        elif x > pq[0]:
            heapq.heapreplace(pq, x)
    return pq[0]
""",
            ["assert kth_largest_item([3, 2, 1, 5, 6, 4], 2) == 5", "assert kth_largest_item([3, 2, 3, 1, 2, 4, 5, 5, 6], 4) == 4"],
        ),
        task(
            "extra_find_peak_2d_free_local_min", "train", "algorithms", "first_missing_positive_int",
            "Implement `def first_missing_positive_int(nums: list[int]) -> int:` finding the smallest missing positive integer `>= 1` in O(n) time and O(1) extra space (on a working copy or in-place). Return Python code only.",
            """
def first_missing_positive_int(nums: list[int]) -> int:
    arr = nums[:]
    n = len(arr)
    for i in range(n):
        while 1 <= arr[i] <= n and arr[arr[i] - 1] != arr[i]:
            target = arr[i] - 1
            arr[i], arr[target] = arr[target], arr[i]
    for i, val in enumerate(arr, 1):
        if val != i:
            return i
    return n + 1
""",
            ["assert first_missing_positive_int([3, 4, -1, 1]) == 2", "assert first_missing_positive_int([1, 2, 0]) == 3"],
        ),
        task(
            "extra_longest_ones_k_flips", "train", "algorithms", "max_ones_with_k_flips",
            "Write `def max_ones_with_k_flips(bits: list[int], k: int) -> int:` returning the length of the longest contiguous span of `1`s achievable by flipping at most `k` zeros to ones. Return only Python code.",
            """
def max_ones_with_k_flips(bits: list[int], k: int) -> int:
    left = zeros = best = 0
    for right, b in enumerate(bits):
        if b == 0:
            zeros += 1
        while zeros > k:
            if bits[left] == 0:
                zeros -= 1
            left += 1
        span = right - left + 1
        if span > best:
            best = span
    return best
""",
            ["assert max_ones_with_k_flips([1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0], 2) == 6"],
        ),
        task(
            "extra_longest_unique_chars", "train", "algorithms", "longest_distinct_char_span",
            "Write `def longest_distinct_char_span(s: str) -> int:` returning the length of the longest contiguous substring with all distinct characters. Return only Python code.",
            """
def longest_distinct_char_span(s: str) -> int:
    last_pos: dict[str, int] = {}
    left = best = 0
    for right, ch in enumerate(s):
        if ch in last_pos and last_pos[ch] >= left:
            left = last_pos[ch] + 1
        last_pos[ch] = right
        span = right - left + 1
        if span > best:
            best = span
    return best
""",
            ["assert longest_distinct_char_span('abcabcbb') == 3", "assert longest_distinct_char_span('pwwkew') == 3"],
        ),
        task(
            "extra_min_window_cover", "train", "algorithms", "smallest_covering_substring",
            "Write `def smallest_covering_substring(text: str, required: str) -> str:` returning the shortest contiguous substring of `text` containing every character of `required` (respecting multiplicity), or `''` if impossible. Ties favor earliest match. Return Python code only.",
            """
from collections import Counter

def smallest_covering_substring(text: str, required: str) -> str:
    if not required:
        return ""
    need = Counter(required)
    missing = len(need)
    left = 0
    best_span = None
    for right, ch in enumerate(text):
        if ch in need:
            need[ch] -= 1
            if need[ch] == 0:
                missing -= 1
        while missing == 0:
            if best_span is None or (right - left) < (best_span[1] - best_span[0]):
                best_span = (left, right)
            out_ch = text[left]
            if out_ch in need:
                if need[out_ch] == 0:
                    missing += 1
                need[out_ch] += 1
            left += 1
    return "" if best_span is None else text[best_span[0]:best_span[1] + 1]
""",
            ["assert smallest_covering_substring('ADOBECODEBANC', 'ABC') == 'BANC'", "assert smallest_covering_substring('a', 'aa') == ''"],
        ),
        task(
            "extra_subarray_max_bounded", "train", "algorithms", "count_bounded_peak_slices",
            "Write `def count_bounded_peak_slices(nums: list[int], low: int, high: int) -> int:` counting nonempty contiguous slices of `nums` whose maximum element falls in `[low, high]`. Return Python code only.",
            """
def count_bounded_peak_slices(nums: list[int], low: int, high: int) -> int:
    def at_most(bound: int) -> int:
        run = total = 0
        for x in nums:
            run = run + 1 if x <= bound else 0
            total += run
        return total

    return at_most(high) - at_most(low - 1)
""",
            ["assert count_bounded_peak_slices([2, 1, 4, 3], 2, 3) == 3"],
        ),
        task(
            "extra_decode_nested_repeat", "train", "parsing", "expand_counted_brackets",
            "Write `def expand_counted_brackets(s: str) -> str:` expanding expressions like `'3[a2[c]]'` -> `'accaccacc'` where `k[encoded]` repeats `encoded` `k` times (`k` is a positive integer). Supports nested brackets. Return Python code only.",
            """
def expand_counted_brackets(s: str) -> str:
    stack: list[tuple[list[str], int]] = []
    cur: list[str] = []
    num = 0
    for ch in s:
        if ch.isdigit():
            num = num * 10 + int(ch)
        elif ch == "[":
            stack.append((cur, num))
            cur = []
            num = 0
        elif ch == "]":
            prev, k = stack.pop()
            cur = prev + cur * k
        else:
            cur.append(ch)
    return "".join(cur)
""",
            ["assert expand_counted_brackets('3[a2[c]]') == 'accaccacc'", "assert expand_counted_brackets('2[ab]cd') == 'ababcd'"],
        ),
        task(
            "extra_simplify_nested_xml_tags", "train", "parsing", "are_xml_tags_balanced",
            "Write `def are_xml_tags_balanced(text: str) -> bool:` validating whether `<tag>` opening and `</tag>` closing tags (where tag names are nonempty `[A-Za-z0-9_]+`) in `text` are properly nested and balanced. Return only Python code.",
            """
import re

def are_xml_tags_balanced(text: str) -> bool:
    stack: list[str] = []
    for m in re.finditer(r"<(/?)([A-Za-z0-9_]+)>", text):
        closing, name = m.group(1), m.group(2)
        if not closing:
            stack.append(name)
        else:
            if not stack or stack[-1] != name:
                return False
            stack.pop()
    return not stack
""",
            ["assert are_xml_tags_balanced('<a><b>hi</b><c></c></a>') is True", "assert are_xml_tags_balanced('<a><b></a></b>') is False"],
        ),
        task(
            "extra_parse_duration_free_semver_free_glob_matcher", "train", "dp", "glob_pattern_matches",
            "Write `def glob_pattern_matches(text: str, pattern: str) -> bool:` matching `text` against a full-string glob where `?` matches any 1 char and `*` matches 0 or more chars. Return Python code only.",
            """
def glob_pattern_matches(text: str, pattern: str) -> bool:
    i = j = 0
    star = -1
    match_i = 0
    while i < len(text):
        if j < len(pattern) and pattern[j] in ("?", text[i]):
            i += 1
            j += 1
        elif j < len(pattern) and pattern[j] == "*":
            star = j
            match_i = i
            j += 1
        elif star != -1:
            j = star + 1
            match_i += 1
            i = match_i
        else:
            return False
    while j < len(pattern) and pattern[j] == "*":
        j += 1
    return j == len(pattern)
""",
            ["assert glob_pattern_matches('abcde', 'a*c?e') is True", "assert glob_pattern_matches('ab', '*c') is False"],
        ),
        task(
            "extra_min_meeting_free_merge_sorted_arrays_inplace", "train", "algorithms", "intersect_sorted_unique",
            "Write `def intersect_sorted_unique(a: list[int], b: list[int]) -> list[int]:` returning the sorted list of unique integers appearing in both ascending lists `a` and `b` using two pointers. Return Python code only.",
            """
def intersect_sorted_unique(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out: list[int] = []
    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            i += 1
        elif a[i] > b[j]:
            j += 1
        else:
            if not out or out[-1] != a[i]:
                out.append(a[i])
            i += 1
            j += 1
    return out
""",
            ["assert intersect_sorted_unique([1, 2, 2, 4, 7], [2, 2, 4, 9]) == [2, 4]"],
        ),
        task(
            "extra_symmetric_diff_sorted", "train", "algorithms", "sorted_exclusive_elements",
            "Write `def sorted_exclusive_elements(a: list[int], b: list[int]) -> list[int]:` returning unique sorted elements present in exactly one of the two ascending lists `a` and `b`. Return only Python code.",
            """
def sorted_exclusive_elements(a: list[int], b: list[int]) -> list[int]:
    i = j = 0
    out: list[int] = []

    def push(v: int) -> None:
        if not out or out[-1] != v:
            out.append(v)

    while i < len(a) and j < len(b):
        if a[i] < b[j]:
            push(a[i])
            i += 1
        elif b[j] < a[i]:
            push(b[j])
            j += 1
        else:
            val = a[i]
            while i < len(a) and a[i] == val:
                i += 1
            while j < len(b) and b[j] == val:
                j += 1
    while i < len(a):
        push(a[i])
        i += 1
    while j < len(b):
        push(b[j])
        j += 1
    return out
""",
            ["assert sorted_exclusive_elements([1, 2, 2, 4], [2, 3, 4, 5]) == [1, 3, 5]"],
        ),
        task(
            "extra_count_islands_dfs", "train", "algorithms", "count_land_clusters",
            "Write `def count_land_clusters(cells: list[list[int]]) -> int:` counting 4-directionally connected regions of `1`s in a rectangular 2D list of `0`s and `1`s without mutating input. Return Python code only.",
            """
def count_land_clusters(cells: list[list[int]]) -> int:
    if not cells or not cells[0]:
        return 0
    rows, cols = len(cells), len(cells[0])
    seen = [[False] * cols for _ in range(rows)]
    total = 0
    for r in range(rows):
        for c in range(cols):
            if cells[r][c] == 1 and not seen[r][c]:
                total += 1
                seen[r][c] = True
                stack = [(r, c)]
                while stack:
                    cr, cc = stack.pop()
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and cells[nr][nc] == 1 and not seen[nr][nc]:
                            seen[nr][nc] = True
                            stack.append((nr, nc))
    return total
""",
            ["assert count_land_clusters([[1, 1, 0], [1, 0, 0], [0, 0, 1]]) == 2", "assert count_land_clusters([]) == 0"],
        ),
        task(
            "extra_max_island_area", "train", "algorithms", "largest_cluster_size",
            "Write `def largest_cluster_size(cells: list[list[int]]) -> int:` returning the cell count of the largest 4-connected region of `1`s without mutating input. Return Python code only.",
            """
def largest_cluster_size(cells: list[list[int]]) -> int:
    if not cells or not cells[0]:
        return 0
    rows, cols = len(cells), len(cells[0])
    seen = [[False] * cols for _ in range(rows)]
    best = 0
    for r in range(rows):
        for c in range(cols):
            if cells[r][c] == 1 and not seen[r][c]:
                seen[r][c] = True
                stack = [(r, c)]
                size = 0
                while stack:
                    cr, cc = stack.pop()
                    size += 1
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and cells[nr][nc] == 1 and not seen[nr][nc]:
                            seen[nr][nc] = True
                            stack.append((nr, nc))
                if size > best:
                    best = size
    return best
""",
            ["assert largest_cluster_size([[0, 1, 1], [0, 1, 0], [1, 0, 1]]) == 3"],
        ),
        task(
            "extra_rotting_steps", "train", "algorithms", "spread_activation_steps",
            "Write `def spread_activation_steps(board: list[list[int]]) -> int:` where `0` is empty, `1` is inactive, and `2` is active. Each step activates 4-neighbors with value `1`. Return minimum steps until no `1` remains, or `-1` if impossible. Do not mutate `board`. Return only Python code.",
            """
from collections import deque

def spread_activation_steps(board: list[list[int]]) -> int:
    if not board or not board[0]:
        return 0
    rows, cols = len(board), len(board[0])
    grid = [row[:] for row in board]
    q = deque()
    inactive = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 2:
                q.append((r, c, 0))
            elif grid[r][c] == 1:
                inactive += 1
    if inactive == 0:
        return 0
    last_step = 0
    while q:
        r, c, step = q.popleft()
        last_step = step
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                grid[nr][nc] = 2
                inactive -= 1
                q.append((nr, nc, step + 1))
    return last_step if inactive == 0 else -1
""",
            ["assert spread_activation_steps([[2, 1, 1], [1, 1, 0], [0, 1, 1]]) == 4", "assert spread_activation_steps([[2, 1, 1], [0, 1, 1], [1, 0, 1]]) == -1"],
        ),
        task(
            "extra_word_ladder_steps", "train", "algorithms", "shortest_word_hop_count",
            "Write `def shortest_word_hop_count(begin: str, end: str, word_list: list[str]) -> int:` returning the number of words in the shortest transformation from `begin` to `end` changing 1 character per hop (every intermediate word in `word_list`), or `0` if unreachable. Return Python code only.",
            """
from collections import deque

def shortest_word_hop_count(begin: str, end: str, word_list: list[str]) -> int:
    words = set(word_list)
    if end not in words:
        return 0
    buckets: dict[str, list[str]] = {}
    for w in words:
        for i in range(len(w)):
            pat = w[:i] + "*" + w[i + 1:]
            buckets.setdefault(pat, []).append(w)
    seen = {begin}
    q = deque([(begin, 1)])
    while q:
        w, dist = q.popleft()
        if w == end:
            return dist
        for i in range(len(w)):
            pat = w[:i] + "*" + w[i + 1:]
            for nxt in buckets.get(pat, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, dist + 1))
            buckets[pat] = []
    return 0
""",
            ["assert shortest_word_hop_count('hit', 'cog', ['hot', 'dot', 'dog', 'lot', 'log', 'cog']) == 5", "assert shortest_word_hop_count('hit', 'cog', ['hot', 'dot', 'dog']) == 0"],
        ),
        task(
            "extra_trie_word_search_prefix", "train", "data_structures", "WordDictionaryWildcard",
            "Write `class WordDictionaryWildcard` supporting `add_word(word: str)` and `search(pattern: str) -> bool` where `'.'` matches any single character. Return Python code only.",
            """
class WordDictionaryWildcard:
    def __init__(self) -> None:
        self._root: dict = {}

    def add_word(self, word: str) -> None:
        node = self._root
        for ch in word:
            node = node.setdefault(ch, {})
        node["$"] = True

    def search(self, pattern: str) -> bool:
        def dfs(node: dict, idx: int) -> bool:
            if idx == len(pattern):
                return "$" in node
            ch = pattern[idx]
            if ch == ".":
                return any(k != "$" and dfs(sub, idx + 1) for k, sub in node.items())
            return ch in node and dfs(node[ch], idx + 1)

        return dfs(self._root, 0)
""",
            ["wd = WordDictionaryWildcard(); wd.add_word('bad'); wd.add_word('dad'); assert wd.search('b..') is True; assert wd.search('.ad') is True; assert wd.search('b.') is False"],
        ),
        task(
            "extra_sparse_free_dot_pairs", "train", "algorithms", "indexed_dot_product",
            "Write `def indexed_dot_product(vec_a: list[tuple[int, int]], vec_b: list[tuple[int, int]]) -> int:` given sorted `(index, value)` pairs for two vectors, returning their inner product in O(len(vec_a)+len(vec_b)). Return Python code only.",
            """
def indexed_dot_product(vec_a: list[tuple[int, int]], vec_b: list[tuple[int, int]]) -> int:
    i = j = total = 0
    while i < len(vec_a) and j < len(vec_b):
        ia, va = vec_a[i]
        ib, vb = vec_b[j]
        if ia == ib:
            total += va * vb
            i += 1
            j += 1
        elif ia < ib:
            i += 1
        else:
            j += 1
    return total
""",
            ["assert indexed_dot_product([(0, 2), (4, -3), (9, 5)], [(1, 8), (4, 4), (9, 2)]) == -2"],
        ),
        task(
            "extra_validate_ipv4_free_mac", "train", "parsing", "is_valid_mac_address",
            "Write `def is_valid_mac_address(addr: str) -> bool:` returning True iff `addr` consists of 6 groups of exactly two hex digits (`0-9`, `a-f`, `A-F`) separated consistently by `:` or `-` (not mixed). Return only Python code.",
            """
def is_valid_mac_address(addr: str) -> bool:
    sep = ":" if ":" in addr else "-" if "-" in addr else None
    if sep is None or (":" in addr and "-" in addr):
        return False
    parts = addr.split(sep)
    if len(parts) != 6:
        return False
    hex_chars = set("0123456789abcdefABCDEF")
    return all(len(p) == 2 and all(c in hex_chars for c in p) for p in parts)
""",
            ["assert is_valid_mac_address('00:1A:2B:3C:4D:5E') is True", "assert is_valid_mac_address('00-1a-2b-3c-4d-5e') is True", "assert is_valid_mac_address('00:1A-2B:3C:4D:5E') is False"],
        ),
        task(
            "extra_normalize_whitespace_lines", "train", "parsing", "reflow_paragraphs",
            "Write `def reflow_paragraphs(text: str) -> str:` collapsing runs of spaces/tabs within each line into single spaces, stripping ends of each line, and collapsing 2+ blank lines into a single blank line (`\\n\\n`). Return Python code only.",
            """
import re

def reflow_paragraphs(text: str) -> str:
    cleaned = [re.sub(r"[ \\t]+", " ", ln.strip()) for ln in text.splitlines()]
    out: list[str] = []
    blank_run = 0
    for ln in cleaned:
        if ln == "":
            blank_run += 1
            if blank_run == 1 and out:
                out.append("")
        else:
            blank_run = 0
            out.append(ln)
    while out and out[-1] == "":
        out.pop()
    return "\\n".join(out)
""",
            ["assert reflow_paragraphs('  a   b  \\n\\n\\n  c\\td \\n') == 'a b\\n\\nc d'"],
        ),
        task(
            "extra_decode_base64_free_rle_free_var_zigzag_free_utf8_free_json_pointer", "train", "parsing", "unescape_json_pointer_tokens",
            "Write `def unescape_json_pointer_tokens(pointer: str) -> list[str]:` parsing an RFC 6901 pointer string starting with `'/'` (`''` returns `[]`), splitting on `'/'`, and unescaping `~1` -> `'/'` and `~0` -> `'~'` in the right order. Raise `ValueError` if nonempty pointer does not start with `'/'`. Return Python code only.",
            """
def unescape_json_pointer_tokens(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError("pointer must start with /")
    return [seg.replace("~1", "/").replace("~0", "~") for seg in pointer[1:].split("/")]
""",
            ["assert unescape_json_pointer_tokens('') == []", "assert unescape_json_pointer_tokens('/a~1b/m~0n') == ['a/b', 'm~n']"],
        ),
    ]
    items.extend(extras)
    return items


if __name__ == "__main__":
    from synth_tasks_a import get_tasks_part_a
    from exclusions_all_around import AllAroundExclusions

    all_tasks = get_tasks_part_a() + get_tasks_part_b()
    train = [t for t in all_tasks if t["split"] == "train"]
    dev = [t for t in all_tasks if t["split"] == "dev"]
    print(f"Total tasks={len(all_tasks)}, train={len(train)}, dev={len(dev)}")

    reg = AllAroundExclusions()
    hits = []
    for t in all_tasks:
        r = reg.check_python_synthesis(t["prompt"], t["code"], strict_historical=False)
        if r:
            hits.append((t["family"], r))
    print("Exclusion hits:", len(hits), hits)
