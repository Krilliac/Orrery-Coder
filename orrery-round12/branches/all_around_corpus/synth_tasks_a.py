"""Part 1 of Standalone Python Function Synthesis tasks (Algorithms, Data Structures, Parsing).

Every task is plain chat mode (target_format='chat'), excluded against AllAroundExclusions,
and executed/verified inside pinned CPython 3.12 WASI.
"""
from __future__ import annotations


def task(
    family: str,
    split: str,
    subcategory: str,
    entry_point: str,
    prompt: str,
    code: str,
    tests: list[str],
) -> dict:
    return {
        "family": family,
        "split": split,
        "subcategory": subcategory,
        "entry_point": entry_point,
        "prompt": prompt.strip(),
        "code": code.strip() + "\n",
        "tests": tests,
    }


def get_tasks_part_a() -> list[dict]:
    items: list[dict] = []

    # =========================================================================
    # ALGORITHMS (32 train + 4 dev)
    # =========================================================================
    items.append(task(
        "boyer_moore_majority", "train", "algorithms", "majority_candidate",
        "Implement `def majority_candidate(nums: list[int]):` returning the element appearing strictly more than len(nums) // 2 times, or `None` if no strict majority exists. Run in O(n) time and O(1) extra space. Return only Python code.",
        """
def majority_candidate(nums: list[int]):
    cand = None
    votes = 0
    for x in nums:
        if votes == 0:
            cand = x
            votes = 1
        elif x == cand:
            votes += 1
        else:
            votes -= 1
    if cand is not None and sum(1 for x in nums if x == cand) > len(nums) // 2:
        return cand
    return None
""",
        [
            "assert majority_candidate([3, 3, 4, 2, 3, 3, 3]) == 3",
            "assert majority_candidate([1, 2, 3, 4]) is None",
            "assert majority_candidate([]) is None",
            "assert majority_candidate([5, 5, 1, 1]) is None",
        ],
    ))

    items.append(task(
        "dutch_three_way", "train", "algorithms", "three_way_pivot",
        "Write a Python function `def three_way_pivot(values: list[int], pivot: int) -> list[int]:` that arranges elements in a new list with all values `< pivot` first, then `== pivot`, then `> pivot`, keeping relative order within each bucket. Return only Python code.",
        """
def three_way_pivot(values: list[int], pivot: int) -> list[int]:
    below = []
    equal = []
    above = []
    for v in values:
        if v < pivot:
            below.append(v)
        elif v == pivot:
            equal.append(v)
        else:
            above.append(v)
    return below + equal + above
""",
        [
            "assert three_way_pivot([9, 4, 2, 4, 7, 1, 5], 4) == [2, 1, 4, 4, 9, 7, 5]",
            "assert three_way_pivot([], 0) == []",
            "assert three_way_pivot([5, 5], 5) == [5, 5]",
        ],
    ))

    items.append(task(
        "functional_cycle_len", "train", "algorithms", "cycle_length_from",
        'Complete this Python function from its docstring:\n```python\ndef cycle_length_from(nxt: list[int], start: int) -> int:\n    """Follow next-index pointers nxt[i] starting at start.\n    Return the length of the cycle reached, or 0 if stepping leaves [0, len(nxt)).\n    """\n```\nReturn only the Python function.',
        """
def cycle_length_from(nxt: list[int], start: int) -> int:
    seen: dict[int, int] = {}
    cur = start
    step = 0
    n = len(nxt)
    while 0 <= cur < n:
        if cur in seen:
            return step - seen[cur]
        seen[cur] = step
        cur = nxt[cur]
        step += 1
    return 0
""",
        [
            "assert cycle_length_from([1, 2, 3, 1], 0) == 3",
            "assert cycle_length_from([1, 2, 9], 0) == 0",
            "assert cycle_length_from([0], 0) == 1",
        ],
    ))

    items.append(task(
        "two_color_graph", "train", "algorithms", "is_two_colorable",
        "Write `def is_two_colorable(num_nodes: int, edges: list[tuple[int, int]]) -> bool:` that returns True iff an undirected graph on `0..num_nodes-1` can be colored with two colors so no edge connects equal colors. Self-loops return False. Return Python code only.",
        """
def is_two_colorable(num_nodes: int, edges: list[tuple[int, int]]) -> bool:
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        if u == v:
            return False
        adj[u].append(v)
        adj[v].append(u)
    color = [-1] * num_nodes
    for root in range(num_nodes):
        if color[root] != -1:
            continue
        color[root] = 0
        stack = [root]
        while stack:
            node = stack.pop()
            for nb in adj[node]:
                if color[nb] == -1:
                    color[nb] = 1 - color[node]
                    stack.append(nb)
                elif color[nb] == color[node]:
                    return False
    return True
""",
        [
            "assert is_two_colorable(4, [(0, 1), (1, 2), (2, 3), (3, 0)]) is True",
            "assert is_two_colorable(3, [(0, 1), (1, 2), (2, 0)]) is False",
            "assert is_two_colorable(2, [(1, 1)]) is False",
            "assert is_two_colorable(0, []) is True",
        ],
    ))

    items.append(task(
        "connected_components_count", "train", "algorithms", "count_components",
        "Implement `def count_components(n: int, edges: list[tuple[int, int]]) -> int:` to return the number of connected components in an undirected graph with vertices `0..n-1` using union-find. Answer with valid Python code only.",
        """
def count_components(n: int, edges: list[tuple[int, int]]) -> int:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comps = n
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            comps -= 1
    return comps
""",
        [
            "assert count_components(5, [(0, 1), (1, 2), (3, 4)]) == 2",
            "assert count_components(4, []) == 4",
            "assert count_components(3, [(0, 1), (1, 2), (0, 2)]) == 1",
        ],
    ))

    items.append(task(
        "greedy_nonoverlap_slots", "train", "algorithms", "max_non_overlapping_slots",
        "Write `def max_non_overlapping_slots(slots: list[tuple[int, int]]) -> int:` where each tuple is `(start, end)` with `start < end`. Two slots do not conflict if one ends at or before the other starts (`prev_end <= next_start`). Return the maximum number of compatible slots. Return Python code only.",
        """
def max_non_overlapping_slots(slots: list[tuple[int, int]]) -> int:
    if not slots:
        return 0
    ordered = sorted(slots, key=lambda pair: (pair[1], pair[0]))
    count = 0
    last_end = None
    for start, end in ordered:
        if last_end is None or start >= last_end:
            count += 1
            last_end = end
    return count
""",
        [
            "assert max_non_overlapping_slots([(1, 4), (2, 3), (3, 5), (0, 6)]) == 2",
            "assert max_non_overlapping_slots([]) == 0",
            "assert max_non_overlapping_slots([(0, 2), (2, 4), (4, 5)]) == 3",
        ],
    ))

    items.append(task(
        "merge_two_sorted", "train", "algorithms", "interlock_two_ordered",
        "Write `def interlock_two_ordered(left: list[int], right: list[int]) -> list[int]:` that merges two ascending integer lists into one ascending list in O(len(left)+len(right)) time without mutating inputs. Return only Python code.",
        """
def interlock_two_ordered(left: list[int], right: list[int]) -> list[int]:
    out = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out
""",
        [
            "assert interlock_two_ordered([1, 4, 7], [2, 4, 6]) == [1, 2, 4, 4, 6, 7]",
            "assert interlock_two_ordered([], [3]) == [3]",
            "assert interlock_two_ordered([], []) == []",
        ],
    ))

    items.append(task(
        "count_inversions_mergesort", "train", "algorithms", "count_order_inversions",
        "Implement `def count_order_inversions(nums: list[int]) -> int:` counting pairs `(i, j)` with `i < j` and `nums[i] > nums[j]` in O(n log n) time without mutating `nums`. Return Python code only.",
        """
def count_order_inversions(nums: list[int]) -> int:
    def sort_count(arr: list[int]) -> tuple[list[int], int]:
        n = len(arr)
        if n <= 1:
            return arr[:], 0
        mid = n // 2
        left, c1 = sort_count(arr[:mid])
        right, c2 = sort_count(arr[mid:])
        merged = []
        i = j = 0
        inv = c1 + c2
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                inv += len(left) - i
                j += 1
        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, inv

    return sort_count(nums)[1]
""",
        [
            "assert count_order_inversions([2, 4, 1, 3, 5]) == 3",
            "assert count_order_inversions([5, 4, 3, 2, 1]) == 10",
            "assert count_order_inversions([1, 2, 3]) == 0",
        ],
    ))

    items.append(task(
        "lexicographic_topo_order", "train", "algorithms", "lex_topological_order",
        "Write `def lex_topological_order(n: int, edges: list[tuple[int, int]]) -> list[int] | None:` returning the lexicographically smallest topological ordering of nodes `0..n-1` given directed edges `(u, v)` meaning `u` precedes `v`. Return `None` if a cycle exists. Return only Python code.",
        """
import heapq

def lex_topological_order(n: int, edges: list[tuple[int, int]]) -> list[int] | None:
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    ready = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        node = heapq.heappop(ready)
        order.append(node)
        for nxt in adj[node]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(ready, nxt)
    return order if len(order) == n else None
""",
        [
            "assert lex_topological_order(4, [(2, 0), (3, 1), (0, 1)]) == [2, 0, 3, 1]",
            "assert lex_topological_order(2, [(0, 1), (1, 0)]) is None",
            "assert lex_topological_order(3, []) == [0, 1, 2]",
        ],
    ))

    items.append(task(
        "shortest_unweighted_hops", "train", "algorithms", "bfs_hop_distances",
        "Write `def bfs_hop_distances(n: int, edges: list[tuple[int, int]], source: int) -> list[int]:` returning a list of length `n` with the fewest undirected edge hops from `source` to each vertex (`-1` if unreachable). Return only Python code.",
        """
from collections import deque

def bfs_hop_distances(n: int, edges: list[tuple[int, int]], source: int) -> list[int]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    dist = [-1] * n
    if not 0 <= source < n:
        return dist
    dist[source] = 0
    q = deque([source])
    while q:
        cur = q.popleft()
        for nb in adj[cur]:
            if dist[nb] == -1:
                dist[nb] = dist[cur] + 1
                q.append(nb)
    return dist
""",
        [
            "assert bfs_hop_distances(5, [(0, 1), (1, 2), (0, 3)], 0) == [0, 1, 2, 1, -1]",
            "assert bfs_hop_distances(3, [], 2) == [-1, -1, 0]",
        ],
    ))

    items.append(task(
        "peak_unimodal_index", "train", "algorithms", "find_unimodal_peak",
        "Implement `def find_unimodal_peak(arr: list[int]) -> int:` for a nonempty list that strictly increases to a single peak and then strictly decreases (monotone allowed at ends if length 1). Return the peak's index in O(log n) time. Return only Python code.",
        """
def find_unimodal_peak(arr: list[int]) -> int:
    lo = 0
    hi = len(arr) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < arr[mid + 1]:
            lo = mid + 1
        else:
            hi = mid
    return lo
""",
        [
            "assert find_unimodal_peak([1, 3, 7, 12, 9, 4]) == 3",
            "assert find_unimodal_peak([10]) == 0",
            "assert find_unimodal_peak([5, 4, 3]) == 0",
            "assert find_unimodal_peak([1, 2, 3]) == 2",
        ],
    ))

    items.append(task(
        "sorted_two_sum_closest", "train", "algorithms", "closest_pair_sum",
        "Write `def closest_pair_sum(sorted_nums: list[int], target: int) -> tuple[int, int]:` taking a sorted list of at least two integers and returning a pair `(a, b)` from distinct indices whose sum `a + b` is closest to `target` (tie-break smaller `a`, then smaller `b`). Return only Python code.",
        """
def closest_pair_sum(sorted_nums: list[int], target: int) -> tuple[int, int]:
    lo = 0
    hi = len(sorted_nums) - 1
    best_pair = (sorted_nums[lo], sorted_nums[hi])
    best_diff = abs(best_pair[0] + best_pair[1] - target)
    while lo < hi:
        s = sorted_nums[lo] + sorted_nums[hi]
        diff = abs(s - target)
        cand = (sorted_nums[lo], sorted_nums[hi])
        if diff < best_diff or (diff == best_diff and cand < best_pair):
            best_diff = diff
            best_pair = cand
        if s < target:
            lo += 1
        elif s > target:
            hi -= 1
        else:
            return cand
    return best_pair
""",
        [
            "assert closest_pair_sum([-4, -1, 2, 5, 9], 3) == (-1, 5) or closest_pair_sum([-4, -1, 2, 5, 9], 3) == (-4, 9)",
            "assert closest_pair_sum([1, 4, 6, 10], 10) == (4, 6)",
            "assert closest_pair_sum([-10, -3, 2, 8], 0) == (-3, 2)",
        ],
    ))

    items.append(task(
        "next_lex_perm_digits", "train", "algorithms", "next_higher_digits",
        "Implement `def next_higher_digits(digits: list[int]) -> list[int] | None:` returning the next lexicographically larger arrangement of `digits`, or `None` if `digits` is already descending. Do not mutate input. Return only Python code.",
        """
def next_higher_digits(digits: list[int]) -> list[int] | None:
    res = digits[:]
    i = len(res) - 2
    while i >= 0 and res[i] >= res[i + 1]:
        i -= 1
    if i < 0:
        return None
    j = len(res) - 1
    while res[j] <= res[i]:
        j -= 1
    res[i], res[j] = res[j], res[i]
    res[i + 1:] = reversed(res[i + 1:])
    return res
""",
        [
            "assert next_higher_digits([1, 2, 3]) == [1, 3, 2]",
            "assert next_higher_digits([1, 3, 2]) == [2, 1, 3]",
            "assert next_higher_digits([3, 2, 1]) is None",
            "assert next_higher_digits([1, 1, 5]) == [1, 5, 1]",
        ],
    ))

    items.append(task(
        "merge_k_sorted_lists", "train", "algorithms", "k_way_merge",
        "Write `def k_way_merge(streams: list[list[int]]) -> list[int]:` combining k ascending lists into a single sorted list using a min-priority queue. Return only Python code.",
        """
import heapq

def k_way_merge(streams: list[list[int]]) -> list[int]:
    pq = []
    for s_idx, stream in enumerate(streams):
        if stream:
            heapq.heappush(pq, (stream[0], s_idx, 0))
    out = []
    while pq:
        val, s_idx, pos = heapq.heappop(pq)
        out.append(val)
        nxt = pos + 1
        if nxt < len(streams[s_idx]):
            heapq.heappush(pq, (streams[s_idx][nxt], s_idx, nxt))
    return out
""",
        [
            "assert k_way_merge([[1, 5, 9], [], [2, 3], [0, 8]]) == [0, 1, 2, 3, 5, 8, 9]",
            "assert k_way_merge([]) == []",
        ],
    ))

    items.append(task(
        "tarjan_bridges", "train", "algorithms", "find_graph_bridges",
        "Implement `def find_graph_bridges(n: int, edges: list[tuple[int, int]]) -> list[tuple[int, int]]:` returning all bridge edges `(min(u,v), max(u,v))` sorted ascending in a simple undirected graph on `0..n-1`. Return Python code only.",
        """
def find_graph_bridges(n: int, edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    disc = [-1] * n
    low = [0] * n
    bridges = []
    timer = [0]

    def dfs(u: int, parent: int) -> None:
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        for v in adj[u]:
            if v == parent:
                continue
            if disc[v] == -1:
                dfs(v, u)
                if low[v] < low[u]:
                    low[u] = low[v]
                if low[v] > disc[u]:
                    bridges.append((min(u, v), max(u, v)))
            elif disc[v] < low[u]:
                low[u] = disc[v]

    for i in range(n):
        if disc[i] == -1:
            dfs(i, -1)
    bridges.sort()
    return bridges
""",
        [
            "assert find_graph_bridges(4, [(0, 1), (1, 2), (2, 0), (1, 3)]) == [(1, 3)]",
            "assert find_graph_bridges(3, [(0, 1), (1, 2), (2, 0)]) == []",
            "assert find_graph_bridges(3, [(0, 1), (1, 2)]) == [(0, 1), (1, 2)]",
        ],
    ))

    items.append(task(
        "zero_sum_triplets", "train", "algorithms", "unique_zero_triplets",
        "Write `def unique_zero_triplets(nums: list[int]) -> list[tuple[int, int, int]]:` returning sorted unique `(a, b, c)` triples (`a <= b <= c`) from distinct indices that sum to 0. Return only Python code.",
        """
def unique_zero_triplets(nums: list[int]) -> list[tuple[int, int, int]]:
    arr = sorted(nums)
    n = len(arr)
    out = []
    for i in range(n - 2):
        if i > 0 and arr[i] == arr[i - 1]:
            continue
        lo, hi = i + 1, n - 1
        while lo < hi:
            s = arr[i] + arr[lo] + arr[hi]
            if s < 0:
                lo += 1
            elif s > 0:
                hi -= 1
            else:
                out.append((arr[i], arr[lo], arr[hi]))
                lo += 1
                hi -= 1
                while lo < hi and arr[lo] == arr[lo - 1]:
                    lo += 1
                while lo < hi and arr[hi] == arr[hi + 1]:
                    hi -= 1
    return out
""",
        [
            "assert unique_zero_triplets([-1, 0, 1, 2, -1, -4]) == [(-1, -1, 2), (-1, 0, 1)]",
            "assert unique_zero_triplets([1, 2, 3]) == []",
        ],
    ))

    items.append(task(
        "cycle_sort_min_swaps", "train", "algorithms", "min_swaps_to_sort",
        "Write `def min_swaps_to_sort(distinct_nums: list[int]) -> int:` returning the minimum number of arbitrary two-element swaps needed to sort a list of distinct integers ascending. Return only Python code.",
        """
def min_swaps_to_sort(distinct_nums: list[int]) -> int:
    indexed = sorted((val, idx) for idx, val in enumerate(distinct_nums))
    visited = [False] * len(distinct_nums)
    swaps = 0
    for i in range(len(distinct_nums)):
        if visited[i] or indexed[i][1] == i:
            continue
        cycle_len = 0
        j = i
        while not visited[j]:
            visited[j] = True
            j = indexed[j][1]
            cycle_len += 1
        swaps += cycle_len - 1
    return swaps
""",
        [
            "assert min_swaps_to_sort([4, 3, 2, 1]) == 2",
            "assert min_swaps_to_sort([1, 5, 4, 3, 2]) == 2",
            "assert min_swaps_to_sort([1, 2, 3]) == 0",
        ],
    ))

    items.append(task(
        "longest_mountain_len", "train", "algorithms", "longest_hill_span",
        "Write `def longest_hill_span(heights: list[int]) -> int:` returning the length of the longest contiguous slice of length >= 3 that strictly rises to a peak and then strictly falls. Return 0 if none exists. Return only Python code.",
        """
def longest_hill_span(heights: list[int]) -> int:
    n = len(heights)
    best = 0
    i = 1
    while i < n - 1:
        if heights[i - 1] < heights[i] > heights[i + 1]:
            left = i - 1
            while left > 0 and heights[left - 1] < heights[left]:
                left -= 1
            right = i + 1
            while right < n - 1 and heights[right] > heights[right + 1]:
                right += 1
            span = right - left + 1
            if span > best:
                best = span
            i = right + 1
        else:
            i += 1
    return best
""",
        [
            "assert longest_hill_span([2, 1, 4, 7, 3, 2, 5]) == 5",
            "assert longest_hill_span([2, 2, 2]) == 0",
            "assert longest_hill_span([1, 3, 2]) == 3",
        ],
    ))

    items.append(task(
        "quickselect_kth", "train", "algorithms", "kth_smallest_value",
        "Implement `def kth_smallest_value(nums: list[int], k: int) -> int:` returning the 0-indexed `k`-th smallest integer using median-of-three or deterministic partitioning without calling `sort()` or `sorted()`. Return only Python code.",
        """
def kth_smallest_value(nums: list[int], k: int) -> int:
    arr = nums[:]
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        pivot = arr[(lo + hi) // 2]
        lt, i, gt = lo, lo, hi
        while i <= gt:
            if arr[i] < pivot:
                arr[lt], arr[i] = arr[i], arr[lt]
                lt += 1
                i += 1
            elif arr[i] > pivot:
                arr[i], arr[gt] = arr[gt], arr[i]
                gt -= 1
            else:
                i += 1
        if k < lt:
            hi = lt - 1
        elif k > gt:
            lo = gt + 1
        else:
            return arr[k]
    raise IndexError("k out of range")
""",
        [
            "assert kth_smallest_value([7, 10, 4, 3, 20, 15], 2) == 7",
            "assert kth_smallest_value([5, 5, 1, 5, 2], 1) == 2",
            "assert kth_smallest_value([9], 0) == 9",
        ],
    ))

    items.append(task(
        "greedy_assign_tasks", "train", "algorithms", "max_tasks_satisfied",
        "Write `def max_tasks_satisfied(demands: list[int], capacities: list[int]) -> int:` where each worker `j` can handle at most one task `i` if `capacities[j] >= demands[i]`. Return the maximum tasks assignable. Return Python code only.",
        """
def max_tasks_satisfied(demands: list[int], capacities: list[int]) -> int:
    d_sorted = sorted(demands)
    c_sorted = sorted(capacities)
    i = j = 0
    while i < len(d_sorted) and j < len(c_sorted):
        if c_sorted[j] >= d_sorted[i]:
            i += 1
        j += 1
    return i
""",
        [
            "assert max_tasks_satisfied([3, 1, 2], [1, 2]) == 2",
            "assert max_tasks_satisfied([5, 6], [1, 2, 3]) == 0",
            "assert max_tasks_satisfied([], [4, 5]) == 0",
        ],
    ))

    items.append(task(
        "min_platforms_events", "train", "algorithms", "min_rooms_needed",
        "Implement `def min_rooms_needed(arrivals: list[int], departures: list[int]) -> int:` given equal-length lists of start and exclusive end timestamps (a room freed at `t` can host a start at `t`). Return the minimum rooms required. Return only Python code.",
        """
def min_rooms_needed(arrivals: list[int], departures: list[int]) -> int:
    starts = sorted(arrivals)
    ends = sorted(departures)
    i = j = active = peak = 0
    while i < len(starts):
        if starts[i] < ends[j]:
            active += 1
            if active > peak:
                peak = active
            i += 1
        else:
            active -= 1
            j += 1
    return peak
""",
        [
            "assert min_rooms_needed([10, 20, 30], [25, 30, 40]) == 2",
            "assert min_rooms_needed([1, 2, 3], [10, 10, 10]) == 3",
            "assert min_rooms_needed([], []) == 0",
        ],
    ))

    items.append(task(
        "cycle_detect_list_dag", "train", "algorithms", "has_directed_cycle",
        "Write `def has_directed_cycle(num_nodes: int, edges: list[tuple[int, int]]) -> bool:` using 3-color iterative or recursive DFS to return True iff the directed graph contains a cycle (including self-loops). Return Python code only.",
        """
def has_directed_cycle(num_nodes: int, edges: list[tuple[int, int]]) -> bool:
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        adj[u].append(v)
    state = [0] * num_nodes  # 0=unseen, 1=visiting, 2=done

    def dfs(u: int) -> bool:
        state[u] = 1
        for v in adj[u]:
            if state[v] == 1:
                return True
            if state[v] == 0 and dfs(v):
                return True
        state[u] = 2
        return False

    return any(state[i] == 0 and dfs(i) for i in range(num_nodes))
""",
        [
            "assert has_directed_cycle(3, [(0, 1), (1, 2), (2, 0)]) is True",
            "assert has_directed_cycle(3, [(0, 1), (1, 2)]) is False",
            "assert has_directed_cycle(2, [(1, 1)]) is True",
        ],
    ))

    items.append(task(
        "euler_path_check", "train", "algorithms", "can_walk_all_edges",
        "Implement `def can_walk_all_edges(n: int, edges: list[tuple[int, int]]) -> bool:` returning True iff a connected undirected multigraph (ignoring isolated vertices) admits an Eulerian trail visiting every edge exactly once. Empty `edges` returns True. Return only Python code.",
        """
def can_walk_all_edges(n: int, edges: list[tuple[int, int]]) -> bool:
    if not edges:
        return True
    adj: list[list[int]] = [[] for _ in range(n)]
    deg = [0] * n
    start = None
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
        deg[u] += 1
        deg[v] += 1
        start = u
    odd = sum(1 for d in deg if d % 2 == 1)
    if odd not in (0, 2):
        return False
    seen = {start}
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return all(deg[i] == 0 or i in seen for i in range(n))
""",
        [
            "assert can_walk_all_edges(4, [(0, 1), (1, 2), (2, 3), (3, 0)]) is True",
            "assert can_walk_all_edges(4, [(0, 1), (0, 2), (0, 3), (1, 2)]) is True",
            "assert can_walk_all_edges(4, [(0, 1), (2, 3)]) is False",
            "assert can_walk_all_edges(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]) is False",
        ],
    ))

    items.append(task(
        "h_index_score", "train", "algorithms", "compute_h_index",
        "Write `def compute_h_index(citations: list[int]) -> int:` returning the largest integer `h` such that at least `h` items have count `>= h`. Runs in O(n) time using counting buckets. Return Python code only.",
        """
def compute_h_index(citations: list[int]) -> int:
    n = len(citations)
    buckets = [0] * (n + 1)
    for c in citations:
        idx = n if c >= n else max(0, c)
        buckets[idx] += 1
    running = 0
    for h in range(n, -1, -1):
        running += buckets[h]
        if running >= h:
            return h
    return 0
""",
        [
            "assert compute_h_index([3, 0, 6, 1, 5]) == 3",
            "assert compute_h_index([1, 3, 1]) == 1",
            "assert compute_h_index([]) == 0",
        ],
    ))

    items.append(task(
        "gas_station_circuit", "train", "algorithms", "circular_trip_start",
        "Write `def circular_trip_start(gain: list[int], cost: list[int]) -> int:` returning the smallest starting index `0..n-1` from which a circular tour succeeds (tank starts at 0 and must never go below 0), or `-1` if impossible. Return only Python code.",
        """
def circular_trip_start(gain: list[int], cost: list[int]) -> int:
    if sum(gain) < sum(cost):
        return -1
    tank = 0
    start = 0
    for idx in range(len(gain)):
        tank += gain[idx] - cost[idx]
        if tank < 0:
            start = idx + 1
            tank = 0
    return start if start < len(gain) else -1
""",
        [
            "assert circular_trip_start([1, 2, 3, 4, 5], [3, 4, 5, 1, 2]) == 3",
            "assert circular_trip_start([2, 3, 4], [3, 4, 3]) == -1",
        ],
    ))

    items.append(task(
        "jump_reach_steps", "train", "algorithms", "min_hops_to_end",
        "Implement `def min_hops_to_end(max_jump: list[int]) -> int:` returning the minimum hops from index 0 to index `len(max_jump) - 1`, or `-1` if unreachable. Assume length >= 1. Return only Python code.",
        """
def min_hops_to_end(max_jump: list[int]) -> int:
    n = len(max_jump)
    if n <= 1:
        return 0
    hops = 0
    cur_end = 0
    farthest = 0
    for i in range(n - 1):
        if i + max_jump[i] > farthest:
            farthest = i + max_jump[i]
        if i == cur_end:
            if farthest <= i:
                return -1
            hops += 1
            cur_end = farthest
            if cur_end >= n - 1:
                return hops
    return hops if cur_end >= n - 1 else -1
""",
        [
            "assert min_hops_to_end([2, 3, 1, 1, 4]) == 2",
            "assert min_hops_to_end([1, 0, 2]) == -1",
            "assert min_hops_to_end([0]) == 0",
        ],
    ))

    items.append(task(
        "stable_radix_free_bucket", "train", "algorithms", "frequency_descending_order",
        "Write `def frequency_descending_order(nums: list[int]) -> list[int]:` sorting items by descending occurrence count, breaking ties by smaller numeric value first. Return only Python code.",
        """
def frequency_descending_order(nums: list[int]) -> list[int]:
    counts: dict[int, int] = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    return sorted(nums, key=lambda x: (-counts[x], x))
""",
        [
            "assert frequency_descending_order([4, 2, 4, 1, 2, 3]) == [2, 2, 4, 4, 1, 3]",
            "assert frequency_descending_order([]) == []",
        ],
    ))

    items.append(task(
        "search_rotated_free_mountain", "train", "algorithms", "find_in_bitonic",
        "Write `def find_in_bitonic(arr: list[int], target: int) -> int:` returning the smallest index of `target` in a strictly bitonic list (strictly rising then strictly falling), or `-1` if absent. Use O(log n) steps. Return only Python code.",
        """
def find_in_bitonic(arr: list[int], target: int) -> int:
    if not arr:
        return -1
    lo, hi = 0, len(arr) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < arr[mid + 1]:
            lo = mid + 1
        else:
            hi = mid
    peak = lo

    def search_asc(l: int, r: int) -> int:
        while l <= r:
            m = (l + r) // 2
            if arr[m] == target:
                return m
            if arr[m] < target:
                l = m + 1
            else:
                r = m - 1
        return -1

    def search_desc(l: int, r: int) -> int:
        while l <= r:
            m = (l + r) // 2
            if arr[m] == target:
                return m
            if arr[m] > target:
                l = m + 1
            else:
                r = m - 1
        return -1

    ans = search_asc(0, peak)
    return ans if ans != -1 else search_desc(peak + 1, len(arr) - 1)
""",
        [
            "assert find_in_bitonic([1, 3, 8, 12, 4, 2], 4) == 4",
            "assert find_in_bitonic([1, 5, 9, 5, 1], 5) == 1",
            "assert find_in_bitonic([1, 5, 2], 7) == -1",
        ],
    ))

    items.append(task(
        "boyer_moore_one_third", "train", "algorithms", "plurality_over_third",
        "Write `def plurality_over_third(nums: list[int]) -> list[int]:` returning all distinct elements appearing strictly more than `len(nums) // 3` times, sorted ascending, in O(n) time and O(1) extra space. Return only Python code.",
        """
def plurality_over_third(nums: list[int]) -> list[int]:
    c1 = c2 = None
    v1 = v2 = 0
    for x in nums:
        if x == c1:
            v1 += 1
        elif x == c2:
            v2 += 1
        elif v1 == 0:
            c1, v1 = x, 1
        elif v2 == 0:
            c2, v2 = x, 1
        else:
            v1 -= 1
            v2 -= 1
    limit = len(nums) // 3
    out = []
    for cand in (c1, c2):
        if cand is not None and cand not in out and sum(1 for x in nums if x == cand) > limit:
            out.append(cand)
    out.sort()
    return out
""",
        [
            "assert plurality_over_third([3, 2, 3]) == [3]",
            "assert plurality_over_third([1, 1, 1, 3, 3, 2, 2, 2]) == [1, 2]",
            "assert plurality_over_third([1, 2, 3]) == []",
        ],
    ))

    items.append(task(
        "max_gap_sorted_diffs", "train", "algorithms", "largest_sorted_gap",
        "Implement `def largest_sorted_gap(nums: list[int]) -> int:` returning the maximum difference between successive values when `nums` is placed in sorted order. Return 0 if `len(nums) < 2`. Return Python code only.",
        """
def largest_sorted_gap(nums: list[int]) -> int:
    if len(nums) < 2:
        return 0
    ordered = sorted(nums)
    best = 0
    for i in range(1, len(ordered)):
        gap = ordered[i] - ordered[i - 1]
        if gap > best:
            best = gap
    return best
""",
        [
            "assert largest_sorted_gap([3, 6, 9, 1]) == 3",
            "assert largest_sorted_gap([10]) == 0",
        ],
    ))

    items.append(task(
        "reach_sink_nodes", "train", "algorithms", "eventual_safe_nodes",
        "Write `def eventual_safe_nodes(graph: list[list[int]]) -> list[int]:` given adjacency lists `graph[u]` for directed nodes `0..n-1`. A node is safe if every path starting there eventually reaches a terminal node (out-degree 0) without entering a cycle. Return sorted safe node indices. Return only Python code.",
        """
def eventual_safe_nodes(graph: list[list[int]]) -> list[int]:
    n = len(graph)
    state = [0] * n  # 0=unvisited, 1=active, 2=safe

    def safe(u: int) -> bool:
        if state[u] != 0:
            return state[u] == 2
        state[u] = 1
        for v in graph[u]:
            if not safe(v):
                return False
        state[u] = 2
        return True

    return [i for i in range(n) if safe(i)]
""",
        [
            "assert eventual_safe_nodes([[1, 2], [2, 3], [5], [0], [5], [], []]) == [2, 4, 5, 6]",
            "assert eventual_safe_nodes([[1], [0]]) == []",
        ],
    ))

    items.append(task(
        "greedy_water_tank", "train", "algorithms", "max_vessel_area",
        "Write `def max_vessel_area(heights: list[int]) -> int:` where vertical walls at index `i` have height `heights[i]`. Return the maximum area `min(heights[i], heights[j]) * (j - i)` formed by two walls `i < j`. Runs in O(n). Return Python code only.",
        """
def max_vessel_area(heights: list[int]) -> int:
    lo = 0
    hi = len(heights) - 1
    best = 0
    while lo < hi:
        h = heights[lo] if heights[lo] < heights[hi] else heights[hi]
        area = h * (hi - lo)
        if area > best:
            best = area
        if heights[lo] <= heights[hi]:
            lo += 1
        else:
            hi -= 1
    return best
""",
        [
            "assert max_vessel_area([1, 8, 6, 2, 5, 4, 8, 3, 7]) == 49",
            "assert max_vessel_area([1, 1]) == 1",
        ],
    ))

    # ALGORITHMS DEV (4)
    items.append(task(
        "scc_kosaraju_dev", "dev", "algorithms", "count_strongly_connected",
        "Write `def count_strongly_connected(n: int, edges: list[tuple[int, int]]) -> int:` returning the number of strongly connected components in a directed graph on `0..n-1`. Return only Python code.",
        """
def count_strongly_connected(n: int, edges: list[tuple[int, int]]) -> int:
    fwd: list[list[int]] = [[] for _ in range(n)]
    rev: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        fwd[u].append(v)
        rev[v].append(u)
    seen = [False] * n
    order = []
    for start in range(n):
        if seen[start]:
            continue
        stack = [(start, 0)]
        seen[start] = True
        while stack:
            node, idx = stack[-1]
            if idx < len(fwd[node]):
                stack[-1] = (node, idx + 1)
                nxt = fwd[node][idx]
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append((nxt, 0))
            else:
                stack.pop()
                order.append(node)
    comp_seen = [False] * n
    count = 0
    for root in reversed(order):
        if comp_seen[root]:
            continue
        count += 1
        comp_seen[root] = True
        dfs = [root]
        while dfs:
            cur = dfs.pop()
            for nb in rev[cur]:
                if not comp_seen[nb]:
                    comp_seen[nb] = True
                    dfs.append(nb)
    return count
""",
        [
            "assert count_strongly_connected(5, [(0, 1), (1, 2), (2, 0), (1, 3), (3, 4)]) == 3",
            "assert count_strongly_connected(3, [(0, 1), (1, 2), (2, 0)]) == 1",
            "assert count_strongly_connected(0, []) == 0",
        ],
    ))

    items.append(task(
        "bellman_free_dag_longest", "dev", "algorithms", "longest_dag_weight",
        "Implement `def longest_dag_weight(n: int, weighted_edges: list[tuple[int, int, int]]) -> int:` where `(u, v, w)` is a directed edge with weight `w` in a DAG on `0..n-1`. Return the maximum total weight of any directed path (0 if `n == 0` or single-node path). Return only Python code.",
        """
def longest_dag_weight(n: int, weighted_edges: list[tuple[int, int, int]]) -> int:
    if n == 0:
        return 0
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v, w in weighted_edges:
        adj[u].append((v, w))
        indeg[v] += 1
    q = [i for i in range(n) if indeg[i] == 0]
    order = []
    idx = 0
    while idx < len(q):
        u = q[idx]
        idx += 1
        order.append(u)
        for v, _ in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    best_at = [0] * n
    for u in order:
        for v, w in adj[u]:
            cand = best_at[u] + w
            if cand > best_at[v]:
                best_at[v] = cand
    return max(best_at)
""",
        [
            "assert longest_dag_weight(4, [(0, 1, 3), (0, 2, 2), (2, 3, 5), (1, 3, 1)]) == 7",
            "assert longest_dag_weight(3, []) == 0",
        ],
    ))

    items.append(task(
        "find_repeated_floyd_dev", "dev", "algorithms", "find_repeated_marker",
        "Write `def find_repeated_marker(nums: list[int]) -> int:` given `n + 1` integers each in `[1, n]` where at least one value appears more than once. Find one repeated integer in O(n) time and O(1) extra space without modifying `nums`. Return Python code only.",
        """
def find_repeated_marker(nums: list[int]) -> int:
    slow = nums[0]
    fast = nums[0]
    while True:
        slow = nums[slow]
        fast = nums[nums[fast]]
        if slow == fast:
            break
    ptr = nums[0]
    while ptr != slow:
        ptr = nums[ptr]
        slow = nums[slow]
    return ptr
""",
        [
            "assert find_repeated_marker([1, 3, 4, 2, 2]) == 2",
            "assert find_repeated_marker([3, 1, 3, 4, 2]) == 3",
        ],
    ))

    items.append(task(
        "lis_patience_dev", "dev", "algorithms", "longest_increasing_len",
        "Write `def longest_increasing_len(nums: list[int]) -> int:` returning the length of the longest strictly increasing (not necessarily contiguous) selection of elements in `nums` in O(n log n) time. Return only Python code.",
        """
import bisect

def longest_increasing_len(nums: list[int]) -> int:
    tails: list[int] = []
    for x in nums:
        pos = bisect.bisect_left(tails, x)
        if pos == len(tails):
            tails.append(x)
        else:
            tails[pos] = x
    return len(tails)
""",
        [
            "assert longest_increasing_len([10, 9, 2, 5, 3, 7, 101, 18]) == 4",
            "assert longest_increasing_len([7, 7, 7]) == 1",
            "assert longest_increasing_len([]) == 0",
        ],
    ))

    # =========================================================================
    # DATA STRUCTURES (28 train + 4 dev)
    # =========================================================================
    items.append(task(
        "min_stack_ds", "train", "data_structures", "MinTrackStack",
        "Implement a class `MinTrackStack` supporting `push(x: int)`, `pop() -> int`, `top() -> int`, and `current_min() -> int`, all in O(1) time. Raise `IndexError` on empty `pop`/`top`/`current_min`. Return only Python code.",
        """
class MinTrackStack:
    def __init__(self) -> None:
        self._items: list[int] = []
        self._mins: list[int] = []

    def push(self, x: int) -> None:
        self._items.append(x)
        m = x if not self._mins or x <= self._mins[-1] else self._mins[-1]
        self._mins.append(m)

    def pop(self) -> int:
        if not self._items:
            raise IndexError("empty stack")
        self._mins.pop()
        return self._items.pop()

    def top(self) -> int:
        if not self._items:
            raise IndexError("empty stack")
        return self._items[-1]

    def current_min(self) -> int:
        if not self._mins:
            raise IndexError("empty stack")
        return self._mins[-1]
""",
        [
            "s = MinTrackStack(); s.push(5); s.push(2); s.push(4); assert s.current_min() == 2; assert s.pop() == 4; assert s.pop() == 2; assert s.current_min() == 5",
        ],
    ))

    items.append(task(
        "max_stack_ds", "train", "data_structures", "MaxTrackStack",
        "Write a Python class `MaxTrackStack` with `push(val: int)`, `pop() -> int`, `peek() -> int`, and `current_max() -> int` in O(1) time. Return only Python code.",
        """
class MaxTrackStack:
    def __init__(self) -> None:
        self._vals: list[int] = []
        self._maxs: list[int] = []

    def push(self, val: int) -> None:
        self._vals.append(val)
        hi = val if not self._maxs or val >= self._maxs[-1] else self._maxs[-1]
        self._maxs.append(hi)

    def pop(self) -> int:
        self._maxs.pop()
        return self._vals.pop()

    def peek(self) -> int:
        return self._vals[-1]

    def current_max(self) -> int:
        return self._maxs[-1]
""",
        [
            "m = MaxTrackStack(); m.push(3); m.push(9); m.push(6); assert m.current_max() == 9; assert m.pop() == 6; assert m.pop() == 9; assert m.current_max() == 3",
        ],
    ))

    items.append(task(
        "queue_two_stacks", "train", "data_structures", "TwoStackFifo",
        "Implement `class TwoStackFifo` simulating a FIFO queue using two internal Python lists (`push(x)`, `pop_front() -> int`, `peek_front() -> int`, `is_empty() -> bool`) with amortized O(1) operations. Return only Python code.",
        """
class TwoStackFifo:
    def __init__(self) -> None:
        self._inbox: list[int] = []
        self._outbox: list[int] = []

    def _shift(self) -> None:
        if not self._outbox:
            while self._inbox:
                self._outbox.append(self._inbox.pop())

    def push(self, x: int) -> None:
        self._inbox.append(x)

    def pop_front(self) -> int:
        self._shift()
        return self._outbox.pop()

    def peek_front(self) -> int:
        self._shift()
        return self._outbox[-1]

    def is_empty(self) -> bool:
        return not self._inbox and not self._outbox
""",
        [
            "q = TwoStackFifo(); assert q.is_empty(); q.push(1); q.push(2); assert q.peek_front() == 1; q.push(3); assert q.pop_front() == 1; assert q.pop_front() == 2; assert q.pop_front() == 3; assert q.is_empty()",
        ],
    ))

    items.append(task(
        "fenwick_prefix_sum", "train", "data_structures", "FenwickRangeSum",
        "Implement a Fenwick tree class `FenwickRangeSum(size: int)` supporting 0-based `add(idx: int, delta: int)`, `prefix_sum(end_exclusive: int) -> int`, and `range_sum(left: int, right_exclusive: int) -> int`. Return Python code only.",
        """
class FenwickRangeSum:
    def __init__(self, size: int) -> None:
        self.size = size
        self._tree = [0] * (size + 1)

    def add(self, idx: int, delta: int) -> None:
        i = idx + 1
        while i <= self.size:
            self._tree[i] += delta
            i += i & -i

    def prefix_sum(self, end_exclusive: int) -> int:
        total = 0
        i = end_exclusive
        while i > 0:
            total += self._tree[i]
            i -= i & -i
        return total

    def range_sum(self, left: int, right_exclusive: int) -> int:
        if right_exclusive <= left:
            return 0
        return self.prefix_sum(right_exclusive) - self.prefix_sum(left)
""",
        [
            "fw = FenwickRangeSum(5); fw.add(1, 4); fw.add(3, 7); fw.add(1, 2); assert fw.prefix_sum(4) == 13; assert fw.range_sum(1, 3) == 6; assert fw.range_sum(2, 2) == 0",
        ],
    ))

    items.append(task(
        "segment_tree_max", "train", "data_structures", "RangeMaxIndex",
        "Write a class `RangeMaxIndex(values: list[int])` using an iterative segment tree to support `update(idx: int, value: int)` and `query_max(left: int, right_exclusive: int) -> int` in O(log n) time. Return only Python code.",
        """
class RangeMaxIndex:
    def __init__(self, values: list[int]) -> None:
        self.n = len(values)
        self._tree = [0] * (2 * self.n)
        for i, v in enumerate(values):
            self._tree[self.n + i] = v
        for i in range(self.n - 1, 0, -1):
            a, b = self._tree[2 * i], self._tree[2 * i + 1]
            self._tree[i] = a if a >= b else b

    def update(self, idx: int, value: int) -> None:
        pos = self.n + idx
        self._tree[pos] = value
        pos //= 2
        while pos >= 1:
            a, b = self._tree[2 * pos], self._tree[2 * pos + 1]
            self._tree[pos] = a if a >= b else b
            pos //= 2

    def query_max(self, left: int, right_exclusive: int) -> int:
        if left >= right_exclusive:
            raise ValueError("empty range")
        l = left + self.n
        r = right_exclusive + self.n
        best = None
        while l < r:
            if l & 1:
                v = self._tree[l]
                best = v if best is None or v > best else best
                l += 1
            if r & 1:
                r -= 1
                v = self._tree[r]
                best = v if best is None or v > best else best
            l //= 2
            r //= 2
        return best
""",
        [
            "rm = RangeMaxIndex([2, 8, 3, 9, 4]); assert rm.query_max(0, 3) == 8; rm.update(2, 15); assert rm.query_max(0, 4) == 15",
        ],
    ))

    items.append(task(
        "prefix_trie_counter", "train", "data_structures", "WordPrefixTrie",
        "Implement `class WordPrefixTrie` supporting `insert(word: str)`, `erase(word: str) -> bool` (removes one occurrence if present and returns True, else False), `count_exact(word: str) -> int`, and `count_prefix(prefix: str) -> int`. Return Python code only.",
        """
class WordPrefixTrie:
    def __init__(self) -> None:
        self._root = {"pass": 0, "end": 0, "next": {}}

    def insert(self, word: str) -> None:
        node = self._root
        node["pass"] += 1
        for ch in word:
            nxt = node["next"].get(ch)
            if nxt is None:
                nxt = {"pass": 0, "end": 0, "next": {}}
                node["next"][ch] = nxt
            node = nxt
            node["pass"] += 1
        node["end"] += 1

    def count_exact(self, word: str) -> int:
        node = self._root
        for ch in word:
            node = node["next"].get(ch)
            if node is None:
                return 0
        return node["end"]

    def count_prefix(self, prefix: str) -> int:
        node = self._root
        for ch in prefix:
            node = node["next"].get(ch)
            if node is None:
                return 0
        return node["pass"]

    def erase(self, word: str) -> bool:
        if self.count_exact(word) == 0:
            return False
        node = self._root
        node["pass"] -= 1
        for ch in word:
            nxt = node["next"][ch]
            nxt["pass"] -= 1
            if nxt["pass"] == 0:
                del node["next"][ch]
                return True
            node = nxt
        node["end"] -= 1
        return True
""",
        [
            "t = WordPrefixTrie(); t.insert('apple'); t.insert('app'); t.insert('app'); assert t.count_prefix('app') == 3; assert t.count_exact('app') == 2; assert t.erase('app') is True; assert t.count_exact('app') == 1; assert t.erase('nope') is False",
        ],
    ))

    items.append(task(
        "bimap_ds", "train", "data_structures", "BijectiveMap",
        "Write `class BijectiveMap` maintaining a 1-to-1 bijection between keys and values: `bind(k, v)` overwrites any prior associations involving `k` or `v`, `get_val(k, default=None)`, `get_key(v, default=None)`, `remove_key(k)`, and `__len__()`. Return Python code only.",
        """
class BijectiveMap:
    def __init__(self) -> None:
        self._fwd: dict = {}
        self._rev: dict = {}

    def bind(self, key, val) -> None:
        if key in self._fwd:
            del self._rev[self._fwd[key]]
        if val in self._rev:
            del self._fwd[self._rev[val]]
        self._fwd[key] = val
        self._rev[val] = key

    def get_val(self, key, default=None):
        return self._fwd.get(key, default)

    def get_key(self, val, default=None):
        return self._rev.get(val, default)

    def remove_key(self, key) -> bool:
        if key not in self._fwd:
            return False
        val = self._fwd.pop(key)
        del self._rev[val]
        return True

    def __len__(self) -> int:
        return len(self._fwd)
""",
        [
            "bm = BijectiveMap(); bm.bind('a', 1); bm.bind('b', 2); bm.bind('a', 2); assert len(bm) == 1; assert bm.get_val('b') is None; assert bm.get_key(2) == 'a'",
        ],
    ))

    items.append(task(
        "sorted_bag_ds", "train", "data_structures", "OrderedBag",
        "Write `class OrderedBag` backed by a sorted list (`bisect`) supporting `add(x: int)`, `discard_one(x: int) -> bool`, `count_lt(x: int) -> int`, `kth(k: int) -> int`, and `__len__()`. Return only Python code.",
        """
import bisect

class OrderedBag:
    def __init__(self) -> None:
        self._data: list[int] = []

    def add(self, x: int) -> None:
        bisect.insort(self._data, x)

    def discard_one(self, x: int) -> bool:
        pos = bisect.bisect_left(self._data, x)
        if pos < len(self._data) and self._data[pos] == x:
            self._data.pop(pos)
            return True
        return False

    def count_lt(self, x: int) -> int:
        return bisect.bisect_left(self._data, x)

    def kth(self, k: int) -> int:
        return self._data[k]

    def __len__(self) -> int:
        return len(self._data)
""",
        [
            "b = OrderedBag(); b.add(5); b.add(2); b.add(5); b.add(8); assert b.count_lt(5) == 1; assert b.kth(2) == 5; assert b.discard_one(5) is True; assert len(b) == 3",
        ],
    ))

    items.append(task(
        "disjoint_set_sizes", "train", "data_structures", "UnionSizeTracker",
        "Implement `class UnionSizeTracker(n: int)` supporting `merge(a: int, b: int) -> int` (merges sets containing `a` and `b` and returns the new component size), `component_size(x: int) -> int`, and `same_set(a: int, b: int) -> bool`. Return Python code only.",
        """
class UnionSizeTracker:
    def __init__(self, n: int) -> None:
        self._parent = list(range(n))
        self._size = [1] * n

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def merge(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return self._size[ra]
        if self._size[ra] < self._size[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._size[ra] += self._size[rb]
        return self._size[ra]

    def component_size(self, x: int) -> int:
        return self._size[self.find(x)]

    def same_set(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)
""",
        [
            "u = UnionSizeTracker(4); assert u.merge(0, 1) == 2; assert u.merge(2, 3) == 2; assert u.merge(1, 3) == 4; assert u.same_set(0, 2); assert u.component_size(2) == 4",
        ],
    ))

    items.append(task(
        "freq_tracker_ds", "train", "data_structures", "FrequencyBoard",
        "Implement `class FrequencyBoard` tracking integer occurrences with `add(x: int)`, `remove_one(x: int) -> bool`, `has_frequency(freq: int) -> bool`, and `freq_of(x: int) -> int` in O(1) per call. Return Python code only.",
        """
class FrequencyBoard:
    def __init__(self) -> None:
        self._counts: dict[int, int] = {}
        self._freq_of_freq: dict[int, int] = {}

    def add(self, x: int) -> None:
        old = self._counts.get(x, 0)
        new = old + 1
        self._counts[x] = new
        if old > 0:
            self._freq_of_freq[old] -= 1
        self._freq_of_freq[new] = self._freq_of_freq.get(new, 0) + 1

    def remove_one(self, x: int) -> bool:
        old = self._counts.get(x, 0)
        if old == 0:
            return False
        self._freq_of_freq[old] -= 1
        new = old - 1
        if new == 0:
            del self._counts[x]
        else:
            self._counts[x] = new
            self._freq_of_freq[new] = self._freq_of_freq.get(new, 0) + 1
        return True

    def has_frequency(self, freq: int) -> bool:
        return self._freq_of_freq.get(freq, 0) > 0

    def freq_of(self, x: int) -> int:
        return self._counts.get(x, 0)
""",
        [
            "fb = FrequencyBoard(); fb.add(3); fb.add(3); assert fb.has_frequency(2); assert fb.remove_one(3) is True; assert not fb.has_frequency(2); assert fb.has_frequency(1)",
        ],
    ))

    items.append(task(
        "bounded_fifo_tape", "train", "data_structures", "FixedCapacityQueue",
        "Write `class FixedCapacityQueue(capacity: int)` implementing a circular FIFO array without `collections.deque`. Methods: `push_back(val) -> bool` (returns False when full), `pop_front()` (raises `IndexError` when empty), `items() -> list`, and `is_full() -> bool`. Return Python code only.",
        """
class FixedCapacityQueue:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._cap = capacity
        self._buf = [None] * capacity
        self._head = 0
        self._len = 0

    def is_full(self) -> bool:
        return self._len == self._cap

    def push_back(self, val) -> bool:
        if self._len == self._cap:
            return False
        tail = (self._head + self._len) % self._cap
        self._buf[tail] = val
        self._len += 1
        return True

    def pop_front(self):
        if self._len == 0:
            raise IndexError("queue is empty")
        val = self._buf[self._head]
        self._buf[self._head] = None
        self._head = (self._head + 1) % self._cap
        self._len -= 1
        return val

    def items(self) -> list:
        return [self._buf[(self._head + i) % self._cap] for i in range(self._len)]
""",
        [
            "q = FixedCapacityQueue(2); assert q.push_back('a'); assert q.push_back('b'); assert not q.push_back('c'); assert q.pop_front() == 'a'; assert q.push_back('c'); assert q.items() == ['b', 'c']",
        ],
    ))

    items.append(task(
        "bloom_free_lru_lfu_like", "train", "data_structures", "RecentEvictionMap",
        "Implement `class RecentEvictionMap(capacity: int)` supporting O(1) `get(key)` (returns value or `-1` if missing) and `put(key, value)` that evicts the least-recently-used key when inserting into a full map. Return only Python code.",
        """
from collections import OrderedDict

class RecentEvictionMap:
    def __init__(self, capacity: int) -> None:
        self._cap = max(0, capacity)
        self._od: OrderedDict = OrderedDict()

    def get(self, key):
        if key not in self._od:
            return -1
        self._od.move_to_end(key)
        return self._od[key]

    def put(self, key, value) -> None:
        if self._cap == 0:
            return
        if key in self._od:
            self._od.move_to_end(key)
        self._od[key] = value
        if len(self._od) > self._cap:
            self._od.popitem(last=False)
""",
        [
            "c = RecentEvictionMap(2); c.put('x', 10); c.put('y', 20); assert c.get('x') == 10; c.put('z', 30); assert c.get('y') == -1; assert c.get('z') == 30",
        ],
    ))

    items.append(task(
        "bloom_bitarray_set", "train", "data_structures", "IntBitSet",
        "Implement `class IntBitSet` storing non-negative integers in a Python `int` bitmask with `add(n: int)`, `discard(n: int)`, `contains(n: int) -> bool`, `union(other: IntBitSet) -> IntBitSet`, and `to_list() -> list[int]` (sorted ascending). Return only Python code.",
        """
class IntBitSet:
    def __init__(self, mask: int = 0) -> None:
        self._mask = mask

    def add(self, n: int) -> None:
        if n < 0:
            raise ValueError("nonnegative integers only")
        self._mask |= 1 << n

    def discard(self, n: int) -> None:
        if n >= 0:
            self._mask &= ~(1 << n)

    def contains(self, n: int) -> bool:
        return n >= 0 and bool((self._mask >> n) & 1)

    def union(self, other: "IntBitSet") -> "IntBitSet":
        return IntBitSet(self._mask | other._mask)

    def to_list(self) -> list[int]:
        out = []
        m = self._mask
        idx = 0
        while m:
            if m & 1:
                out.append(idx)
            m >>= 1
            idx += 1
        return out
""",
        [
            "a = IntBitSet(); a.add(4); a.add(1); b = IntBitSet(); b.add(2); b.add(4); assert a.union(b).to_list() == [1, 2, 4]; a.discard(1); assert not a.contains(1)",
        ],
    ))

    items.append(task(
        "undo_text_cursor", "train", "data_structures", "CursorEditor",
        "Write `class CursorEditor` managing text around a cursor: `append_text(s: str)` adds at cursor and moves cursor to end of insertion, `backspace(k: int) -> str` deletes up to `k` chars left of cursor and returns deleted slice, `move_left(k: int) -> str` and `move_right(k: int) -> str` shift cursor and return up to last 10 chars left of cursor. Return Python code only.",
        """
class CursorEditor:
    def __init__(self) -> None:
        self._left: list[str] = []
        self._right: list[str] = []

    def append_text(self, s: str) -> None:
        self._left.extend(s)

    def backspace(self, k: int) -> str:
        removed = []
        for _ in range(min(k, len(self._left))):
            removed.append(self._left.pop())
        removed.reverse()
        return "".join(removed)

    def _window_left(self) -> str:
        return "".join(self._left[-10:])

    def move_left(self, k: int) -> str:
        for _ in range(min(k, len(self._left))):
            self._right.append(self._left.pop())
        return self._window_left()

    def move_right(self, k: int) -> str:
        for _ in range(min(k, len(self._right))):
            self._left.append(self._right.pop())
        return self._window_left()

    def text(self) -> str:
        return "".join(self._left) + "".join(reversed(self._right))
""",
        [
            "ed = CursorEditor(); ed.append_text('hello'); assert ed.move_left(2) == 'hel'; ed.append_text('XY'); assert ed.text() == 'helXYlo'; assert ed.backspace(2) == 'XY'; assert ed.move_right(2) == 'hello'",
        ],
    ))

    items.append(task(
        "lfu_frequency_cache", "train", "data_structures", "LeastFrequentCache",
        "Implement `class LeastFrequentCache(capacity: int)` with `get(key: int) -> int` (`-1` if absent) and `put(key: int, val: int)` evicting the least-frequently-used entry (breaking ties by least-recently-used). Runs in O(1). Return only Python code.",
        """
from collections import OrderedDict, defaultdict

class LeastFrequentCache:
    def __init__(self, capacity: int) -> None:
        self._cap = capacity
        self._vals: dict[int, int] = {}
        self._freqs: dict[int, int] = {}
        self._groups: dict[int, OrderedDict] = defaultdict(OrderedDict)
        self._min_freq = 0

    def _touch(self, key: int) -> None:
        f = self._freqs[key]
        del self._groups[f][key]
        if not self._groups[f]:
            del self._groups[f]
            if self._min_freq == f:
                self._min_freq += 1
        nf = f + 1
        self._freqs[key] = nf
        self._groups[nf][key] = None

    def get(self, key: int) -> int:
        if key not in self._vals:
            return -1
        self._touch(key)
        return self._vals[key]

    def put(self, key: int, val: int) -> None:
        if self._cap <= 0:
            return
        if key in self._vals:
            self._vals[key] = val
            self._touch(key)
            return
        if len(self._vals) == self._cap:
            evict_k, _ = self._groups[self._min_freq].popitem(last=False)
            if not self._groups[self._min_freq]:
                del self._groups[self._min_freq]
            del self._vals[evict_k]
            del self._freqs[evict_k]
        self._vals[key] = val
        self._freqs[key] = 1
        self._groups[1][key] = None
        self._min_freq = 1
""",
        [
            "c = LeastFrequentCache(2); c.put(1, 10); c.put(2, 20); assert c.get(1) == 10; c.put(3, 30); assert c.get(2) == -1; assert c.get(3) == 30",
        ],
    ))

    items.append(task(
        "nested_flat_iter", "train", "data_structures", "RecursiveListStepper",
        "Write `class RecursiveListStepper(nested: list)` supporting `has_next() -> bool` and `next_int() -> int` over an arbitrarily nested list of integers and sublists, yielding integers left-to-right lazily using a stack. Return only Python code.",
        """
class RecursiveListStepper:
    def __init__(self, nested: list) -> None:
        self._stack = list(reversed(nested))

    def _advance(self) -> None:
        while self._stack and isinstance(self._stack[-1], list):
            top = self._stack.pop()
            for item in reversed(top):
                self._stack.append(item)

    def has_next(self) -> bool:
        self._advance()
        return bool(self._stack)

    def next_int(self) -> int:
        if not self.has_next():
            raise StopIteration
        return self._stack.pop()
""",
        [
            "it = RecursiveListStepper([[1, [2, []]], 3, [[4], 5]]); out = []; \nwhile it.has_next(): out.append(it.next_int())\nassert out == [1, 2, 3, 4, 5]",
        ],
    ))

    items.append(task(
        "priority_scheduler_ds", "train", "data_structures", "PriorityTicketQueue",
        "Implement `class PriorityTicketQueue` where `enqueue_ticket` is avoided—instead provide `submit(ticket_id: str, urgency: int)`, `pop_next() -> str | None` returning the highest `urgency` ticket (tie-breaking by earliest submission), and `pending() -> int`. Return Python code only.",
        """
import heapq

class PriorityTicketQueue:
    def __init__(self) -> None:
        self._seq = 0
        self._pq: list[tuple[int, int, str]] = []

    def submit(self, ticket_id: str, urgency: int) -> None:
        heapq.heappush(self._pq, (-urgency, self._seq, ticket_id))
        self._seq += 1

    def pop_next(self) -> str | None:
        if not self._pq:
            return None
        return heapq.heappop(self._pq)[2]

    def pending(self) -> int:
        return len(self._pq)
""",
        [
            "q = PriorityTicketQueue(); q.submit('t1', 2); q.submit('t2', 5); q.submit('t3', 5); assert q.pop_next() == 't2'; assert q.pop_next() == 't3'; assert q.pop_next() == 't1'; assert q.pop_next() is None",
        ],
    ))

    items.append(task(
        "doubly_linked_deque", "train", "data_structures", "DoublyLinkedTape",
        "Write `class DoublyLinkedTape` using custom node links (not `collections.deque` or `list` indexing) supporting `push_left(v)`, `push_right(v)`, `pop_left()`, `pop_right()`, and `to_list() -> list`. Raise `IndexError` when popping empty. Return Python code only.",
        """
class _LinkNode:
    __slots__ = ("val", "prev", "next")

    def __init__(self, val) -> None:
        self.val = val
        self.prev = None
        self.next = None


class DoublyLinkedTape:
    def __init__(self) -> None:
        self._head = None
        self._tail = None

    def push_left(self, val) -> None:
        node = _LinkNode(val)
        if self._head is None:
            self._head = self._tail = node
        else:
            node.next = self._head
            self._head.prev = node
            self._head = node

    def push_right(self, val) -> None:
        node = _LinkNode(val)
        if self._tail is None:
            self._head = self._tail = node
        else:
            node.prev = self._tail
            self._tail.next = node
            self._tail = node

    def pop_left(self):
        if self._head is None:
            raise IndexError("empty")
        val = self._head.val
        self._head = self._head.next
        if self._head is None:
            self._tail = None
        else:
            self._head.prev = None
        return val

    def pop_right(self):
        if self._tail is None:
            raise IndexError("empty")
        val = self._tail.val
        self._tail = self._tail.prev
        if self._tail is None:
            self._head = None
        else:
            self._tail.next = None
        return val

    def to_list(self) -> list:
        out = []
        cur = self._head
        while cur is not None:
            out.append(cur.val)
            cur = cur.next
        return out
""",
        [
            "d = DoublyLinkedTape(); d.push_left(2); d.push_left(1); d.push_right(3); assert d.to_list() == [1, 2, 3]; assert d.pop_right() == 3; assert d.pop_left() == 1; assert d.to_list() == [2]",
        ],
    ))

    items.append(task(
        "random_o1_bag", "train", "data_structures", "SwapRemoveBag",
        "Write `class SwapRemoveBag` storing unique integers with O(1) `insert(val: int) -> bool`, `remove(val: int) -> bool`, `contains(val: int) -> bool`, and `snapshot() -> list[int]`. Return only Python code.",
        """
class SwapRemoveBag:
    def __init__(self) -> None:
        self._vals: list[int] = []
        self._pos: dict[int, int] = {}

    def insert(self, val: int) -> bool:
        if val in self._pos:
            return False
        self._pos[val] = len(self._vals)
        self._vals.append(val)
        return True

    def remove(self, val: int) -> bool:
        if val not in self._pos:
            return False
        idx = self._pos.pop(val)
        last = self._vals.pop()
        if idx < len(self._vals):
            self._vals[idx] = last
            self._pos[last] = idx
        return True

    def contains(self, val: int) -> bool:
        return val in self._pos

    def snapshot(self) -> list[int]:
        return sorted(self._vals)
""",
        [
            "b = SwapRemoveBag(); assert b.insert(10); assert not b.insert(10); assert b.insert(20); assert b.remove(10); assert not b.contains(10); assert b.snapshot() == [20]",
        ],
    ))

    items.append(task(
        "median_two_heaps_free", "train", "data_structures", "StreamingMedianPair",
        "Write `class StreamingMedianPair` tracking a running numeric stream with `push(x: int)` and `median_double() -> int`: return `2 * median` as an integer (even if the median is `.5`, e.g., median `3.5` returns `7`, median `4` returns `8`). Return Python code only.",
        """
import heapq

class StreamingMedianPair:
    def __init__(self) -> None:
        self._low: list[int] = []   # max via negation
        self._high: list[int] = []  # min

    def push(self, x: int) -> None:
        if not self._low or x <= -self._low[0]:
            heapq.heappush(self._low, -x)
        else:
            heapq.heappush(self._high, x)
        if len(self._low) > len(self._high) + 1:
            heapq.heappush(self._high, -heapq.heappop(self._low))
        elif len(self._high) > len(self._low):
            heapq.heappush(self._low, -heapq.heappop(self._high))

    def median_double(self) -> int:
        if not self._low:
            raise ValueError("empty")
        if len(self._low) > len(self._high):
            return 2 * (-self._low[0])
        return -self._low[0] + self._high[0]
""",
        [
            "sm = StreamingMedianPair(); sm.push(1); assert sm.median_double() == 2; sm.push(4); assert sm.median_double() == 5; sm.push(9); assert sm.median_double() == 8",
        ],
    ))

    # DATA STRUCTURES DEV (4)
    items.append(task(
        "snapshot_array_dev", "dev", "data_structures", "SnapshotArray",
        "Write `class SnapshotArray(length: int)` supporting `assign(index: int, val: int)`, `take_snapshot() -> int` (returning 0-based snap id), and `read_at(index: int, snap_id: int) -> int` using binary search over per-index version histories. Initial values are 0. Return only Python code.",
        """
import bisect

class SnapshotArray:
    def __init__(self, length: int) -> None:
        self._snap_id = 0
        self._hist: list[list[tuple[int, int]]] = [[(0, 0)] for _ in range(length)]

    def assign(self, index: int, val: int) -> None:
        entries = self._hist[index]
        if entries[-1][0] == self._snap_id:
            entries[-1] = (self._snap_id, val)
        else:
            entries.append((self._snap_id, val))

    def take_snapshot(self) -> int:
        cur = self._snap_id
        self._snap_id += 1
        return cur

    def read_at(self, index: int, snap_id: int) -> int:
        entries = self._hist[index]
        pos = bisect.bisect_right(entries, (snap_id, float("inf"))) - 1
        return entries[pos][1]
""",
        [
            "sa = SnapshotArray(3); sa.assign(0, 5); s0 = sa.take_snapshot(); sa.assign(0, 9); s1 = sa.take_snapshot(); assert sa.read_at(0, s0) == 5; assert sa.read_at(0, s1) == 9; assert sa.read_at(1, s0) == 0",
        ],
    ))

    items.append(task(
        "browser_history_dev", "dev", "data_structures", "NavigationHistory",
        "Implement `class NavigationHistory(homepage: str)` with `visit(url: str)` (clears forward stack), `back(steps: int) -> str`, `forward(steps: int) -> str`, and `current() -> str`. Return Python code only.",
        """
class NavigationHistory:
    def __init__(self, homepage: str) -> None:
        self._history = [homepage]
        self._idx = 0

    def visit(self, url: str) -> None:
        del self._history[self._idx + 1:]
        self._history.append(url)
        self._idx += 1

    def back(self, steps: int) -> str:
        self._idx = max(0, self._idx - steps)
        return self._history[self._idx]

    def forward(self, steps: int) -> str:
        self._idx = min(len(self._history) - 1, self._idx + steps)
        return self._history[self._idx]

    def current(self) -> str:
        return self._history[self._idx]
""",
        [
            "nh = NavigationHistory('home'); nh.visit('a'); nh.visit('b'); assert nh.back(1) == 'a'; nh.visit('c'); assert nh.forward(5) == 'c'; assert nh.back(5) == 'home'",
        ],
    ))

    items.append(task(
        "time_map_dev", "dev", "data_structures", "StampedKeyStore",
        "Implement `class StampedKeyStore` storing `(key, value, stamp)` entries where stamps per key arrive strictly increasing. Methods: `put(key: str, value: str, stamp: int)` and `get_at(key: str, stamp: int) -> str` returning the value at the largest recorded stamp `<= stamp`, or `''` if none. Return only Python code.",
        """
import bisect

class StampedKeyStore:
    def __init__(self) -> None:
        self._stamps: dict[str, list[int]] = {}
        self._values: dict[str, list[str]] = {}

    def put(self, key: str, value: str, stamp: int) -> None:
        self._stamps.setdefault(key, []).append(stamp)
        self._values.setdefault(key, []).append(value)

    def get_at(self, key: str, stamp: int) -> str:
        ts = self._stamps.get(key)
        if not ts:
            return ""
        pos = bisect.bisect_right(ts, stamp) - 1
        return self._values[key][pos] if pos >= 0 else ""
""",
        [
            "sk = StampedKeyStore(); sk.put('k', 'v1', 2); sk.put('k', 'v2', 6); assert sk.get_at('k', 1) == ''; assert sk.get_at('k', 4) == 'v1'; assert sk.get_at('k', 6) == 'v2'",
        ],
    ))

    items.append(task(
        "mono_stack_span_dev", "dev", "data_structures", "DailySpanTracker",
        "Write `class DailySpanTracker` with `push(price: int) -> int` returning how many contiguous backward days up to and including today had price `<= today's price` in amortized O(1) time. Return only Python code.",
        """
class DailySpanTracker:
    def __init__(self) -> None:
        self._stack: list[tuple[int, int]] = []

    def push(self, price: int) -> int:
        span = 1
        while self._stack and self._stack[-1][0] <= price:
            span += self._stack.pop()[1]
        self._stack.append((price, span))
        return span
""",
        [
            "ds = DailySpanTracker(); assert [ds.push(p) for p in [100, 80, 60, 70, 60, 75, 85]] == [1, 1, 1, 2, 1, 4, 6]",
        ],
    ))

    # =========================================================================
    # PARSING & TEXT PROCESSING (22 train + 4 dev)
    # =========================================================================
    items.append(task(
        "parse_ini_sections", "train", "parsing", "parse_ini_sections",
        "Implement `def parse_ini_sections(text: str) -> dict[str, dict[str, str]]:` parsing INI-style text with `[section]` headers and `key = value` lines. Ignore blank lines and `#` comments; keys before any section go under `'DEFAULT'`. Strip whitespace around section names, keys, and values. Return only Python code.",
        """
def parse_ini_sections(text: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    section = "DEFAULT"
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            result.setdefault(section, {})
        elif "=" in line:
            k, v = line.split("=", 1)
            result.setdefault(section, {})[k.strip()] = v.strip()
    return result
""",
        [
            "assert parse_ini_sections('a = 1\\n# skip\\n[db]\\nhost = localhost\\nport = 5432') == {'DEFAULT': {'a': '1'}, 'db': {'host': 'localhost', 'port': '5432'}}",
        ],
    ))

    items.append(task(
        "split_top_level_commas", "train", "parsing", "split_top_level_args",
        "Write `def split_top_level_args(expr: str) -> list[str]:` splitting `expr` on commas only at depth 0 outside `(...)`, `[...]`, `{...}`, and single/double quoted strings (honoring backslash escapes). Strip whitespace from each item; empty input returns `[]`. Return only Python code.",
        """
def split_top_level_args(expr: str) -> list[str]:
    if not expr.strip():
        return []
    parts = []
    start = 0
    depth = 0
    quote = None
    escaped = False
    for i, ch in enumerate(expr):
        if escaped:
            escaped = False
            continue
        if quote is not None:
            if ch == "\\\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(expr[start:i].strip())
            start = i + 1
    parts.append(expr[start:].strip())
    return parts
""",
        [
            "assert split_top_level_args('a, f(1, 2), \"x,y\", [3, 4]') == ['a', 'f(1, 2)', '\"x,y\"', '[3, 4]']",
            "assert split_top_level_args('   ') == []",
        ],
    ))

    items.append(task(
        "eval_infix_arith", "train", "parsing", "evaluate_infix_expr",
        "Write `def evaluate_infix_expr(expr: str) -> int:` evaluating an infix arithmetic expression containing non-negative integer literals, `+`, `-`, `*`, parentheses `(...)`, and spaces (with standard operator precedence and unary `-`). Return only Python code.",
        """
def evaluate_infix_expr(expr: str) -> int:
    tokens = []
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit():
            j = i
            while j < len(expr) and expr[j].isdigit():
                j += 1
            tokens.append(expr[i:j])
            i = j
        else:
            tokens.append(ch)
            i += 1
    pos = [0]

    def parse_expr() -> int:
        val = parse_term()
        while pos[0] < len(tokens) and tokens[pos[0]] in ("+", "-"):
            op = tokens[pos[0]]
            pos[0] += 1
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> int:
        val = parse_factor()
        while pos[0] < len(tokens) and tokens[pos[0]] == "*":
            pos[0] += 1
            val *= parse_factor()
        return val

    def parse_factor() -> int:
        tok = tokens[pos[0]]
        if tok == "-":
            pos[0] += 1
            return -parse_factor()
        if tok == "(":
            pos[0] += 1
            val = parse_expr()
            pos[0] += 1  # consume ')'
            return val
        pos[0] += 1
        return int(tok)

    return parse_expr()
""",
        [
            "assert evaluate_infix_expr('2 + 3 * (4 - 1)') == 11",
            "assert evaluate_infix_expr('-(5 + 2) * 3') == -21",
        ],
    ))

    items.append(task(
        "render_template_vars", "train", "parsing", "render_mustache_fields",
        "Implement `def render_mustache_fields(template: str, values: dict[str, str]) -> str:` replacing every `{{name}}` placeholder (whitespace around `name` allowed inside braces) with `values[name]`. Raise `KeyError` if a referenced variable is missing from `values`. Return Python code only.",
        """
import re

def render_mustache_fields(template: str, values: dict[str, str]) -> str:
    def _sub(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        if name not in values:
            raise KeyError(name)
        return str(values[name])

    return re.sub(r"\\{\\{\\s*([A-Za-z_][A-Za-z0-9_]*)\\s*\\}\\}", _sub, template)
""",
        [
            "assert render_mustache_fields('Hi {{ user }}, item={{id}}!', {'user': 'Ada', 'id': '42'}) == 'Hi Ada, item=42!'",
        ],
    ))

    items.append(task(
        "parse_byte_units", "train", "parsing", "parse_iec_bytes",
        "Write `def parse_iec_bytes(spec: str) -> int:` parsing unsigned integer sizes like `'512B'`, `'4KiB'`, `'2MiB'`, `'1GiB'`, or bare `'1024'` (case-insensitive units: B=1, K/KB/KiB=1024, M/MB/MiB=1024**2, G/GB/GiB=1024**3). Raise `ValueError` on invalid inputs. Return only Python code.",
        """
import re

def parse_iec_bytes(spec: str) -> int:
    m = re.fullmatch(r"\\s*(\\d+)\\s*([A-Za-z]*)\\s*", spec)
    if not m:
        raise ValueError(f"invalid byte spec: {spec!r}")
    num = int(m.group(1))
    unit = m.group(2).lower()
    scale = {
        "": 1, "b": 1,
        "k": 1024, "kb": 1024, "kib": 1024,
        "m": 1024 ** 2, "mb": 1024 ** 2, "mib": 1024 ** 2,
        "g": 1024 ** 3, "gb": 1024 ** 3, "gib": 1024 ** 3,
    }
    if unit not in scale:
        raise ValueError(f"unknown unit: {unit!r}")
    return num * scale[unit]
""",
        [
            "assert parse_iec_bytes('4KiB') == 4096",
            "assert parse_iec_bytes(' 2 mb ') == 2 * 1024 * 1024",
            "assert parse_iec_bytes('512') == 512",
        ],
    ))

    items.append(task(
        "parse_log_lines", "train", "parsing", "filter_log_entries",
        "Implement `def filter_log_entries(lines: list[str], min_level: str) -> list[dict[str, str]]:` parsing lines formatted as `[LEVEL] <timestamp> <message>`. Levels ordered `DEBUG < INFO < WARN < ERROR`. Return entries at or above `min_level` with keys `'level'`, `'ts'`, `'message'`; skip malformed lines. Return Python code only.",
        """
import re

def filter_log_entries(lines: list[str], min_level: str) -> list[dict[str, str]]:
    rank = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3}
    cutoff = rank[min_level]
    pat = re.compile(r"^\\[(DEBUG|INFO|WARN|ERROR)\\]\\s+(\\S+)\\s+(.*)$")
    out = []
    for line in lines:
        m = pat.match(line.strip())
        if not m:
            continue
        lvl, ts, msg = m.groups()
        if rank[lvl] >= cutoff:
            out.append({"level": lvl, "ts": ts, "message": msg})
    return out
""",
        [
            "assert filter_log_entries(['[DEBUG] t1 low', '[WARN] t2 disk high', 'bad', '[ERROR] t3 crash'], 'WARN') == [{'level': 'WARN', 'ts': 't2', 'message': 'disk high'}, {'level': 'ERROR', 'ts': 't3', 'message': 'crash'}]",
        ],
    ))

    items.append(task(
        "parse_sexpr_lists", "train", "parsing", "parse_sexpr",
        "Write `def parse_sexpr(src: str):` parsing an S-expression string into nested Python lists of strings and integers (decimal integers become `int`, bare words stay `str`, `(...)` become `list`). Assume well-formed input. Return only Python code.",
        """
def parse_sexpr(src: str):
    spaced = src.replace("(", " ( ").replace(")", " ) ")
    tokens = spaced.split()
    pos = [0]

    def read():
        tok = tokens[pos[0]]
        pos[0] += 1
        if tok == "(":
            items = []
            while tokens[pos[0]] != ")":
                items.append(read())
            pos[0] += 1
            return items
        if tok.lstrip("-").isdigit() and tok != "-":
            return int(tok)
        return tok

    return read()
""",
        [
            "assert parse_sexpr('(add 1 (mul -2 3))') == ['add', 1, ['mul', -2, 3]]",
        ],
    ))

    items.append(task(
        "decode_escaped_pipes", "train", "parsing", "split_pipe_fields",
        "Implement `def split_pipe_fields(line: str) -> list[str]:` splitting a single line on unescaped `|` separators. Backslash escapes `\\|` and `\\\\` must unescape into literal `|` and `\\`. Return only Python code.",
        """
def split_pipe_fields(line: str) -> list[str]:
    fields = []
    buf = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\\\" and i + 1 < len(line):
            buf.append(line[i + 1])
            i += 2
        elif ch == "|":
            fields.append("".join(buf))
            buf.clear()
            i += 1
        else:
            buf.append(ch)
            i += 1
    fields.append("".join(buf))
    return fields
""",
        [
            "assert split_pipe_fields('a|b\\\\|c|d\\\\\\\\e') == ['a', 'b|c', 'd\\\\e']",
            "assert split_pipe_fields('solo') == ['solo']",
        ],
    ))

    items.append(task(
        "parse_css_rgb", "train", "parsing", "parse_color_code",
        "Write `def parse_color_code(code: str) -> tuple[int, int, int]:` converting `#RGB` or `#RRGGBB` CSS color strings (case-insensitive) into `(r, g, b)` integers `0..255`. Raise `ValueError` for invalid inputs. Return only Python code.",
        """
def parse_color_code(code: str) -> tuple[int, int, int]:
    if not isinstance(code, str) or not code.startswith("#"):
        raise ValueError("missing # prefix")
    body = code[1:]
    if len(body) == 3:
        body = "".join(ch * 2 for ch in body)
    if len(body) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in body):
        raise ValueError("invalid color digits")
    return (int(body[0:2], 16), int(body[2:4], 16), int(body[4:6], 16))
""",
        [
            "assert parse_color_code('#f80') == (255, 136, 0)",
            "assert parse_color_code('#1a2B3c') == (26, 43, 60)",
        ],
    ))

    items.append(task(
        "extract_balanced_spans", "train", "parsing", "balanced_angle_tags",
        "Write `def balanced_angle_tags(text: str) -> list[str]:` extracting all outermost `<...>` tag contents (excluding the `<` and `>`) from `text`. Ignore nested `<` inside an already-open tag by counting depth, and ignore unclosed trailing tags. Return only Python code.",
        """
def balanced_angle_tags(text: str) -> list[str]:
    out = []
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "<":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
            if depth == 0:
                out.append(text[start:i])
    return out
""",
        [
            "assert balanced_angle_tags('a <one <inner>> b <two> c <unclosed') == ['one <inner>', 'two']",
        ],
    ))

    items.append(task(
        "decode_varlen_chunks_free", "train", "parsing", "decode_length_prefixed",
        "Write `def decode_length_prefixed(payload: str) -> list[str]:` decoding a stream of `<len>:<data>` records such as `'3:abc5:hello0:'` into `['abc', 'hello', '']`. Raise `ValueError` on truncated or malformed records. Return Python code only.",
        """
def decode_length_prefixed(payload: str) -> list[str]:
    out = []
    i = 0
    while i < len(payload):
        colon = payload.find(":", i)
        if colon == -1 or colon == i or not payload[i:colon].isdigit():
            raise ValueError("invalid length prefix")
        length = int(payload[i:colon])
        start = colon + 1
        end = start + length
        if end > len(payload):
            raise ValueError("truncated record")
        out.append(payload[start:end])
        i = end
    return out
""",
        [
            "assert decode_length_prefixed('3:abc5:hello0:') == ['abc', 'hello', '']",
            "assert decode_length_prefixed('') == []",
        ],
    ))

    items.append(task(
        "encode_length_prefixed", "train", "parsing", "encode_length_prefixed",
        "Write `def encode_length_prefixed(items: list[str]) -> str:` encoding each string `s` as `f'{len(s)}:{s}'` concatenated together. Return only Python code.",
        """
def encode_length_prefixed(items: list[str]) -> str:
    return "".join(f"{len(s)}:{s}" for s in items)
""",
        [
            "assert encode_length_prefixed(['abc', '', 'x:y']) == '3:abc0:3:x:y'",
        ],
    ))

    items.append(task(
        "parse_cli_flags", "train", "parsing", "parse_flag_tokens",
        "Write `def parse_flag_tokens(argv: list[str]) -> dict[str, object]:` parsing `--flag value`, `--flag=value`, and bare boolean `--verbose` tokens (if `--x` is followed by end or another `--y`, its value is `True`), plus positional args collected under key `'_'`. Return only Python code.",
        """
def parse_flag_tokens(argv: list[str]) -> dict[str, object]:
    out: dict[str, object] = {"_": []}
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--") and len(tok) > 2:
            if "=" in tok:
                k, v = tok[2:].split("=", 1)
                out[k] = v
                i += 1
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                out[tok[2:]] = argv[i + 1]
                i += 2
            else:
                out[tok[2:]] = True
                i += 1
        else:
            out["_"].append(tok)
            i += 1
    return out
""",
        [
            "assert parse_flag_tokens(['--host=local', '--port', '8080', 'run', '--dry']) == {'_': ['run'], 'host': 'local', 'port': '8080', 'dry': True}",
            "assert parse_flag_tokens(['--dry', '--mode=fast']) == {'_': [], 'dry': True, 'mode': 'fast'}",
        ],
    ))

    items.append(task(
        "parse_fixed_cols", "train", "parsing", "slice_fixed_columns",
        "Write `def slice_fixed_columns(lines: list[str], widths: list[int]) -> list[list[str]]:` slicing each line into adjoining fields of exact widths (`widths[i]`), stripping trailing/leading spaces per field. Return only Python code.",
        """
def slice_fixed_columns(lines: list[str], widths: list[int]) -> list[list[str]]:
    rows = []
    for line in lines:
        pos = 0
        row = []
        for w in widths:
            row.append(line[pos:pos + w].strip())
            pos += w
        rows.append(row)
    return rows
""",
        [
            "assert slice_fixed_columns(['Ada   42  ', 'Grace 101 '], [6, 4]) == [['Ada', '42'], ['Grace', '101']]",
        ],
    ))

    items.append(task(
        "camel_to_snake_clean", "train", "parsing", "camel_to_snake_case",
        "Write `def camel_to_snake_case(name: str) -> str:` converting CamelCase or mixedCase names (including capital runs like `'HTTPServer'` -> `'http_server'` and `'userID'` -> `'user_id'`) to lowercase snake_case. Return only Python code.",
        """
import re

def camel_to_snake_case(name: str) -> str:
    s1 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\\1_\\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\\1_\\2", s1)
    return s2.lower()
""",
        [
            "assert camel_to_snake_case('HTTPServer') == 'http_server'",
            "assert camel_to_snake_case('userID2') == 'user_id2'",
            "assert camel_to_snake_case('parseValue') == 'parse_value'",
        ],
    ))

    items.append(task(
        "snake_to_camel_clean", "train", "parsing", "snake_to_camel_case",
        "Write `def snake_to_camel_case(name: str, upper_first: bool = False) -> str:` converting underscore-separated parts (ignoring empty parts) into camelCase or PascalCase when `upper_first=True`. Return only Python code.",
        """
def snake_to_camel_case(name: str, upper_first: bool = False) -> str:
    parts = [p for p in name.split("_") if p]
    if not parts:
        return ""
    head = parts[0].capitalize() if upper_first else parts[0].lower()
    tail = "".join(p.capitalize() for p in parts[1:])
    return head + tail
""",
        [
            "assert snake_to_camel_case('max_buffer_size') == 'maxBufferSize'",
            "assert snake_to_camel_case('max_buffer_size', True) == 'MaxBufferSize'",
            "assert snake_to_camel_case('__') == ''",
        ],
    ))

    items.append(task(
        "parse_key_dot_path", "train", "parsing", "lookup_dotted_key",
        "Write `def lookup_dotted_key(doc: dict, dotted: str, default=None):` traversing nested dictionaries along `.`-separated segments in `dotted`, returning `default` if any segment is missing or encounters a non-dict. Return only Python code.",
        """
def lookup_dotted_key(doc: dict, dotted: str, default=None):
    if not dotted:
        return default
    cur = doc
    for seg in dotted.split("."):
        if not isinstance(cur, dict) or seg not in cur:
            return default
        cur = cur[seg]
    return cur
""",
        [
            "assert lookup_dotted_key({'a': {'b': {'c': 7}}}, 'a.b.c') == 7",
            "assert lookup_dotted_key({'a': 5}, 'a.b', -1) == -1",
        ],
    ))

    items.append(task(
        "assign_dotted_key", "train", "parsing", "set_dotted_key",
        "Write `def set_dotted_key(doc: dict, dotted: str, value) -> dict:` setting `dotted` (like `'net.retry.cap'`) inside `doc` (creating intermediate dicts as needed) and returning `doc`. Raise `ValueError` if an intermediate value is not a dict. Return only Python code.",
        """
def set_dotted_key(doc: dict, dotted: str, value) -> dict:
    parts = [p for p in dotted.split(".") if p]
    if not parts:
        raise ValueError("empty dotted key")
    cur = doc
    for seg in parts[:-1]:
        if seg not in cur:
            cur[seg] = {}
        elif not isinstance(cur[seg], dict):
            raise ValueError(f"non-dict at {seg!r}")
        cur = cur[seg]
    cur[parts[-1]] = value
    return doc
""",
        [
            "d = {}; assert set_dotted_key(d, 'a.b.c', 9) == {'a': {'b': {'c': 9}}}",
        ],
    ))

    items.append(task(
        "parse_time_hms", "train", "parsing", "hms_to_seconds",
        "Write `def hms_to_seconds(stamp: str) -> int:` parsing `'MM:SS'` or `'HH:MM:SS'` strings with valid `00<=MM<60` and `00<=SS<60` into total integer seconds. Raise `ValueError` on invalid formats or bounds. Return Python code only.",
        """
def hms_to_seconds(stamp: str) -> int:
    parts = stamp.strip().split(":")
    if len(parts) not in (2, 3) or any(not p.isdigit() for p in parts):
        raise ValueError("invalid timestamp")
    nums = [int(p) for p in parts]
    if len(nums) == 2:
        h, m, s = 0, nums[0], nums[1]
    else:
        h, m, s = nums
    if not (0 <= m < 60 and 0 <= s < 60):
        raise ValueError("minute/second out of bounds")
    return h * 3600 + m * 60 + s
""",
        [
            "assert hms_to_seconds('01:02:03') == 3723",
            "assert hms_to_seconds('12:30') == 750",
        ],
    ))

    items.append(task(
        "normalize_tsv_records", "train", "parsing", "parse_tsv_dicts",
        "Implement `def parse_tsv_dicts(raw: str) -> list[dict[str, str]]:` splitting tab-separated text where the first non-empty line gives header column names and subsequent non-empty lines produce dicts mapping each header to its cell (default `''` if fewer cells). Return Python code only.",
        """
def parse_tsv_dicts(raw: str) -> list[dict[str, str]]:
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return []
    headers = [h.strip() for h in lines[0].split("\\t")]
    rows = []
    for ln in lines[1:]:
        cells = ln.split("\\t")
        row = {h: (cells[i].strip() if i < len(cells) else "") for i, h in enumerate(headers)}
        rows.append(row)
    return rows
""",
        [
            "assert parse_tsv_dicts('name\\trole\\nAda\\teng\\nLin') == [{'name': 'Ada', 'role': 'eng'}, {'name': 'Lin', 'role': ''}]",
        ],
    ))

    items.append(task(
        "decode_backslash_escapes", "train", "parsing", "unescape_c_escapes",
        "Write `def unescape_c_escapes(s: str) -> str:` decoding `\\\\`, `\\n`, `\\t`, `\\r`, and `\\\"` sequences inside a string without calling `eval` or `codecs.decode`. Return only Python code.",
        """
def unescape_c_escapes(s: str) -> str:
    table = {"\\\\": "\\\\", "n": "\\n", "t": "\\t", "r": "\\r", '"': '"'}
    out = []
    i = 0
    while i < len(s):
        if s[i] == "\\\\" and i + 1 < len(s) and s[i + 1] in table:
            out.append(table[s[i + 1]])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return "".join(out)
""",
        [
            "assert unescape_c_escapes('a\\\\nb\\\\tc\\\\\\\\d\\\\\"') == 'a\\nb\\tc\\\\d\"'",
        ],
    ))

    items.append(task(
        "parse_outline_indent", "train", "parsing", "parse_indented_outline",
        "Implement `def parse_indented_outline(lines: list[str]) -> list[tuple[int, str]]:` where each non-blank line begins with spaces (multiple of 2) followed by `- <label>`. Return `(depth, label)` pairs where `depth = leading_spaces // 2`. Return Python code only.",
        """
def parse_indented_outline(lines: list[str]) -> list[tuple[int, str]]:
    out = []
    for raw in lines:
        if not raw.strip():
            continue
        spaces = len(raw) - len(raw.lstrip(" "))
        text = raw.lstrip(" ")
        if text.startswith("- "):
            text = text[2:].strip()
        out.append((spaces // 2, text))
    return out
""",
        [
            "assert parse_indented_outline(['- root', '  - child', '    - leaf']) == [(0, 'root'), (1, 'child'), (2, 'leaf')]",
        ],
    ))

    # PARSING DEV (4)
    items.append(task(
        "parse_mini_json_dev", "dev", "parsing", "parse_simple_json_obj",
        "Write `def parse_simple_json_obj(text: str) -> dict[str, object]:` parsing a flat or nested JSON-like object whose values are double-quoted strings (no escapes needed), integers, booleans (`true`/`false`), `null` (`None`), or nested objects `{...}` without importing `json`. Return Python code only.",
        """
def parse_simple_json_obj(text: str) -> dict[str, object]:
    n = len(text)
    pos = [0]

    def skip_ws() -> None:
        while pos[0] < n and text[pos[0]].isspace():
            pos[0] += 1

    def parse_str() -> str:
        pos[0] += 1  # '"'
        start = pos[0]
        while text[pos[0]] != '"':
            pos[0] += 1
        val = text[start:pos[0]]
        pos[0] += 1
        return val

    def parse_val():
        skip_ws()
        ch = text[pos[0]]
        if ch == "{":
            return parse_obj()
        if ch == '"':
            return parse_str()
        if text.startswith("true", pos[0]):
            pos[0] += 4
            return True
        if text.startswith("false", pos[0]):
            pos[0] += 5
            return False
        if text.startswith("null", pos[0]):
            pos[0] += 4
            return None
        start = pos[0]
        if text[pos[0]] == "-":
            pos[0] += 1
        while pos[0] < n and text[pos[0]].isdigit():
            pos[0] += 1
        return int(text[start:pos[0]])

    def parse_obj() -> dict[str, object]:
        pos[0] += 1  # '{'
        out = {}
        skip_ws()
        if text[pos[0]] == "}":
            pos[0] += 1
            return out
        while True:
            skip_ws()
            k = parse_str()
            skip_ws()
            pos[0] += 1  # ':'
            out[k] = parse_val()
            skip_ws()
            if text[pos[0]] == ",":
                pos[0] += 1
            else:
                pos[0] += 1  # '}'
                return out

    return parse_val()
""",
        [
            "assert parse_simple_json_obj('{\"a\": 1, \"nested\": {\"ok\": true, \"nil\": null}, \"s\": \"hi\"}') == {'a': 1, 'nested': {'ok': True, 'nil': None}, 's': 'hi'}",
        ],
    ))

    items.append(task(
        "parse_range_spec_dev", "dev", "parsing", "expand_page_spec",
        "Write `def expand_page_spec(spec: str) -> list[int]:` expanding comma-separated positive page numbers and inclusive ranges like `'1, 3-5, 4'` into a sorted unique list `[1, 3, 4, 5]`. Ignore whitespace; empty input gives `[]`. Return only Python code.",
        """
def expand_page_spec(spec: str) -> list[int]:
    if not spec.strip():
        return []
    pages = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            for p in range(min(a, b), max(a, b) + 1):
                pages.add(p)
        else:
            pages.add(int(tok))
    return sorted(pages)
""",
        [
            "assert expand_page_spec('1, 3-5, 4, 9') == [1, 3, 4, 5, 9]",
            "assert expand_page_spec('') == []",
        ],
    ))

    items.append(task(
        "parse_bracket_paths_dev", "dev", "parsing", "expand_brace_pattern",
        "Write `def expand_brace_pattern(pattern: str) -> list[str]:` expanding at most one `{a,b,c}` group inside `pattern`, e.g., `'src/{foo,bar}.py'` -> `['src/foo.py', 'src/bar.py']`. If no braces appear, return `[pattern]`. Return Python code only.",
        """
def expand_brace_pattern(pattern: str) -> list[str]:
    l = pattern.find("{")
    r = pattern.find("}", l + 1) if l != -1 else -1
    if l == -1 or r == -1:
        return [pattern]
    prefix = pattern[:l]
    suffix = pattern[r + 1:]
    choices = pattern[l + 1:r].split(",")
    return [f"{prefix}{opt}{suffix}" for opt in choices]
""",
        [
            "assert expand_brace_pattern('src/{alpha,beta}.py') == ['src/alpha.py', 'src/beta.py']",
            "assert expand_brace_pattern('plain.txt') == ['plain.txt']",
        ],
    ))

    items.append(task(
        "parse_env_assignments_dev", "dev", "parsing", "parse_dotenv_lines",
        "Write `def parse_dotenv_lines(content: str) -> dict[str, str]:` parsing `.env` format: ignore blank lines and `#` comments, strip optional leading `export `, split on first `=`, and unwrap matching surrounding single or double quotes from the value. Return only Python code.",
        """
def parse_dotenv_lines(content: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        env[key] = val
    return env
""",
        [
            "assert parse_dotenv_lines('# comment\\nexport HOST=\"127.0.0.1\"\\nPORT=9000\\n') == {'HOST': '127.0.0.1', 'PORT': '9000'}",
        ],
    ))

    return items


if __name__ == "__main__":
    from exclusions_all_around import AllAroundExclusions
    reg = AllAroundExclusions()
    tasks = get_tasks_part_a()
    print("Part A count:", len(tasks), "train:", sum(t["split"] == "train" for t in tasks), "dev:", sum(t["split"] == "dev" for t in tasks))
    hits = []
    for t in tasks:
        reason = reg.check_python_synthesis(t["prompt"], t["code"], strict_historical=False)
        if reason:
            hits.append((t["family"], reason))
    print("Exclusion hits:", len(hits), hits)
