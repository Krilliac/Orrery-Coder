"""Private original fixtures. Never send this module to training/generation lanes."""
import textwrap

CASES = []


def add(split, family, contract, name, args, broken, fixed, public, hidden, control=False):
    def source(body):
        return "def " + name + "(" + args + "):\n" + textwrap.indent(textwrap.dedent(body).strip(), "    ") + "\n"
    kind = "working_control" if control else "repair"
    number = 1 + sum(c["public"]["split"] == split and c["public"]["kind"] == kind for c in CASES)
    task_id = "r7-" + split + ("-c" if control else "-r") + str(number).zfill(2)
    path = "src/" + family + ".py"
    CASES.append({"public": {"id": task_id, "family": family, "split": split, "kind": kind,
        "path": path, "source": source(broken), "tests": public,
        "request": contract + " Inspect " + path + "; fix a bug if present. Respond with one literal edit action, or a final action if the file is correct. Visible checks: " + " ; ".join(public)},
        "private": {"id": task_id, "reference": source(fixed), "hidden": hidden}})


add("dev", "ceil_integer_division", "Return mathematical ceil(n/d) for integer n and positive integer d.", "ceil_div", "n, d",
    "return n // d", "return -(-n // d)", ["assert ceil_div(7,3) == 3"],
    ["assert ceil_div(-7,3) == -2", "assert ceil_div(0,5) == 0", "assert ceil_div(12,4) == 3", "assert ceil_div(1,9) == 1"])
add("dev", "fahrenheit_to_celsius", "Convert a real Fahrenheit value to Celsius using (f-32)*5/9.", "to_celsius", "f",
    "return f - 32 * 5 / 9", "return (f - 32) * 5 / 9", ["assert to_celsius(32) == 0"],
    ["assert abs(to_celsius(212)-100)<1e-9", "assert abs(to_celsius(-40)+40)<1e-9", "assert abs(to_celsius(50)-10)<1e-9"])
add("dev", "unsigned_popcount", "Count the one bits in a nonnegative integer n, including zero.", "bit_count", "n",
    """total = 0
while n:
    n //= 2
    total += n % 2
return total""",
    """total = 0
while n:
    total += n % 2
    n //= 2
return total""", ["assert bit_count(7) == 3"],
    ["assert bit_count(0) == 0", "assert bit_count(1) == 1", "assert bit_count(1024) == 1", "assert bit_count(42) == 3"])
add("dev", "ascii_caesar_shift", "Shift lowercase ASCII letters cyclically by integer k; preserve all other characters.", "shift_letters", "text, k",
    "return ''.join(chr(97+(ord(c)-97+k)%25) if 'a'<=c<='z' else c for c in text)",
    "return ''.join(chr(97+(ord(c)-97+k)%26) if 'a'<=c<='z' else c for c in text)", ["assert shift_letters('xyz',3) == 'abc'"],
    ["assert shift_letters('a Z!',-1) == 'z Z!'", "assert shift_letters('',8) == ''", "assert shift_letters('code',52) == 'code'"])
add("dev", "decode_rle_pairs", "Decode (single-character, nonnegative-count) pairs by repeating each character count times.", "decode_pairs", "pairs",
    "return ''.join(c for c, count in pairs)", "return ''.join(c * count for c, count in pairs)", ["assert decode_pairs([('a',3),('b',1)]) == 'aaab'"],
    ["assert decode_pairs([]) == ''", "assert decode_pairs([('x',0),('y',2)]) == 'yy'", "assert decode_pairs([(' ',3)]) == '   '"])
add("dev", "transpose_rectangular", "Transpose a rectangular list of rows. Empty input and rows with zero columns yield []. Do not mutate input.", "transpose", "rows",
    """if not rows:
    return []
return [[row[i] for row in rows] for i in range(len(rows))]""",
    """if not rows:
    return []
return [[row[i] for row in rows] for i in range(len(rows[0]))]""", ["assert transpose([[1,2,3],[4,5,6]]) == [[1,4],[2,5],[3,6]]"],
    ["assert transpose([]) == []", "assert transpose([[],[]]) == []", "assert transpose([[9],[8],[7]]) == [[9,8,7]]", "assert transpose([[1,2]]) == [[1],[2]]"])
add("dev", "balanced_round_brackets", "Return whether text consisting only of '(' and ')' is properly balanced; no prefix may close too early.", "balanced", "text",
    """depth = 0
for c in text:
    depth += 1 if c == '(' else -1
return depth == 0""",
    """depth = 0
for c in text:
    depth += 1 if c == '(' else -1
    if depth < 0:
        return False
return depth == 0""", ["assert balanced(')(') is False"],
    ["assert balanced('') is True", "assert balanced('(()())') is True", "assert balanced('(()') is False", "assert balanced('())(') is False"])
add("dev", "lower_bound_index", "Return the first index i in sorted ascending values where values[i]>=target; return len(values) if none.", "lower_bound", "values, target",
    """lo, hi = 0, len(values)
while lo < hi:
    mid = (lo + hi) // 2
    if values[mid] <= target:
        lo = mid + 1
    else:
        hi = mid
return lo""",
    """lo, hi = 0, len(values)
while lo < hi:
    mid = (lo + hi) // 2
    if values[mid] < target:
        lo = mid + 1
    else:
        hi = mid
return lo""", ["assert lower_bound([1,3,3,5],3) == 1"],
    ["assert lower_bound([],3) == 0", "assert lower_bound([2,4],1) == 0", "assert lower_bound([2,4],5) == 2", "assert lower_bound([2,4],3) == 1"])
add("dev", "subtract_multiset", "For each integer in removals, remove only its first remaining occurrence from a copy of values, if present. Preserve order and inputs.", "subtract_items", "values, removals",
    """out = list(values)
for value in removals:
    while value in out:
        out.remove(value)
return out""",
    """out = list(values)
for value in removals:
    if value in out:
        out.remove(value)
return out""", ["assert subtract_items([1,1,2],[1]) == [1,2]"],
    ["assert subtract_items([3,2,3,2],[2,2,2]) == [3,3]", "assert subtract_items([], [9]) == []", "x=[4,4]; assert subtract_items(x,[4])==[4] and x==[4,4]"])
add("dev", "round_robin_deal", "Deal items in input order to positive-count players cyclically starting with player zero, returning independent buckets.", "deal", "items, players",
    """out = [[] for _ in range(players)]
for i, item in enumerate(items):
    out[i // players].append(item)
return out""",
    """out = [[] for _ in range(players)]
for i, item in enumerate(items):
    out[i % players].append(item)
return out""", ["assert deal([1,2,3,4],2) == [[1,3],[2,4]]"],
    ["assert deal([],3) == [[],[],[]]", "assert deal([1,2],4) == [[1],[2],[],[]]", "assert deal([1,2,3],1) == [[1,2,3]]", "x=deal([],2); x[0].append(9); assert x[1]==[]"])
add("dev", "fixed_width_binary", "Return a binary string of exactly width characters for 0<=n<2**width and width>=1.", "binary_field", "n, width",
    "return bin(n)[2:].ljust(width, '0')", "return bin(n)[2:].rjust(width, '0')", ["assert binary_field(3,5) == '00011'"],
    ["assert binary_field(0,3) == '000'", "assert binary_field(1,1) == '1'", "assert binary_field(10,4) == '1010'"])
add("dev", "right_pad_text", "Append enough copies of single-character fill to reach width. Leave longer text unchanged; width is nonnegative.", "pad_right", "text, width, fill",
    "return text + fill * (width + len(text))", "return text + fill * max(0, width - len(text))", ["assert pad_right('ab',5,'.') == 'ab...'"],
    ["assert pad_right('abc',1,'x') == 'abc'", "assert pad_right('',3,'-') == '---'", "assert pad_right('ok',2,' ') == 'ok'"])

add("final", "percent_decode_ascii", "Decode valid %HH ASCII escapes in text; preserve ordinary ASCII characters. All percent escapes are complete and hexadecimal.", "percent_decode", "text",
    """out = ''
i = 0
while i < len(text):
    if text[i] == '%':
        out += chr(int(text[i+1:i+2],16))
        i += 3
    else:
        out += text[i]
        i += 1
return out""",
    """out = ''
i = 0
while i < len(text):
    if text[i] == '%':
        out += chr(int(text[i+1:i+3],16))
        i += 3
    else:
        out += text[i]
        i += 1
return out""", ["assert percent_decode('a%20b') == 'a b'"],
    ["assert percent_decode('') == ''", "assert percent_decode('%41%42%43') == 'ABC'", "assert percent_decode('a+b%2f') == 'a+b/'"])
add("final", "roman_numeral_parse", "Parse a valid uppercase Roman numeral, including subtractive pairs. Empty text represents zero.", "roman_value", "text",
    """values = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}
return sum(values[c] for c in text)""",
    """values = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}
total = 0
for i, c in enumerate(text):
    value = values[c]
    total += -value if i+1 < len(text) and value < values[text[i+1]] else value
return total""", ["assert roman_value('IV') == 4"],
    ["assert roman_value('') == 0", "assert roman_value('MCMXCIV') == 1994", "assert roman_value('VIII') == 8", "assert roman_value('XLIX') == 49"])
add("final", "cartesian_product_pairs", "Return all ordered pairs (a,b), with a from left outermost and b from right innermost, preserving duplicates.", "product_pairs", "left, right",
    "return list(zip(left, right))", "return [(a,b) for a in left for b in right]", ["assert product_pairs([1,2],['x','y']) == [(1,'x'),(1,'y'),(2,'x'),(2,'y')]"],
    ["assert product_pairs([], [1]) == []", "assert product_pairs([1],[]) == []", "assert product_pairs([2,2],[3]) == [(2,3),(2,3)]"])
add("final", "chunks_with_tail", "Partition a list into consecutive nonoverlapping chunks of positive size, retaining a final short chunk. Do not mutate input.", "chunks", "values, size",
    "return [values[i:i+size] for i in range(0,len(values)-size+1,size)]", "return [values[i:i+size] for i in range(0,len(values),size)]", ["assert chunks([1,2,3,4,5],2) == [[1,2],[3,4],[5]]"],
    ["assert chunks([],3) == []", "assert chunks([1],4) == [[1]]", "assert chunks([1,2,3],1) == [[1],[2],[3]]", "assert chunks([1,2,3,4],2) == [[1,2],[3,4]]"])
add("final", "ascii_identifier_check", "Check nonempty ASCII identifiers: first character is an ASCII letter or underscore, later characters may also be ASCII digits.", "ascii_identifier", "text",
    "return bool(text) and all(c.isalnum() or c == '_' for c in text)",
    "return bool(text) and (text[0] in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_') and all(c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789' for c in text)", ["assert ascii_identifier('2bad') is False"],
    ["assert ascii_identifier('_a2') is True", "assert ascii_identifier('') is False", "assert ascii_identifier('é') is False", "assert ascii_identifier('a-b') is False"])
add("final", "reverse_word_order", "Split on any whitespace and return words in reverse order separated by one space; collapse all whitespace.", "reverse_words", "text",
    "return ' '.join(text.split(' ')[::-1])", "return ' '.join(text.split()[::-1])", ["assert reverse_words('a  b') == 'b a'"],
    [r"assert reverse_words('  one\t two\nthree ') == 'three two one'", "assert reverse_words('   ') == ''", "assert reverse_words('x') == 'x'"])
add("final", "triangle_validity", "Return whether three strictly positive side lengths form a nondegenerate triangle.", "triangle", "a, b, c",
    "return a+b >= c and a+c >= b and b+c >= a", "return min(a,b,c)>0 and a+b > c and a+c > b and b+c > a", ["assert triangle(1,2,3) is False"],
    ["assert triangle(3,4,5) is True", "assert triangle(0,1,1) is False", "assert triangle(-1,2,2) is False", "assert triangle(2,2,2) is True"])
add("final", "rectangle_overlap_area", "Return intersection area of axis-aligned (x0,y0,x1,y1) rectangles with ordered endpoints. Touching/disjoint rectangles have area zero.", "overlap_area", "a, b",
    "return (min(a[2],b[2])-max(a[0],b[0])) * (min(a[3],b[3])-max(a[1],b[1]))",
    "return max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))", ["assert overlap_area((0,0,1,1),(2,2,3,3)) == 0"],
    ["assert overlap_area((0,0,3,3),(1,1,4,4)) == 4", "assert overlap_area((0,0,1,2),(1,0,3,2)) == 0", "assert overlap_area((-2,-2,2,2),(-1,-1,1,1)) == 4"])
add("final", "sieve_primes", "Return ascending prime integers at most nonnegative n, including n when prime.", "primes_to", "n",
    """flags = [True] * (n+1)
for p in range(2, int(n**0.5)+1):
    if flags[p]:
        for k in range(p*p,n+1,p):
            flags[k] = False
return [i for i in range(2,n) if flags[i]]""",
    """flags = [True] * (n+1)
for p in range(2, int(n**0.5)+1):
    if flags[p]:
        for k in range(p*p,n+1,p):
            flags[k] = False
return [i for i in range(2,n+1) if flags[i]]""", ["assert primes_to(7) == [2,3,5,7]"],
    ["assert primes_to(0) == []", "assert primes_to(2) == [2]", "assert primes_to(10) == [2,3,5,7]", "assert primes_to(25) == [2,3,5,7,11,13,17,19,23]"])
add("final", "format_hms_duration", "Format nonnegative seconds as H:MM:SS; hours may exceed 23, minutes and seconds use two digits.", "format_duration", "seconds",
    "return f'{seconds//3600}:{seconds//60:02d}:{seconds%60:02d}'", "return f'{seconds//3600}:{(seconds//60)%60:02d}:{seconds%60:02d}'", ["assert format_duration(3661) == '1:01:01'"],
    ["assert format_duration(0) == '0:00:00'", "assert format_duration(59) == '0:00:59'", "assert format_duration(90000) == '25:00:00'"])
add("final", "invert_injective_mapping", "Invert a mapping with distinct hashable values: original values become keys, original keys become values. Do not mutate input.", "invert_map", "mapping",
    "return {key:value for key,value in mapping.items()}", "return {value:key for key,value in mapping.items()}", ["assert invert_map({'a':2,'b':3}) == {2:'a',3:'b'}"],
    ["assert invert_map({}) == {}", "assert invert_map({4:'x'}) == {'x':4}", "x={'p':8}; assert invert_map(x)=={8:'p'} and x=={'p':8}"])
add("final", "integer_square_root", "Return floor(sqrt(n)) exactly for any nonnegative integer n; avoid floating-point rounding.", "isqrt", "n",
    """lo, hi = 0, n+1
while lo+1 < hi:
    mid = (lo+hi)//2
    if mid*mid < n:
        lo = mid
    else:
        hi = mid
return lo""",
    """lo, hi = 0, n+1
while lo+1 < hi:
    mid = (lo+hi)//2
    if mid*mid <= n:
        lo = mid
    else:
        hi = mid
return lo""", ["assert isqrt(9) == 3"],
    ["assert isqrt(0) == 0", "assert isqrt(1) == 1", "assert isqrt(15) == 3", "assert isqrt(1000000000000000000000001) == 1000000000000"])
add("final", "decimal_add_digit_lists", "Add two nonempty big-endian decimal digit lists without leading zeros (except [0]); return canonical digits and preserve inputs.", "add_digits", "left, right",
    """i, j = len(left)-1, len(right)-1
carry = 0
out = []
while i >= 0 or j >= 0:
    total = carry + (left[i] if i >= 0 else 0) + (right[j] if j >= 0 else 0)
    out.append(total % 10)
    carry = total // 10
    i -= 1
    j -= 1
return out[::-1]""",
    """i, j = len(left)-1, len(right)-1
carry = 0
out = []
while i >= 0 or j >= 0 or carry:
    total = carry + (left[i] if i >= 0 else 0) + (right[j] if j >= 0 else 0)
    out.append(total % 10)
    carry = total // 10
    i -= 1
    j -= 1
return out[::-1]""", ["assert add_digits([9],[1]) == [1,0]"],
    ["assert add_digits([0],[0]) == [0]", "assert add_digits([9,9,9],[1]) == [1,0,0,0]", "assert add_digits([1,2],[3,4]) == [4,6]", "a=[8]; assert add_digits(a,[3])==[1,1] and a==[8]"])
add("final", "remove_at_position", "Return a list with the element at valid nonnegative index removed; preserve all others and the input.", "remove_index", "values, index",
    "return values[:index] + values[index:]", "return values[:index] + values[index+1:]", ["assert remove_index([3,4,5],1) == [3,5]"],
    ["assert remove_index([1],0) == []", "assert remove_index([1,2,3],0) == [2,3]", "x=[1,2,3]; assert remove_index(x,2)==[1,2] and x==[1,2,3]"])
add("final", "arithmetic_progression_sum", "Return the exact sum of count terms starting at first, increasing by step; count is nonnegative and all arguments integers.", "progression_sum", "first, step, count",
    "return count * (2*first + count*step) // 2", "return count * (2*first + (count-1)*step) // 2", ["assert progression_sum(2,3,4) == 26"],
    ["assert progression_sum(9,8,0) == 0", "assert progression_sum(-3,2,1) == -3", "assert progression_sum(10,-2,5) == 30", "assert progression_sum(1,0,7) == 7"])
add("final", "postfix_integer_eval", "Evaluate a valid postfix token list of signed integer literals and +,-,* operators; subtraction respects left/right order.", "postfix", "tokens",
    """stack = []
for token in tokens:
    if token in ('+','-','*'):
        left = stack.pop()
        right = stack.pop()
        stack.append(left+right if token=='+' else left-right if token=='-' else left*right)
    else:
        stack.append(int(token))
return stack[0]""",
    """stack = []
for token in tokens:
    if token in ('+','-','*'):
        right = stack.pop()
        left = stack.pop()
        stack.append(left+right if token=='+' else left-right if token=='-' else left*right)
    else:
        stack.append(int(token))
return stack[0]""", ["assert postfix(['7','2','-']) == 5"],
    ["assert postfix(['-4']) == -4", "assert postfix(['2','3','+','4','*']) == 20", "assert postfix(['10','2','3','*','-']) == 4"])
add("final", "flood_fill_size", "For a nonempty rectangular grid of integers, return the 4-neighbor same-value component size at valid row,col. Do not mutate grid.", "component_size", "grid, row, col",
    """target = grid[row][col]
todo = [(row,col)]
seen = {(row,col)}
while todo:
    r,c = todo.pop()
    for nr,nc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
        if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and (nr,nc) not in seen:
            seen.add((nr,nc))
            todo.append((nr,nc))
return len(seen)""",
    """target = grid[row][col]
todo = [(row,col)]
seen = {(row,col)}
while todo:
    r,c = todo.pop()
    for nr,nc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
        if 0 <= nr < len(grid) and 0 <= nc < len(grid[0]) and grid[nr][nc] == target and (nr,nc) not in seen:
            seen.add((nr,nc))
            todo.append((nr,nc))
return len(seen)""", ["assert component_size([[1,0],[0,1]],0,0) == 1"],
    ["assert component_size([[2]],0,0) == 1", "assert component_size([[1,1,0],[0,1,0]],0,0) == 3", "assert component_size([[0,1],[0,1]],0,1) == 2", "x=[[3,3]]; assert component_size(x,0,0)==2 and x==[[3,3]]"])
add("final", "determinant_2x2", "Return the determinant a*d-b*c of a two-by-two numeric matrix.", "determinant", "matrix",
    "return matrix[0][0]*matrix[1][1] + matrix[0][1]*matrix[1][0]", "return matrix[0][0]*matrix[1][1] - matrix[0][1]*matrix[1][0]", ["assert determinant([[1,2],[3,4]]) == -2"],
    ["assert determinant([[1,0],[0,1]]) == 1", "assert determinant([[2,4],[1,2]]) == 0", "assert determinant([[-1,3],[2,-4]]) == -2"])
add("final", "utf8_byte_count", "Return the length in bytes of the UTF-8 encoding of a Unicode string.", "utf8_size", "text",
    "return len(text)", "return len(text.encode('utf-8'))", ["assert utf8_size('é') == 2"],
    ["assert utf8_size('') == 0", "assert utf8_size('abc') == 3", "assert utf8_size('猫!') == 4", "assert utf8_size('😀') == 4"])
add("final", "nested_list_depth", "Return maximum nested-list depth: any non-list leaf has depth zero, an empty list depth one, and a list one plus its deepest child.", "list_depth", "value",
    """if not isinstance(value,list):
    return 0
return max((list_depth(child) for child in value), default=0)""",
    """if not isinstance(value,list):
    return 0
return 1 + max((list_depth(child) for child in value), default=0)""", ["assert list_depth([]) == 1"],
    ["assert list_depth(7) == 0", "assert list_depth([1,[2,[3]]]) == 3", "assert list_depth([[],[]]) == 2", "assert list_depth('abc') == 0"])

add("dev", "middle_character", "For odd-length nonempty text return its single middle character.", "middle", "text", "return text[len(text)//2]", "return text[len(text)//2]", ["assert middle('abc') == 'b'"], ["assert middle('x') == 'x'", "assert middle('12345') == '3'"], True)
add("dev", "scalar_absolute_value", "Return the absolute value of a real number.", "magnitude", "value", "return -value if value < 0 else value", "return -value if value < 0 else value", ["assert magnitude(-3) == 3"], ["assert magnitude(0) == 0", "assert magnitude(4.5) == 4.5"], True)
add("dev", "reverse_tuple", "Return a tuple's elements in reverse order, as a tuple.", "reverse_tuple", "values", "return values[::-1]", "return values[::-1]", ["assert reverse_tuple((1,2,3)) == (3,2,1)"], ["assert reverse_tuple(()) == ()", "assert reverse_tuple(('a',)) == ('a',)"], True)
add("dev", "concatenate_with_separator", "Join string parts using separator exactly between consecutive parts.", "join_parts", "parts, separator", "return separator.join(parts)", "return separator.join(parts)", ["assert join_parts(['a','b'],':') == 'a:b'"], ["assert join_parts([],',') == ''", "assert join_parts(['x'],'--') == 'x'", "assert join_parts(['','',''],'-') == '--'"], True)
add("final", "strip_ascii_spaces", "Remove only ASCII space characters from both ends of text; preserve tabs and internal spaces.", "trim_spaces", "text", "return text.strip(' ')", "return text.strip(' ')", ["assert trim_spaces('  a b ') == 'a b'"], ["assert trim_spaces('   ') == ''", "assert trim_spaces(' \tx\t ') == '\tx\t'", "assert trim_spaces('') == ''"], True)
add("final", "rectangle_perimeter", "Return perimeter of a rectangle with nonnegative numeric width and height.", "perimeter", "width, height", "return 2*(width+height)", "return 2*(width+height)", ["assert perimeter(3,4) == 14"], ["assert perimeter(0,0) == 0", "assert perimeter(2.5,1) == 7", "assert perimeter(0,3) == 6"], True)
add("final", "list_prepend_copy", "Return a new list containing item followed by values. Preserve values and keep nested values unchanged.", "prepend", "item, values", "return [item] + list(values)", "return [item] + list(values)", ["assert prepend(0,[1,2]) == [0,1,2]"], ["assert prepend('x',[]) == ['x']", "x=[1]; y=prepend(2,x); y.append(3); assert x==[1]", "assert prepend([1],[[2]]) == [[1],[2]]"], True)
add("final", "boolean_implication", "Return logical implication for Boolean arguments: false only when premise is true and conclusion false.", "implies", "premise, conclusion", "return (not premise) or conclusion", "return (not premise) or conclusion", ["assert implies(True,False) is False"], ["assert implies(False,False) is True", "assert implies(False,True) is True", "assert implies(True,True) is True"], True)
