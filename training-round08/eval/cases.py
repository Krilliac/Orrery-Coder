"""Original private Round08 fixtures; never training or ranker input."""
import textwrap

CASES = []


def add(split, family, name, args, body, old, new, contract, visible, hidden, control=False):
    normalized = textwrap.dedent(body).strip()
    reference = "def " + name + "(" + args + "):\n" + textwrap.indent(normalized, "    ") + "\n"
    if control:
        source = reference
    elif old in normalized:
        source = "def " + name + "(" + args + "):\n" + textwrap.indent(normalized.replace(old, new, 1), "    ") + "\n"
    else:
        source = reference.replace(old, new, 1)
    if not control and source == reference:
        raise ValueError("Invalid broken fixture: " + family)
    kind = "working_control" if control else "repair"
    number = 1 + sum(c["public"]["split"] == split and c["public"]["kind"] == kind for c in CASES)
    task_id = "r8-" + split + ("-c" if control else "-r") + str(number).zfill(2)
    path = "src/" + family + ".py"
    CASES.append({"public": {"id": task_id, "split": split, "family": family, "kind": kind, "path": path,
        "source": source, "tests": visible, "request": contract + " Inspect " + path + "; repair it if needed. Respond with one literal edit action, or final if already correct. Visible checks: " + " ; ".join(visible)},
        "private": {"id": task_id, "reference": reference, "hidden": hidden}})


add("dev", "parse_utc_offset", "offset_minutes", "text", """sign = -1 if text[0] == '-' else 1
hours, minutes = map(int, text[1:].split(':'))
return sign * (hours*60 + minutes)""", "sign * (hours*60 + minutes)", "sign * hours*60 + minutes",
    "Parse a valid signed HH:MM UTC offset into signed minutes; the sign applies to hours and minutes.", ["assert offset_minutes('-02:30') == -150"], ["assert offset_minutes('+05:45')==345", "assert offset_minutes('-00:15')==-15", "assert offset_minutes('+00:00')==0"])
add("dev", "luhn_check_digit", "check_digit", "digits", """total = 0
for i, c in enumerate(reversed(digits)):
    value = int(c)
    if i % 2 == 0:
        value *= 2
        if value > 9:
            value -= 9
    total += value
return (-total) % 10""", "        if value > 9:\n            value -= 9\n", "",
    "Return the decimal check digit to append to a digit payload: double rightmost payload digit and alternating digits leftward, subtract9 from doubled values above9, then choose a digit making total divisible by10. Empty payload yields0.", ["assert check_digit('9')==1"], ["assert check_digit('')==0", "assert check_digit('7992739871')==3", "assert check_digit('12345')==5"])
add("dev", "posix_dot_segments", "normalize_segments", "text", """out = []
for part in text.split('/'):
    if part in ('', '.'):
        continue
    if part == '..':
        if out:
            out.pop()
    else:
        out.append(part)
return '/'.join(out)""", "        if out:\n            out.pop()", "        pass",
    "Normalize slash-separated relative text segments: ignore empty/dot, '..' removes the latest retained segment if any; ignore excess leading '..'. Return slash-joined text. No filesystem access.", ["assert normalize_segments('a/b/../c')=='a/c'"], ["assert normalize_segments('../../x//./y')=='x/y'", "assert normalize_segments('a/..')==''", "assert normalize_segments('')==''"])
add("dev", "word_wrap_columns", "wrap_words", "words, width", """lines = []
current = ''
for word in words:
    if current and len(current)+1+len(word) > width:
        lines.append(current)
        current = word
    else:
        current = current + ' ' + word if current else word
if current:
    lines.append(current)
return lines""", "    if current:\n        lines.append(current)\n", "",
    "Greedily wrap nonempty words into lines of at most positive width with one separating space; words longer than width stand alone, never split. Return all lines, including the final partial line.", ["assert wrap_words(['a','bb','c'],4)==['a bb','c']"], ["assert wrap_words([],3)==[]", "assert wrap_words(['longword','x'],3)==['longword','x']", "assert wrap_words(['a','b'],3)==['a b']"])
add("dev", "ipv4_literal_validation", "ipv4_valid", "text", """parts = text.split('.')
return len(parts)==4 and all(p and all('0'<=c<='9' for c in p) and (len(p)==1 or p[0]!='0') and 0<=int(p)<=255 for p in parts)""", "int(p)<=255", "int(p)<255",
    "Validate exactly four ASCII decimal octets0..255 separated by dots, no leading zeros except single0, no signs/whitespace.", ["assert ipv4_valid('255.1.2.3') is True"], ["assert ipv4_valid('0.0.0.0') is True", "assert ipv4_valid('01.2.3.4') is False", "assert ipv4_valid('1.2.3') is False", "assert ipv4_valid('1.2.3.256') is False"])
add("dev", "inventory_event_balance", "inventory", "events", """stock = {}
for item, delta in events:
    stock[item] = stock.get(item,0) + delta
return {item:count for item,count in stock.items() if count != 0}""", "stock.get(item,0) + delta", "delta",
    "Apply ordered (item,signed-quantity-change) events, starting at zero. Return final per-item quantities, omitting exact zero balances; negative balances are retained.", ["assert inventory([('a',3),('a',-1)])=={'a':2}"], ["assert inventory([])=={}", "assert inventory([('x',2),('x',-2),('y',-3)])=={'y':-3}", "assert inventory([('a',1),('b',4),('a',2)])=={'a':3,'b':4}"])
add("dev", "polynomial_derivative", "derivative", "coefficients", "return [i*coefficients[i] for i in range(1,len(coefficients))]", "i*coefficients[i]", "coefficients[i]",
    "Coefficients are in ascending power order. Return derivative coefficients in the same order; constants/empty input yield[]. Preserve input.", ["assert derivative([4,3,2])==[3,4]"], ["assert derivative([])==[]", "assert derivative([9])==[]", "assert derivative([0,-2,0,5])==[-2,0,15]"])
add("dev", "quarter_turn_point", "rotate_point", "point, turns", """x,y = point
for _ in range(turns % 4):
    x,y = -y,x
return (x,y)""", "x,y = -y,x", "x,y = y,-x",
    "Rotate an(x,y)point counterclockwise by integer quarter turns, including negative turns.", ["assert rotate_point((2,3),1)==(-3,2)"], ["assert rotate_point((2,3),-1)==(3,-2)", "assert rotate_point((1,-4),6)==(-1,4)", "assert rotate_point((5,6),0)==(5,6)"])
add("dev", "config_layer_override", "merge_layers", "layers", """out = {}
for layer in layers:
    out.update(layer)
return out""", "    out.update(layer)", "    out = dict(layer)",
    "Merge mappings left to right; later layers override matching keys while retaining earlier unmatched keys. Return a new mapping and preserve layers.", ["assert merge_layers([{'a':1},{'b':2}])=={'a':1,'b':2}"], ["assert merge_layers([])=={}", "assert merge_layers([{'a':1},{'a':3}])=={'a':3}", "x={'p':7}; y=merge_layers([x,{}]); y['p']=9; assert x=={'p':7}"])
add("dev", "thousands_separators", "group_digits", "number", """sign = '-' if number < 0 else ''
digits = str(abs(number))
parts = []
while digits:
    parts.append(digits[-3:])
    digits = digits[:-3]
return sign + ','.join(reversed(parts))""", "','.join(reversed(parts))", "','.join(parts)",
    "Format an integer in decimal with comma-separated three-digit groups from the right, preserving a leading minus sign.", ["assert group_digits(1234567)=='1,234,567'"], ["assert group_digits(0)=='0'", "assert group_digits(-1234)=='-1,234'", "assert group_digits(999)=='999'"])
add("dev", "fixed_decimal_parse", "parse_cents", "text", """sign = -1 if text.startswith('-') else 1
value = text[1:] if text[:1] in ('-','+') else text
whole, dot, fraction = value.partition('.')
return sign*(int(whole)*100 + int((fraction+'00')[:2]))""", "int((fraction+'00')[:2])", "int(fraction or '0')",
    "Parse signed decimal text into integer hundredths without floats. Whole digits are nonempty, optional fractional part has one or two digits. No rounding needed.", ["assert parse_cents('1.5')==150"], ["assert parse_cents('-0.05')==-5", "assert parse_cents('+12')==1200", "assert parse_cents('3.42')==342"])
add("dev", "common_margin_dedent", "dedent_lines", "lines", """margins = [len(line)-len(line.lstrip(' ')) for line in lines if line.strip(' ')]
margin = min(margins) if margins else 0
return [line[margin:] if line.strip(' ') else '' for line in lines]""", "min(margins)", "max(margins)",
    "Remove the smallest ASCII-space indentation among nonblank lines from every nonblank line; turn space-only blank lines into empty strings.", ["assert dedent_lines(['  a','    b'])==['a','  b']"], ["assert dedent_lines([])==[]", "assert dedent_lines(['   ',''])==['','']", "assert dedent_lines(['a',' b'])==['a',' b']"])
add("dev", "newline_normalization", "normalize_newlines", "text", r"return text.replace('\r\n','\n').replace('\r','\n')", r".replace('\r\n','\n').replace('\r','\n')", r".replace('\r','\n')",
    "Normalize CRLF and lone CR into LF, preserving existing LF and all other characters.", [r"assert normalize_newlines('a\r\nb')=='a\nb'"], [r"assert normalize_newlines('x\ry\nz')=='x\ny\nz'", "assert normalize_newlines('')==''", r"assert normalize_newlines('\r\n\r')=='\n\n'"])
add("dev", "fixed_tab_stops", "expand_tabs", "text, width", r"""out = ''
column = 0
for c in text:
    if c == '\t':
        count = width - column % width
        out += ' ' * count
        column += count
    else:
        out += c
        column = 0 if c == '\n' else column+1
return out""", "width - column % width", "width",
    "Replace tabs with spaces to reach the next positive-width column stop; reset column after LF.", [r"assert expand_tabs('a\tb',4)=='a   b'"], [r"assert expand_tabs('\t',3)=='   '", r"assert expand_tabs('abcd\tx',4)=='abcd    x'", r"assert expand_tabs('abc\nq\t',4)=='abc\nq   '"])
add("dev", "permutation_composition", "compose", "left, right", "return [left[right[i]] for i in range(len(left))]", "left[right[i]]", "right[left[i]]",
    "For same-length permutations of0..n-1, return composition applying right first then left: result[i]=left[right[i]].",
    ["assert compose([1,0,2],[0,2,1])==[1,2,0]"], ["assert compose([],[])==[]", "assert compose([2,0,1],[1,2,0])==[0,1,2]", "assert compose([0],[0])==[0]"])
add("dev", "tic_tac_toe_winner", "winner", "board", """lines = list(board) + [[board[r][c] for r in range(3)] for c in range(3)]
lines += [[board[i][i] for i in range(3)], [board[i][2-i] for i in range(3)]]
for line in lines:
    if line[0] != '.' and line[0] == line[1] == line[2]:
        return line[0]
return None""", "    lines += [[board[i][i] for i in range(3)], [board[i][2-i] for i in range(3)]]\n", "",
    "For a3x3board of X,O,dot, return the winning symbol across a row,column,or diagonal, elseNone. Inputs have at most one winner.", ["assert winner(['X..','.X.','..X'])=='X'"], ["assert winner(['OOO','X..','X..'])=='O'", "assert winner(['XOX','XOO','OXX']) is None", "assert winner(['..O','.O.','OXX'])=='O'"])

add("dev", "surround_text", "surround", "text, left, right", "return left + text + right", "", "", "Return left,text,right concatenated exactly in that order.", ["assert surround('x','[',']')=='[x]'"], ["assert surround('','','')==''", "assert surround('a','<<','>')=='<<a>'"], True)
add("dev", "named_point_record", "point_record", "x, y", "return {'x':x,'y':y}", "", "", "Return a new mapping with exact keys x,y and the corresponding supplied values.", ["assert point_record(2,3)=={'x':2,'y':3}"], ["assert point_record(None,0)=={'x':None,'y':0}", "a=point_record(1,2); b=point_record(1,2); a['x']=9; assert b['x']==1"], True)
add("dev", "independent_grid_rows", "zero_grid", "rows, columns", "return [[0]*columns for _ in range(rows)]", "", "", "Return rows independent zero-filled lists of columns entries; dimensions are nonnegative.", ["assert zero_grid(2,2)==[[0,0],[0,0]]"], ["assert zero_grid(0,3)==[]", "g=zero_grid(2,1); g[0][0]=9; assert g[1]==[0]", "assert zero_grid(2,0)==[[],[]]"], True)
add("dev", "circle_circumference", "circumference", "radius, pi", "return 2*pi*radius", "", "", "Return2*pi*radius using the supplied pi constant and nonnegative radius.", ["assert circumference(3,3.0)==18"], ["assert circumference(0,3.14)==0", "assert circumference(1.5,3.0)==9"], True)

add("final", "text_splices_original_offsets", "apply_splices", "text, edits", """out = []
cursor = 0
for start,end,replacement in edits:
    out.append(text[cursor:start])
    out.append(replacement)
    cursor = end
out.append(text[cursor:])
return ''.join(out)""", "cursor = end", "cursor = start", "Apply sorted,nonoverlapping(start,end,replacement)splices using original text offsets and half-open ranges; edits may insert/delete. Preserve untouched text.", ["assert apply_splices('abcdef',[(1,3,'X')])=='aXdef'"], ["assert apply_splices('abc',[])=='abc'", "assert apply_splices('abcd',[(0,0,'!'),(1,3,''),(4,4,'?')])=='!ad?'", "assert apply_splices('ab',[(0,2,'')])==''"])
add("final", "ordered_record_groups", "group_records", "records", """groups = {}
for key,value in records:
    groups.setdefault(key,[]).append(value)
return list(groups.items())""", "groups.setdefault(key,[]).append(value)", "groups[key] = [value]", "Group(key,value)records preserving first key appearance and every value in input order. Return list of(key,values)groups.", ["assert group_records([('a',1),('b',2),('a',3)])==[('a',[1,3]),('b',[2])]"], ["assert group_records([])==[]", "assert group_records([(2,'x'),(2,'x')])==[(2,['x','x'])]", "assert group_records([('q',0)])==[('q',[0])]"])
add("final", "consecutive_integer_ranges", "integer_ranges", "values", """if not values:
    return []
out = []
start = last = values[0]
for value in values[1:]:
    if value != last+1:
        out.append((start,last))
        start = value
    last = value
out.append((start,last))
return out""", "value != last+1", "value != last", "Compress strictly increasing unique integers into maximal inclusive consecutive(start,end)ranges.", ["assert integer_ranges([1,2,4])==[(1,2),(4,4)]"], ["assert integer_ranges([])==[]", "assert integer_ranges([-3,-2,-1,1,2])==[(-3,-1),(1,2)]", "assert integer_ranges([7])==[(7,7)]"])
add("final", "game_of_life_step", "life_step", "grid", """if not grid:
    return []
height,width = len(grid),len(grid[0])
out = [[0]*width for _ in range(height)]
for r in range(height):
    for c in range(width):
        count = sum(grid[r+dr][c+dc] for dr in (-1,0,1) for dc in (-1,0,1) if (dr or dc) and 0<=r+dr<height and 0<=c+dc<width)
        out[r][c] = int(count==3 or grid[r][c]==1 and count==2)
return out""", "(dr or dc) and ", "", "Return one simultaneous bounded8-neighbor binary Life step: birth at3neighbors, live survival at2or3; outside is dead. Preserve input.", ["assert life_step([[1,1],[1,1]])==[[1,1],[1,1]]"], ["assert life_step([])==[]", "assert life_step([[1]])==[[0]]", "assert life_step([[0,0,0],[1,1,1],[0,0,0]])==[[0,1,0],[0,1,0],[0,1,0]]"])
add("final", "expiration_filter_records", "active_records", "records, now", "return [r for r in records if r['expires'] is None or r['expires'] > now]", "> now", ">= now", "Retain records in input order when expires isNone or strictly later than integer now; equality is expired. Preserve records.", ["assert active_records([{'id':1,'expires':5}],5)==[]"], ["assert active_records([],3)==[]", "assert active_records([{'id':2,'expires':None},{'id':3,'expires':8},{'id':4,'expires':2}],4)==[{'id':2,'expires':None},{'id':3,'expires':8}]"])
add("final", "raw_query_multimap", "query_fields", "text", """out = {}
for field in text.split('&'):
    if not field:
        continue
    key,sep,value = field.partition('=')
    out.setdefault(key,[]).append(value)
return out""", "out.setdefault(key,[]).append(value)", "out[key] = [value]", "Parse raw ampersand-separated query fields into key->list of raw values. Split only first equals, missing equals means empty value, ignore empty fields; no percent or plus decoding.", ["assert query_fields('a=1&a=2')=={'a':['1','2']}"], ["assert query_fields('')=={}", "assert query_fields('x=a=b&&flag&=z')=={'x':['a=b'],'flag':[''],'':['z']}", "assert query_fields('p=%20+')=={'p':['%20+']}"])
add("final", "quoted_word_tokenizer", "quoted_words", "text", """out = []
word = ''
quoted = False
active = False
for c in text:
    if c == '"':
        quoted = not quoted
        active = True
    elif c == ' ' and not quoted:
        if active:
            out.append(word)
            word = ''
            active = False
    else:
        word += c
        active = True
if active:
    out.append(word)
return out""", "c == ' ' and not quoted", "c == ' '", "Split at ASCII spaces outside balanced double quotes; remove quotes, concatenate quoted/unquoted pieces, retain empty quoted tokens. No escapes.", ["assert quoted_words('a \"b c\"')==['a','b c']"], ["assert quoted_words('')==[]", "assert quoted_words('  \"\" x  ')==['','x']", "assert quoted_words('ab\" cd\"e')==['ab cde']"])
add("final", "integer_factorization", "prime_factors", "number", """out = []
p = 2
while p*p <= number:
    while number % p == 0:
        out.append(p)
        number //= p
    p += 1
if number > 1:
    out.append(number)
return out""", "while number % p == 0:", "if number % p == 0:", "Return ascending prime factors with multiplicity for a positive integer;1yields[].", ["assert prime_factors(12)==[2,2,3]"], ["assert prime_factors(1)==[]", "assert prime_factors(49)==[7,7]", "assert prime_factors(17)==[17]", "assert prime_factors(60)==[2,2,3,5]"])
add("final", "continued_fraction_value", "continued_fraction", "coefficients", """value = float(coefficients[-1])
for coefficient in reversed(coefficients[:-1]):
    value = coefficient + 1/value
return value""", "reversed(coefficients[:-1])", "coefficients[:-1]", "Evaluate nonempty finite continued fraction[a0;a1,...] as a0+1/(a1+...); later coefficients positive.", ["assert abs(continued_fraction([1,2,3])-10/7)<1e-9"], ["assert continued_fraction([4])==4", "assert abs(continued_fraction([0,2])-0.5)<1e-9", "assert abs(continued_fraction([2,1,2])-8/3)<1e-9"])
add("final", "factorial_trailing_zeros", "factorial_zeros", "n", """total = 0
divisor = 5
while divisor <= n:
    total += n//divisor
    divisor *= 5
return total""", "divisor *= 5", "divisor += 5", "Return count of trailing decimal zeros in n! for nonnegative n without constructing factorial.", ["assert factorial_zeros(25)==6"], ["assert factorial_zeros(0)==0", "assert factorial_zeros(5)==1", "assert factorial_zeros(100)==24"])
add("final", "matrix_product", "matrix_multiply", "left, right", "return [[sum(left[i][k]*right[k][j] for k in range(len(right))) for j in range(len(right[0]))] for i in range(len(left))]", "right[k][j]", "right[j][k]", "Multiply two nonempty rectangular numeric matrices of compatible positive dimensions; preserve inputs.", ["assert matrix_multiply([[1,2]],[[3],[4]])==[[11]]"], ["assert matrix_multiply([[1,2],[3,4]],[[1,0],[0,1]])==[[1,2],[3,4]]", "assert matrix_multiply([[2]],[[3,4]])==[[6,8]]"])
add("final", "cnf_boolean_eval", "cnf_value", "clauses, values", "return all(any(values[name] if positive else not values[name] for name,positive in clause) for clause in clauses)", "return all(", "return any(", "Evaluate CNF clauses: each literal(name,positive)uses values[name] or its negation; OR within clauses,AND across. Empty conjunctionTrue,empty clauseFalse.", ["assert cnf_value([[('x',True)],[('y',True)]],{'x':True,'y':False}) is False"], ["assert cnf_value([],{}) is True", "assert cnf_value([[]],{}) is False", "assert cnf_value([[('x',False),('y',True)]],{'x':False,'y':False}) is True"])
add("final", "interval_subtract", "subtract_interval", "start, end, cut_start, cut_end", """if start >= end:
    return []
if cut_end <= start or cut_start >= end or cut_start >= cut_end:
    return [(start,end)]
out = []
if start < cut_start:
    out.append((start,min(end,cut_start)))
if cut_end < end:
    out.append((max(start,cut_end),end))
return out""", "max(start,cut_end)", "max(start,cut_start)", "Subtract half-open[cut_start,cut_end)from[start,end); return sorted nonempty remaining half-open intervals, no mutation. Ordered endpoints,empty intervals allowed.", ["assert subtract_interval(0,10,3,7)==[(0,3),(7,10)]"], ["assert subtract_interval(0,3,5,8)==[(0,3)]", "assert subtract_interval(0,3,-1,4)==[]", "assert subtract_interval(2,2,0,4)==[]", "assert subtract_interval(0,4,2,2)==[(0,4)]"])
add("final", "document_heading_sections", "sections", "lines", """out = []
title = None
body = []
for line in lines:
    if line.startswith('# '):
        if title is not None:
            out.append((title,body))
        title = line[2:]
        body = []
    elif title is not None:
        body.append(line)
if title is not None:
    out.append((title,body))
return out""", "if title is not None:\n    out.append((title,body))\nreturn out", "return out", "Return(title,body-lines)sections started by exact'# 'prefix; ignore preamble,retain empty/final sections and unchanged body text.", ["assert sections(['# A','x'])==[('A',['x'])]"], ["assert sections(['preamble'])==[]", "assert sections(['# A','# B'])==[('A',[]),('B',[])]", "assert sections(['# ','## x'])==[('', ['## x'])]"])
add("final", "strip_block_comments", "without_comments", "text", """out = ''
i = 0
while i < len(text):
    if text.startswith('/*',i):
        i = text.index('*/',i+2)+2
    else:
        out += text[i]
        i += 1
return out""", "while i < len(text):", "if i < len(text):", "Remove all nonnested /*...*/ blocks from ordinary text; all blocks closed. Preserve outside characters exactly.", ["assert without_comments('a/*note*/b')=='ab'"], ["assert without_comments('')==''", "assert without_comments('/*x*//*y*/')==''", "assert without_comments('abc')=='abc'"])
add("final", "semantic_version_compare", "version_compare", "left, right", """a = list(map(int,left.split('.')))
b = list(map(int,right.split('.')))
length = max(len(a),len(b))
a += [0]*(length-len(a))
b += [0]*(length-len(b))
return (a>b)-(a<b)""", "list(map(int,left.split('.')))", "left.split('.')", "Compare dot-separated nonnegative integer version components numerically,missing tail components count as zero. Return-1,0,or1.", ["assert version_compare('1.10','1.2')==1"], ["assert version_compare('1.2','1.2.0')==0", "assert version_compare('0.9','1')==-1", "assert version_compare('02.0','2')==0"])
add("final", "bounding_box_points", "bounding_box", "points", """if not points:
    return None
xs = [p[0] for p in points]
ys = [p[1] for p in points]
return (min(xs),min(ys),max(xs),max(ys))""", "max(xs)", "min(xs)", "Return(min_x,min_y,max_x,max_y)bounding all2Dpoints,orNone for empty input.", ["assert bounding_box([(1,4),(-2,7)])==(-2,4,1,7)"], ["assert bounding_box([]) is None", "assert bounding_box([(3,-1)])==(3,-1,3,-1)", "assert bounding_box([(-5,-4),(0,0),(2,-8)])==(-5,-8,2,0)"])
add("final", "three_way_partition", "partition_three", "values, pivot", "return ([x for x in values if x<pivot],[x for x in values if x==pivot],[x for x in values if x>pivot])", "if x==pivot", "if x>pivot", "Return(less,equal,greater)lists around pivot,preserving input order and duplicates within each; preserve input.", ["assert partition_three([2,1,2,3],2)==([1],[2,2],[3])"], ["assert partition_three([],0)==([],[],[])", "assert partition_three([-1,0,1],0)==([-1],[0],[1])", "x=[4,2]; assert partition_three(x,3)==([2],[],[4]) and x==[4,2]"])
add("final", "finite_state_acceptance", "accepts", "text, transitions, start, finals", """state = start
for symbol in text:
    key = (state,symbol)
    if key not in transitions:
        return False
    state = transitions[key]
return state in finals""", "key = (state,symbol)", "key = (start,symbol)", "Run supplied deterministic transition mapping(state,symbol)->next_state from start; missing transition rejects. Accept exactly final states after all symbols,including empty text.", ["assert accepts('ab',{(0,'a'):1,(1,'b'):2},0,{2}) is True"], ["assert accepts('',{},0,{0}) is True", "assert accepts('x',{},0,{0}) is False", "assert accepts('aa',{(0,'a'):1,(1,'a'):1},0,{1}) is True"])
add("final", "harmonic_number", "harmonic", "n", "return sum(1/i for i in range(1,n+1))", "range(1,n+1)", "range(1,n)", "Return H_n=sum1/i for i=1..n for nonnegative integer n; H_0=0.", ["assert harmonic(1)==1"], ["assert harmonic(0)==0", "assert abs(harmonic(2)-1.5)<1e-9", "assert abs(harmonic(4)-25/12)<1e-9"])
add("final", "transitive_closure", "reachable", "matrix", """out = [list(row) for row in matrix]
n = len(out)
for k in range(n):
    for i in range(n):
        for j in range(n):
            out[i][j] = bool(out[i][j] or out[i][k] and out[k][j])
return out""", "out[i][j] or out[i][k] and out[k][j]", "out[i][j] and out[i][k] and out[k][j]", "Compute Boolean transitive closure of a square adjacency matrix; positive-length paths only,do not force diagonalTrue. Preserve input.", ["assert reachable([[False,True,False],[False,False,True],[False,False,False]])==[[False,True,True],[False,False,True],[False,False,False]]"], ["assert reachable([])==[]", "assert reachable([[False]])==[[False]]", "assert reachable([[False,True],[True,False]])==[[True,True],[True,True]]"])
add("final", "powerset_sequence", "subsets", "values", """out = [[]]
for value in values:
    out += [subset+[value] for subset in out]
return out""", "out = [[]]", "out = []", "Return positional subsets in iterative doubling order: begin[[]],for each element append copies of all current subsets with that element added; preserve duplicate positions.", ["assert subsets([1,2])==[[],[1],[2],[1,2]]"], ["assert subsets([])==[[]]", "assert subsets(['x'])==[[],['x']]", "assert subsets([1,1])==[[],[1],[1],[1,1]]"])
add("final", "maximum_subarray_sum", "max_subarray", "values", """if not values:
    return 0
best = running = values[0]
for value in values[1:]:
    running = max(value,running+value)
    best = max(best,running)
return best""", "best = running = values[0]", "best = running = 0", "Return maximum sum of a nonempty contiguous subarray;empty input yields0;all-negative input must retain its best element.", ["assert max_subarray([-4,-2,-7])==-2"], ["assert max_subarray([])==0", "assert max_subarray([2,-3,4,1])==5", "assert max_subarray([9])==9"])
add("final", "knight_board_moves", "knight_moves", "row, col, size", """moves = ((-2,-1),(-2,1),(-1,-2),(-1,2),(1,-2),(1,2),(2,-1),(2,1))
return sorted((row+dr,col+dc) for dr,dc in moves if 0<=row+dr<size and 0<=col+dc<size)""", "0<=col+dc<size", "0<col+dc<size", "Return sorted legal destination(row,col)pairs for one knight move on size-by-size zero-indexed board,from a valid position.", ["assert knight_moves(2,1,4)==[(0,0),(0,2),(1,3),(3,3)]"], ["assert knight_moves(0,0,1)==[]", "assert knight_moves(0,0,3)==[(1,2),(2,1)]", "assert knight_moves(1,1,3)==[]"])

add("final", "mapping_get_default", "lookup", "mapping, key, default", "return mapping.get(key,default)", "", "", "Return present mapped value even if falsy;otherwise supplied default,without mutation.", ["assert lookup({'x':0},'x',9)==0"], ["assert lookup({},'x',7)==7", "assert lookup({'p':None},'p',8) is None"], True)
add("final", "diagonal_identity_matrix", "identity", "size", "return [[int(r==c) for c in range(size)] for r in range(size)]", "", "", "Return square integer identity matrix of nonnegative size,with independent rows.", ["assert identity(2)==[[1,0],[0,1]]"], ["assert identity(0)==[]", "assert identity(1)==[[1]]", "a=identity(2); a[0][0]=9; assert a[1]==[0,1]"], True)
add("final", "fibonacci_n", "fibonacci", "n", """a,b = 0,1
for _ in range(n):
    a,b = b,a+b
return a""", "", "", "Return F_n for n>=0 with F_0=0,F_1=1.", ["assert fibonacci(7)==13"], ["assert fibonacci(0)==0", "assert fibonacci(1)==1", "assert fibonacci(10)==55"], True)
add("final", "complex_conjugate_pair", "conjugate", "value", "return (value[0],-value[1])", "", "", "Represent a complex number as(real,imaginary);return its conjugate pair without changing input.", ["assert conjugate((2,3))==(2,-3)"], ["assert conjugate((0,0))==(0,0)", "assert conjugate((-1,-4))==(-1,4)"], True)
