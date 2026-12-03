"""Private original R09 repair fixtures; never expose references/localization to models."""
import textwrap
CASES = []

def add(split,family,name,args,body,old,new,request,tests,hidden,control=False):
    body = textwrap.dedent(body).strip()
    prefix = "def "+name+"("+args+"):\n"
    reference = prefix+textwrap.indent(body,"    ")+"\n"
    if control:
        source = reference
    elif old in body:
        source = prefix+textwrap.indent(body.replace(old,new,1),"    ")+"\n"
    else:
        source = reference.replace(old,new,1)
    if not control and source==reference:
        raise ValueError("Unchanged broken fixture "+family)
    kind = "working_control" if control else "repair"
    n = 1+sum(c["public"]["split"]==split and c["public"]["kind"]==kind for c in CASES)
    key = "r9-"+split+("-c" if control else "-r")+str(n).zfill(2)
    path = "src/"+family+".py"
    CASES.append({"public":{"id":key,"family":family,"split":split,"kind":kind,"request":request+" Inspect "+path+" and fix if needed; output one literal edit or final if already correct. Visible checks: "+" ; ".join(tests),"path":path,"source":source,"tests":tests},"private":{"id":key,"reference":reference,"hidden":hidden}})

add("dev","csv_row_render","csv_row","cells",r'''out = []
for cell in cells:
    if any(c in cell for c in (',',chr(34),chr(10))):
        out.append(chr(34)+cell.replace(chr(34),chr(34)*2)+chr(34))
    else:
        out.append(cell)
return ','.join(out)''',"cell.replace(chr(34),chr(34)*2)", "cell", "Render one CSV row: comma-separated strings; quote fields containing comma,double quote,or LF and double every internal quote.", ["assert csv_row(['a'+chr(34)+'b'])==chr(34)+'a'+chr(34)*2+'b'+chr(34)"],["assert csv_row([])==''", "assert csv_row(['a,b','x'])=='\"a,b\",x'", "assert csv_row(['','plain'])==',plain'", "assert csv_row(['x'+chr(10)+'y'])==chr(34)+'x'+chr(10)+'y'+chr(34)"])
add("dev","parse_compact_duration","duration_seconds","text", """units = {'h':3600,'m':60,'s':1}
total = number = 0
for c in text:
    if c.isdigit():
        number = number*10+int(c)
    else:
        total += number*units[c]
        number = 0
return total""", "        number = 0\n", "", "Parse a valid concatenation of unsigned decimal counts followed by h,m,or s into total seconds; repeated units add,empty text yields0.",["assert duration_seconds('1h2m')==3720"],["assert duration_seconds('')==0","assert duration_seconds('3m4s')==184","assert duration_seconds('2s3s')==5"])
add("dev","wildcard_star_match","star_match","text, pattern", """old = [True]+[False]*len(text)
for token in pattern:
    new = [False]*(len(text)+1)
    if token == '*':
        new[0] = old[0]
        for i in range(1,len(text)+1):
            new[i] = old[i] or new[i-1]
    else:
        for i in range(1,len(text)+1):
            new[i] = old[i-1] and text[i-1]==token
    old = new
return old[-1]""", "new[0] = old[0]", "new[0] = False", "Match whole text against a pattern where only*is special and matches any number of characters,including zero; all other characters are literal.",["assert star_match('','*') is True"],["assert star_match('abc','a*c') is True","assert star_match('abc','a*d') is False","assert star_match('','') is True","assert star_match('ab','**b') is True"])
add("dev","sparse_matrix_add","sparse_add","left, right", """out = dict(left)
for position,value in right.items():
    out[position] = out.get(position,0)+value
return {position:value for position,value in out.items() if value != 0}""", "return {position:value for position,value in out.items() if value != 0}","return out", "Add sparse numeric matrices represented by(row,col)->value mappings,omitting exact-zero results and preserving inputs.",["assert sparse_add({(0,0):1},{(0,0):-1})=={}"],["assert sparse_add({}, {})=={}","assert sparse_add({(1,2):3},{(2,1):4})=={(1,2):3,(2,1):4}","x={(0,1):2}; sparse_add(x,{(0,1):3}); assert x=={(0,1):2}"])
add("dev","bounded_ring_enqueue","ring_tail","values, capacity", """out = []
for value in values:
    out.append(value)
    if len(out)>capacity:
        out.pop(0)
return out""", "out.pop(0)", "out.pop()", "Enqueue values into an initially empty positive-capacity ring; discard oldest on overflow,return oldest-to-newest retained values.",["assert ring_tail([1,2,3],2)==[2,3]"],["assert ring_tail([],2)==[]","assert ring_tail([4,5],1)==[5]","assert ring_tail([1,2],5)==[1,2]"])
add("dev","rename_keys_simultaneous","rename_keys","mapping, renames", "return {renames.get(key,key):value for key,value in mapping.items()}", "return {renames.get(key,key):value for key,value in mapping.items()}", """out = dict(mapping)
for old,new in renames.items():
    if old in out:
        out[new] = out.pop(old)
return out""", "Rename mapping keys simultaneously based on original keys; preserve values and input. Result keys are guaranteed distinct,including swaps/cycles.",["assert rename_keys({'a':1,'b':2},{'a':'b','b':'a'})=={'b':1,'a':2}"],["assert rename_keys({}, {})=={}","assert rename_keys({'x':7},{'missing':'x'})=={'x':7}","x={'a':3}; assert rename_keys(x,{'a':'z'})=={'z':3} and x=={'a':3}"])
add("dev","greedy_coin_notes","coin_counts","amount, denominations", """counts = []
for coin in denominations:
    count,amount = divmod(amount,coin)
    counts.append(count)
return counts""", "count,amount = divmod(amount,coin)", "count = amount//coin", "Greedily decompose a nonnegative amount using supplied descending positive coin values,returning count for each denomination and updating remainder each step.",["assert coin_counts(27,[10,5,1])==[2,1,2]"],["assert coin_counts(0,[5,1])==[0,0]","assert coin_counts(8,[3,1])==[2,2]","assert coin_counts(9,[])==[]"])
add("dev","numeric_template_expand","expand_template","template, values", "return template.format(*values)", "template.format(*values)","template.format(values)", "Expand valid{0},{1},...positional placeholders using string values; no formatting options or escaped braces occur.",["assert expand_template('{1}-{0}',['a','b'])=='b-a'"],["assert expand_template('x',[])=='x'","assert expand_template('{0}{0}',['q'])=='qq'","assert expand_template('{2}',['a','b','c'])=='c'"])
add("dev","bucketized_histogram","histogram","values, boundaries", """counts = [0]*(len(boundaries)+1)
for value in values:
    index = sum(value >= boundary for boundary in boundaries)
    counts[index] += 1
return counts""", "value >= boundary", "value > boundary", "Ascending boundaries partition numbers into[-inf,b0),[b0,b1),...,last-to-inf; count input values per bin without mutation.",["assert histogram([0,1,2],[1,2])==[1,1,1]"],["assert histogram([],[3])==[0,0]","assert histogram([-2,4],[])==[2]","assert histogram([3,3,4],[3])==[0,3]"])
add("dev","distribute_integer_remainder","distribute","total, buckets", """quotient,remainder = divmod(total,buckets)
return [quotient+int(i<remainder) for i in range(buckets)]""", "i<remainder", "i<=remainder", "Split nonnegative integer total into positive bucket count as evenly as possible; give the first remainder buckets one extra.",["assert distribute(8,3)==[3,3,2]"],["assert distribute(0,2)==[0,0]","assert distribute(2,5)==[1,1,0,0,0]","assert distribute(9,1)==[9]"])
add("dev","expand_ipv6_zero_groups","expand_groups","text", """left,separator,right = text.partition('::')
if not separator:
    groups = text.split(':')
else:
    a = left.split(':') if left else []
    b = right.split(':') if right else []
    groups = a+['0']*(8-len(a)-len(b))+b
return ':'.join(group.lower().zfill(4) for group in groups)""", "8-len(a)-len(b)", "8-len(a)", "Expand valid eight-group hexadecimal colon notation: at most one::stands for enough zero groups to reach8; lowercase and pad every group to4digits.",["assert expand_groups('1::2')=='0001:0000:0000:0000:0000:0000:0000:0002'"],["assert expand_groups('::')==':'.join(['0000']*8)","assert expand_groups('A:B:C:D:E:F:1:2')=='000a:000b:000c:000d:000e:000f:0001:0002'","assert expand_groups('1:2:3:4:5:6:7::')=='0001:0002:0003:0004:0005:0006:0007:0000'"])
add("dev","split_escaped_delimiter","split_escaped","text, separator",r'''out = []
word = ''
escaped = False
for c in text:
    if escaped:
        word += c
        escaped = False
    elif c == chr(92):
        escaped = True
    elif c == separator:
        out.append(word)
        word = ''
    else:
        word += c
if escaped:
    word += chr(92)
out.append(word)
return out''', "if escaped:\n    word += chr(92)\n", "", "Split at unescaped separator,where backslash escapes the next character; keep empty fields and retain a dangling final backslash literally. Separator is one non-backslash character.",["assert split_escaped('a,b'+chr(92),',')==['a','b'+chr(92)]"],["assert split_escaped('a'+chr(92)+',b,c',',')==['a,b','c']","assert split_escaped('',',')==['']","assert split_escaped(',,',',')==['','','']"])
add("dev","interval_overlap_pairs","overlap_pairs","left, right", "return [(i,j) for i,a in enumerate(left) for j,b in enumerate(right) if max(a[0],b[0])<min(a[1],b[1])]", "<min(", "<=min(", "Return(i,j)for all strictly positive intersections between half-open intervals,ordered by left index then right; touching endpoints do not overlap.",["assert overlap_pairs([(0,2)],[(2,4)])==[]"],["assert overlap_pairs([(0,3),(5,7)],[(1,2),(6,8)])==[(0,0),(1,1)]","assert overlap_pairs([],[(0,1)])==[]","assert overlap_pairs([(1,1)],[(0,2)])==[]"])
add("dev","continued_logical_lines","logical_lines","lines",r'''out = []
pending = ''
for line in lines:
    if line.endswith(chr(92)):
        pending += line[:-1]
    else:
        out.append(pending+line)
        pending = ''
if pending:
    out.append(pending)
return out''', "        pending = ''\n", "", "Join physical lines ending in backslash with the next line without a separator,removing each continuation backslash. Emit any remaining text at EOF and preserve ordinary empty lines.",["assert logical_lines(['a'+chr(92),'b','c'])==['ab','c']"],["assert logical_lines([])==[]","assert logical_lines(['x'+chr(92),'y'+chr(92)])==['xy']","assert logical_lines(['','q'])==['','q']"])

add("dev","ordinal_suffix_text","ordinal_suffix","n", """if 10<=n%100<=20:
    return 'th'
return {1:'st',2:'nd',3:'rd'}.get(n%10,'th')""", "", "", "Return English ordinal suffix for nonnegative integer n,including11/12/13exceptions.",["assert ordinal_suffix(11)=='th'"],["assert ordinal_suffix(1)=='st'","assert ordinal_suffix(22)=='nd'","assert ordinal_suffix(113)=='th'"],True)
add("dev","list_index_pairs","indexed","values, start", "return list(enumerate(values,start))", "", "", "Return(index,value)pairs starting at supplied integer start,preserving values/order.",["assert indexed(['a','b'],3)==[(3,'a'),(4,'b')]"],["assert indexed([],0)==[]","assert indexed([None],-1)==[(-1,None)]"],True)
add("dev","choose_non_none","coalesce_none","value, fallback", "return fallback if value is None else value", "", "", "Use fallback only when value isNone; preserve false,zero,and empty values.",["assert coalesce_none(0,7)==0"],["assert coalesce_none(None,4)==4","assert coalesce_none('',8)==''","assert coalesce_none(False,True) is False"],True)
add("dev","function_compose_apply","compose_apply","outer, inner, value", "return outer(inner(value))", "", "", "Apply inner once then outer once and return the result.",["assert compose_apply(lambda x:x*2,lambda x:x+1,3)==8"],["assert compose_apply(str,lambda x:x-2,5)=='3'","assert compose_apply(lambda x:x,lambda x:-x,0)==0"],True)

add("final","shortest_weighted_path_edges","shortest_path","nodes, edges, start, goal", """distance = [float('inf')]*nodes
distance[start] = 0
for _ in range(nodes-1):
    for u,v,weight in edges:
        distance[v] = min(distance[v],distance[u]+weight)
return None if distance[goal]==float('inf') else distance[goal]""", "distance[u]+weight", "weight", "Return shortest directed path weight with nonnegative edges(u,v,weight),orNone when unreachable. Nodes are0..nodes-1;start==goal permits zero-length path.",["assert shortest_path(3,[(0,1,2),(1,2,3)],0,2)==5"],["assert shortest_path(2,[],0,1) is None","assert shortest_path(1,[],0,0)==0","assert shortest_path(3,[(0,2,9),(0,1,2),(1,2,1)],0,2)==3"])
add("final","bipartite_matching_size","matching_size","adjacency, right_count", """matched = [-1]*right_count
def augment(left,seen):
    for right in adjacency[left]:
        if right in seen:
            continue
        seen.add(right)
        if matched[right]==-1 or augment(matched[right],seen):
            matched[right] = left
            return True
    return False
return sum(augment(left,set()) for left in range(len(adjacency)))""", "matched[right]==-1 or augment(matched[right],seen)", "matched[right]==-1", "Return maximum bipartite matching cardinality;adjacency lists right IDs for each left vertex,right IDs valid,duplicates permitted.",["assert matching_size([[0,1],[0]],2)==2"],["assert matching_size([],3)==0","assert matching_size([[0],[0]],1)==1","assert matching_size([[],[1]],2)==1","assert matching_size([[0,0],[1]],2)==2"])
add("final","string_period_length","period_length","text", """if not text:
    return 0
for period in range(1,len(text)+1):
    if len(text)%period==0 and all(c==text[i%period] for i,c in enumerate(text)):
        return period""", "len(text)%period==0 and ", "", "Return shortest prefix length whose whole-number repetition equals text;empty text has period0.",["assert period_length('ababa')==5"],["assert period_length('')==0","assert period_length('abab')==2","assert period_length('aaaa')==1","assert period_length('abc')==3"])
add("final","decimal_long_division","divide_decimal","digits, divisor", """out = []
remainder = 0
for c in digits:
    quotient,remainder = divmod(remainder*10+int(c),divisor)
    out.append(str(quotient))
return (''.join(out).lstrip('0') or '0',remainder)""", " or '0'", "", "Divide a nonempty canonical nonnegative decimal digit string by positive integer divisor;return(canonical quotient string,remainder),without converting whole input to int.",["assert divide_decimal('3',5)==('0',3)"],["assert divide_decimal('100',3)==('33',1)","assert divide_decimal('0',2)==('0',0)","assert divide_decimal('12345',10)==('1234',5)"])
add("final","fractional_knapsack_value","knapsack_value","items, capacity", """total = 0.0
for value,weight in sorted(items,key=lambda item:item[0]/item[1],reverse=True):
    take = min(capacity,weight)
    total += take*value/weight
    capacity -= take
return total""", "item[0]/item[1]", "item[0]", "Maximize fractional-item value within nonnegative capacity;items(value,positive weight)have nonnegative value and may be split. Preserve items.",["assert knapsack_value([(10,10),(9,1)],1)==9"],["assert knapsack_value([],4)==0","assert knapsack_value([(4,2)],1)==2","assert knapsack_value([(10,10),(9,1)],11)==19","assert knapsack_value([(3,1)],0)==0"])
add("final","permutation_lex_rank","permutation_rank","values", """from math import factorial
rank = 0
for i,value in enumerate(values):
    rank += sum(other<value for other in values[i+1:])*factorial(len(values)-i-1)
return rank""", "factorial(len(values)-i-1)", "factorial(len(values)-i)", "Return zero-based lexicographic rank of a permutation of0..n-1;empty permutation rank0.",["assert permutation_rank([1,0,2])==2"],["assert permutation_rank([])==0","assert permutation_rank([0,1,2])==0","assert permutation_rank([2,1,0])==5","assert permutation_rank([0])==0"])
add("final","bresenham_grid_line","grid_line","x0, y0, x1, y1", """dx,sx = abs(x1-x0),1 if x0<x1 else -1
dy,sy = -abs(y1-y0),1 if y0<y1 else -1
error = dx+dy
out = []
while True:
    out.append((x0,y0))
    if x0==x1 and y0==y1:
        break
    twice = 2*error
    if twice>=dy:
        error += dy
        x0 += sx
    if twice<=dx:
        error += dx
        y0 += sy
return out""", "    out.append((x0,y0))\n    if x0==x1 and y0==y1:\n        break", "    if x0==x1 and y0==y1:\n        break\n    out.append((x0,y0))", "Return inclusive integer-grid Bresenham line points from start to end,using standard symmetric error updates and including both endpoints.",["assert grid_line(0,0,2,0)==[(0,0),(1,0),(2,0)]"],["assert grid_line(1,2,1,2)==[(1,2)]","assert grid_line(2,2,0,0)==[(2,2),(1,1),(0,0)]","assert grid_line(0,0,0,2)==[(0,0),(0,1),(0,2)]"])
add("final","prefix_code_decode","decode_prefix","bits, code", """out = []
buffer = ''
for bit in bits:
    buffer += bit
    if buffer in code:
        out.append(code[buffer])
        buffer = ''
return out""", "        buffer = ''\n", "", "Decode a valid bit string using a prefix-free mapping of nonempty bitstrings to symbols;return symbols in order;empty encoded text yields[].",
    ["assert decode_prefix('010',{'0':'A','10':'B'})==['A','B']"],["assert decode_prefix('',{'0':'x'})==[]","assert decode_prefix('11100',{'0':'A','10':'B','11':'C'})==['C','B','A']","assert decode_prefix('00',{'0':'q'})==['q','q']"])
add("final","union_closed_intervals","union_intervals","intervals", """out = []
for start,end in sorted(intervals):
    if not out or start>out[-1][1]:
        out.append([start,end])
    else:
        out[-1][1] = max(out[-1][1],end)
return [tuple(pair) for pair in out]""", "max(out[-1][1],end)", "min(out[-1][1],end)", "Return sorted union of closed intervals with ordered numeric endpoints,merging overlaps and touching endpoints. Preserve input.",["assert union_intervals([(1,5),(2,3)])==[(1,5)]"],["assert union_intervals([])==[]","assert union_intervals([(0,1),(1,2)])==[(0,2)]","assert union_intervals([(2,3),(0,1)])==[(0,1),(2,3)]","x=[[1,4],[2,5]]; union_intervals(x); assert x==[[1,4],[2,5]]"])
add("final","transaction_commit_rollback","transactions","initial, commands", """state = dict(initial)
snapshots = []
for command in commands:
    if command[0]=='begin':
        snapshots.append(dict(state))
    elif command[0]=='set':
        state[command[1]] = command[2]
    elif command[0]=='rollback':
        state = snapshots.pop()
    elif command[0]=='commit':
        snapshots.pop()
return state""", "snapshots.append(dict(state))", "snapshots.append(state)", "Apply valid nested begin/set/commit/rollback commands to a shallow mapping copy. Begin snapshots current state;commit retains writes;rollback restores most recent snapshot. Preserve initial.",["assert transactions({'a':1},[('begin',),('set','a',2),('rollback',)])=={'a':1}"],["assert transactions({},[('begin',),('set','x',3),('commit',)])=={'x':3}","assert transactions({},[('begin',),('set','x',1),('begin',),('set','x',2),('commit',),('rollback',)])=={}","x={'a':1}; transactions(x,[('set','a',9)]); assert x=={'a':1}"])
add("final","natural_sort_chunks","natural_sorted","values", r'''import re
def key(text):
    return tuple((0,int(part)) if part.isdigit() else (1,part) for part in re.split(r'([0-9]+)',text))
return sorted(values,key=key)''', "(0,int(part))", "(0,part)", "Stable natural sort ASCII strings by alternating case-sensitive text and numeric digit runs,comparing digit runs as integers;numeric ties preserve input order.",["assert natural_sorted(['a10','a2'])==['a2','a10']"],["assert natural_sorted([])==[]","assert natural_sorted(['x2','x02','x1'])==['x1','x2','x02']","assert natural_sorted(['b','a'])==['a','b']"])
add("final","bracketed_binary_root","bisect_root","function, low, high, steps", """for _ in range(steps):
    mid = (low+high)/2
    if function(mid)<0:
        low = mid
    else:
        high = mid
return (low+high)/2""", "        low = mid\n    else:\n        high = mid", "        high = mid\n    else:\n        low = mid", "Approximate a zero of a continuous strictly increasing function bracketed by low/high using exactly steps bisections,then return interval midpoint;function(low)<=0<=function(high).",
    ["assert abs(bisect_root(lambda x:x*x-2,0,2,40)-2**0.5)<1e-9"],["assert abs(bisect_root(lambda x:x-3,-5,8,45)-3)<1e-9","assert abs(bisect_root(lambda x:x,0,1,40))<1e-9","assert bisect_root(lambda x:x,-2,4,0)==1"])
add("final","interleave_bits_morton","morton","x, y, bits", """value = 0
for i in range(bits):
    value |= ((x>>i)&1)<<(2*i)
    value |= ((y>>i)&1)<<(2*i+1)
return value""", "<<(2*i+1)", "<<(2*i)", "Interleave the low bits bits of nonnegative x,y:bit i of x goes to2*i,bit i of y to2*i+1. Inputs fit specified width.",["assert morton(0,1,2)==2"],["assert morton(1,0,2)==1","assert morton(3,3,2)==15","assert morton(0,0,0)==0","assert morton(2,1,2)==6"])
add("final","bit_mask_field_update","set_field","value, offset, width, replacement", """mask = ((1<<width)-1)<<offset
return (value & ~mask) | (replacement<<offset)""", "(value & ~mask)", "value", "Replace width bits starting at offset in a nonnegative integer,preserving all outside bits. Width positive,offset nonnegative,replacement fits width.",["assert set_field(15,1,2,0)==9"],["assert set_field(0,2,3,5)==20","assert set_field(255,0,4,2)==242","assert set_field(16,0,2,3)==19"])
add("final","parse_nested_number_list","parse_numbers","text", """text = ''.join(text.split())
position = 0
def value():
    nonlocal position
    if text[position]=='[':
        position += 1
        out = []
        if text[position]==']':
            position += 1
            return out
        while True:
            out.append(value())
            token = text[position]
            position += 1
            if token==']':
                return out
    start = position
    if text[position]=='-':
        position += 1
    while position<len(text) and text[position].isdigit():
        position += 1
    return int(text[start:position])
return value()""", "    if text[position]=='-':\n        position += 1\n", "", "Parse a valid nonempty expression of nested square-bracket lists and signed integers,with commas/optional whitespace;return Python lists/ints. No eval or host commands.",["assert parse_numbers('[-1,2]')==[-1,2]"],["assert parse_numbers('[]')==[]","assert parse_numbers(' [1, [2,-3], []] ')==[1,[2,-3],[]]","assert parse_numbers('-12')==-12"])
add("final","integer_partition_count","partition_count","n", """counts = [0]*(n+1)
counts[0] = 1
for part in range(1,n+1):
    for subtotal in range(part,n+1):
        counts[subtotal] += counts[subtotal-part]
return counts[n]""", "range(part,n+1)", "range(n,part-1,-1)", "Return number of unordered partitions of nonnegative integer n into positive integers;empty partition counts once for0.",["assert partition_count(4)==5"],["assert partition_count(0)==1","assert partition_count(1)==1","assert partition_count(5)==7","assert partition_count(3)==3"])
add("final","binary_heap_operations","heap_pops","commands", """import heapq
heap = []
out = []
for command in commands:
    if command[0]=='push':
        heapq.heappush(heap,command[1])
    else:
        out.append(heapq.heappop(heap))
return out""", "heapq.heappop(heap)", "heap.pop()", "Replay('push',value)and('pop',)on an initially empty min-heap,return popped values. Pop is only requested when nonempty.",["assert heap_pops([('push',2),('push',1),('push',3),('pop',)])==[1]"],["assert heap_pops([])==[]","assert heap_pops([('push',-1),('push',4),('pop',),('pop',)])==[-1,4]","assert heap_pops([('push',2),('pop',),('push',1),('pop',)])==[2,1]"])
add("final","monotonic_next_greater","next_greater","values", """out = [None]*len(values)
stack = []
for i,value in enumerate(values):
    while stack and values[stack[-1]]<value:
        out[stack.pop()] = value
    stack.append(i)
return out""", "values[stack[-1]]<value", "values[stack[-1]]<=value", "For each position return the first strictly greater value to its right,orNone when absent;preserve input.",["assert next_greater([2,2,3])==[3,3,None]"],["assert next_greater([])==[]","assert next_greater([3,2,1])==[None,None,None]","assert next_greater([1,3,2])==[3,None,None]"])
add("final","lattice_paths_blocked","path_count","height, width, blocked", """counts = [[0]*width for _ in range(height)]
counts[0][0] = 1
for r in range(height):
    for c in range(width):
        if (r,c) in blocked:
            counts[r][c] = 0
            continue
        if r:
            counts[r][c] += counts[r-1][c]
        if c:
            counts[r][c] += counts[r][c-1]
return counts[-1][-1]""", "            counts[r][c] = 0\n", "", "Count right/down paths from(0,0)to(height-1,width-1)on positive-sized grid avoiding blocked cells,including blocked endpoints yielding0.",["assert path_count(2,2,{(0,0)})==0"],["assert path_count(2,2,set())==2","assert path_count(3,3,{(1,1)})==2","assert path_count(1,1,set())==1","assert path_count(2,2,{(1,1)})==0"])
add("final","terminal_backspace_render","render_backspaces","text", """out = []
for c in text:
    if c==chr(8):
        if out:
            out.pop()
    else:
        out.append(c)
return ''.join(out)""", "        if out:\n            out.pop()", "        out.pop()", "Render text with ASCII backspace removing the preceding retained character,or doing nothing when empty;other characters append normally.",["assert render_backspaces(chr(8)+'a')=='a'"],["assert render_backspaces('')==''","assert render_backspaces('a'+chr(8)+'b')=='b'","assert render_backspaces('abc'+chr(8)*2)=='a'"])
add("final","deep_dict_diff","dictionary_diff","left, right", """out = set()
def visit(a,b,path):
    for key in a.keys() | b.keys():
        here = path+(key,)
        if key not in a or key not in b:
            out.add(here)
        elif isinstance(a[key],dict) and isinstance(b[key],dict):
            visit(a[key],b[key],here)
        elif a[key]!=b[key]:
            out.add(here)
visit(left,right,())
return out""", "a.keys() | b.keys()", "a.keys() & b.keys()", "Return set of key-path tuples where nested mappings differ. Missing keys report that path once;recurse only when both values are dicts;other unequal values report their path. Preserve inputs.",["assert dictionary_diff({'a':1},{})=={('a',)}"],["assert dictionary_diff({}, {})==set()","assert dictionary_diff({'a':{'b':2}},{'a':{'b':3}})=={('a','b')}","assert dictionary_diff({'x':{}},{'x':1})=={('x',)}","assert dictionary_diff({}, {'a':{'b':1}})=={('a',)}"])
add("final","compensated_sum","accurate_sum","values", """total = correction = 0.0
for value in values:
    combined = total+value
    if abs(total)>=abs(value):
        correction += (total-combined)+value
    else:
        correction += (value-combined)+total
    total = combined
return total+correction""", "return total+correction", "return total", "Sum finite floating values using Neumaier compensation,returning running total plus accumulated roundoff correction.",["assert accurate_sum([1e16,1,-1e16])==1"],["assert accurate_sum([])==0","assert accurate_sum([1,2,3])==6","assert accurate_sum([1e100,1,-1e100,2])==3"])

add("final","safe_divmod_pair","division_pair","value, divisor", "return divmod(value,divisor)", "", "", "Return Python floor quotient and remainder for integer value and positive divisor.",["assert division_pair(-7,3)==(-3,2)"],["assert division_pair(0,4)==(0,0)","assert division_pair(8,2)==(4,0)"],True)
add("final","leading_digit_span","leading_digits","text", """end = 0
while end<len(text) and '0'<=text[end]<='9':
    end += 1
return text[:end]""", "", "", "Return leading ASCII-digit substring without converting it,including preserved leading zeros.",["assert leading_digits('001x')=='001'"],["assert leading_digits('abc')==''","assert leading_digits('')==''","assert leading_digits('123')=='123'"],True)
add("final","success_value_record","success","value", "return {'ok':True,'value':value}", "", "", "Wrap any supplied value in a new mapping with exact keys ok=True and value.",["assert success(0)=={'ok':True,'value':0}"],["assert success(None)=={'ok':True,'value':None}","a=success(1); b=success(1); a['ok']=False; assert b['ok'] is True"],True)
add("final","reverse_mapping_items","reversed_items","mapping", "return list(mapping.items())[::-1]", "", "", "Return mapping(key,value)items in reverse insertion order,without inverting keys/values or modifying input.",["assert reversed_items({'a':1,'b':2})==[('b',2),('a',1)]"],["assert reversed_items({})==[]","assert reversed_items({'x':None})==[('x',None)]"],True)
