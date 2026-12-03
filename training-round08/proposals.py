"""Deterministic bounded source-only local Python proposals. No task/test/reference API."""
import ast
import copy
import hashlib

VERSION='round08-source-only-v1'


def digest(text):return hashlib.sha256(text.encode('utf8')).hexdigest()


def compact_edit(before,after):
    if before==after:raise ValueError('Unchanged source')
    left=0
    while left<min(len(before),len(after))and before[left]==after[left]:left+=1
    right=0
    while right<min(len(before)-left,len(after)-left)and before[-right-1]==after[-right-1]:right+=1
    stop=len(before)-right;newstop=len(after)-right
    while True:
        old=before[left:stop];new=after[left:newstop]
        if old and before.find(old)==before.rfind(old)and before.replace(old,new,1)==after:return {'old':old,'new':new}
        if left>0:left-=1
        elif stop<len(before):stop+=1;newstop+=1
        else:raise ValueError('No unique nonempty edit')


def propose(source,k=12):
    """Return at most k syntax-valid full sources in fixed hash order, unchanged included."""
    if not isinstance(source,str)or len(source)>32768 or not 1<=k<=64:raise ValueError('Bounded source and k required')
    try:tree=ast.parse(source)
    except (SyntaxError,ValueError,RecursionError):return []
    nodes=list(ast.walk(tree))
    if len(nodes)>2500:return []
    lines=source.splitlines(keepends=True);offsets=[0]
    for line in lines:offsets.append(offsets[-1]+len(line))
    def span(node):
        if not hasattr(node,'end_lineno')or node.end_lineno is None:return None
        a=offsets[node.lineno-1]+len(lines[node.lineno-1].encode()[:node.col_offset].decode())
        b=offsets[node.end_lineno-1]+len(lines[node.end_lineno-1].encode()[:node.end_col_offset].decode())
        return a,b
    candidates={source:{'source':source,'kind':'unchanged','edit_type':'unchanged','old':'','new':'','source_sha256':digest(source)}}
    def add(node,text,kind):
        if len(candidates)>=513 or len(text)>512:return
        bounds=span(node)
        if bounds is None:return
        a,b=bounds;value=source[:a]+text+source[b:]
        if value in candidates or value==source:return
        try:ast.parse(value);edit=compact_edit(source,value)
        except (SyntaxError,ValueError,RecursionError):return
        candidates[value]={'source':value,'kind':kind,'edit_type':kind,**edit,'source_sha256':digest(value)}
    local_names=set()
    for node in nodes:
        if isinstance(node,ast.arg):local_names.add(node.arg)
        elif isinstance(node,ast.Name)and isinstance(node.ctx,ast.Store):local_names.add(node.id)
    comparisons={ast.Eq:(ast.NotEq,),ast.NotEq:(ast.Eq,),ast.Lt:(ast.LtE,ast.Gt),ast.LtE:(ast.Lt,ast.GtE),ast.Gt:(ast.GtE,ast.Lt),ast.GtE:(ast.Gt,ast.LtE),ast.In:(ast.NotIn,),ast.NotIn:(ast.In,),ast.Is:(ast.IsNot,),ast.IsNot:(ast.Is,)}
    binary={ast.Add:(ast.Sub,ast.Mult),ast.Sub:(ast.Add,),ast.Mult:(ast.Add,ast.FloorDiv),ast.Div:(ast.Mult,ast.FloorDiv),ast.FloorDiv:(ast.Div,ast.Mod),ast.Mod:(ast.FloorDiv,),ast.Pow:(ast.Mult,),ast.BitAnd:(ast.BitOr,),ast.BitOr:(ast.BitAnd,),ast.BitXor:(ast.BitOr,)}
    methods={'append':('extend',),'extend':('append',),'add':('update',),'update':('add',),'pop':('remove',),'remove':('pop',),'sort':('reverse',),'reverse':('sort',),'startswith':('endswith',),'endswith':('startswith',),'count':('index',),'index':('count',),'get':('pop',)}
    for node in nodes:
        if len(candidates)>=513:break
        if isinstance(node,ast.Compare):
            for index,op in enumerate(node.ops):
                for replacement in comparisons.get(type(op),()):
                    changed=copy.deepcopy(node);changed.ops[index]=replacement();add(node,ast.unparse(changed),'comparison')
        elif isinstance(node,ast.BinOp):
            for replacement in binary.get(type(node.op),()):
                changed=copy.deepcopy(node);changed.op=replacement();add(node,'('+ast.unparse(changed)+')','binary_operator')
            add(node,ast.unparse(node.left),'missing_term');add(node,ast.unparse(node.right),'missing_term')
        elif isinstance(node,ast.BoolOp):
            changed=copy.deepcopy(node);changed.op=ast.Or()if isinstance(node.op,ast.And)else ast.And();add(node,'('+ast.unparse(changed)+')','boolean_operator')
        elif isinstance(node,ast.UnaryOp):
            if isinstance(node.op,ast.Not):add(node,ast.unparse(node.operand),'boolean_negation')
            elif isinstance(node.op,(ast.USub,ast.UAdd)):
                changed=copy.deepcopy(node);changed.op=ast.UAdd()if isinstance(node.op,ast.USub)else ast.USub();add(node,ast.unparse(changed),'unary_sign')
        elif isinstance(node,ast.Constant):
            if type(node.value)is bool:add(node,str(not node.value),'boolean_constant')
            elif type(node.value)is int and -100<=node.value<=100:
                for number in sorted({node.value-1,node.value+1,0,1,-1}-{node.value}):add(node,str(number),'integer_constant')
        elif isinstance(node,ast.Name)and isinstance(node.ctx,ast.Load)and node.id in local_names:
            others=sorted(local_names-{node.id},key=lambda name:digest(source+node.id+name))[:3]
            for name in others:add(node,name,'wrong_variable')
        elif isinstance(node,ast.Call):
            if len(node.args)>=2:
                changed=copy.deepcopy(node);changed.args[0],changed.args[1]=changed.args[1],changed.args[0];add(node,ast.unparse(changed),'argument_order')
                for position in range(min(2,len(node.args))):
                    changed=copy.deepcopy(node);changed.args.pop(position);add(node,ast.unparse(changed),'missing_argument')
            if isinstance(node.func,ast.Attribute):
                for method in methods.get(node.func.attr,()):
                    changed=copy.deepcopy(node);changed.func.attr=method;add(node,ast.unparse(changed),'collection_method')
        elif isinstance(node,ast.Subscript)and isinstance(node.slice,ast.Slice):
            for field in ('lower','upper'):
                bound=getattr(node.slice,field)
                alternatives=[None,ast.Constant(0),ast.Constant(-1)]if bound is None else [None,ast.BinOp(left=copy.deepcopy(bound),op=ast.Add(),right=ast.Constant(1)),ast.BinOp(left=copy.deepcopy(bound),op=ast.Sub(),right=ast.Constant(1))]
                for alternative in alternatives:
                    changed=copy.deepcopy(node);setattr(changed.slice,field,alternative);add(node,ast.unparse(ast.fix_missing_locations(changed)),'slice_endpoint')
        elif isinstance(node,ast.IfExp):
            changed=copy.deepcopy(node);changed.body,changed.orelse=changed.orelse,changed.body;add(node,ast.unparse(changed),'conditional_branch')
        elif isinstance(node,ast.If):add(node.test,'not ('+ast.unparse(node.test)+')','condition_negation')
    def order(candidate):return digest(VERSION+'\0'+digest(source)+'\0'+candidate['kind']+'\0'+candidate['source_sha256'])
    changed=sorted((c for text,c in candidates.items()if text!=source),key=order)[:max(0,k-1)]
    return sorted(changed+[candidates[source]],key=order)
