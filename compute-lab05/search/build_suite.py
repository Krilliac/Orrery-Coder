"""Author a fixed repair-search test set with public and hidden assertions."""
from pathlib import Path
import hashlib,json

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make():
    public=[];private=[]
    families=[
      ('bounded_count','Count values inside the inclusive bounds.',
       "def {fn}(values, lower, upper):\n    return sum(lower <= value < upper for value in values)\n",
       "def {fn}(values, lower, upper):\n    return sum(lower <= value <= upper for value in values)\n",
       ["assert {fn}([1, 4, 7], 1, 4) == 2"],
       ["assert {fn}([], -5, 2) == 0","assert {fn}([2,2,-1,4], 2, 2) == 2","assert {fn}([-4,-3,-2],-4,-2)==3"]),
      ('neighbor_drop','Return the number of adjacent pairs whose second value is smaller than the first.',
       "def {fn}(values):\n    return sum(values[i] > values[i - 1] for i in range(1, len(values)))\n",
       "def {fn}(values):\n    return sum(values[i] < values[i - 1] for i in range(1, len(values)))\n",
       ["assert {fn}([5, 3, 4, 1]) == 2"],
       ["assert {fn}([]) == 0","assert {fn}([2,2,2]) == 0","assert {fn}([4,3,2,1]) == 3","assert {fn}([-1,-3,0,-5])==2"]),
      ('prefix_exclusive','Sum values before the first stop marker, excluding the marker itself.',
       "def {fn}(values, stop):\n    total = 0\n    for value in values:\n        total += value\n        if value == stop:\n            break\n    return total\n",
       "def {fn}(values, stop):\n    total = 0\n    for value in values:\n        if value == stop:\n            break\n        total += value\n    return total\n",
       ["assert {fn}([2, 5, 8], 5) == 2"],
       ["assert {fn}([],4)==0","assert {fn}([4,5],4)==0","assert {fn}([1,2,3],9)==6","assert {fn}([-3,-2,-1],-1)==-5"]),
      ('suffix_shift','Move the final n elements to the front. Empty input stays empty; n wraps by input length.',
       "def {fn}(values, n):\n    if not values:\n        return []\n    n %= len(values)\n    return values[n:] + values[:n]\n",
       "def {fn}(values, n):\n    if not values:\n        return []\n    n %= len(values)\n    return values[-n:] + values[:-n]\n",
       ["assert {fn}([2,4,6,8], 1)==[8,2,4,6]"],
       ["assert {fn}([],3)==[]","assert {fn}([1,2,3],0)==[1,2,3]","assert {fn}([1,2,3],5)==[2,3,1]","assert {fn}([1,2,3],-1)==[2,3,1]"]),
      ('argmin_last','Return the index of the final occurrence of the smallest value, or -1 for empty input.',
       "def {fn}(values):\n    best = -1\n    for i, value in enumerate(values):\n        if best == -1 or value < values[best]:\n            best = i\n    return best\n",
       "def {fn}(values):\n    best = -1\n    for i, value in enumerate(values):\n        if best == -1 or value <= values[best]:\n            best = i\n    return best\n",
       ["assert {fn}([5,2,4,2])==3"],
       ["assert {fn}([])==-1","assert {fn}([7])==0","assert {fn}([0,0,0])==2","assert {fn}([-3,-2,-3,-1])==2"]),
      ('alternating_total','Sum values at even indices and subtract values at odd indices, beginning with plus.',
       "def {fn}(values):\n    return sum(value if i % 2 else -value for i, value in enumerate(values))\n",
       "def {fn}(values):\n    return sum(-value if i % 2 else value for i, value in enumerate(values))\n",
       ["assert {fn}([8,3,2])==7"],
       ["assert {fn}([])==0","assert {fn}([9])==9","assert {fn}([2,5,1,4])==-6","assert {fn}([-2,-5,-1])==2"]),
      ('merge_counts','Return combined key counts from two dictionaries. Include keys that appear in either dictionary.',
       "def {fn}(left, right):\n    result = dict(left)\n    for key, value in right.items():\n        result[key] = value\n    return result\n",
       "def {fn}(left, right):\n    result = dict(left)\n    for key, value in right.items():\n        result[key] = result.get(key, 0) + value\n    return result\n",
       ["assert {fn}({'a':2}, {'a':3,'b':1})=={'a':5,'b':1}"],
       ["assert {fn}({}, {})=={}","assert {fn}({'x':4},{})=={'x':4}","assert {fn}({'q':-2},{'q':2})=={'q':0}","a={'z':3}; assert {fn}(a,{'z':1})=={'z':4}; assert a=={'z':3}"]),
      ('unique_tail','Keep only the final occurrence of each value, preserving the order of the retained occurrences.',
       "def {fn}(values):\n    return [value for i, value in enumerate(values) if value not in values[:i]]\n",
       "def {fn}(values):\n    return [value for i, value in enumerate(values) if value not in values[i + 1:]]\n",
       ["assert {fn}([1,2,1,3,2])==[1,3,2]"],
       ["assert {fn}([])==[]","assert {fn}([4,4,4])==[4]","assert {fn}(['a','b','a'])==['b','a']","assert {fn}([1,2,3])==[1,2,3]"]),
    ]
    for k,(fam,goal,bad,good,pub,hid) in enumerate(families):
        for variant in range(3):
            name=f"inspect_{fam}_{['cedar','juniper','maple'][variant]}"
            path=f"src/check_{k}_{variant}.py"
            replacements={'fn':name}
            row={'id':f'{fam}-{variant}','family':fam,'path':path,'request':f'{goal} Fix the function in {path}. Use one literal edit action.','source':bad.format(**replacements),'tests':[s.replace('{fn}',name) for s in pub]}
            public.append(row);private.append({'id':row['id'],'reference':good.format(**replacements),'hidden':[s.replace('{fn}',name) for s in hid]})
    for file,obj in [('public.json',public),('private.json',private)]:
        p=HERE/file
        if p.exists():raise FileExistsError(p)
        p.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
    protocol={'tasks':24,'families':8,'variants_per_family':3,'model':'D:/CodexScratch/orrery-coder-20261201/runs/coding-round-04/sft-new-clean/best',
      'decoding':{'greedy':1,'samples':5,'temperature':0.8,'top_p':0.95,'max_new_tokens':160,'seed':50291},
      'selection':'First public-passing candidate in order greedy then sampled; sample-likelihood uses original-model mean token log likelihood.',
      'fixed_methods':['greedy','sample_first','likelihood_best_of_six','execution_first_public_pass','oracle_any_hidden_pass'],
      'adaptive_cost':'Counterfactual serial generation stops at the first public-passing candidate; full-batch cost also reported separately.',
      'public_sha256':sha(HERE/'public.json'),'private_sha256':sha(HERE/'private.json'),
      'novelty':'Freshly authored benchmark. Semantic motifs may occur in predecessor training; no claim of global pretraining decontamination.',
      'hypothesis':'Public execution can improve sample selection, while adaptive stopping can retain those successes at lower expected generation cost.'}
    (HERE/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
    print('SEALED',24,8)
if __name__=='__main__':make()
