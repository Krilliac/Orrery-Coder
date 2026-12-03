import os
"""Seal fresh operator defects before discrete-search outcomes."""
from pathlib import Path
import hashlib,json
H=Path(__file__).resolve().parent
def main():
 rows=[];hidden=[]
 templates=[
 ('divisibility','Count values exactly divisible by divisor.',
  "def {f}(values, divisor):\n    return sum(value % divisor != 0 for value in values)\n",
  "def {f}(values, divisor):\n    return sum(value % divisor == 0 for value in values)\n",
  ["assert {f}([3,4,6],3)==2"],["assert {f}([],2)==0","assert {f}([2,4,6],2)==3","assert {f}([-6,-3,0,2],3)==3"]),
 ('pair_difference','Return left minus right for each pair.',
  "def {f}(pairs):\n    return [left + right for left, right in pairs]\n",
  "def {f}(pairs):\n    return [left - right for left, right in pairs]\n",
  ["assert {f}([(9,2),(4,1)])==[7,3]"],["assert {f}([])==[]","assert {f}([(1,5),(-2,-8),(0,0)])==[-4,6,0]"]),
 ('strict_majority','Return whether strictly more than half the Boolean votes are true.',
  "def {f}(votes):\n    return sum(votes) <= len(votes) // 2\n",
  "def {f}(votes):\n    return sum(votes) > len(votes) // 2\n",
  ["assert {f}([True,False,True]) is True"],["assert {f}([]) is False","assert {f}([True,False]) is False","assert {f}([False,False,True]) is False","assert {f}([True,True]) is True"]),
 ('range_fraction','Map value to its fraction of the interval from lower to upper. Assume upper differs from lower.',
  "def {f}(value, lower, upper):\n    return (value - lower) / (upper + lower)\n",
  "def {f}(value, lower, upper):\n    return (value - lower) / (upper - lower)\n",
  ["assert {f}(5,2,8)==0.5"],["assert {f}(2,2,8)==0","assert {f}(8,2,8)==1","assert {f}(-3,-5,-1)==0.5"]),
 ('alternating_accumulator','Add even-indexed values and subtract odd-indexed values.',
  "def {f}(values):\n    total = 0\n    for i, value in enumerate(values):\n        if i % 2 == 0:\n            total -= value\n        else:\n            total -= value\n    return total\n",
  "def {f}(values):\n    total = 0\n    for i, value in enumerate(values):\n        if i % 2 == 0:\n            total += value\n        else:\n            total -= value\n    return total\n",
  ["assert {f}([7,2,1])==6"],["assert {f}([])==0","assert {f}([3])==3","assert {f}([-3,-2,4,8])==-5"]),
 ('open_interval','Keep values strictly above lower and strictly below upper.',
  "def {f}(values, lower, upper):\n    return [v for v in values if v > lower or v < upper]\n",
  "def {f}(values, lower, upper):\n    return [v for v in values if v > lower and v < upper]\n",
  ["assert {f}([0,2,5,7],1,6)==[2,5]"],["assert {f}([],1,3)==[]","assert {f}([1,2,3],1,3)==[2]","assert {f}([-4,-3,-2,-1],-4,-1)==[-3,-2]"])
 ]
 for family,goal,bad,good,tests,secret in templates:
  for i in range(2):
   f='check_'+family+'_'+['ash','fir'][i];c={'id':family+'-'+str(i),'family':family,'source':bad.replace('{f}',f),'request':goal,'public':[t.replace('{f}',f)for t in tests]}
   rows.append(c);hidden.append({'id':c['id'],'reference':good.replace('{f}',f),'hidden':[t.replace('{f}',f)for t in secret]})
 for name,obj in [('fresh-public.json',rows),('fresh-private.json',hidden)]:
  p=H/name
  if p.exists():raise FileExistsError(p)
  p.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
 protocol={'fresh_tasks':12,'fresh_families':6,'reused_tasks':24,'reuse':'Earlier language-model sampling results already inspected; reused set exploratory.',
  'model_calls':0,'candidate_budget':6,'candidate_generation':'Single AST comparison, arithmetic binary, augmented-assignment or Boolean-operator substitutions. Round-robin AST sites; omit noops and duplicate sources; fixed operator ordering.',
  'selection':'First public-passing candidate, fallback first candidate. Baselines first candidate, seeded random single candidate. Hidden oracle upper bound only.',
  'seed':50711,'scope':'Hand-authored operator defects favor this repair language. No claim broad model capability or general code repair.',
  'hashes':{n:hashlib.sha256((H/n).read_bytes()).hexdigest()for n in ['fresh-public.json','fresh-private.json']}}
 (H/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf8')
 print('SEALED',len(rows))
if __name__=='__main__':main()
