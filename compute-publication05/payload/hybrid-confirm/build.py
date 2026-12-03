import os
from pathlib import Path
import hashlib,json
H=Path(__file__).resolve().parent
def main():
 specs=[
 ('last_window','Return the final n items, or an empty list when n is zero. Assume n is nonnegative.',
  'def {f}(items, n):\n    return items[:n] if n else []\n',
  'def {f}(items, n):\n    return items[-n:] if n else []\n',
  ['assert {f}([2,4,6,8],2)==[6,8]'],['assert {f}([1,2],0)==[]','assert {f}([],3)==[]','assert {f}([1,2],8)==[1,2]'],'outside:wrong slice'),
 ('unique_sorted','Return the unique input numbers in ascending order.',
  'def {f}(values):\n    return sorted(values)\n',
  'def {f}(values):\n    return sorted(set(values))\n',
  ['assert {f}([3,1,3,2])==[1,2,3]'],['assert {f}([])==[]','assert {f}([-1,-1,0])==[-1,0]','assert {f}([5,5,5])==[5]'],'outside:missing operation'),
 ('lookup_key','Look up key in mapping and return fallback when absent.',
  'def {f}(mapping, key, fallback):\n    return mapping.get(fallback, fallback)\n',
  'def {f}(mapping, key, fallback):\n    return mapping.get(key, fallback)\n',
  ["assert {f}({'q':8},'q',2)==8"],["assert {f}({},'x',5)==5","assert {f}({'x':0},'x',9)==0","assert {f}({'a':4,'b':7},'b','a')==7"],'outside:wrong variable'),
 ('absolute_single','Return the nonnegative magnitude of value.',
  'def {f}(value):\n    return -value if value > 0 else value\n',
  'def {f}(value):\n    return -value if value < 0 else value\n',
  ['assert {f}(-7)==7'],['assert {f}(0)==0','assert {f}(6)==6','assert {f}(-1)==1'],'inside:comparison'),
 ('self_product','Return value multiplied by itself.',
  'def {f}(value):\n    return value + value\n',
  'def {f}(value):\n    return value * value\n',
  ['assert {f}(5)==25'],['assert {f}(0)==0','assert {f}(-3)==9','assert {f}(1)==1'],'inside:binary'),
 ('tail_or_default','Return the final list element, or fallback for an empty list.',
  'def {f}(values, fallback):\n    return values[0] if values else fallback\n',
  'def {f}(values, fallback):\n    return values[-1] if values else fallback\n',
  ['assert {f}([3,5,7],0)==7'],['assert {f}([],8)==8','assert {f}([0],9)==0','assert {f}([-4,1],2)==1'],'outside:wrong index'),
 ('split_whitespace','Split text on arbitrary runs of whitespace and omit empty pieces.',
  "def {f}(text):\n    return text.split(',')\n",
  'def {f}(text):\n    return text.split()\n',
  ["assert {f}('red  blue')==['red','blue']"],["assert {f}('')==[]","assert {f}(' a\\tb\\n c ')==['a','b','c']","assert {f}('x,y')==['x,y']"],'outside:wrong call argument'),
 ('ceil_batches','Return the number of size-sized batches needed to hold total items. Assume total>=0 and size>0.',
  'def {f}(total, size):\n    return (total + size + 1) // size\n',
  'def {f}(total, size):\n    return (total + size - 1) // size\n',
  ['assert {f}(4,2)==2'],['assert {f}(0,3)==0','assert {f}(5,2)==3','assert {f}(1,8)==1','assert {f}(8,1)==8'],'inside:binary'),
 ('ordered_pair','Return the inputs as a pair in their original order.',
  'def {f}(first, second):\n    return (second, first)\n',
  'def {f}(first, second):\n    return (first, second)\n',
  ["assert {f}('a','b')==('a','b')"],["assert {f}(0,4)==(0,4)","assert {f}(None,False)==(None,False)"],'outside:wrong variables'),
 ('prefix_numbers','Return all integers from zero through n inclusive. Assume n>=0.',
  'def {f}(n):\n    return list(range(n))\n',
  'def {f}(n):\n    return list(range(n + 1))\n',
  ['assert {f}(2)==[0,1,2]'],['assert {f}(0)==[0]','assert {f}(1)==[0,1]','assert {f}(4)==[0,1,2,3,4]'],'outside:missing operation'),
 ('end_matches','Count words that end with suffix.',
  'def {f}(words, suffix):\n    return sum(word.startswith(suffix) for word in words)\n',
  'def {f}(words, suffix):\n    return sum(word.endswith(suffix) for word in words)\n',
  ["assert {f}(['ingot','walking','ring'],'ing')==2"],["assert {f}([], 'x')==0","assert {f}(['a','bb'],'')==2","assert {f}(['zzab','abzz'],'ab')==1"],'outside:wrong method'),
 ('positive_balance','Return True when the number of positive values exceeds the number of negative values. Ignore zero.',
  'def {f}(values):\n    return sum(v > 0 for v in values) < sum(v < 0 for v in values)\n',
  'def {f}(values):\n    return sum(v > 0 for v in values) > sum(v < 0 for v in values)\n',
  ['assert {f}([1,2,-3]) is True'],['assert {f}([]) is False','assert {f}([0,0]) is False','assert {f}([-1,-2,3]) is False','assert {f}([1,-1]) is False'],'inside:comparison')
 ]
 pub=[];private=[]
 for i,(family,goal,bad,ref,visible,hidden,scope) in enumerate(specs):
  fn='probe_'+family+'_spruce';path=f'src/repair_{i}.py'
  pub.append({'id':family,'family':family,'path':path,'request':goal+' Fix the function in '+path+'. Use one literal edit action.',
   'source':bad.replace('{f}',fn),'tests':[t.replace('{f}',fn)for t in visible],'grammar_scope':scope})
  private.append({'id':family,'reference':ref.replace('{f}',fn),'hidden':[t.replace('{f}',fn)for t in hidden]})
 for name,obj in [('public.json',pub),('private.json',private)]:
  p=H/name
  if p.exists():raise FileExistsError(p)
  p.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf8')
 spec={'tasks':12,'distinct_families':12,'model_calls_max_candidates':6,'neural':'one greedy + five temperature0.8 top_p0.95 sampled, max160tokens,seed50291+index*7 and90291+index*7',
  'discrete':'unchanged generic AST operator generator from repair-prior/run.py, six distinct cap',
  'fixed_selection':'first public-passing neural candidate; if no neural public pass, first public-passing discrete candidate; fallback highest mean original-model likelihood neural candidate',
  'individual_baselines':['unchanged','greedy','neural_execution','discrete_execution','hybrid'],
  'hidden_test_rule':'Selections written before hidden assertions scored; no method changes after scores',
  'novelty':'New authored test cases, eight repairs outside operator-edit language; no global pretraining novelty claim.',
  'public_sha256':hashlib.sha256((H/'public.json').read_bytes()).hexdigest(),'private_sha256':hashlib.sha256((H/'private.json').read_bytes()).hexdigest()}
 (H/'protocol.json').write_text(json.dumps(spec,indent=2)+'\n')
 print('SEALED',len(pub))
if __name__=='__main__':main()
