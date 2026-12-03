import json,sys,tempfile,unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate as e
import compare as paired

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.append(str(e.BASE/'eval/wasm/runtime-env/Lib/site-packages'))
        from orrery.wasm_python_eval import WasmPythonJudge
        cls.judge=WasmPythonJudge(e.BASE/'eval/wasm/runtime',seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
    @classmethod
    def tearDownClass(cls):cls.judge.close()
    def case(self):
        return {'id':'proof','mutant':'def scale(x):\n    return x + 1\n','teacher':'def scale(x):\n    return x * 2\n',
                'reference':{'tool':'edit','args':{'path':'solution.py','old':'return x + 1','new':'return x * 2'}},
                'visible_tests':['assert scale(0) == 0'],'all_provider_tests':['assert scale(0) == 0','assert scale(3) == 6'],
                'additional_provider_test_count':1}
    def score(self,case,action):
        with tempfile.TemporaryDirectory(dir=HERE)as d:return e.score_one(case,json.dumps(action)if isinstance(action,dict)else action,self.judge,Path(d)/'workspace')
    def test_real_reference_and_sealed_family_mapping(self):
        cases=e.cases();self.assertEqual(len(cases),37)
        c=cases[0];r=self.score(c,c['reference'])
        self.assertTrue(r['source_changed']and r['exact_reference_action']and r['exact_reference_source']and r['visible_passed']and r['all_provider_passed'])
    def test_noop_and_invalid_cannot_claim_repair(self):
        c=self.case();ref=c['reference'];bad={'tool':'edit','args':dict(ref['args'],new=ref['args']['old'])}
        r=self.score(c,bad);self.assertFalse(r['source_changed']);self.assertFalse(r['all_provider_passed'])
        r=self.score(c,'{"tool":"edit"');self.assertFalse(r['valid_json']);self.assertFalse(r['all_provider_passed'])
        r=self.score(c,{'tool':'read','args':{'path':'solution.py'}});self.assertTrue(r['valid_json']);self.assertFalse(r['edit_proposed'])
    def test_actual_hidden_assertion_rejects_visible_only_overfit(self):
        c=self.case();a={'tool':'edit','args':dict(c['reference']['args'],new='return 0')}
        r=self.score(c,a);self.assertTrue(r['source_changed']);self.assertTrue(r['visible_passed']);self.assertFalse(r['all_provider_passed'])
    def test_freeze_requires_model_and_case_identity(self):
        with tempfile.TemporaryDirectory(dir=HERE)as d:
            p=Path(d)/'freeze.json';m=Path(d)/'model';m.mkdir()
            p.write_text(json.dumps({'candidate_selection_complete':False,'models':{'parent':str(m)},'conditional_validation_sha256':e.sha(e.DATA/'validation.jsonl')}))
            with self.assertRaises(ValueError):e.check_freeze(p,'parent',m)
            j=json.loads(p.read_text());j['candidate_selection_complete']=True;p.write_text(json.dumps(j));self.assertTrue(e.check_freeze(p,'parent',m))
            j['conditional_validation_sha256']='0'*64;p.write_text(json.dumps(j))
            with self.assertRaises(ValueError):e.check_freeze(p,'parent',m)

    def test_pair_matcher_rejects_prompt_mismatch(self):
        fields=('valid_json','edit_proposed','source_changed','exact_reference_source','visible_passed','all_provider_passed')
        with tempfile.TemporaryDirectory(dir=HERE)as temp:
            root=Path(temp);parent=root/'parent';candidate=root/'candidate';parent.mkdir();candidate.mkdir()
            gen={'max_new_tokens':192,'batch_size':8,'greedy':True,'native_tool_template':True,'teacher_observation_history':True,'no_context_truncation':True,'device':'cuda'}
            for folder in (parent,candidate):
                e.put(folder/'generation.json',gen)
                e.put(folder/'summary.json',{'complete':True,'tasks':37,'freeze_sha256':'same','validation_sha256':'same','label':folder.name,**{k:0 for k in fields}})
                values=[{'id':str(i),'prompt_token_sha256':'same',**{k:False for k in fields}}for i in range(37)]
                (folder/'results.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in values),encoding='utf8')
            result=paired.compare(parent,candidate);self.assertTrue(result['matched_prompt_tokens_and_generation_conditions'])
            values[0]['prompt_token_sha256']='different';(candidate/'results.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in values),encoding='utf8')
            with self.assertRaises(AssertionError):paired.compare(parent,candidate)

if __name__=='__main__':unittest.main()
