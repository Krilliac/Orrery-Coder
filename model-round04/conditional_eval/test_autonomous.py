import json,sys,tempfile,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import autonomous as a
from orrery.tool_protocol import TOOL_SYSTEM,wire

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.append(str(a.conditional.BASE/'eval/wasm/runtime-env/Lib/site-packages'))
        from orrery.wasm_python_eval import WasmPythonJudge
        cls.judge=WasmPythonJudge(a.conditional.BASE/'eval/wasm/runtime',seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
    @classmethod
    def tearDownClass(cls):cls.judge.close()
    def case(self):
        return {'id':'oracle','group':'one','mutant':'def scale(x):\n    return x + 1\n','teacher':'def scale(x):\n    return x * 2\n',
                'visible_tests':['assert scale(0) == 0','assert scale(1) == 2'],
                'all_provider_tests':['assert scale(0) == 0','assert scale(1) == 2','assert scale(3) == 6'],
                'additional_provider_test_count':1}
    def test_only_original_task_initially_then_real_tools(self):
        c=self.case();request='Fix scale in solution.py. Visible assertions: assert scale(0)==0; assert scale(1)==2.'
        sequence=[{'tool':'read','args':{'path':'solution.py'}},{'tool':'tests','args':{}},
                  {'tool':'edit','args':{'path':'solution.py','old':'return x + 1','new':'return x * 2'}},
                  {'tool':'tests','args':{}},{'tool':'final','args':{'answer':'Fixed and verified visible tests.','confidence':'high'}}]
        calls=[]
        def actor(messages):
            calls.append(json.loads(json.dumps(messages)));return wire(sequence[len(calls)-1])
        with tempfile.TemporaryDirectory(dir=HERE)as d:
            root=Path(d);(root/'solution.py').write_text(c['mutant'],encoding='utf8',newline='\n')
            tools=a.WorkspaceTools(root,allowed_files=['solution.py'],test_runner=a.visible_runner(c,self.judge))
            ep=a.run_episode(actor,request,tools,a.ReferenceLibrary.for_workspace(root,['solution.py']),max_actions=12)
            result=a.grade(c,ep,root,self.judge)
        self.assertEqual(calls[0],[{'role':'system','content':TOOL_SYSTEM},{'role':'user','content':request}])
        self.assertTrue(result['all_provider_passed']);self.assertTrue(result['declared_complete_verified'])
        self.assertFalse(ep['events'][1]['observation']['ok']);self.assertTrue(ep['events'][3]['observation']['ok'])
        self.assertEqual(len(ep['events']),5)
    def test_behavior_success_without_tests_is_separate(self):
        c=self.case()
        with tempfile.TemporaryDirectory(dir=HERE)as d:
            root=Path(d);(root/'solution.py').write_text(c['teacher'],encoding='utf8',newline='\n')
            ep={'events':[],'stop':'model_final','completion':{'status':'complete','message':'done'}}
            result=a.grade(c,ep,root,self.judge)
        self.assertTrue(result['all_provider_passed']);self.assertTrue(result['model_declared_complete']);self.assertFalse(result['declared_complete_verified'])
    def test_hidden_assertions_reject_visible_only_repair(self):
        c=self.case();c['visible_tests']=['assert scale(0)==0','assert scale(1)==2']
        with tempfile.TemporaryDirectory(dir=HERE)as d:
            root=Path(d);(root/'solution.py').write_text('def scale(x):\n    return 0 if x == 0 else 2\n',encoding='utf8',newline='\n')
            runner=a.visible_runner(c,self.judge);proof=runner(root);self.assertEqual(proof['returncode'],0)
            ep={'events':[{'action':{'tool':'tests','args':{}},'observation':{'ok':True,'returncode':0}}],
                'stop':'model_final','completion':{'status':'complete'}}
            result=a.grade(c,ep,root,self.judge)
        self.assertTrue(result['visible_passed']);self.assertFalse(result['all_provider_passed']);self.assertFalse(result['declared_complete_verified'])

if __name__=='__main__':unittest.main()
