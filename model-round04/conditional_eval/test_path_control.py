import copy,sys,tempfile,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import path_control as p
from orrery.tool_protocol import wire

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.append(str(p.base.BASE/'eval/wasm/runtime-env/Lib/site-packages'))
        from orrery.wasm_python_eval import WasmPythonJudge
        cls.judge=WasmPythonJudge(p.base.BASE/'eval/wasm/runtime',seconds=1.5,fuel=3000000000,memory_mib=192,output_bytes=1800)
        cls.cases=p.base.cases()
    @classmethod
    def tearDownClass(cls):cls.judge.close()
    def test_all37_real_rerendered_histories_only_change_filename(self):
        with tempfile.TemporaryDirectory(dir=HERE)as d:
            names=[]
            for c in self.cases:
                root=Path(d)/c['id'];root.mkdir();case=p.prepare(c,self.judge,root)
                names.append(case['declared_path']);self.assertFalse(case['prepared_visible_failure']['passed'])
                self.assertEqual(case['prompt_differences_beyond_filename'],[])
                self.assertEqual(case['visible_tests'],c['visible_tests']);self.assertEqual(case['mutant'],c['mutant'])
                self.assertNotIn('solution.py',case['declared_path'])
            self.assertEqual(len(set(names)),37)
    def test_original_filename_is_rejected_and_reference_renamed_edit_passes(self):
        with tempfile.TemporaryDirectory(dir=HERE)as d:
            root=Path(d)/'prepared';root.mkdir();case=p.prepare(self.cases[0],self.judge,root)
            bad=Path(d)/'wrong';bad.mkdir();r=p.grade(case,wire(case['reference']),self.judge,bad)
            self.assertTrue(r['edit_still_solution_py']);self.assertFalse(r['source_changed']);self.assertFalse(r['all_provider_passed'])
            action=copy.deepcopy(case['reference']);action['args']['path']=case['declared_path']
            good=Path(d)/'good';good.mkdir();r=p.grade(case,wire(action),self.judge,good)
            self.assertTrue(r['edit_correct_destination']);self.assertTrue(r['source_changed']);self.assertTrue(r['all_provider_passed'])

if __name__=='__main__':unittest.main()
