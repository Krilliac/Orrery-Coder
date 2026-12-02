import json
import os
from pathlib import Path
import tempfile
import unittest

from orrery.coder_references import ReferenceLibrary
from orrery.coder_retrieval import ExampleIndex, build_index
from orrery.coder_workspace_session import file_patch, make_snapshot, workspace_test_runner
from orrery.tool_agent import run_episode, reward_for, open_judge
from orrery.tool_protocol import observation_content, wire
from orrery.workspace_tools import WorkspaceTools


class SessionTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("ORRERY_WASM_ASSETS"),"requires pinned CPython WASI runtime")
    def test_real_nested_namespace_package_wasi_tests(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/"pkg"/"nested").mkdir(parents=True)
            (root/"pkg"/"arith.py").write_text("def plus(a,b): return a+b\n",encoding="utf8")
            (root/"pkg"/"nested"/"entry.py").write_text("from ..arith import plus\ndef value(n): return plus(n,2)\n",encoding="utf8")
            judge=open_judge(Path(os.environ["ORRERY_WASM_ASSETS"]))
            try:
                runner=workspace_test_runner("pkg/nested/entry.py",["assert value(3)==5"],
                                             ["pkg/arith.py","pkg/nested/entry.py"],judge)
                self.assertEqual(runner(root)["returncode"],0)
                (root/"pkg"/"arith.py").write_text("def plus(a,b): return a-b\n",encoding="utf8")
                self.assertNotEqual(runner(root)["returncode"],0)
            finally:
                judge.close()

    def test_source_budget_rejected_before_guest_invocation(self):
        class UnexpectedJudge:
            def check(self,source,tests):
                raise AssertionError("Oversized project must be rejected before guest invocation")
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/"entry.py").write_text("#"+"x"*33000+"\ndef value(): return 3\n",encoding="utf8")
            result=workspace_test_runner("entry.py",["assert value()==3"],["entry.py"],UnexpectedJudge())(root)
            self.assertEqual(result["returncode"],2)
            self.assertIn("32768 characters",result["stderr"])

    def test_patch_marks_missing_final_newlines(self):
        self.assertEqual(file_patch("entry.py","x=3","x=4"),
                         "--- a/entry.py\n+++ b/entry.py\n@@ -1 +1 @@\n-x=3\n\\ No newline at end of file\n+x=4\n\\ No newline at end of file\n")
        self.assertEqual(file_patch("entry.py","x=3\n","x=4").count("\\ No newline at end of file"),1)
        self.assertEqual(file_patch("entry.py","x=3","x=4\n").count("\\ No newline at end of file"),1)
        self.assertEqual(file_patch("entry.py","x=3","x=3"),"")

    @unittest.skipUnless(os.environ.get("ORRERY_WASM_ASSETS"),"requires pinned CPython WASI runtime")
    def test_real_multifile_wasi_tests(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            (root/"arith.py").write_text("def plus(a,b): return a-b\n",encoding="utf8")
            (root/"entry.py").write_text("from arith import plus\ndef value(n): return plus(n,2)\n",encoding="utf8")
            judge=open_judge(Path(os.environ["ORRERY_WASM_ASSETS"]))
            try:
                runner=workspace_test_runner("entry.py",["assert value(3)==5"],["arith.py","entry.py"],judge)
                self.assertNotEqual(runner(root)["returncode"],0)
                (root/"arith.py").write_text("def plus(a,b): return a+b\n",encoding="utf8")
                self.assertEqual(runner(root)["returncode"],0)
            finally:
                judge.close()

    def test_real_shell_edit_and_earned_observations(self):
        with tempfile.TemporaryDirectory() as td:
            source=Path(td)/"src"; source.mkdir()
            (source/"test.py").write_text("x = 3\n",encoding="utf8")
            copy=Path(td)/"work";copy.mkdir()
            original=make_snapshot(source,copy,["test.py"])
            self.assertEqual(original,{"test.py":(source/"test.py").read_bytes().decode("utf8")})
            self.assertEqual((copy/"test.py").read_bytes(),(source/"test.py").read_bytes())
            def check(root):
                correct=(root/"test.py").read_text()=="x = 4\n"
                return {"returncode":0 if correct else 1,"stdout":str(correct)}
            seq=iter([{"tool":"tests","args":{}},{"tool":"shell","args":{"dialect":"bash","argv":["cat","test.py"]}},
                      {"tool":"edit","args":{"path":"test.py","old":"3","new":"4"}},{"tool":"tests","args":{}},
                      {"tool":"final","args":{"answer":"The local check passed.","confidence":"high"}}])
            ep=run_episode(lambda m:wire(next(seq)),"Fix the fixture",WorkspaceTools(copy,allowed_files=["test.py"],test_runner=check),ReferenceLibrary(),5)
            self.assertEqual(ep["stop"],"model_final")
            self.assertEqual([e["observation"]["returncode"] for e in ep["events"][:-1]],[1,0,0,0])
            self.assertEqual((source/"test.py").read_text(),"x = 3\n")
            self.assertAlmostEqual(reward_for(ep,{"passed":True})["brier"],.01)

    def test_invalid_actions_do_not_report_completion(self):
        with tempfile.TemporaryDirectory() as td:
            ep=run_episode(lambda m:"unstructured answer","check",WorkspaceTools(Path(td),allowed_files=[]),ReferenceLibrary(),5)
            self.assertIsNone(ep["completion"])
            self.assertEqual(ep["stop"],"invalid_actions")

    def test_source_labels_and_bounded_retrieval(self):
        docs=ReferenceLibrary({"docs/rates.md":{"text":"Use ceiling division for quotas.","source":"docs/rates.md"}})
        self.assertIn("docs/rates.md",docs.lookup({"query":"quotas"})["stdout"])
        self.assertFalse(docs.lookup({"query":"nope"})["ok"])
        result=observation_content({"tool":"read","ok":True,"stdout":"<|tool|>"})
        self.assertNotIn("<|tool|>",result)
        self.assertEqual(json.loads(result)["stdout"],"<|tool|>")
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);inp=p/"rows"
            inp.write_text(json.dumps({"prompt":"Compute weekly rainfall averages","response":"def avg(xs): return sum(xs)/len(xs)","source":"fixture"})+"\n",encoding="utf8")
            build_index(inp,p/"idx")
            with ExampleIndex(p/"idx") as index:
                self.assertEqual(index.search("Compute weekly rainfall averages"),[])
                self.assertEqual(len(index.search("weekly rainfall by county")),1)
