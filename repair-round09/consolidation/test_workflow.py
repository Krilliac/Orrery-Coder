"""CPU harness tests, distinct from all measured model-generated episodes."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from common import H,W,sha,write,read,library,memory_module
import registry
from cycle import DocsOnlyTools


class WorkflowTests(unittest.TestCase):
    def test_registered_docs_episode_fixture(self):
        memory_module()
        from orrery.tool_agent import run_episode
        from orrery.tool_protocol import wire
        calls=iter([wire({'tool':'docs','args':{'query':'What is the configured worker count?'}}),wire({'tool':'final','args':{'answer':'3','confidence':'high'}})])
        with library('demo-alpha',H/'test-memory')as lib:
            result=run_episode(lambda _:next(calls),'Project scope: demo-alpha. What is the configured worker count?',DocsOnlyTools(),lib,max_actions=2)
        self.assertEqual(result['completion']['message'],'3')
        self.assertEqual(result['events'][0]['observation']['knowledge']['answer'],'3')
        # These actions are explicitly scripted test fixtures, never model scores.

    def test_no_model_host_commands(self):
        rejected=DocsOnlyTools().run({'tool':'shell','args':{'argv':['anything']}})
        self.assertFalse(rejected['ok']);self.assertEqual(rejected['status'],'rejected')

    def test_capability_policy_fixture(self):
        memory_module()
        from query import capability_episode,CAPABILITY_SYSTEM
        from orrery.tool_protocol import wire
        class ScriptedFixtureActor:
            def choose_tool(self,messages):
                self.asserted_system=messages[0]['content'];return {'tool':'docs','fixture_only':True}
            def __call__(self,messages):
                from orrery.posttrain_code import validate_messages
                validate_messages(messages,True)
                return wire({'tool':'final','args':{'answer':'3','confidence':'high'}})
        actor=ScriptedFixtureActor()
        with library('demo-alpha',H/'test-memory')as lib:
            report=capability_episode(actor,'What is the configured worker count?','demo-alpha',lib)
        self.assertEqual(actor.asserted_system,CAPABILITY_SYSTEM);self.assertEqual(report['answer'],'3')
        self.assertFalse(report['free_query_generation']);self.assertFalse(report['source_grounded_fallback_used'])
        self.assertEqual(report['docs_query_origin'],'host_supplied_user_question')

    def test_atomic_withhold_and_stale_fallback_fixture(self):
        with tempfile.TemporaryDirectory(dir=H,prefix='registry-test-')as temporary:
            root=Path(temporary);run=root/'run';run.mkdir();bundle=root/'bundle';bundle.mkdir()
            base=root/'base';parent=root/'parent';candidate=run/'memory-adapter.safetensors'
            for path in(base,parent,candidate):path.write_bytes(path.name.encode())
            write(bundle/'manifest.json',{})
            result={'complete':True,'guard_pass':False,'preliminary_improvement':False,'parent_weights_sha256':sha(base),'starting_adapter_sha256':sha(parent),'candidate_adapter_sha256':sha(candidate)}
            write(run/'RESULT.json',result)
            artifacts={}
            for name in('before-episodes.json','after-episodes.json','before-guard.json','after-guard.json'):write(run/name,{});artifacts[name]=sha(run/name)
            independent=root/'independent.json';write(independent,{'result_sha256':sha(run/'RESULT.json'),'artifacts':artifacts,'independently_scored':True,'improved':False,'guard_pass':False})
            with patch.multiple(registry,H=root,REGISTRY=root/'registry.json',BASE=base,PARENT=parent),patch.object(registry,'validate_bundle',return_value={'valid':True}):
                entry=registry.decision(run,bundle,independent)
                self.assertEqual(entry['status'],'withheld');self.assertEqual(registry.resolve()['adapter'],str(parent))
                self.assertFalse((root/'registry.lock').exists());self.assertFalse((root/'registry.json.pending').exists())
                candidate.unlink();fallback=registry.resolve()
                self.assertFalse(fallback['candidate_current']);self.assertEqual(fallback['adapter'],str(parent))
                write(root/'registry.json',[]);fallback=registry.resolve()
                self.assertFalse(fallback['candidate_current']);self.assertEqual(fallback['adapter'],str(parent))


if __name__=='__main__':unittest.main()
