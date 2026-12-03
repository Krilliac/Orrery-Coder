"""Benign source/version/restart/provenance tests; no model or network calls."""
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from create_demo import create,QUESTIONS,PYTHON_FACTS
from memory import HERE,ORRERY,PersistentReferenceLibrary,digest


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='test-',dir=HERE)
        self.root=Path(self.temp.name).resolve();assert self.root.is_relative_to(HERE.resolve())
        self.demo=self.root/'demo';create(self.demo)
        self.db=self.root/'memory.sqlite';self.catalog=self.demo/'demo-alpha/catalog.json'

    def tearDown(self):
        assert self.root.resolve().is_relative_to(HERE.resolve())
        self.temp.cleanup()

    def library(self,scope='demo-alpha'):
        return PersistentReferenceLibrary(self.db,self.demo/scope/'catalog.json',scope)

    def cli(self,*args,scope='demo-alpha'):
        result=subprocess.run([sys.executable,'-B',str(HERE/'memory.py'),'--db',str(self.db),'--catalog',str(self.demo/scope/'catalog.json'),'--scope',scope,*args],capture_output=True,text=True)
        if result.returncode:raise AssertionError(result.stderr[-2000:])
        return json.loads(result.stdout.splitlines()[-1])

    def save(self,path,value):path.write_text(json.dumps(value),encoding='utf-8')
    def catalog_value(self):return json.loads(self.catalog.read_text())

    def test_independent_process_restart_and_project_scope(self):
        first=self.cli('ask',QUESTIONS[0][1]);second=self.cli('recall',QUESTIONS[0][1])
        self.assertEqual(first['knowledge']['answer'],'3');self.assertEqual(second['knowledge']['answer'],'3')
        self.assertEqual(first['knowledge']['fact_id'],second['knowledge']['fact_id'])
        self.assertEqual(self.cli('status')['retrievals'],2)
        self.assertEqual(self.cli('ask',QUESTIONS[0][1],scope='demo-beta')['knowledge']['answer'],'5')
        self.assertEqual(self.cli('recall',QUESTIONS[0][1])['knowledge']['answer'],'3')

    def test_revision_corrects_and_removal_invalidates_export(self):
        old=self.root/'old.jsonl';self.cli('export','--out',str(old))
        rows=[json.loads(line) for line in old.read_text().splitlines()]
        settings=self.demo/'demo-alpha/settings.json';values=json.loads(settings.read_text());values['worker_count']=7;del values['artifact_suffix'];self.save(settings,values)
        catalog=self.catalog_value();catalog['sources'][0]['revision']='demo-v2';self.save(self.catalog,catalog)
        self.assertEqual(self.cli('recall',QUESTIONS[0][1])['knowledge']['answer'],'7')
        with self.library() as library:
            old_worker=next(r for r in rows if r['question']==QUESTIONS[0][1])
            self.assertFalse(library.validate_record(old_worker)['valid'])
            new=self.root/'new.jsonl';library.export(new)
            fresh=[json.loads(line) for line in new.read_text().splitlines()]
            self.assertEqual(len(fresh),6)
            self.assertEqual(next(r['answer'] for r in fresh if r['question']==QUESTIONS[0][1]),'7')
            self.assertNotIn(QUESTIONS[2][1],[r['question'] for r in fresh])
            self.assertTrue(all(library.validate_record(r)['valid'] for r in fresh))

    def test_missing_untrusted_and_retracted_sources_excluded(self):
        self.cli('ask',PYTHON_FACTS[0]['question'])
        notes=self.demo/'demo-alpha/python-notes.json';value=json.loads(notes.read_text());value['facts'][0]['retracted']=True;self.save(notes,value)
        with self.library() as library:
            result=library.ask(PYTHON_FACTS[0]['question']);self.assertFalse(result['ok'])
            target=self.root/'retracted.jsonl';library.export(target)
            self.assertEqual(len(target.read_text().splitlines()),6)
        notes.unlink()
        catalog=self.catalog_value()
        (self.demo/'demo-alpha/untrusted.json').write_text('{"value":"UNVERIFIED_PRIVATE_SENTINEL"}',encoding='utf-8')
        catalog['sources'].append({'id':'untrusted','path':'untrusted.json','kind':'json_settings','trusted':False,'facts':[{'id':'x','question':'What is untrusted value?','pointer':['value']}]})
        self.save(self.catalog,catalog)
        with self.library() as library:
            target=self.root/'missing.jsonl';library.export(target)
            self.assertEqual(len(target.read_text().splitlines()),4)
            self.assertNotIn('UNVERIFIED_PRIVATE_SENTINEL','\n'.join(library.db.iterdump()))

    def test_conflicting_sources_quarantined_then_retired(self):
        catalog=self.catalog_value();other=self.demo/'demo-alpha/alternate.json';self.save(other,{'worker_count':99})
        catalog['sources'].append({'id':'alternate','path':'alternate.json','kind':'json_settings','trusted':True,'revision':'v1','facts':[{'id':'workers','question':QUESTIONS[0][1],'pointer':['worker_count']}]})
        self.save(self.catalog,catalog)
        with self.library() as library:
            self.assertFalse(library.ask(QUESTIONS[0][1])['ok'])
            target=self.root/'conflicts.jsonl';library.export(target)
            rows=[json.loads(line) for line in target.read_text().splitlines()]
            self.assertNotIn(QUESTIONS[0][1],[r['question'] for r in rows])
            self.assertGreaterEqual(library.status()['facts'].get('conflict',0),2)
        catalog['sources'].pop();self.save(self.catalog,catalog)
        self.assertEqual(self.cli('recall',QUESTIONS[0][1])['knowledge']['answer'],'3')

    def test_failed_wasi_verification_and_bounded_retries(self):
        notes=self.demo/'demo-alpha/python-notes.json';value=json.loads(notes.read_text());value['facts'][0]['value']=9;self.save(notes,value)
        with self.library() as library:
            target=self.root/'rejected.jsonl';library.export(target)
            rows=[json.loads(line) for line in target.read_text().splitlines()]
            self.assertNotIn(PYTHON_FACTS[0]['question'],[r['question'] for r in rows])
            self.assertGreater(library.status()['gaps'].get('pending',0),0)
            for _ in range(3):
                result=library.research(max_jobs=2,max_rounds=1,max_seconds=10)
                self.assertLessEqual(result['jobs_attempted'],2)
            attempts=library.db.execute('SELECT max(attempts) FROM gaps').fetchone()[0]
            self.assertLessEqual(attempts,2)
            self.assertGreater(library.status()['gaps'].get('unresolved',0),0)

    def test_no_unregistered_prompt_secret_or_model_output_ingestion(self):
        sentinel='UNREGISTERED_PRIVATE_MESSAGE_91'
        (self.demo/'demo-alpha/private-prompt-history.json').write_text(sentinel,encoding='utf-8')
        values=json.loads((self.demo/'demo-alpha/settings.json').read_text());values['password']=sentinel;self.save(self.demo/'demo-alpha/settings.json',values)
        catalog=self.catalog_value();catalog['sources'].append({'id':'denied','path':'secrets.json','kind':'json_settings','trusted':True,'facts':[{'id':'x','question':'Private property?','pointer':['value']}]})
        (self.demo/'demo-alpha/secrets.json').write_text(json.dumps({'value':sentinel}),encoding='utf-8');self.save(self.catalog,catalog)
        with self.library() as library:
            self.assertFalse(library.ask(sentinel)['ok']);library.learn(sentinel,confidence=.2)
            with self.assertRaises(TypeError):library.learn(sentinel,model_answer=sentinel)
            target=self.root/'public-only.jsonl';library.export(target)
            self.assertNotIn(sentinel,'\n'.join(library.db.iterdump()))
            self.assertNotIn(sentinel,target.read_text())
            self.assertNotIn(sentinel,library.status().__repr__())

    def test_real_gap_resolved_after_source_added_across_processes(self):
        question='What is the project checkpoint interval?'
        self.assertFalse(self.cli('ask',question)['ok'])
        stopped=self.cli('scheduler','--max-jobs','2','--max-rounds','2')
        self.assertIn(stopped['stop'],('no_new_evidence','no_due_gaps','job_budget'))
        catalog=self.catalog_value();self.save(self.demo/'demo-alpha/checkpoint.json',{'interval':12})
        catalog['sources'].append({'id':'checkpoint-notes','path':'checkpoint.json','kind':'json_settings','trusted':True,'revision':'added-v1','tag':'synthetic_project_settings','facts':[{'id':'interval','question':question,'pointer':['interval']}]})
        self.save(self.catalog,catalog)
        result=self.cli('scheduler','--max-jobs','2','--max-rounds','2')
        self.assertEqual(result['stop'],'no_due_gaps')
        self.assertEqual(self.cli('recall',question)['knowledge']['answer'],'12')
        self.assertGreaterEqual(self.cli('status')['gaps'].get('resolved',0),1)
        unknown=self.cli('ask','Which entirely unregistered galaxy is green?');self.assertFalse(unknown['ok'])

    def test_actual_docs_run_episode_receipt_and_observed_use(self):
        sys.path.insert(0,str(ORRERY))
        from orrery.tool_agent import run_episode
        from orrery.tool_protocol import wire
        from orrery.workspace_tools import WorkspaceTools
        workspace=self.root/'workspace';workspace.mkdir()
        actions=iter([{'tool':'docs','args':{'query':QUESTIONS[0][1]}},{'tool':'final','args':{'answer':'3','confidence':'high'}}])
        with self.library() as library:
            episode=run_episode(lambda messages:wire(next(actions)),QUESTIONS[0][1],WorkspaceTools(workspace,allowed_files=[]),library,max_actions=2)
            receipt=episode['events'][0]['observation'];self.assertTrue(receipt['ok']);self.assertIn('Answer: 3',receipt['stdout'])
            self.assertEqual(episode['stop'],'model_final')
            self.assertEqual(episode['completion']['message'],'3')
            proof_digest=digest(json.dumps({'receipt':receipt,'answer_verified':True},sort_keys=True))
            library.observe(receipt['knowledge']['fact_id'],passed=True,evidence_digest=proof_digest)
            target=self.root/'used.jsonl';library.export(target,used_only=True)
            rows=[json.loads(line) for line in target.read_text().splitlines()];self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['observed_successes'],1)
            altered=dict(rows[0]);altered['answer']='4';self.assertFalse(library.validate_record(altered)['valid'])

    def test_malformed_revision_fails_closed_and_research_defers(self):
        self.cli('ask',PYTHON_FACTS[0]['question'])
        notes=self.demo/'demo-alpha/python-notes.json';self.save(notes,[])
        with self.library() as library:
            self.assertFalse(library.ask(PYTHON_FACTS[0]['question'])['ok'])
            target=self.root/'format-rejected.jsonl';library.export(target)
            self.assertEqual(len(target.read_text().splitlines()),4)
        self.save(self.catalog,[])
        self.assertEqual(self.cli('ask',QUESTIONS[0][1])['status'],'source_error')

    def test_research_checks_budget_before_behavior_probes(self):
        with self.library() as library:
            library.learn('An out-of-catalog research question',confidence=.1)
            result=library.research(max_jobs=2,max_rounds=2,max_seconds=1)
            self.assertEqual(result['stop'],'time_budget')
            self.assertTrue(result['changes'][0]['budget_exhausted'])
            self.assertEqual(library.ask(PYTHON_FACTS[0]['question'])['knowledge']['answer'],'0')

    def test_export_validation_binds_approval_paths_and_training_messages(self):
        import copy
        with self.library() as library:
            target=self.root/'bound.jsonl';library.export(target)
            row=json.loads(target.read_text().splitlines()[0]);self.assertTrue(library.validate_record(row)['valid'])
            for key,value in (('status','rejected'),('approved',False),('source_path','../other.json'),('tag','invented_real_source'),('verification',{'kind':'invented'})):
                changed=copy.deepcopy(row);changed[key]=value;self.assertFalse(library.validate_record(changed)['valid'])
            changed=copy.deepcopy(row);changed['messages'][-1]['content']='unsupported answer';self.assertFalse(library.validate_record(changed)['valid'])

if __name__=='__main__':unittest.main(verbosity=2)
