"""Benign scope/integrity/roundtrip/payload tests; no model inference or network."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from portable import HERE,api,augment_payload,restore,snapshot,verify_bundle


class PortableTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='test-',dir=HERE);self.root=Path(self.temp.name).resolve()
        assert self.root.is_relative_to(HERE.resolve())
        self.bundle=self.root/'bundle';shutil.copytree(HERE/'bundle-alpha',self.bundle)
    def tearDown(self):
        assert self.root.resolve().is_relative_to(HERE.resolve());self.temp.cleanup()
    def payload(self):return {'model':'unchanged-model-alias','messages':[{'role':'system','content':'Caller policy.'},{'role':'user','content':'Earlier','caller_tag':'preserve'},{'role':'assistant','content':'Reply'},{'role':'user','content':'Now?'}],'temperature':0.2,'max_tokens':19,'metadata':{'caller':'keep'}}
    def library(self):return api().PersistentReferenceLibrary(self.root/'client.sqlite',HERE/'bundle-alpha/catalog.json','demo-alpha')

    def test_bundle_single_scope_no_database_or_weights(self):
        manifest,rows=verify_bundle(self.bundle,'demo-alpha')
        self.assertEqual(len(rows),7);self.assertFalse(manifest['includes_sqlite']);self.assertFalse(manifest['includes_model_weights'])
        self.assertNotIn(b'demo-beta',b''.join(p.read_bytes() for p in self.bundle.iterdir() if p.is_file()))

    def test_independent_directory_rebuild_and_lookup(self):
        out=self.root/'restored';result=restore(self.bundle,'demo-alpha',out)
        self.assertEqual(result['facts_rebuilt'],7);self.assertTrue(result['all_row_source_evidence_fingerprints_valid'])
        self.assertTrue((out/'state.sqlite').exists());self.assertFalse(result['raw_sqlite_copied'])

    def test_changed_source_and_extra_scope_rejected(self):
        settings=self.bundle/'settings.json';values=json.loads(settings.read_text());values['worker_count']=77;settings.write_text(json.dumps(values),encoding='utf-8')
        with self.assertRaises(ValueError):verify_bundle(self.bundle,'demo-alpha')
        settings.write_bytes((HERE/'bundle-alpha/settings.json').read_bytes())
        (self.bundle/'other-project.json').write_text('{"scope":"other"}',encoding='utf-8')
        with self.assertRaises(ValueError):verify_bundle(self.bundle,'demo-alpha')

    def test_scope_and_path_mismatch_rejected(self):
        with self.assertRaises(ValueError):verify_bundle(self.bundle,'demo-beta')
        manifest=json.loads((self.bundle/'manifest.json').read_text());manifest['files']['../outside']={'size':0,'sha256':'0'*64}
        (self.bundle/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        with self.assertRaises(ValueError):verify_bundle(self.bundle,'demo-alpha')

    def test_unselected_settings_do_not_enter_snapshot(self):
        source=self.root/'source';shutil.copytree(HERE.parent/'knowledge/demo/demo-alpha',source)
        values=json.loads((source/'settings.json').read_text());values['unselected_note']='BENIGN_UNSELECTED_MARKER';(source/'settings.json').write_text(json.dumps(values),encoding='utf-8')
        with self.assertRaises(ValueError):snapshot(source/'catalog.json','demo-alpha',self.root/'rejected')
        copied=b''.join(p.read_bytes() for p in (self.root/'rejected').rglob('*') if p.is_file())
        self.assertNotIn(b'BENIGN_UNSELECTED_MARKER',copied)

    def test_bridge_preserves_original_messages_and_fields(self):
        original=self.payload();before=copy.deepcopy(original)
        with self.library() as library:augmented,proof=augment_payload(original,library,'What is the configured worker count?','demo-alpha')
        self.assertEqual(original,before);self.assertTrue(proof['injected'])
        index=proof['insertion_index'];self.assertEqual(augmented['messages'][:index]+augmented['messages'][index+1:],before['messages'])
        self.assertEqual({k:v for k,v in augmented.items() if k!='messages'},{k:v for k,v in before.items() if k!='messages'})
        self.assertIn('<verified-project-evidence>',augmented['messages'][index]['content'])

    def test_missing_fact_and_budget_do_not_rewrite_caller(self):
        original=self.payload()
        with self.library() as library:
            unchanged,proof=augment_payload(original,library,'UNREGISTERED_SYMBOL_413','demo-alpha')
            self.assertFalse(proof['injected']);self.assertEqual(unchanged,original)
            with self.assertRaises(ValueError):augment_payload(original,library,'What is the configured worker count?','demo-alpha',evidence_bytes=256)
            with self.assertRaises(ValueError):augment_payload(original,library,'What is the configured worker count?','demo-beta')

    def test_new_source_revision_changes_context_not_model(self):
        out=self.root/'restored';restore(self.bundle,'demo-alpha',out)
        settings=out/'settings.json';values=json.loads(settings.read_text());values['worker_count']=9;settings.write_text(json.dumps(values),encoding='utf-8')
        with api().PersistentReferenceLibrary(out/'state.sqlite',out/'catalog.json','demo-alpha') as library:
            augmented,proof=augment_payload(self.payload(),library,'What is the configured worker count?','demo-alpha')
            self.assertEqual(proof['lookup_receipt']['knowledge']['answer'],'9')
            original_worker=next(r for r in [json.loads(line) for line in (out/'facts.jsonl').read_text().splitlines()] if r['question']=='What is the configured worker count?')
            self.assertFalse(library.validate_record(original_worker)['valid'])
            self.assertFalse(proof['model_weights_touched'])

    def test_actual_sonder_builder_with_offline_stub(self):
        from sonder_transport_probe import run
        result,augmented,posts=run(HERE/'restored-alpha','demo-alpha')
        self.assertEqual(result['mode'],'OFFLINE_TRANSPORT_STUB_ONLY');self.assertTrue(result['actual_gateway_generate_used'])
        self.assertTrue(result['provenance_binding_validated']);self.assertEqual(result['network_requests'],0)

if __name__=='__main__':unittest.main(verbosity=2)
