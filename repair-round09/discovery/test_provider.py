"""CPU integration checks; behavior is executed only inside pinned CPython WASI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from provider import HERE,DiscoveryReferenceLibrary,initialize,parse_probe,save


class DiscoveryTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory(prefix="test-state-",dir=HERE)
  self.root=Path(self.temp.name);self.policy=initialize(self.root,scope="discovery-test")
 def tearDown(self):self.temp.cleanup()
 def cli(self,query):
  run=subprocess.run([sys.executable,str(HERE/'provider.py'),'--state',str(self.root),'recall',query],capture_output=True,text=True,timeout=45)
  self.assertEqual(run.returncode,0,run.stderr);return json.loads(run.stdout)
 def test_untrusted_probe_grammar_and_budget(self):
  rejected=["os.system('echo hi')","bisect.bisect_right(__import__('os'),2)","bisect.bisect_right([1]*1000,1)",
   "bisect.bisect_right([x for x in range(3)],1)","bisect.bisect_right([1],1).__class__", "heapq.nlargest(100,[1])",
   "itertools.islice([1],1000000)","statistics.mean([10**100])","statistics.mean([[[[1]]]])",
   "bisect.bisect_right([1],x=1)","bisect.bisect_right([1],1);print(3)","getattr(bisect,'bisect_right')([1],1)",
   "statistics.mean([float('nan')])","bisect.bisect_right([1],1,**{})","heapq.nsmallest(True,[1])"]
  for query in rejected:
   with self.subTest(query=query):
    with self.assertRaises((ValueError,SyntaxError)):parse_probe(query,self.policy)
  with DiscoveryReferenceLibrary(self.root) as library:
   for query in rejected+['docs: os.system','docs: imaginary.frobnicate','docs: unfamiliar gibberish api']:
    receipt=library.lookup({'query':query if query.startswith('docs:') else 'probe: '+query})
    self.assertFalse(receipt['ok']);self.assertEqual(receipt['status'],'unsupported')
   self.assertEqual(library.status()['facts'],{})
 def test_dynamic_docs_and_repeated_observations_restart_export(self):
  cases=[('docs: statistics.quantiles',None),('probe: bisect.bisect_right([3,3,5,8],3)','2'),
         ('probe: heapq.nsmallest(3,[9,2,7,1,5])','[1,2,5]')]
  with DiscoveryReferenceLibrary(self.root) as library:
   self.assertEqual(library.registry,[])
   for query,answer in cases:
    receipt=library.lookup({'query':query});self.assertTrue(receipt['ok'],receipt)
    self.assertTrue(receipt['discovery']['newly_generated'])
    if answer is not None:self.assertEqual(receipt['knowledge']['answer'],answer)
   self.assertEqual(len(library.registry),3)
   for row in library.registry:
    if row['kind']=='wasi_probe':
     self.assertEqual(row['evidence']['repeat_count'],2);self.assertTrue(row['evidence']['outputs_match'])
   exported=library.export(self.root/'verified.jsonl');self.assertEqual(exported['rows'],3)
   rows=[json.loads(line) for line in (self.root/'verified.jsonl').read_text().splitlines()]
   self.assertTrue(all(library.validate_record(row)['valid'] for row in rows))
  for query,answer in cases:
   receipt=self.cli(query);self.assertTrue(receipt['ok'],receipt)
   self.assertFalse(receipt['discovery']['newly_generated'])
   if answer is not None:self.assertEqual(receipt['knowledge']['answer'],answer)
 def test_note_tamper_and_source_fingerprint_drift(self):
  query='docs: bisect.bisect_left'
  with DiscoveryReferenceLibrary(self.root) as library:
   self.assertTrue(library.lookup({'query':query})['ok']);library.export(self.root/'before.jsonl')
   before=json.loads((self.root/'before.jsonl').read_text());record=library.registry[0]
  note=self.root/'records'/(record['id']+'.json');forged=json.loads(note.read_text());forged['facts'][0]['value']='forged';save(note,forged)
  with DiscoveryReferenceLibrary(self.root) as library:
   self.assertFalse(library.validate_record(before)['valid'])
   fresh=library.lookup({'query':query});self.assertTrue(fresh['ok']);self.assertNotEqual(fresh['knowledge']['answer'],'forged')
   self.assertTrue(fresh['discovery']['newly_generated'])
  policy=json.loads((self.root/'policy.json').read_text());policy['revision']='owner-v2';save(self.root/'policy.json',policy)
  with DiscoveryReferenceLibrary(self.root) as library:
   self.assertFalse(library.validate_record(before)['valid'])
   after=library.lookup({'query':query});self.assertTrue(after['ok'])
   self.assertNotEqual(after['discovery']['source_fingerprint'],record['fingerprint'])
 def test_guest_failure_is_not_a_fact(self):
  with DiscoveryReferenceLibrary(self.root) as library:
   receipt=library.lookup({'query':'probe: statistics.mean([])'})
   self.assertFalse(receipt['ok']);self.assertEqual(library.registry,[])
   self.assertEqual(library.status()['facts'],{})

if __name__=='__main__':unittest.main(verbosity=2)
