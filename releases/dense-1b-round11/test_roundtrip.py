"""Independent decoder roundtrips, ZIP/GGUF dedup, XOR, corruption and path gates."""
from pathlib import Path
import hashlib,json,random,struct,subprocess,sys,tempfile,time,unittest,zipfile
import build,restore
from unittest.mock import patch
HOME=Path(__file__).resolve().parent
def st_file(path,data):
 header=json.dumps({'weight':{'dtype':'F32','shape':[len(data)//4],'data_offsets':[0,len(data)]}},separators=(',',':')).encode();header+=b' '*((-len(header))%8);path.write_bytes(struct.pack('<Q',len(header))+header+data)
def gg_file(path,data):
 key=b'general.alignment';kv=struct.pack('<Q',len(key))+key+struct.pack('<II',4,32);name=b'weight';tensor=struct.pack('<Q',len(name))+name+struct.pack('<IQIQ',1,len(data)//4,0,0)
 header=b'GGUF'+struct.pack('<IQQ',3,1,1)+kv+tensor;header+=b'\0'*((-len(header))%32);path.write_bytes(header+data)
class Roundtrip(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=HOME,prefix='selftest-');self.root=Path(self.tmp.name);self.b=build.Builder(self.root,self.root/'stage',time.monotonic()+60);self.raw=random.Random(7).randbytes(4<<20)
 def tearDown(self):self.tmp.cleanup()
 def test_xor_and_exact_restore(self):
  first=self.root/'selected.safetensors';second=self.root/'variant.safetensors';st_file(first,self.raw);mask=(b'\1'+b'\0'*63)*(len(self.raw)//64);st_file(second,restore.xor_bytes(self.raw,mask))
  self.b.add_file(first,standalone=True,reference=True);self.b.add_file(second,delta=True)
  self.assertTrue(any(x['codec']=='zlib-xor' for x in self.b.m['chunks'].values()))
  self.assertTrue(all(x['bytes']<=128<<20 for x in self.b.m['parts'].values()))
 def test_stored_kit_reuses_gguf_payload_and_restores_zip(self):
  model=self.root/'model.gguf';kit=self.root/'kit.zip';gg_file(model,self.raw);self.b.add_file(model,standalone=True);before=set(self.b.m['chunks'])
  with zipfile.ZipFile(kit,'w',compression=zipfile.ZIP_STORED) as z:z.write(model,'models/model.gguf');z.writestr('README.txt','Model kit')
  name=self.b.add_file(kit,standalone=True);entry=self.b.m['files'][name]
  shared=[key for key in entry['chunks'] if key in before];self.assertGreaterEqual(sum(self.b.m['chunks'][x]['raw_bytes'] for x in shared),len(self.raw))
 def test_corrupt_part_is_rejected(self):
  model=self.root/'data.bin';model.write_bytes(self.raw);name=self.b.add_file(model);asset=next(iter(self.b.m['parts']));path=self.b.parts/asset
  with path.open('r+b') as f:f.seek(-1,2);old=f.read(1);f.seek(-1,2);f.write(bytes([old[0]^1]))
  reader=restore.Reader(self.b.m,self.b.parts)
  with self.assertRaises(ValueError):reader.chunk(self.b.m['files'][name]['chunks'][0])
 def test_corruption_then_retry_leaves_no_partial_target(self):
  source=self.root/'source.bin';source.write_bytes(self.raw);name=self.b.add_file(source);asset=next(iter(self.b.m['parts']));file=self.b.parts/asset;original=file.read_bytes()
  file.write_bytes(original[:-1]+bytes([original[-1]^1]));target=self.root/'restored.bin';reader=restore.Reader(self.b.m,self.b.parts)
  with self.assertRaises(ValueError):reader.write_file(self.b.m['files'][name],target)
  self.assertFalse(target.exists());self.assertEqual(list(self.root.glob('.orrery-restore-*')),[])
  file.write_bytes(original);reader.write_file(self.b.m['files'][name],target);self.assertEqual(target.read_bytes(),self.raw)
 def test_concurrent_different_output_is_not_replaced(self):
  source=self.root/'source.bin';source.write_bytes(self.raw);name=self.b.add_file(source);target=self.root/'restored.bin';reader=restore.Reader(self.b.m,self.b.parts)
  def concurrent_writer(first,last):
   Path(last).write_bytes(b'concurrent-owner');raise FileExistsError('concurrent')
  with patch('restore.publish_new',side_effect=concurrent_writer):
   with self.assertRaises(FileExistsError):reader.write_file(self.b.m['files'][name],target)
  self.assertEqual(target.read_bytes(),b'concurrent-owner');self.assertEqual(list(self.root.glob('.orrery-restore-*')),[])
 def test_path_and_asset_gates(self):
  for text in ['../outside','C:/user','.ssh/../file','/absolute','a\\b']:
   with self.subTest(text=text):
    with self.assertRaises(ValueError):restore.checked_relative(text)
  with self.assertRaises(ValueError):restore.Reader(self.b.m,self.b.parts).verify_asset('../../outside')
 def test_final_catalog_portability_and_ready_closure(self):
  source=self.root/'data.bin';source.write_bytes(self.raw);name=self.b.add_file(source);self.b.ready('test',[name]);snapshot=self.b.out/'manifests/manifest-0001.json';before=snapshot.read_bytes()
  manifest=self.b.out/'manifest.json';record=json.loads(manifest.read_text(encoding='utf8'));record['parts']['unused-record']={'bytes':1,'sha256':'0'*64};build.write(manifest,record)
  build.write(self.b.out/'COMPLETE.json',{'complete':True,'manifest_sha256':restore.sha_file(manifest)})
  result=subprocess.run([sys.executable,str(HOME/'finalize.py'),'--stage',str(self.b.out)],capture_output=True,text=True,timeout=20)
  self.assertEqual(result.returncode,0,result.stderr);final=json.loads(manifest.read_text(encoding='utf8'));self.assertNotIn('source_root',final);self.assertNotIn('unused-record',final['parts']);self.assertEqual(snapshot.read_bytes(),before)
  audit=json.loads((self.b.out/'FINAL-CATALOG-AUDIT.json').read_text(encoding='utf8'));self.assertEqual(audit['missing_from_READY_union'],[]);self.assertEqual(audit['removed_unused_part_records'],1)
if __name__=='__main__':unittest.main(verbosity=2)
