"""Byte-exact, bounded, offline heavy-artifact staging. No uploads or pickle loads."""
from __future__ import annotations
from pathlib import Path
import argparse,collections,hashlib,json,os,re,struct,tempfile,time,uuid,zipfile,zlib
import restore
ROOTS=['model-round04','compute-lab05','compute-publication05','repair-round06','training-round07','training-round08','repair-round09','orrery-round10','orrery-round11']
SKIP={'.git','__pycache__','.pytest_cache','.venv','venv','runtime-env','node_modules','.cache'}
CHUNK=4<<20;PART_LIMIT=96<<20;MAGIC=b'ORRH1\0\0\1'
BASE_SHA='45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84'
COMPANIONS=['config.json','configuration_orrery.py','modeling_orrery.py','tokenizer.json','tokenizer_config.json','chat_template.jinja','generation_config.json','LICENSE','model.safetensors.index.json','growth.json','continued-training.json']
def sha(path):return restore.sha_file(path)
def write(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.name+'.new');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8');temporary.replace(path)
def scan(root):
 files=[]
 for name in ROOTS:
  stack=[root/name]
  while stack:
   directory=stack.pop()
   if not directory.exists():continue
   for item in os.scandir(directory):
    p=Path(item.path)
    if item.is_symlink():continue
    if item.is_dir(follow_symlinks=False):
     if item.name not in SKIP and not p.is_junction():stack.append(p)
    else:files.append(p)
 return files
def safetensor_ranges(file,base=0,length=None):
 length=length if length is not None else file.stat().st_size
 with file.open('rb') as f:
  f.seek(base);size=struct.unpack('<Q',f.read(8))[0]
  if size>16<<20 or size+8>length:raise ValueError('Invalid safetensors header')
  header=json.loads(f.read(size));start=base+8+size;items=[]
  for name,entry in header.items():
   if name!='__metadata__':
    lo,hi=entry['data_offsets']
    if hi>lo:items.append((start+lo,start+hi,'tensor:'+name))
  result=[(base,start-base,'header')];cursor=start
  for lo,hi,role in sorted(items):
   if lo<cursor or hi>base+length:raise ValueError('Invalid tensor extents')
   if lo>cursor:result.append((cursor,lo-cursor,'padding'))
   result.append((lo,hi-lo,role));cursor=hi
  if cursor<base+length:result.append((cursor,base+length-cursor,'padding'))
  return result
def gguf_ranges(file,base=0,length=None):
 length=length if length is not None else file.stat().st_size
 with file.open('rb') as f:
  f.seek(base)
  if f.read(4)!=b'GGUF':raise ValueError('Invalid GGUF')
  version,tensors,keys=struct.unpack('<IQQ',f.read(20));assert version in [2,3] and tensors<100000 and keys<100000
  sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
  def string():
   n=struct.unpack('<Q',f.read(8))[0]
   if n>16<<20:raise ValueError('Oversized GGUF string')
   return f.read(n).decode('utf8')
  def skip(kind):
   if kind==8:string();return None
   if kind==9:
    child,count=struct.unpack('<IQ',f.read(12))
    if child in sizes:f.seek(sizes[child]*count,1)
    else:
     for _ in range(count):skip(child)
    return None
   value=f.read(sizes[kind]);return int.from_bytes(value,'little') if kind in [0,2,4,10] else None
  alignment=32
  for _ in range(keys):
   key=string();kind=struct.unpack('<I',f.read(4))[0];value=skip(kind)
   if key=='general.alignment':alignment=value
  entries=[]
  for _ in range(tensors):
   name=string();dimensions=struct.unpack('<I',f.read(4))[0];f.seek(dimensions*8+4,1);offset=struct.unpack('<Q',f.read(8))[0];entries.append((offset,name))
  start=base+((f.tell()-base+alignment-1)//alignment)*alignment;result=[(base,start-base,'header')]
  for i,(offset,name) in enumerate(sorted(entries)):
   first=start+offset;last=start+sorted(entries)[i+1][0] if i+1<len(entries) else base+length
   if not start<=first<=last<=base+length:raise ValueError('GGUF extent escapes file')
   if last>first:result.append((first,last-first,'gguf:'+name))
  return result
def zip_ranges(file):
 length=file.stat().st_size;result=[];cursor=0
 with zipfile.ZipFile(file) as archive,file.open('rb') as f:
  for info in sorted(archive.infolist(),key=lambda v:v.header_offset):
   if info.compress_type!=zipfile.ZIP_STORED or info.is_dir() or info.file_size<128<<10:continue
   f.seek(info.header_offset);head=f.read(30)
   if head[:4]!=b'PK\x03\x04':raise ValueError('Invalid local ZIP header')
   name_length,extra_length=struct.unpack('<HH',head[26:30]);start=info.header_offset+30+name_length+extra_length;end=start+info.compress_size
   if start<cursor or end>length:raise ValueError('ZIP data extent escapes file')
   if start>cursor:result.append((cursor,start-cursor,'zip-wrapper'))
   if info.filename.lower().endswith('.gguf'):result.extend(gguf_ranges(file,start,info.file_size))
   elif info.filename.lower().endswith('.safetensors'):result.extend(safetensor_ranges(file,start,info.file_size))
   else:result.append((start,info.file_size,'zip-member:'+info.filename))
   cursor=end
 if cursor<length:result.append((cursor,length-cursor,'zip-wrapper'))
 return result or [(0,length,'raw')]
def ranges(file):
 if file.suffix=='.safetensors':result=safetensor_ranges(file)
 elif file.suffix=='.gguf':result=gguf_ranges(file)
 elif file.suffix=='.zip':result=zip_ranges(file)
 else:result=[(0,file.stat().st_size,'raw')]
 cursor=0
 for first,size,_ in result:
  if first!=cursor or size<0:raise ValueError('Noncontiguous file segmentation')
  cursor+=size
 if cursor!=file.stat().st_size:raise ValueError('Incomplete file segmentation')
 return result
class Builder:
 def __init__(self,workspace,out,deadline,resume=False,level=6):
  self.root=workspace.resolve();self.out=out.resolve();self.parts=self.out/'parts';self.parts.mkdir(parents=True,exist_ok=True);self.work=self.out/'verification-temp';self.work.mkdir(exist_ok=True)
  self.deadline=deadline;self.started=time.monotonic();self.active=None;self.pending=[];self.reference={};self.verified=set();self.reader=None;self.level=level
  self.m={'schema':restore.SCHEMA,'raw_chunk_limit':CHUNK,'asset_limit':128<<20,'parts':{},'chunks':{},'files':{},'sets':{},'external_files':{},'source_root':str(self.root),'verification':{},'notes':['No pickle deserialization or model execution.','Selected native/GGUF/kit have standalone inline chunk closures.','Other checkpoints may use reversible zlib-XOR against selected chunks.']}
  if resume:
   self.m=json.loads((self.out/'manifest.json').read_text(encoding='utf8'))
   if self.m['schema']!=restore.SCHEMA or self.m['source_root']!=str(self.root):raise ValueError('Resume manifest differs from workspace')
  self.base=self.root/'repair-round06/base-release/model.safetensors';self.external_id='published-dense-538m'
 def check_time(self):
  if time.monotonic()>self.deadline:raise TimeoutError('Bounded staging ceiling reached; published READY sets remain usable')
 def flush(self):
  if self.active is None:return
  handle,path,digest=self.active;handle.flush();os.fsync(handle.fileno());handle.close();value=digest.hexdigest();name='orrery-h1-'+value+'.bin';final=self.parts/name
  if final.exists():
   if sha(final)!=value:raise ValueError('Existing content-addressed part changed')
   path.unlink()
  else:path.rename(final)
  size=final.stat().st_size
  if size>PART_LIMIT:raise ValueError('Part exceeds bounded asset limit')
  self.m['parts'][name]={'sha256':value,'bytes':size}
  for key in self.pending:self.m['chunks'][key]['asset']=name
  self.active=None;self.pending=[]
 def add_frame(self,key,raw,encoded,codec,base=None):
  if self.active is not None and self.active[0].tell()+len(encoded)>PART_LIMIT:self.flush()
  if self.active is None:
   path=self.parts/('.pending-'+uuid.uuid4().hex+'.tmp');handle=path.open('xb');handle.write(MAGIC);digest=hashlib.sha256(MAGIC);self.active=(handle,path,digest)
  handle,path,digest=self.active;offset=handle.tell();handle.write(encoded);digest.update(encoded)
  descriptor={'codec':codec,'raw_bytes':len(raw),'offset':offset,'encoded_bytes':len(encoded),'encoded_sha256':hashlib.sha256(encoded).hexdigest()}
  if base:descriptor['base']=base
  self.m['chunks'][key]=descriptor;self.pending.append(key)
 def add_chunk(self,raw,standalone=False,basis=None):
  key=hashlib.sha256(raw).hexdigest();existing=self.m['chunks'].get(key)
  if existing and not (standalone and existing['codec']=='external'):return key
  encoded=zlib.compress(raw,self.level);codec='zlib';base=None
  if basis and basis!=key and len(raw)>=65536:
   # The basis is always from the already finalized selected checkpoint; the
   # current variant pack need not be closed for this independent read.
   reader=restore.Reader(self.m,self.parts,{self.external_id:self.base},self.verified);original=reader.chunk(basis)
   if len(original)==len(raw):
    candidate=zlib.compress(restore.xor_bytes(raw,original),self.level)
    if len(candidate)+64<len(encoded)*.95:encoded=candidate;codec='zlib-xor';base=basis
  self.add_frame(key,raw,encoded,codec,base);return key
 def seed_base(self):
  if sha(self.base)!=BASE_SHA:raise ValueError('Published base local identity failed')
  record=json.loads((self.base.parent/'manifest.json').read_text(encoding='utf8'))
  self.m['external_files'][self.external_id]={'sha256':BASE_SHA,'bytes':self.base.stat().st_size,'release':'https://github.com/Krilliac/Orrery-Coder/releases/tag/dense-538m-round04-base','release_id':466407863,'model_parts':record['model']['parts'],'published_assets':record['assets'],'remote_state':'Pinned local publication receipt; uploader independently verifies current remote assets.'}
  with self.base.open('rb') as source:
   for first,size,role in ranges(self.base):
    for position in range(0,size,CHUNK):
     source.seek(first+position);raw=source.read(min(CHUNK,size-position));key=hashlib.sha256(raw).hexdigest()
     self.m['chunks'].setdefault(key,{'codec':'external','raw_bytes':len(raw),'external_id':self.external_id,'offset':first+position})
  print(json.dumps({'stage':'published-base-verified','sha256':BASE_SHA,'bytes':self.base.stat().st_size}),flush=True)
 def add_file(self,file,standalone=False,reference=False,delta=False,external=False,expected=None):
  self.check_time()
  if file.is_symlink() or not file.resolve().is_relative_to(self.root):raise ValueError('Artifact source escapes workspace')
  relative=file.relative_to(self.root).as_posix()
  if relative in self.m['files']:
   entry=self.m['files'][relative]
   if file.stat().st_size!=entry['bytes'] or (expected and expected!=entry['sha256']):raise ValueError('Existing staged source identity changed')
   if reference:
    keys=iter(entry['chunks'])
    for first,size,role in ranges(file):
     for position in range(0,size,CHUNK):
      key=next(keys)
      if role.startswith('tensor:'):self.reference[(role,position,min(CHUNK,size-position))]=key
   return relative
  before=file.stat();entry={'path':relative,'bytes':before.st_size,'chunks':[]}
  if external:entry.update(external_file=self.external_id,sha256=BASE_SHA)
  else:
   with file.open('rb') as source:
    for first,size,role in ranges(file):
     for position in range(0,size,CHUNK):
      self.check_time();source.seek(first+position);raw=source.read(min(CHUNK,size-position))
      if not raw:raise ValueError('Source truncated')
      basis=self.reference.get((role,position,len(raw))) if delta and role.startswith('tensor:') else None
      key=self.add_chunk(raw,standalone,basis);entry['chunks'].append(key)
      if reference and role.startswith('tensor:'):self.reference[(role,position,len(raw))]=key
   entry['sha256']=sha(file)
  after=file.stat()
  if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Source changed while staging')
  if expected and entry['sha256']!=expected:raise ValueError('Source proof SHA differs: '+relative)
  self.flush();self.m['files'][relative]=entry
  reader=restore.Reader(self.m,self.parts,{self.external_id:self.base},self.verified)
  destination=self.work/('verify-'+uuid.uuid4().hex+'.bin')
  try:result=reader.write_file(entry,destination)
  finally:
   if destination.exists():destination.unlink()
  self.m['verification'][relative]=result
  write(self.out/'manifest.json',self.m)
  print(json.dumps({'stage':'file-restored-verified','path':relative,'bytes':entry['bytes'],'sha256':entry['sha256']}),flush=True)
  return relative
 def ready(self,identifier,files):
  if identifier in self.m['sets']:
   if self.m['sets'][identifier]['files']!=files:raise ValueError('Existing verified bundle membership changed')
   return
  self.flush();self.m['sets'][identifier]={'files':files,'restore_verified':True};number=len(self.m['sets']);snapshot=self.out/'manifests'/f'manifest-{number:04d}.json';write(snapshot,self.m);write(self.out/'manifest.json',self.m)
  required_chunks=set()
  def closure(key):
   if key in required_chunks:return
   required_chunks.add(key);value=self.m['chunks'][key]
   if value.get('base'):closure(value['base'])
  for name in files:
   for key in self.m['files'][name].get('chunks',[]):closure(key)
  asset_names=sorted({self.m['chunks'][key]['asset'] for key in required_chunks if self.m['chunks'][key]['codec']!='external'})
  assets=[{'name':name,'local_path':str((self.parts/name).resolve()),**self.m['parts'][name]} for name in asset_names]
  external_refs={self.m['chunks'][key]['external_id'] for key in required_chunks if self.m['chunks'][key]['codec']=='external'}|{self.m['files'][name]['external_file'] for name in files if 'external_file' in self.m['files'][name]}
  record={'schema':'orrery-heavy-ready-v1','status':'verified','bundle_id':identifier,'manifest_file':str(snapshot.resolve()),'manifest_sha256':sha(snapshot),'assets':assets,'raw_files':files,'raw_bytes':sum(self.m['files'][name]['bytes'] for name in files),'restore_verified':True,'asset_bytes':sum(value['bytes'] for value in assets),'external_refs':sorted(external_refs)}
  ready=self.out/f'READY-{number:04d}-{identifier}.json';write(ready,record);print(json.dumps({'stage':'READY','bundle_id':identifier,'path':str(ready),'raw_bytes':record['raw_bytes'],'asset_bytes':record['asset_bytes'],'assets':len(assets)}),flush=True)
 def repack_small(self):
  """Avoid making a tiny shared norm drag a whole96MiB model part into a kit."""
  self.flush();reader=restore.Reader(self.m,self.parts,{self.external_id:self.base},self.verified)
  keys=[key for key,value in self.m['chunks'].items() if value['codec']!='external' and value['raw_bytes']<=65536]
  for key in keys:
   raw=reader.chunk(key);self.add_frame(key,raw,zlib.compress(raw,6),'zlib')
  self.flush();write(self.out/'manifest.json',self.m)
def inventory(root):
 files=scan(root);packages=[];weights=set()
 for file in files:
  if file.name=='model.safetensors.index.json':
   index=json.loads(file.read_text(encoding='utf8'));names=sorted(set(index['weight_map'].values()))
   if any(Path(name).name!=name or ':' in name or '\\' in name for name in names):raise ValueError('Unsafe checkpoint member name')
   members=[file.parent/name for name in names]
   if not members or not all(p.is_file() for p in members) or not (file.parent/'config.json').exists():continue
   proof={}
   for name in ['continued-training.json','growth.json']:
    if (file.parent/name).exists():proof=json.loads((file.parent/name).read_text(encoding='utf8'));break
   packages.append((file.parent,members,proof.get('shards',{})));weights.update(members)
 # The restoration copy is an alias, not a distinct publishable checkpoint.
 base=root/'repair-round06/base-release';packages.append((base,[base/'model.safetensors'],{'model.safetensors':BASE_SHA}));weights.add(base/'model.safetensors');weights.add(base/'restore-v2-check/model.safetensors')
 selected=root/'orrery-round11/full-training/step-1536';packages.sort(key=lambda record:(record[0]!=selected,record[0].as_posix()))
 small=[p for p in files if p.suffix=='.safetensors' and p not in weights and p.stat().st_size<40_000_000]
 dense_delta=sorted((root/'orrery-round11/node/full-local').glob('delta-*.safetensors'))
 ggufs=sorted(p for p in files if p.suffix=='.gguf' and p.is_file())
 numerical=sorted(p for p in files if p.suffix in ['.npy','.npz'])
 optimizers=sorted(p for p in files if p.suffix=='.pt' and (p.name=='optimizer-state.pt' or p.as_posix().endswith('/run/resume.pt')))
 kits=[root/'orrery-round11/Orrery-1B-Sonder-kit.zip',root/'orrery-round10/Orrery-538M-Sonder-kit.zip',root/'orrery-round10/Orrery-memory-client-win-x64.zip']
 return packages,small,dense_delta,ggufs,numerical,optimizers,[p for p in kits if p.is_file()]
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workspace',type=Path,default=Path.cwd());parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'stage');parser.add_argument('--minutes',type=float,default=75);parser.add_argument('--resume',action='store_true');parser.add_argument('--level',type=int,choices=range(1,10),default=6);a=parser.parse_args()
 root=a.workspace.resolve();out=a.out.resolve();home=Path(__file__).resolve().parent
 if not out.is_relative_to(home) or out==home:raise ValueError('Staging must stay below owned heavy/ directory')
 if (out/'manifest.json').exists() and not a.resume:raise FileExistsError('Use --resume for existing verified staging')
 b=Builder(root,out,time.monotonic()+a.minutes*60,resume=a.resume,level=a.level);b.seed_base();packages,small,dense_delta,ggufs,numerical,optimizers,kits=inventory(root)
 selected=root/'orrery-round11/full-training/step-1536';selected_record=next(x for x in packages if x[0]==selected)
 def checkpoint(identifier,record):
  folder,members,proof=record;entries=[]
  for file in members:entries.append(b.add_file(file,standalone=folder==selected,reference=folder==selected,delta=folder!=selected and 'orrery-round11' in file.parts,external=file==b.base,expected=proof.get(file.name)))
  for name in COMPANIONS:
   file=folder/name
   if file.is_file():entries.append(b.add_file(file,standalone=folder==selected))
  b.ready(identifier,entries)
 checkpoint('selected-native',selected_record)
 # Existing READY closures already pin the small-frame layout. Repacking every
 # resume adds an unnecessary full-asset verification sweep and new part aliases.
 if not a.resume:b.repack_small()
 final_gguf=root/'orrery-round11/release/orrery-1b-f16.gguf';entries=[b.add_file(final_gguf,standalone=True)]
 for name in ['orrery-1b-f16.json','FIDELITY.json','EXPORT-PROVENANCE.json']:
  file=final_gguf.parent/name
  if file.exists():entries.append(b.add_file(file,standalone=True))
 b.ready('final-gguf',entries)
 final_kit=root/'orrery-round11/Orrery-1B-Sonder-kit.zip';b.ready('final-kit',[b.add_file(final_kit,standalone=True)])
 for record in packages:
  if record[0]!=selected:checkpoint(re.sub('[^a-z0-9-]','-',record[0].relative_to(root).as_posix().lower()),record)
 small_files=[]
 for file in small:
  small_files.append(b.add_file(file))
  for name in ['training.json','config.json','manifest.json','receipt.json']:
   companion=file.parent/name
   if companion.is_file() and companion.stat().st_size<2_000_000:small_files.append(b.add_file(companion))
 b.ready('all-small-updates',list(dict.fromkeys(small_files)))
 if dense_delta:
  entries=[b.add_file(p) for p in dense_delta]
  for name in ['transfer.json','manifest.json','receipt.json','TRANSFER-VERIFIED.json','HEADER-AUDIT.json']:
   file=dense_delta[0].parent/name
   if file.exists():entries.append(b.add_file(file))
  b.ready('node-full-dense-delta',entries)
 for file in ggufs:
  if file!=final_gguf:b.ready(file.stem.replace('_','-'),[b.add_file(file)])
 for file in kits:
  if file!=final_kit:b.ready(file.stem.lower().replace('_','-'),[b.add_file(file)])
 b.ready('optimizer-states',[b.add_file(file) for file in optimizers])
 b.ready('numerical-evidence',[b.add_file(file) for file in numerical])
 write(out/'COMPLETE.json',{'complete':True,'sets':len(b.m['sets']),'files':len(b.m['files']),'parts':len(b.m['parts']),'part_bytes':sum(p['bytes'] for p in b.m['parts'].values()),'raw_file_bytes':sum(p['bytes'] for p in b.m['files'].values()),'verified_every_file':len(b.m['files'])==len(b.m['verification']),'seconds':time.monotonic()-b.started,'manifest_sha256':sha(out/'manifest.json')});print((out/'COMPLETE.json').read_text(encoding='utf8'),flush=True)
if __name__=='__main__':main()
