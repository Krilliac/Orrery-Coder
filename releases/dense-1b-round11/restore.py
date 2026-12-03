"""Offline byte-exact Orrery heavy-artifact restoration. No pickle/model execution."""
from __future__ import annotations
from pathlib import Path,PurePosixPath
import argparse,collections,hashlib,json,os,re,tempfile,uuid,zlib
SCHEMA='orrery-heavy-cas-v1';LIMIT=128<<20;RAW_LIMIT=4<<20
def sha_file(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def checked_relative(text):
 if not isinstance(text,str) or not text or '\\' in text or ':' in text:raise ValueError('Unsafe relative path')
 p=PurePosixPath(text)
 if p.is_absolute() or any(x in ('','.','..') for x in p.parts):raise ValueError('Unsafe relative path')
 return p
def xor_bytes(left,right):
 if len(left)!=len(right):raise ValueError('XOR lengths differ')
 return (int.from_bytes(left,'little')^int.from_bytes(right,'little')).to_bytes(len(left),'little')
def publish_new(temporary,target):
 # Windows rename is atomic and refuses existing targets. POSIX rename replaces
 # targets, so use a same-filesystem hard link there instead.
 if os.name=='nt':os.rename(temporary,target)
 else:os.link(temporary,target)
class Reader:
 def __init__(self,manifest,parts,external=None,verified=None):
  if manifest.get('schema')!=SCHEMA:raise ValueError('Wrong manifest schema')
  self.m=manifest;self.parts=Path(parts).resolve();self.external={k:Path(v).resolve() for k,v in (external or {}).items()};self.verified=verified if verified is not None else set();self.cache=collections.OrderedDict();self.cache_bytes=0
 def verify_asset(self,name):
  if not re.fullmatch(r'orrery-h1-[a-f0-9]{64}\.bin',name):raise ValueError('Unsafe asset name')
  spec=self.m['parts'][name];path=self.parts/name
  if path.is_symlink() or not path.resolve().is_relative_to(self.parts):raise ValueError('Asset escapes parts directory')
  stat=path.stat();key=(str(path),stat.st_size,stat.st_mtime_ns)
  if key not in self.verified:
   if stat.st_size!=spec['bytes'] or stat.st_size>LIMIT or sha_file(path)!=spec['sha256']:raise ValueError('Asset checksum/length differs: '+name)
   self.verified.add(key)
  return path
 def external_file(self,identifier):
  if identifier not in self.external:raise ValueError('Supply --external '+identifier+'=PATH to the verified published file')
  path=self.external[identifier];spec=self.m['external_files'][identifier];s=path.stat();key=(str(path),s.st_size,s.st_mtime_ns)
  if key not in self.verified:
   if s.st_size!=spec['bytes'] or sha_file(path)!=spec['sha256']:raise ValueError('Published external file does not match its pinned identity')
   self.verified.add(key)
  return path
 def chunk(self,digest,ancestors=()):
  if not re.fullmatch('[a-f0-9]{64}',digest) or digest in ancestors or len(ancestors)>3:raise ValueError('Invalid/cyclic chunk dependency')
  if digest in self.cache:self.cache.move_to_end(digest);return self.cache[digest]
  spec=self.m['chunks'][digest];size=spec['raw_bytes']
  if not 0<size<=RAW_LIMIT:raise ValueError('Invalid bounded raw chunk length')
  if spec['codec']=='external':
   path=self.external_file(spec['external_id'])
   with path.open('rb') as f:f.seek(spec['offset']);raw=f.read(size)
  else:
   path=self.verify_asset(spec['asset']);offset,length=spec['offset'],spec['encoded_bytes']
   if offset<8 or not 0<length<=LIMIT or offset+length>path.stat().st_size:raise ValueError('Encoded frame escapes asset')
   with path.open('rb') as f:f.seek(offset);encoded=f.read(length)
   if hashlib.sha256(encoded).hexdigest()!=spec['encoded_sha256']:raise ValueError('Frame checksum differs')
   decoder=zlib.decompressobj();raw=decoder.decompress(encoded,size+1)
   if len(raw)!=size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:raise ValueError('Invalid bounded zlib frame')
   if spec['codec']=='zlib-xor':raw=xor_bytes(raw,self.chunk(spec['base'],ancestors+(digest,)))
   elif spec['codec']!='zlib':raise ValueError('Unknown codec')
  if len(raw)!=size or hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Raw chunk checksum differs')
  self.cache[digest]=raw;self.cache_bytes+=len(raw)
  while self.cache_bytes>64<<20:
   _,value=self.cache.popitem(last=False);self.cache_bytes-=len(value)
  return raw
 def write_file(self,entry,target):
  target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
  temporary=target.with_name('.orrery-restore-'+uuid.uuid4().hex+'.tmp');digest=hashlib.sha256();count=0
  try:
   with temporary.open('xb') as out:
    if 'external_file' in entry:
     with self.external_file(entry['external_file']).open('rb') as f:
      for value in iter(lambda:f.read(1<<20),b''):out.write(value);digest.update(value);count+=len(value)
    else:
     for key in entry['chunks']:
      value=self.chunk(key);out.write(value);digest.update(value);count+=len(value)
    out.flush();os.fsync(out.fileno())
   if count!=entry['bytes'] or digest.hexdigest()!=entry['sha256']:raise ValueError('Restored file checksum differs: '+entry['path'])
   try:
    publish_new(temporary,target)
   except FileExistsError:
    if target.is_symlink() or target.is_junction() or not target.is_file() or target.stat().st_size!=entry['bytes'] or sha_file(target)!=entry['sha256']:
     raise FileExistsError('Concurrent different output refused: '+str(target))
   return {'path':entry['path'],'sha256':digest.hexdigest(),'bytes':count,'verified':True}
  finally:
   if temporary.exists():temporary.unlink()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--parts',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--set',dest='sets',action='append');p.add_argument('--external',action='append',default=[]);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
 manifest=json.loads(a.manifest.read_text(encoding='utf8'));parts=a.parts or a.manifest.parent.parent/'parts';external={}
 for value in a.external:
  name,sep,path=value.partition('=')
  if not sep:raise ValueError('Use --external NAME=PATH')
  external[name]=path
 reader=Reader(manifest,parts,external);wanted=set()
 for name in a.sets or manifest['sets']:
  wanted.update(manifest['sets'][name]['files'])
 output=a.out.resolve();output.mkdir(parents=True,exist_ok=True);results=[]
 for name in sorted(wanted):
  entry=manifest['files'][name];relative=checked_relative(entry['path']);target=output/Path(*relative.parts)
  if not target.resolve().is_relative_to(output):raise ValueError('Output path escapes destination')
  cursor=target.parent
  while cursor!=output:
   if cursor.is_symlink() or cursor.is_junction():raise ValueError('Output reparse point refused')
   cursor=cursor.parent
  if a.verify_only:
   with tempfile.TemporaryDirectory(prefix='orrery-verify-',dir=output) as scratch:results.append(reader.write_file(entry,Path(scratch)/'restored.bin'))
  elif target.exists():
   if target.stat().st_size!=entry['bytes'] or sha_file(target)!=entry['sha256']:raise FileExistsError('Different output already exists: '+str(target))
   results.append({'path':name,'already_verified':True})
  else:results.append(reader.write_file(entry,target))
 print(json.dumps({'verified':True,'files':len(results),'sets':a.sets or list(manifest['sets']),'bytes':sum(manifest['files'][n]['bytes'] for n in wanted)}))
if __name__=='__main__':main()
