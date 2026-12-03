"""Offline assembly of the pinned already-published base; downloads are owner-managed."""
from pathlib import Path
import argparse,hashlib,json,uuid
from restore import publish_new
def sha(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--parts',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 manifest=json.loads(a.manifest.read_text(encoding='utf8'));record=manifest['external_files']['published-dense-538m'];root=a.parts.resolve();out=a.out.resolve()
 if out.exists():raise FileExistsError('Existing output refused')
 out.parent.mkdir(parents=True,exist_ok=True);temporary=out.with_name(out.name+'.assembling-'+uuid.uuid4().hex);digest=hashlib.sha256();count=0
 try:
  with temporary.open('xb') as target:
   for name in record['model_parts']:
    if Path(name).name!=name or ':' in name or '\\' in name:raise ValueError('Unsafe published asset name')
    file=root/name;expected=record['published_assets'][name]
    if file.is_symlink() or not file.resolve().is_relative_to(root):raise ValueError('Published part escapes directory')
    if file.stat().st_size!=expected['size'] or sha(file)!=expected['sha256']:raise ValueError('Published part checksum differs: '+name)
    with file.open('rb') as source:
     for value in iter(lambda:source.read(1<<20),b''):target.write(value);digest.update(value);count+=len(value)
  if count!=record['bytes'] or digest.hexdigest()!=record['sha256']:raise ValueError('Assembled base identity differs')
  publish_new(temporary,out)
 finally:
  if temporary.exists():temporary.unlink()
 print(json.dumps({'verified':True,'path':str(out),'bytes':count,'sha256':digest.hexdigest()}))
if __name__=='__main__':main()
