"""Finalize a completed local producer catalog; old READY snapshots stay immutable."""
from pathlib import Path
import argparse,hashlib,json,os
from restore import checked_relative

def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(path):return json.loads(path.read_text(encoding='utf8'))
def write(path,value):
 temporary=path.with_name(path.name+'.finalizing')
 with temporary.open('w',encoding='utf8',newline='\n') as f:json.dump(value,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(temporary,path)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,default=Path(__file__).resolve().parent/'stage');a=p.parse_args();stage=a.stage.resolve();home=Path(__file__).resolve().parent
 if not stage.is_relative_to(home):raise ValueError('Stage outside owned directory')
 complete=load(stage/'COMPLETE.json');m=load(stage/'manifest.json')
 if not complete.get('complete'):raise ValueError('Producer is not complete')
 if complete['manifest_sha256']!=sha(stage/'manifest.json'):raise ValueError('Producer manifest checksum differs')
 ready_assets=set();ready_sets=set();snapshots=[]
 for path in sorted(stage.glob('READY-*.json')):
  r=load(path);snapshot=stage/'manifests'/Path(r['manifest_file']).name
  if sha(snapshot)!=r['manifest_sha256']:raise ValueError('Immutable snapshot changed: '+path.name)
  if not r.get('restore_verified') or set(r['raw_files'])!=set(m['sets'][r['bundle_id']]['files']):raise ValueError('READY membership differs: '+path.name)
  frozen=load(snapshot)
  for name in r['raw_files']:
   if any(frozen['files'][name][key]!=m['files'][name][key] for key in ['path','bytes','sha256']):raise ValueError('READY file identity differs: '+name)
  ready_sets.add(r['bundle_id']);ready_assets.update(x['name'] for x in r['assets']);snapshots.append({'ready':path.name,'ready_sha256':sha(path),'manifest':snapshot.name,'manifest_sha256':r['manifest_sha256']})
 if ready_sets!=set(m['sets']):raise ValueError('Final sets differ from immutable READY sets')
 files=set().union(*(set(x['files']) for x in m['sets'].values()))
 if files!=set(m['files']):raise ValueError('Files outside logical sets')
 required=set()
 def visit(key,parents=()):
  if key in parents or len(parents)>3:raise ValueError('Chunk cycle/depth')
  if key in required:return
  entry=m['chunks'][key];required.add(key)
  if entry['codec']=='zlib-xor':visit(entry['base'],parents+(key,))
 for name,entry in m['files'].items():
  checked_relative(name)
  v=m['verification'][name]
  if not v['verified'] or v['sha256']!=entry['sha256'] or v['bytes']!=entry['bytes']:raise ValueError('Unverified file: '+name)
  for key in entry.get('chunks',[]):visit(key)
 needed={m['chunks'][key]['asset'] for key in required if m['chunks'][key]['codec']!='external'}
 kept=needed|ready_assets
 for name in kept:
  spec=m['parts'][name];part=stage/'parts'/name
  if part.stat().st_size!=spec['bytes'] or not 8<spec['bytes']<=128<<20:raise ValueError('Part missing/size: '+name)
 missing=sorted(needed-ready_assets)
 if missing:
  write(stage/'TRANSFER-PLAN-final.json',{'schema':'orrery-heavy-transfer-v1','reason':'Final decoder closure beyond READY union','assets':[{'name':name,'local_path':str(stage/'parts'/name),**m['parts'][name]} for name in missing]})
 old_parts=len(m['parts']);old_chunks=len(m['chunks']);m['parts']={key:m['parts'][key] for key in sorted(kept)};m['chunks']={key:m['chunks'][key] for key in sorted(required)};m.pop('source_root',None)
 write(stage/'manifest.json',m)
 complete.update({'manifest_sha256':sha(stage/'manifest.json'),'parts':len(m['parts']),'part_bytes':sum(x['bytes'] for x in m['parts'].values()),'portable_final_catalog':True,'ready_closure_missing_parts':len(missing),'verified_every_file':True})
 write(stage/'COMPLETE.json',complete)
 audit={'complete':True,'files':len(files),'sets':len(ready_sets),'parts':len(kept),'decoder_parts':len(needed),'ready_union_parts':len(ready_assets),'raw_file_bytes':sum(x['bytes'] for x in m['files'].values()),'part_bytes':complete['part_bytes'],'max_part_bytes':max(x['bytes'] for x in m['parts'].values()),'removed_unused_part_records':old_parts-len(kept),'removed_unused_chunk_records':old_chunks-len(required),'missing_from_READY_union':missing,'final_manifest_sha256':complete['manifest_sha256'],'complete_sha256':sha(stage/'COMPLETE.json'),'immutable_snapshots':snapshots,'utilities':{name:sha(home/name) for name in ['restore.py','assemble_base.py','build.py','finalize.py']}}
 write(stage/'FINAL-CATALOG-AUDIT.json',audit);print(json.dumps({key:value for key,value in audit.items() if key not in ['immutable_snapshots','utilities']}))
if __name__=='__main__':main()
