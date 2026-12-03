from pathlib import Path
import build,time
root=Path.cwd();out=root/'publish-orrery/heavy/stage'
assert (out/'READY-0017-orrery-538m-sonder-kit.json').exists()
b=build.Builder(root,out,time.monotonic()+35,resume=True,level=1)
_,_,_,_,numerical,optimizers,_=build.inventory(root)
file=root/'orrery-round10/Orrery-memory-client-win-x64.zip'
b.ready('orrery-memory-client-win-x64',[b.add_file(file)])
b.ready('optimizer-states',[b.add_file(file) for file in optimizers])
b.ready('numerical-evidence',[b.add_file(file) for file in numerical])
build.write(out/'COMPLETE.json',{'complete':True,'sets':len(b.m['sets']),'files':len(b.m['files']),'parts':len(b.m['parts']),'part_bytes':sum(p['bytes'] for p in b.m['parts'].values()),'raw_file_bytes':sum(p['bytes'] for p in b.m['files'].values()),'verified_every_file':len(b.m['files'])==len(b.m['verification']),'seconds':time.monotonic()-b.started,'manifest_sha256':build.sha(out/'manifest.json'),'finish':'bounded-small-only; previously verified base/model closures retained'})
print((out/'COMPLETE.json').read_text())
