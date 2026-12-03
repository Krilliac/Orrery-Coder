from pathlib import Path
import json,hashlib
from restore import Reader
p=Path(__file__).resolve().parent/'stage';m=json.loads((p/'manifest.json').read_text());plan=json.loads((p/'TRANSFER-PLAN-final.json').read_text());names={x['name'] for x in plan['assets']};r=Reader(m,p/'parts',{'published-dense-538m':Path.cwd()/'repair-round06/base-release/model.safetensors'})
keys=[k for k,v in m['chunks'].items() if v.get('asset') in names]
for key in keys:r.chunk(key)
receipt={'verified':True,'assets':len(names),'raw_chunks':len(keys),'raw_bytes':sum(m['chunks'][k]['raw_bytes'] for k in keys),'plan_sha256':hashlib.sha256((p/'TRANSFER-PLAN-final.json').read_bytes()).hexdigest(),'catalog_sha256':hashlib.sha256((p/'manifest.json').read_bytes()).hexdigest()}
(p/'EXTRA-PARTS-VERIFIED.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
