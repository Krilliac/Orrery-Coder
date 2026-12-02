import os
"""Independent consistency checks after all choices and hidden scores exist."""
from pathlib import Path
import hashlib,json

H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 s=read(H/'run/summary.json');protocol=read(H/'protocol.json');generation=read(H/'run/generation.json')
 assert sha(H/'protocol.json')==s['protocol_sha256']==generation['protocol_sha256']
 assert sha(H/'public.json')==protocol['public_sha256']and sha(H/'private.json')==protocol['private_sha256']
 assert sha(H/'run/selection.json')==s['selection_sha256']
 sel=read(H/'run/selection.json');assert sel['hidden_assertions_used_for_selection']is False
 assert len(s['results'])==24 and all(len(r['candidates'])==6 for r in s['results'])
 assert all(not h or c['public_passed'] for r in s['results'] for c,h in zip(r['candidates'],r['hidden']))
 for r in s['results']:
  hits=[i for i,c in enumerate(r['candidates'])if c['public_passed']]
  assert r['selected']['execution_first_public_pass']==(hits[0]if hits else r['selected']['likelihood_best_of_six'])
  assert r['adaptive_generated_candidates']==(hits[0]+1 if hits else 6)
 path=Path(generation['model']);seal=read(path/'export_integrity.json')
 for name,expected in seal['files'].items():
  assert Path(name).name==name and sha(path/name)==expected,name
 data={'passed':True,'tasks':24,'candidates':144,'method_arithmetic_checked':True,
       'public_and_hidden_sha256_verified':True,'actual_sealed_model_files_verified_after_measurement':True,
       'model_export_receipt_sha256':sha(path/'export_integrity.json'),'model_identity_timing':'Post-measurement source integrity audit; no separate before-run content hash was stored by this lane.',
       'no_op_or_rejected_candidates':sum(not c['changed']for r in s['results']for c in r['candidates']),
       'all_hidden_pass_candidates_also_pass_public':True,'posthoc_exploratory_adaptive_token_estimate':False,
       'adaptive_rule_prespecified':True,'adaptive_latency_measured':False,
       'report_sha256':sha(H/'RESULTS.md'),'script_sha256':sha(H/'run.py')}
 (H/'AUDIT.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
 print(json.dumps(data))
if __name__=='__main__':main()
