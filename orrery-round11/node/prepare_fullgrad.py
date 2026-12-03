"""Seal identical root probe tokens and streaming baseline tensor fingerprints."""
from pathlib import Path
import ast,hashlib,json,math,struct,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
 sys.path.insert(0,str(ROOT/'compute-publication05/checkout'))
 from transformers import PreTrainedTokenizerFast
 from orrery.posttrain_code import configure_chat_tokenizer,encode_conversation
 base=ROOT/'orrery-round11/base-1b';growth=json.loads((base/'growth.json').read_text(encoding='utf8'));assert growth['partial_updates']==[]
 token=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(base,local_files_only=True),True)
 with (ROOT/'orrery-round10/learning/data/train.jsonl').open(encoding='utf8') as stream:row=json.loads(next(stream))
 encoded=encode_conversation(token,row['messages'],row['response'],1152,tool_mode=True);assert len(encoded['input_ids'])==264 and encoded['target_tokens']==30
 source=ROOT/'compute-publication05/checkout/orrery/posttrain_preferences.py';text=source.read_text(encoding='utf8');tree=ast.parse(text);lines=text.splitlines(keepends=True)
 snippets=[''.join(lines[n.lineno-1:n.end_lineno]) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['_head_logprob','sequence_logprobs']];assert len(snippets)==2
 helper='import torch\nimport torch.nn.functional as F\nfrom torch.utils.checkpoint import checkpoint\n\n'+'\n\n'.join(snippets)
 (HERE/'fullgrad_math.py').write_text(helper,encoding='utf8')
 payload={'schema':'orrery-fixed-fullgrad-probe-v1','source_row':row['id'],'input_ids':encoded['input_ids'],'labels':encoded['labels'],'target_tokens':encoded['target_tokens'],'root_probe_sha256':sha(ROOT/'orrery-round11/growth/full_gradient_probe.py'),'helper_source_sha256':sha(source),'root_growth_sha256':sha(base/'growth.json'),'growth':growth,'partial_updates':False}
 (HERE/'fullgrad-input.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf8')
 fingerprints={}
 for name,expected in growth['shards'].items():
  file=base/name;assert sha(file)==expected
  with file.open('rb') as stream:
   n=struct.unpack('<Q',stream.read(8))[0];header=json.loads(stream.read(n));offset=8+n
   for key,item in header.items():
    if key=='__metadata__':continue
    start,stop=item['data_offsets'];stream.seek(offset+start);remaining=stop-start;digest=hashlib.sha256()
    while remaining:
     chunk=stream.read(min(1<<20,remaining));assert chunk;digest.update(chunk);remaining-=len(chunk)
    count=math.prod(item['shape']);positions=sorted(set(int(i*(count-1)/7) for i in range(8))) if count else [];values=[]
    for position in positions:stream.seek(offset+start+4*position);values.append(struct.unpack('<f',stream.read(4))[0])
    fingerprints[key]={'dtype':item['dtype'],'shape':item['shape'],'sha256':digest.hexdigest(),'sample_positions':positions,'sample_values':values}
 out={'root_growth_sha256':sha(base/'growth.json'),'tensors':fingerprints,'count':len(fingerprints),'checkpoint_shards':growth['shards']}
 (HERE/'fullgrad-baseline-fingerprints.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'input_tokens':264,'targets':30,'input_file_sha256':sha(HERE/'fullgrad-input.json'),'baseline_tensors':len(fingerprints),'fingerprints_sha256':sha(HERE/'fullgrad-baseline-fingerprints.json')}))
if __name__=='__main__':main()
