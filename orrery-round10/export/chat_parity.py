"""Actual archived verified-docs observation, multi-turn framing and native tokens."""
from pathlib import Path
import hashlib,json,os,sys
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
def sha(path):
 with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def main():
 from transformers import PreTrainedTokenizerFast
 from transformers.utils.chat_template_utils import _compile_jinja_template
 sys.path.insert(0,str(ROOT/'compute-publication05/checkout'))
 from orrery.posttrain_code import configure_chat_tokenizer,conversation_token_ids
 from orrery.tool_protocol import TOOL_SYSTEM,observation_content,wire,parse_action
 from llama_cpu import LlamaCPU,render_chat
 archived=ROOT/'repair-round09/discovery/proof-state-v3/first-discovery.json'
 observation=json.loads(archived.read_text(encoding='utf8'))[0]
 assert observation['query']=='docs: statistics.quantiles' and observation['receipt']['ok']
 messages=[{'role':'system','content':TOOL_SYSTEM},
  {'role':'user','content':'Consult installed documentation and explain what statistics.quantiles returns.'},
  {'role':'assistant','content':wire({'tool':'docs','args':{'query':observation['query']}})},
  {'role':'tool','content':observation_content(observation['receipt'])}]
 parse_action(messages[2]['content'])
 tok=configure_chat_tokenizer(PreTrainedTokenizerFast.from_pretrained(ROOT/'repair-round06/base-release',local_files_only=True),True)
 # Two prefixes: after an actual docs tool observation and after a completed
 # assistant response followed by a new user turn. Both must keep assistant EOS.
 followup=messages+[{'role':'assistant','content':wire({'tool':'final','args':{'answer':'It divides data into intervals with equal probability; the result is a list of cut points.','confidence':'high','status':'complete'}})},
  {'role':'user','content':'Now give the result type in one sentence.'}]
 header=json.loads((HERE/'header.json').read_text(encoding='utf8'))['metadata']
 exported=_compile_jinja_template(header['tokenizer.chat_template']);records=[]
 with LlamaCPU(HERE/'orrery-538m-r08-line-f16.gguf',n_ctx=2048) as loader:
  for name,history in [('after-docs',messages),('follow-up',followup)]:
   native=conversation_token_ids(tok,history,True);training_text=tok.apply_chat_template(history,tokenize=False,add_generation_prompt=True)
   manual=render_chat(history);rendered=exported.render(messages=history,add_generation_prompt=True,bos_token=tok.bos_token,eos_token=tok.eos_token)
   official_ids=loader.tokenize(rendered,add_special=True);manual_ids=loader.chat_tokens(history)
   assert manual==training_text and official_ids==native==manual_ids
   assert native.count(tok.bos_token_id)==1
   assert native.count(tok.eos_token_id)==sum(row['role']=='assistant' for row in history)
   assert training_text.endswith('<|im_start|><|assistant|>\n')
   assert loader.detokenize(native,special=True)==training_text
   records.append({'name':name,'messages':history,'token_count':len(native),'native_token_ids':native,
    'training_text_sha256':hashlib.sha256(training_text.encode()).hexdigest(),'official_exported_template_tokenizer_equal':True,
    'manual_chat_tokens_equal':True,'one_bos':True,'assistant_eos_count':native.count(tok.eos_token_id),'detokenize_roundtrip':True})
  assert loader.is_eog(tok.eos_token_id)
  unicode='café λ — tokens';assert loader.detokenize(loader.tokenize(unicode))==unicode
  eos={'token_id':tok.eos_token_id,'native_eog':loader.is_eog(tok.eos_token_id)}
 receipt={'completed':True,'scope':'Framing parity using actual previously verified docs observation; no model capability score inferred',
  'observation_source':str(archived),'observation_source_sha256':sha(archived),'artifact_sha256':sha(HERE/'orrery-538m-r08-line-f16.gguf'),
  'exported_auto_bos':header['tokenizer.ggml.add_bos_token'],'exported_add_eos':header['tokenizer.ggml.add_eos_token'],
  'wrapper_contract':'render_chat includes literal BOS, tokenize with add_special=False; official GGUF template omits BOS and tokenizer adds it',
  'records':records,'eos':eos,'unicode_detokenize_roundtrip':True}
 (HERE/'chat-parity-receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
 print(json.dumps({key:value for key,value in receipt.items() if key!='records'}));print([(r['name'],r['token_count'],r['assistant_eos_count']) for r in records])
if __name__=='__main__':main()
