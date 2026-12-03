"""Isolated CPU DLL HTTP upstream with Orrery softcap restored before greedy/diagnostics.

Only deterministic greedy generation is implemented. F16 mapping remains approximate;
temperature sampling,grammar/tools and calibrated probability claims are not invented.
"""
import argparse
from datetime import datetime,timezone
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid
import numpy as np

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
EXPORT=HERE.parent/'export'

def load(path):
    spec=importlib.util.spec_from_file_location('qualified_orrery_cpu',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--gguf',type=Path,required=True);parser.add_argument('--gguf-sha256',required=True)
    parser.add_argument('--port',type=int,default=18448);parser.add_argument('--state-dir',type=Path,required=True)
    parser.add_argument('--alias',default='orrery-cpu-r08-softcap');parser.add_argument('--capture-receipts',action='store_true')
    parser.add_argument('--loader',type=Path,default=Path(os.environ.get('ORRERY_LLAMA_CPU_LOADER',str(EXPORT/'llama_cpu.py'))));args=parser.parse_args()
    if sha(args.gguf)!=args.gguf_sha256:raise ValueError('GGUF checksum mismatch')
    args.state_dir.mkdir(parents=True,exist_ok=True)
    module=load(args.loader);loader=module.LlamaCPU(args.gguf,threads=2,n_ctx=2048)
    lock=threading.Lock();alias=args.alias;startup=time.monotonic()
    stops={token for text in ('<eos>','<|im_end|>') for token in [loader.tokenize(text,add_special=False)[0]] if len(loader.tokenize(text,add_special=False))==1}
    contract={'alias':alias,'gguf_sha256':args.gguf_sha256,'cpu_backend':loader.cpu_backend,'threads':2,'n_ctx':2048,'n_vocab':loader.n_vocab,
        'ngl':0,'offload_kqv':False,'op_offload':False,'kv_type':'f32','softcap':30,'softcap_applied_before_sampling':True,
        'sampling':'greedy_only','remaining_fidelity':'Qwen3-mapped F16 numeric approximation','loader_sha256':sha(args.loader),
        'capture_chat_receipts':args.capture_receipts,
        'metadata':loader.metadata,'stop_token_ids':sorted(stops),'probability_claim':'Unit-temperature softcapped model distribution diagnostics only;not empirical calibration.'}
    (args.state_dir/'upstream-contract.json').write_text(json.dumps(contract,indent=2)+'\n',encoding='utf-8')

    class Handler(BaseHTTPRequestHandler):
        protocol_version='HTTP/1.1'
        def log_message(self,format,*values):pass
        def reply(self,status,value):
            raw=json.dumps(value,ensure_ascii=False).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def error(self,text,code='invalid_request'):
            print(json.dumps({'request_rejected':True,'reason':text}),flush=True)
            self.reply(400,{'error':{'message':text,'type':'invalid_request_error','code':code}})
        def reply_generation(self,result,streaming):
            if not streaming:self.reply(200,result);return
            # SI internally requires SSE even for a non-streaming external request.
            # This bounded prototype buffers generation and emits one content chunk;
            # it does not claim real-time token streaming or first-token latency.
            common={key:result[key] for key in ('id','created','model')}
            first={**common,'object':'chat.completion.chunk','choices':[{'index':0,'delta':{'role':'assistant','content':result['choices'][0]['message']['content']},'finish_reason':None}]}
            last={**common,'object':'chat.completion.chunk','choices':[{'index':0,'delta':{},'finish_reason':result['choices'][0]['finish_reason']}],
                'usage':result['usage'],'timings':result['timings'],'orrery':result['orrery']}
            raw=('data: '+json.dumps(first,ensure_ascii=False)+'\n\ndata: '+json.dumps(last,ensure_ascii=False)+'\n\ndata: [DONE]\n\n').encode()
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            if self.path=='/health':self.reply(200,{'status':'ok','model':alias,'cpu_only':True,'softcap_restored':True});return
            if self.path=='/v1/models':self.reply(200,{'object':'list','data':[{'id':alias,'object':'model','owned_by':'isolated-orrery-cpu'}]});return
            if self.path=='/props':self.reply(200,{'default_generation_settings':{'n_ctx':2048,'n_predict':64},'total_slots':1,'model_path':str(args.gguf.resolve()),'orrery':contract});return
            self.reply(404,{'error':{'message':'Not implemented','code':'not_found'}})
        def do_POST(self):
            self.connection.settimeout(15)
            try:
                count=int(self.headers.get('Content-Length','0'))
                if not 1<=count<=65536:raise ValueError('Body must be1..65536bytes')
                value=json.loads(self.rfile.read(count));messages=value.get('messages')
                if self.path not in ('/v1/chat/completions','/apply-template'):self.reply(404,{'error':{'code':'not_found','message':'Only chat/apply-template'}});return
                if not isinstance(messages,list) or not 1<=len(messages)<=40:raise ValueError('Bounded message array required')
                if value.get('model',alias) not in (alias,'default'):raise ValueError('Model alias does not name this instance')
                if self.path=='/apply-template':self.reply(200,{'prompt':module.render_chat(messages)});return
                streaming=value.get('stream') is True
                if value.get('temperature',0)!=0 or value.get('top_p',1)!=1:raise ValueError('Only greedy temperature0/top_p1 is qualified')
                for key in ('tools','tool_choice','grammar','response_format','logprobs','top_logprobs'):
                    if key in value and value[key] not in (None,False):raise ValueError('Unsupported sampling/tool constraint:'+key)
                for key in ('presence_penalty','frequency_penalty','repeat_penalty'):
                    if key in value and value[key]!=(1 if key=='repeat_penalty' else 0):raise ValueError('Nondefault penalty unsupported:'+key)
                maximum=value.get('max_completion_tokens',value.get('max_tokens',64))
                if type(maximum) is not int or not 1<=maximum<=128:raise ValueError('Max tokens must be1..128')
                prompt=loader.chat_tokens(messages)
                if len(prompt)+maximum>2048:raise ValueError('Context exceeds2048;no silent truncation')
                if not lock.acquire(timeout=2):self.reply(429,{'error':{'code':'busy','message':'One CPU slot already running'}});return
                try:
                    begun=time.monotonic();logits=loader.logits(prompt,reset=True,correct=True);prefill=time.monotonic()-begun
                    emitted=[];finish='length';first_diagnostic=None;sampled=0
                    for _ in range(maximum):
                        if time.monotonic()-begun>60:raise TimeoutError('Bounded60second generation deadline')
                        token=int(logits.argmax());sampled+=1
                        if first_diagnostic is None:
                            z=logits.astype(np.float64);normalizer=float(np.log(np.exp(z-z.max()).sum())+z.max())
                            first_diagnostic={'token_id':token,'unit_temperature_logprob':float(z[token]-normalizer),'top1_probability':float(np.exp(z[token]-normalizer))}
                        if token in stops or loader.is_eog(token):finish='stop';break
                        emitted.append(token)
                        requested=value.get('stop',[]);requested=[requested] if isinstance(requested,str) else requested
                        if requested and any(stop and stop in loader.detokenize(emitted) for stop in requested):finish='stop';break
                        if sampled<maximum:logits=loader.logits([token],reset=False,correct=True)
                    text=loader.detokenize(emitted)
                    for stop in requested if emitted else []:
                        if stop and stop in text:text=text[:text.index(stop)]
                    elapsed=time.monotonic()-begun
                    result={'id':'chatcmpl-softcap-'+uuid.uuid4().hex,'object':'chat.completion','created':int(time.time()),'model':alias,
                        'choices':[{'index':0,'message':{'role':'assistant','content':text},'finish_reason':finish}],
                        'usage':{'prompt_tokens':len(prompt),'completion_tokens':sampled,'total_tokens':len(prompt)+sampled},
                        'timings':{'prompt_n':len(prompt),'cache_n':0,'prompt_ms':prefill*1000,'predicted_n':sampled,'predicted_ms':max(0,elapsed-prefill)*1000},
                        'orrery':{**contract,'first_token_diagnostic':first_diagnostic,'stop_reason':finish,'prompt_bos_count':prompt.count(1)}}
                    if args.capture_receipts:
                        with (args.state_dir/'actual-upstream-responses.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(result,ensure_ascii=False)+'\n')
                    self.reply_generation(result,streaming)
                finally:lock.release()
            except (ValueError,TypeError,KeyError,TimeoutError) as error:self.error(str(error))
            except Exception as error:self.reply(500,{'error':{'code':'runtime_error','message':type(error).__name__+':'+str(error)[:300]}})
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler);server.daemon_threads=True
    print(json.dumps({'ready':True,'url':'http://127.0.0.1:'+str(args.port),'contract':contract}),flush=True)
    try:server.serve_forever(poll_interval=.25)
    except KeyboardInterrupt:pass
    finally:server.server_close();loader.close()

if __name__=='__main__':main()
