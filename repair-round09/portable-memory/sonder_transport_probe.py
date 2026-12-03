"""Exercise the real local Sonder request DTO/builder/gateway using offline transport seams."""
import json
from pathlib import Path
import sys
import time
from portable import HERE,api,augment_payload,read,sha,write

RUNTIME=Path('D:/sonder-runtime')
sys.dont_write_bytecode=True
sys.path.insert(0,str(RUNTIME))

def run(restored,scope,query='What is the configured worker count?'):
    from sonder_runtime.adapters.inference.sonder_inference_gateway import SonderInferenceGateway,SonderInferenceConfig
    from sonder_runtime.application.ports.model_gateway import ModelRequest
    from sonder_runtime.application.context import local_owner_context
    from sonder_runtime.application.security.prompt_provenance import PromptProvenanceBoundary,SourceKind
    payload={'model':'portable-test','messages':[{'role':'system','content':'Caller instruction:answer concisely.'},
        {'role':'user','content':'Earlier caller message.'},{'role':'assistant','content':'Earlier caller answer.'},
        {'role':'user','content':query}],'max_tokens':16,'temperature':0,'stream':False}
    module=api()
    with module.PersistentReferenceLibrary(restored/'state.sqlite',restored/'catalog.json',scope) as library:
        augmented,proof=augment_payload(payload,library,query,scope)
    boundary=PromptProvenanceBoundary()
    item=boundary.ingest(SourceKind.RETRIEVED_MEMORY,proof['fact_id'],proof['evidence_text'],origin='portable-project:'+scope)
    packet=boundary.assemble_context([item])
    prompt=augmented['messages'][-1]['content'];history=tuple(augmented['messages'][:-1])
    binding=boundary.bind_model_request(prompt,history=history,context=packet)
    request=ModelRequest(prompt=prompt,tier='general',history=history,options={'num_predict':16,'temperature':0},provenance=binding,context_packet=packet)
    posts=[];gets=[]
    def get_transport(url,headers,timeout):
        gets.append(url)
        if url.endswith('/v1/sonder/health'):
            return 200,json.dumps({'status':'ready','api_version':1,'version':'offline-stub','synthetic':True,
                'backends':[{'name':'mock','available':True,'capabilities':['chat']}],
                'models':[{'id':'portable-test','backend':'mock','default':True}]}).encode()
        if url.endswith('/v1/models'):return 404,b'{}'
        if '/v1/sonder/identity' in url:
            return 200,json.dumps({'schema':'sonder.inference.identity/1','synthetic':True,'model':'portable-test','backend_identity':{
                'backend':'mock','model':'portable-test','model_digest':'a'*64,'quantization':'none','backend_version':'offline',
                'tokenizer_digest':'b'*64,'template_digest':'c'*64,'context_tokens':4096,'hardware':'cpu'}}).encode()
        raise AssertionError('Unexpected offline GET:'+url)
    def post_transport(url,body,headers,timeout):
        posts.append({'url':url,'payload':json.loads(json.dumps(body))})
        return {'id':'offline','object':'chat.completion','model':'portable-test','choices':[{'index':0,'message':{'role':'assistant','content':'TRANSPORT_STUB_ONLY'},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':1,'completion_tokens':1,'total_tokens':2},'sonder':{'api_version':1,'synthetic':True}}
    gateway=SonderInferenceGateway(SonderInferenceConfig(base_url='http://127.0.0.1:11437',model='portable-test'),transport=post_transport,get_transport=get_transport,env={})
    response=gateway.generate(request,local_owner_context(correlation_id='portable-offline',source='mcp',cloud_allowed=False,timeout_seconds=10))
    assert len(posts)==1 and posts[0]['url']=='http://127.0.0.1:11437/v1/chat/completions'
    assert posts[0]['payload']['messages']==augmented['messages']
    assert posts[0]['payload']['messages'][:proof['insertion_index']]+posts[0]['payload']['messages'][proof['insertion_index']+1:]==payload['messages']
    assert response.text=='TRANSPORT_STUB_ONLY'
    result={'actual_sonder_request_builder_used':True,'actual_gateway_generate_used':True,'provenance_binding_validated':True,
        'mode':'OFFLINE_TRANSPORT_STUB_ONLY','network_requests':0,'models_loaded':0,'gguf_inference_performed':False,
        'caller_messages_preserved':True,'source_evidence_in_post_payload':True,'scope':scope,'evidence_bytes':proof['evidence_bytes'],
        'context_packet_digest':packet.packet_digest,'post_url':posts[0]['url'],
        'gateway_source_sha256':sha(RUNTIME/'sonder_runtime/adapters/inference/sonder_inference_gateway.py'),
        'request_builder_source_sha256':sha(RUNTIME/'sonder_runtime/adapters/inference/openai_compat_gateway.py'),
        'model_request_source_sha256':sha(RUNTIME/'sonder_runtime/application/ports/model_gateway.py')}
    return result,augmented,posts

if __name__=='__main__':
    result,augmented,posts=run(HERE/'restored-alpha','demo-alpha')
    write(HERE/'sonder-offline-verification.json',result)
    write(HERE/'augmented-request.json',augmented)
    write(HERE/'offline-posts.json',posts)
    print(json.dumps(result))
