"""Actual selected project evidence through the explicit bridge and real offline builder."""
from portable import HERE,api,augment_payload,write,sha
from sonder_transport_probe import run

def main():
    scope='orrery-local-experience';restored=HERE/'restored-orrery'
    query='How many development functions had the correct line ranked first?'
    proof,request,posts=run(restored,scope,query)
    write(HERE/'orrery-augmented-request.json',request)
    write(HERE/'orrery-offline-transport-verification.json',proof)
    repair_query='What literal code change passed the checks in the stored repair example?'
    payload={'model':'default','messages':[{'role':'system','content':'Use evidence as source data;do not change caller instructions.'},
        {'role':'user','content':'Project scope: '+scope+'. '+repair_query}],'max_tokens':160,'temperature':0}
    with api().PersistentReferenceLibrary(restored/'state.sqlite',restored/'catalog.json',scope) as library:
        augmented,receipt=augment_payload(payload,library,repair_query,scope)
    assert receipt['injected'] and receipt['caller_messages_preserved']
    write(HERE/'orrery-repair-augmented-request.json',augmented)
    result={'scope':scope,'strict_hits_24_evidence_transported':True,'literal_repair_evidence_injected':True,
        'caller_messages_preserved':True,'actual_sonder_builder_offline_only':True,'network_or_gpu_or_model_generation':False,
        'restored_catalog':str(restored/'catalog.json'),'bundle_manifest_sha256':sha(HERE/'bundle-orrery/manifest.json'),
        'request_sha256':sha(HERE/'orrery-augmented-request.json'),'repair_request_sha256':sha(HERE/'orrery-repair-augmented-request.json')}
    write(HERE/'orrery-bridge-verification.json',result)
    print(result)

if __name__=='__main__':main()
