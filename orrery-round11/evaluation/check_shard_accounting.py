"""Count stored tensors and bytes from safetensors headers without loading a model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


WIDTHS={'F64':8,'F32':4,'F16':2,'BF16':2,'I64':8,'I32':4,'I16':2,'I8':1,'U8':1,'BOOL':1}


def sha(path):
    with path.open('rb')as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def audit(root):
    root=root.resolve()
    index=root/'model.safetensors.index.json'
    mapping=json.loads(index.read_text(encoding='utf8'))
    recorded=json.loads((root/'growth.json').read_text(encoding='utf8'))
    names=sorted(set(mapping['weight_map'].values()))
    actual={}
    total_elements=0
    total_bytes=0
    dtype_counts={}
    receipts={}
    for name in names:
        if Path(name).name!=name:
            raise ValueError('Unexpected shard path')
        path=root/name
        with path.open('rb')as source:
            size=struct.unpack('<Q',source.read(8))[0]
            if size>1024*1024:
                raise ValueError('Unexpected header size')
            header=json.loads(source.read(size))
        intervals=[]
        count=0
        for tensor,metadata in header.items():
            if tensor=='__metadata__':
                continue
            if tensor in actual or mapping['weight_map'].get(tensor)!=name:
                raise ValueError('Tensor/index ownership mismatch')
            actual[tensor]=name
            dtype=metadata['dtype']
            elements=math.prod(metadata['shape'])
            start,end=metadata['data_offsets']
            if start<0 or end<start or end-start!=elements*WIDTHS[dtype]:
                raise ValueError('Tensor shape/byte range mismatch')
            intervals.append((start,end))
            total_elements+=elements
            total_bytes+=end-start
            dtype_counts[dtype]=dtype_counts.get(dtype,0)+elements
            count+=1
        intervals.sort()
        expected=0
        for start,end in intervals:
            if start!=expected:
                raise ValueError('Tensor data gap or overlap')
            expected=end
        if path.stat().st_size!=8+size+expected:
            raise ValueError('Shard file length differs from tensor data')
        digest=sha(path)
        if digest!=recorded['shards'][name]:
            raise ValueError('Immutable grown-base shard fingerprint changed')
        receipts[name]={'sha256':digest,'tensor_count':count,'file_bytes':path.stat().st_size,'data_bytes':expected}
    if actual!=mapping['weight_map'] or total_bytes!=mapping['metadata']['total_size']:
        raise ValueError('Index total or tensor set differs from saved shards')
    if total_elements!=recorded['new_parameters']:
        raise ValueError('Stored scalar count differs from declared parameter count')
    return {'checkpoint':str(root),'index_sha256':sha(index),'lineage_sha256':sha(root/'growth.json'),
            'stored_parameter_elements':total_elements,'tensor_data_bytes':total_bytes,'stored_tensors':len(actual),
            'shards':receipts,'elements_by_dtype':dtype_counts,'all_header_bounds_valid':True,'all_source_hashes_valid':True,
            'model_loaded':False,'optimizer_or_activation_memory_measured':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.checkpoint)
    with args.out.open('x',encoding='utf8')as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps({key:result[key]for key in ('stored_parameter_elements','tensor_data_bytes','stored_tensors','elements_by_dtype','all_source_hashes_valid')}))
