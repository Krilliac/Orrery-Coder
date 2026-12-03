"""Compare matched optimizer receipts and the complete first backward gradient on CPU."""
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    amd_path=HERE/"node/xt-training-bench/result-amd.json"
    rtx_path=HERE/"result-rtx.json"
    amd,rtx=read(amd_path),read(rtx_path)
    common=("script_sha256","base_weights_sha256","starting_adapter_sha256","batch_sha256","seed","optimizer",
            "warmup_steps","measured_steps","trainable_parameters","input_tokens_per_step","target_tokens_per_step",
            "autocast_dtype","master_dtype","batch_size","sequence_length")
    for name in common:assert amd[name]==rtx[name],name
    assert all(r["complete"] and r["all_parameters_finite"] and r["adapter_delta_l2"]>0 for r in (amd,rtx))
    def grad(path,rec):
        g=path.with_name(path.stem+"-first-grad.safetensors")
        assert hashlib.sha256(g.read_bytes()).hexdigest()==rec["first_grad_sha256"]
        return load_file(str(g))
    a,b=grad(amd_path,amd),grad(rtx_path,rtx)
    assert a.keys()==b.keys()
    aa=bb=ab=dd=0.;count=0
    for key in a:
        x=a[key].astype(np.float64,copy=False).ravel()
        y=b[key].astype(np.float64,copy=False).ravel()
        assert x.shape==y.shape
        aa+=float(x@x);bb+=float(y@y);ab+=float(x@y);dd+=float((x-y)@(x-y));count+=x.size
    assert aa>0 and bb>0 and count==amd["trainable_parameters"]
    fields=("device","torch","input_tokens_per_second","target_tokens_per_second","peak_allocated_bytes",
            "measured_steps","measured_seconds","first_loss","adapter_delta_l2")
    result={"complete":True,"identical_configuration":{k:amd[k] for k in common},
          "rx_9060_xt":{k:amd[k] for k in fields},"rtx_5070_ti":{k:rtx[k] for k in fields},
          "xt_fraction_of_rtx_throughput":amd["input_tokens_per_second"]/rtx["input_tokens_per_second"],
          "first_grad_parameters":count,"first_gradient_cosine":ab/(aa*bb)**.5,
          "first_gradient_relative_l2_vs_rtx":(dd/bb)**.5}
    (HERE/"GPU-COMPARISON.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k!="identical_configuration"}))


if __name__=="__main__":main()
