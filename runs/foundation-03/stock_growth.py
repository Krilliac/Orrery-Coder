from phase_a import *
def expand_stock(tag,source,out):
    bf16=D/(tag+"-bf16")
    stage(tag+"-cast",[sys.executable,"-u",D/"cast_dense.py",source,bf16],bf16/"conversion.json",270)
    stage(tag+"-grow",cli("stream_grow_coder","--src",bf16,"--dst",out,"--num-experts",5,
        "--top-k",2,"--engram-buckets",4915200,"--engram-dim",512,"--engram-heads",4,"--chunk-mib",8,"--shard-mib",256,
        "--seed",191),out/"growth.json",560)
    g=read(out/"growth.json")
    assert g["dst_params"]["total_params"]==3056315393,g["dst_params"]
    return bf16
if __name__=="__main__":
    assert read(D/"wide-control-parity.json")["passed"]
    expand_stock("stock3b-control",D/"wide-control",D/"stock3b-control")
    print("3B_CONTROL_EXPORTED",flush=True)
