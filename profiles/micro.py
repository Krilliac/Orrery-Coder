import torch, time
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
dev="cuda"
def bench(f,n=50,w=10):
    for _ in range(w): f()
    torch.cuda.synchronize(); s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)/n
print(torch.cuda.get_device_name(0), torch.__version__)
for (M,K,N,name) in [(8192,1024,2816,"mlp gate/up"),(8192,2816,1024,"mlp down"),(8192,1024,1024,"q/o proj"),(8192,1024,32768,"lm_head"),(16384,1024,2816,"mlp gate/up M=16k")]:
    a=torch.randn(M,K,device=dev,dtype=torch.bfloat16); b=torch.randn(K,N,device=dev,dtype=torch.bfloat16)
    t=bench(lambda: a@b); print(f"GEMM {name:20s} {M}x{K}x{N}: {t*1e3:8.1f} us  {2*M*K*N/t/1e9:6.1f} TFLOPS")
B,H,KV,S,D=8,16,4,1024,64
q=torch.randn(B,H,S,D,device=dev,dtype=torch.bfloat16,requires_grad=True)
k=torch.randn(B,KV,S,D,device=dev,dtype=torch.bfloat16,requires_grad=True)
v=torch.randn(B,KV,S,D,device=dev,dtype=torch.bfloat16,requires_grad=True)
flops=4*B*H*S*S*D*0.5*3.5  # causal fwd(2 matmuls)+bwd(~2.5x) approx: fwd 4*B*H*S*S*D/2 ; bwd 2.5x fwd => 3.5x total
def run(backend,gqa_native):
    def f():
        with sdpa_kernel(backend):
            if gqa_native: o=F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True)
            else: o=F.scaled_dot_product_attention(q,k.repeat_interleave(4,1),v.repeat_interleave(4,1),is_causal=True)
            o.sum().backward()
    return f
for be in (SDPBackend.FLASH_ATTENTION,SDPBackend.EFFICIENT_ATTENTION,SDPBackend.CUDNN_ATTENTION):
    for g in (True,False):
        try:
            t=bench(run(be,g),n=30); print(f"SDPA {be.name:20s} gqa_native={g}: fwd+bwd {t*1e3:8.0f} us  ~{flops/t/1e9:5.1f} TFLOPS(causal-effective)")
        except Exception as ex: print(f"SDPA {be.name} gqa_native={g}: FAIL {str(ex)[:90]}")
with torch.no_grad():
    from torch.nn.attention import SDPBackend
    pass
print("default dispatch (what train_lm does):", end=" ")
t=bench(lambda: F.scaled_dot_product_attention(q,k,v,is_causal=True,enable_gqa=True).sum().backward(),n=30); print(f"{t*1e3:.0f} us")
