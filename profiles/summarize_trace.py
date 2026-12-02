import json,sys,re,collections
f=sys.argv[1]; T=json.load(open(f))
ev=T["traceEvents"]
# active window: ProfilerStep#N events (cpu_op category 'user_annotation')
steps=[e for e in ev if e.get("name","").startswith("ProfilerStep#") and e.get("ph")=="X"]
steps.sort(key=lambda e:e["ts"]); print("profiler steps:",len(steps))
t0=steps[0]["ts"]; t1=steps[-1]["ts"]+steps[-1]["dur"]; wall=t1-t0
k=[e for e in ev if e.get("ph")=="X" and e.get("cat") in("kernel","gpu_memcpy","gpu_memset") and t0<=e["ts"]<=t1]
print("wall ms",wall/1e3,"n_gpu_events",len(k))
def cls(n,cat):
    l=n.lower()
    if cat=="gpu_memcpy": return "memcpy"
    if cat=="gpu_memset": return "memset"
    if re.search(r"flash|fmha|sdpa|attention|efficient_attention|cudnn.*(sdpa|fprop)|attn",l): return "attention (sdpa/flash)"
    if re.search(r"chunk_|fla_|delta|recompute_w_u|fwd_prepare|solve_tril|gated_delta|mamba",l): return "FLA/deltanet"
    if re.search(r"gemm|cutlass|cublas|nvjet|ampere_|sm\d+_xmma|wgmma|splitk|sgemm|bf16.*(s\d+|tn|nn|nt)|gemv|xmma|matmul|^mm|triton_tem|triton_mm",l): return "GEMM/matmul"
    if re.search(r"adam|multi_tensor|foreach|clip|norm_|l2norm|vectorized_elementwise.*(mul|add)|lerp|optimizer",l) and re.search(r"adam|multi_tensor|apply_|foreach",l): return "optimizer (adamw/foreach)"
    if re.search(r"cross_entropy|softmax|nll|log_softmax|ce_chunk|logsumexp|tanh",l): return "CE/softmax/softcap"
    if re.search(r"rms|norm|layer_norm",l): return "norm"
    if re.search(r"rope|rotary|cos|sin",l): return "rope"
    if l.startswith("triton_"): return "inductor fused (triton_*) elementwise/norm/rope/etc"
    return "other elementwise/reduce/index"
by=collections.Counter(); cnt=collections.Counter(); names=collections.Counter(); ncnt=collections.Counter()
for e in k:
    c=cls(e["name"],e["cat"]); by[c]+=e["dur"]; cnt[c]+=1
    names[e["name"]]+=e["dur"]; ncnt[e["name"]]+=1
# GPU busy = union of kernel intervals (streams may overlap)
iv=sorted((e["ts"],e["ts"]+e["dur"]) for e in k)
busy=0;cur=None
for a,b in iv:
    if cur is None: cur=[a,b]
    elif a<=cur[1]: cur[1]=max(cur[1],b)
    else: busy+=cur[1]-cur[0]; cur=[a,b]
busy+=cur[1]-cur[0]
tot=sum(by.values())
print(f"sum kernel time {tot/1e3:.1f} ms ; GPU busy (interval union) {busy/1e3:.1f} ms of {wall/1e3:.1f} ms wall => busy {busy/wall*100:.1f}% idle {100-busy/wall*100:.1f}%")
print("\nCategory share of summed kernel time:")
for c,v in by.most_common(): print(f"  {c:55s} {v/1e3:9.1f} ms {v/tot*100:5.1f}%  ({cnt[c]} kernels)  {v/wall*100:5.1f}% of wall")
print("\nTop 15 kernels:")
for n,v in names.most_common(15): print(f"  {v/1e3:8.1f} ms {v/tot*100:5.1f}% x{ncnt[n]:6d}  {n[:110]}")
# gaps
gaps=[b[0]-a[1] for a,b in zip(iv,iv[1:]) if b[0]>a[1]]
import statistics
print("\ngaps: n",len(gaps),"total ms",sum(gaps)/1e3,"gaps>100us:",sum(1 for g in gaps if g>100),"sum of >100us ms",sum(g for g in gaps if g>100)/1e3,"gaps>1ms:",sum(1 for g in gaps if g>1000),sum(g for g in gaps if g>1000)/1e3)
# per-step
for s in steps[:3]+steps[-1:]:
    kk=[e for e in k if s["ts"]<=e["ts"]<=s["ts"]+s["dur"]]
    print("step",s["name"],"dur ms",s["dur"]/1e3,"kernel sum",sum(e["dur"] for e in kk)/1e3)
print("steps avg ms",wall/len(steps)/1e3)
# host syncs
sy=[e for e in ev if e.get("ph")=="X" and e.get("cat") in("cuda_runtime","cuda_driver") and re.search(r"Synchronize|cudaMemcpy|cuMemcpy|cudaStreamWaitEvent|EventSynchronize|cudaMemcpyAsync",e["name"]) and t0<=e["ts"]<=t1]
c2=collections.Counter(e["name"] for e in sy); d2=collections.defaultdict(float)
for e in sy: d2[e["name"]]+=e["dur"]
print("\nhost sync-ish runtime calls in window:",len(steps),"steps")
for n,c in c2.most_common(8): print(f"  {n:40s} {c:6d} ({c/len(steps):.1f}/step) total {d2[n]/1e3:.1f} ms")
# optimizer & annotated
ann=[e for e in ev if e.get("ph")=="X" and e.get("name")=="optimizer_step" and t0<=e["ts"]<=t1]
print("optimizer_step CPU annot: n",len(ann),"avg ms",sum(e["dur"] for e in ann)/max(1,len(ann))/1e3)
