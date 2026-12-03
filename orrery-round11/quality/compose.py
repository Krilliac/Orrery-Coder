"""Best rank8 approximation of an additive effective LoRA matrix, without dense weights."""
import torch


def compose(a,b,original,coefficient=.5):
    result={};energy=[]
    for name in sorted(key for key in a if key.endswith('lora_A')):
        other=name[:-len('lora_A')]+'lora_B'
        # ΔW = B_A A_A + c B_B A_B - c B_0 A_0. Signs are in
        # left factors; QR/SVD is invariant to original factor gauges.
        left=torch.cat([a[other].double(),coefficient*b[other].double(),-coefficient*original[other].double()],dim=1)
        right=torch.cat([a[name].double(),b[name].double(),original[name].double()],dim=0)
        ql,rl=torch.linalg.qr(left,mode='reduced');qr,rr=torch.linalg.qr(right.T,mode='reduced')
        u,s,vh=torch.linalg.svd(rl@rr.T,full_matrices=False);rank=min(8,len(s));root=s[:rank].sqrt()
        result[other]=((ql@u[:,:rank])*root).float().contiguous()
        result[name]=(root[:,None]*(vh[:rank]@qr.T)).float().contiguous()
        total=float(s.square().sum());discard=float(s[rank:].square().sum())
        energy.append({'projection':name[:-len('.lora_A')],'total_frobenius_squared':total,'discarded_frobenius_squared':discard,'discarded_fraction':discard/max(total,1e-30)})
        assert result[name].shape==a[name].shape and result[other].shape==a[other].shape
        assert torch.isfinite(result[name]).all()and torch.isfinite(result[other]).all()
    total=sum(row['total_frobenius_squared']for row in energy);discard=sum(row['discarded_frobenius_squared']for row in energy)
    return result,{'coefficient':coefficient,'rank':8,'method':'QR of concatenated rank24 factors; SVD of <=24x24 core; best Frobenius rank8 reconstruction per projection','total_frobenius_squared':total,'discarded_frobenius_squared':discard,'discarded_fraction':discard/max(total,1e-30),'projections':energy}
