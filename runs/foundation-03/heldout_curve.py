from phase_a import *
from stratified_val import sample,score
import torch
if __name__=="__main__":
    torch.set_num_threads(2)
    sets={}
    for key,folder,n in [("lib",ROOT/"data/foundation-03/release-004",6),("program",ROOT/"data/program-foundation-03",72)]:
        batches,ledger=sample(folder,n)
        target=D/("stratified-"+key+"-ledger.json")
        if not target.exists():write(target,ledger)
        assert read(target)==ledger
        sets[key]=(batches,target)
    def run(k,path):
        for key,(batches,target) in sets.items():
            dest=D/("heldout-"+key+"-"+k+".json")
            if not dest.exists():
                start=time.monotonic();v=score(path,batches)
                write(dest,{**v,"seconds":time.monotonic()-start,"ledger_sha256":sha(target)})
    run("small-foundation",D/"small-cpt-clean/export")
    waitfile(D/"foundation-wide.stage.json",max(30,left()-900))
    run("wide-foundation",D/"wide-cpt/export")
    print("CURVES_COMPLETE",flush=True)
